#include "../include/pirate/Dedisperser.hpp"
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/CudaStreamPool.hpp"
#include "../include/pirate/CudaEventRingbuf.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/RingbufCopyKernel.hpp"
#include "../include/pirate/TreeGriddingKernel.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/CoalescedDdKernel2.hpp"
#include "../include/pirate/GpuDequantizationKernel.hpp"
#include "../include/pirate/GpuBowtieGrouper.hpp"   // GpuGrouperBase, and test_one()'s grouper
#include "../include/pirate/XEngineMetadata.hpp"    // test_one()'s grouper
#include "../include/pirate/MegaRingbuf.hpp"
#include "../include/pirate/varmap.hpp"
#include "../include/pirate/constants.hpp"  // xdiv(), pow2()
#include "../include/pirate/inlines.hpp"  // xdiv(), pow2()
#include "../include/pirate/utils.hpp"    // safe_memcpy_*

#include <ksgpu/rand_utils.hpp>
#include <ksgpu/test_utils.hpp>
#include <ksgpu/cuda_utils.hpp>   // CudaStreamWrapper
#include <ksgpu/KernelTimer.hpp>

#include <optional>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif

// General notes on synchronization and ring buffers, useful for reference
// throughout this code.
//
//  - 6 MegaRingbuf zones: gpu, host, g2h, h2g, et_host, et_gpu
//
//  - 5+2 MegaRingbuf-adjacent kernels: dd1, g2g, g2h, h2g, cdd2, et_h2h, et_h2g
//
//  - Per-kernel inbufs and outbufs:
//
//      dd1 kernel:     inbufs []                 outbufs [gpu,g2h]
//      g2g kernel:     inbufs [gpu]              outbufs [g2h]
//      g2h kernel:     inbufs [g2h]              outbufs [host]
//      h2g kernel:     inbufs [host]             outbufs [h2g]
//      cdd2 kernel:    inbufs [gpu,h2g,et_gpu]   outbufs []
//      et_h2h kernel:  inbufs [host]             outbufs [et_host]
//      et_h2g kernel:  inbufs [et_host]          outbufs [et_gpu]
//
// FIXME now that the dust has settled, this synchronization logic is mechanical
// enough that I could capture it in a KernelGraph helper class, which keeps track
// of lagged dependencies between kernels. A KernelGraph::Node could represent
// a kernel, and contain shared_ptr<CudaEventRingbuf>. A KernelGraph::Edge could
// represent a kernel dependency with lags. (There may also be a KernelGraph::Buffer
// used temporarily when building the graph.) Note that initializing CudaEventRingbuf
// capacities may be a sticking point. Don't forget KernelGraph::to_yaml()!
//
// Note that this code always synchronizes with g2h/h2g streams, and always spawns
// an early trigger thread, even in simple cases where there are no host buffers
// (or no early triggers). This small inefficiency is something that a KernelGraph
// could fix.
//
// Note that the synchronization between main thread and et_h2h thread
// is entirely via CudaEventRingbufs:
//
//   - evrb_g2h: produced in main thread, consumed in worker
//   - evrb_cdd2: produced in main thread, consumed in worker
//   - evrb_et_h2g: produced in worker, consumed in main thread


// Helper for GpuDedisperser constructor.
// Concatenate scalar + vector.
template<typename T>
static inline vector<T> svcat(const T &s, const vector<T> &v)
{
    long n = v.size();
    vector<T> ret(n+1);

    ret[0] = s;
    for (long i = 0; i < n; i++)
        ret[i+1] = v[i];

    return ret;
}


// Static factory function.
std::shared_ptr<GpuDedisperser> GpuDedisperser::create(const GpuDedisperser::Params &params)
{
    return std::shared_ptr<GpuDedisperser>(new GpuDedisperser(params));
}


GpuDedisperser::GpuDedisperser(const GpuDedisperser::Params &params_) :
    params(params_)
{
    xassert(params.plan);

    // The plan must be a COMPLETE one (DedispersionPlan::Params::mega_ringbuf and gpu_kernels
    // both true): the kernel and buffer params used below are only filled in a gpu_kernels plan.
    xassert(params.plan->params.mega_ringbuf);
    xassert(params.plan->params.gpu_kernels);
    xassert(params.stream_pool);
    xassert(params.cuda_device_id >= 0);
    xassert_eq(params.plan->num_active_batches, params.stream_pool->num_compute_streams);

    if (params.num_consumers < 0) {
        stringstream ss;
        ss << "GpuDedisperser constructor: params.num_consumers=" << params.num_consumers
           << " must be >= 0 (0 is allowed; the default of -1 is a 'you forgot to set it' sentinel)";
        throw runtime_error(ss.str());
    }

    // Size per-consumer state vectors to params.num_consumers. evrb_release_output
    // is filled below alongside the other CudaEventRingbufs.
    this->curr_output_acquire_seq_id.assign(params.num_consumers, 0);
    this->curr_output_release_seq_id.assign(params.num_consumers, 0);
    this->evrb_release_output.assign(params.num_consumers, nullptr);

    if (params.nbatches_out == 0)
        params.nbatches_out = params.plan->num_active_batches;

    if (params.nbatches_wt == 0)
        params.nbatches_wt = params.plan->num_active_batches;

    xassert(params.nbatches_out >= params.plan->num_active_batches);
    xassert(params.nbatches_wt >= params.plan->num_active_batches);

    this->plan = params.plan;
    this->stream_pool = params.stream_pool;
    this->mega_ringbuf = plan->mega_ringbuf;
    this->config = plan->config;

    // There's some cut-and-paste between this constructor and the ReferenceDedisperser
    // constructor, but not enough to bother defining a common base class.

    this->dtype = plan->dtype;
    this->nfreq = plan->nfreq;
    this->nt_in = plan->nt_in;
    this->total_beams = plan->beams_per_gpu;
    this->beams_per_batch = plan->beams_per_batch;
    this->nstreams = plan->num_active_batches;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->ntrees = plan->ntrees;
    this->trees = plan->trees;

    long bytes_per_elt = xdiv(dtype.nbits, 8);
    long nbits_per_segment = plan->nelts_per_segment * dtype.nbits;
    xassert_eq(nbits_per_segment, 8 * constants::bytes_per_gpu_cache_line);  // currently assumed in a few places
    
    // input_arrays: shape (nstreams, beams_per_batch, nfreq, nt_in).
    long input_nbytes = nstreams * beams_per_batch * nfreq * nt_in * bytes_per_elt;
    resource_tracker.add_gmem_footprint("input_arrays", input_nbytes, true);

    // Tree gridding kernel.
    this->tree_gridding_kernel = make_shared<GpuTreeGriddingKernel> (plan->tree_gridding_kernel_params);
    this->resource_tracker += tree_gridding_kernel->resource_tracker;

    // Lagged downsampler.
    this->lds_kernel = GpuLaggedDownsamplingKernel::make(plan->lds_params);
    this->resource_tracker += lds_kernel->resource_tracker;

    // Stage1 dedispersion buffers.
    for (long istream = 0; istream < nstreams; istream++) {
        DedispersionBuffer buf(plan->stage1_dd_buf_params);
        this->resource_tracker.add_gmem_footprint("stage1_dd_bufs", buf.footprint_nbytes, true);
        this->stage1_dd_bufs.push_back(buf);
    }

    // Stage1 dedispersion kernels.
    for (long ipri = 0; ipri < plan->num_primary_trees; ipri++) {
        const DedispersionKernelParams &dd_params = plan->stage1_dd_kernel_params.at(ipri);
        auto dd_kernel = make_shared<GpuDedispersionKernel> (dd_params);
        this->resource_tracker += dd_kernel->resource_tracker;
        this->stage1_dd_kernels.push_back(dd_kernel);
    }

    // MegaRingbuf.
    this->gpu_ringbuf_nelts = plan->mega_ringbuf->gpu_global_nseg * plan->nelts_per_segment;
    this->host_ringbuf_nelts = plan->mega_ringbuf->host_global_nseg * plan->nelts_per_segment;
    this->resource_tracker.add_gmem_footprint("gpu_ringbuf", gpu_ringbuf_nelts * bytes_per_elt, true);
    this->resource_tracker.add_hmem_footprint("host_ringbuf", host_ringbuf_nelts * bytes_per_elt, true);

    // MegaRingbuf copy kernels.
    this->g2g_copy_kernel = make_shared<GpuRingbufCopyKernel> (plan->g2g_copy_kernel_params);
    this->h2h_copy_kernel = make_shared<CpuRingbufCopyKernel> (plan->h2h_copy_kernel_params);
    this->resource_tracker += g2g_copy_kernel->resource_tracker;
    this->resource_tracker += h2h_copy_kernel->resource_tracker;

    // Main GPU<->host copies.
    long SB = constants::bytes_per_gpu_cache_line;
    for (const MegaRingbuf::Zone &host_zone: plan->mega_ringbuf->host_zones) {
        long nbytes = beams_per_batch * host_zone.segments_per_frame * SB;
        resource_tracker.add_memcpy_g2h("g2h", nbytes);
        resource_tracker.add_memcpy_h2g("h2g", nbytes); 
    }

    // et_host -> et_gpu (early trigger only)
    long et_nbytes = beams_per_batch * plan->mega_ringbuf->et_host_zone.segments_per_frame * SB;
    resource_tracker.add_memcpy_h2g("et_h2g", et_nbytes);

    // cdd2 kernels.
    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionKernelParams &dd_params = plan->stage2_dd_kernel_params.at(itree);
        const PeakFindingKernelParams &pf_params = plan->stage2_pf_params.at(itree);
        auto cdd2_kernel = make_shared<CoalescedDdKernel2> (dd_params, pf_params);
        this->resource_tracker += cdd2_kernel->resource_tracker;
        this->cdd2_kernels.push_back(cdd2_kernel);
        this->Dcores.push_back(cdd2_kernel->Dcore);
    }

    // Set up the output ringbuf shape metadata (output_ringbuf.allocate() uses
    // it later). Axis 0 has length (nbatches_out * beams_per_batch); see the
    // doc-comment on struct Outputs.
    output_ringbuf.dtype = dtype;
    output_ringbuf.nbeams = params.nbatches_out * beams_per_batch;

    // Peak-finding weight/output arrays.
    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &tree = trees.at(itree);
        const vector<long> &wt_shape = cdd2_kernels.at(itree)->expected_wt_shape;
        const vector<long> &wt_strides = cdd2_kernels.at(itree)->expected_wt_strides;

        // "Extended" weight shapes with an extra length-(nbatches_wt) axis added.
        this->extended_wt_shapes.push_back(svcat(params.nbatches_wt, wt_shape));
        this->extended_wt_strides.push_back(svcat(wt_shape[0] * wt_strides[0], wt_strides));

        long wt_nbytes = params.nbatches_wt * wt_shape[0] * wt_strides[0] * bytes_per_elt;
        resource_tracker.add_gmem_footprint("wt_arrays", wt_nbytes, true);

        output_ringbuf.ndm_out.push_back(tree.ndm_out);
        output_ringbuf.nt_out.push_back(tree.nt_out);

        long out_nelts = output_ringbuf.nbeams * tree.ndm_out * tree.nt_out;
        resource_tracker.add_gmem_footprint("out_max", out_nelts * bytes_per_elt, true);
        resource_tracker.add_gmem_footprint("out_argmax", out_nelts * 4, true);  // uint = 4 bytes
    }

    // Grouper: its persistent state (GPU and host memory), plus one scratch array per compute
    // stream (see allocate()). Its plan must be ours: the grouper checks every batch against its
    // own plan's shapes. Its device and initial_chunk must be ours too: it checks each batch's
    // ichunk_fpga_based, and its kernels run on our streams.
    if (params.grouper) {
        xassert(params.grouper->plan == params.plan);
        xassert_eq(params.grouper->cuda_device_id, params.cuda_device_id);
        xassert_eq(params.grouper->initial_chunk, params.initial_chunk);
        this->resource_tracker += params.grouper->resource_tracker;

        // One footprint entry per array, so that each allocation is aligned separately.
        if (params.grouper->scratch_nelts > 0)
            for (long i = 0; i < nstreams; i++)
                resource_tracker.add_gmem_footprint("grouper_scratch", params.grouper->scratch_nelts * 8, true);
    }

    // The kernel-launching code makes assumptions about the MegaRingbuf buffer sizes.
    // List all of these assumptions in one place, and check them.

    const long BT = total_beams;                 // total beams
    const long BA = nstreams * beams_per_batch;  // active beams

    shared_ptr<MegaRingbuf> mega_ringbuf = plan->mega_ringbuf;
    long max_clag = mega_ringbuf->max_clag;

    xassert_divisible(config.beams_per_gpu, config.beams_per_batch);   // assert that length-BB copies don't "wrap"
    xassert(mega_ringbuf->gpu_zones.size() == uint(max_clag+1));
    xassert(mega_ringbuf->host_zones.size() == uint(max_clag+1));
    xassert(mega_ringbuf->h2g_zones.size() == uint(max_clag+1));
    xassert(mega_ringbuf->g2h_zones.size() == uint(max_clag+1));

    for (int clag = 0; clag <= mega_ringbuf->max_clag; clag++) {
        MegaRingbuf::Zone &host_zone = mega_ringbuf->host_zones.at(clag);
        MegaRingbuf::Zone &g2h_zone = mega_ringbuf->g2h_zones.at(clag);
        MegaRingbuf::Zone &h2g_zone = mega_ringbuf->h2g_zones.at(clag);

        xassert(host_zone.segments_per_frame == g2h_zone.segments_per_frame);
        xassert(host_zone.segments_per_frame == h2g_zone.segments_per_frame);

        xassert(host_zone.num_frames == clag*BT + BA);
        xassert(g2h_zone.num_frames == BA);
        xassert(h2g_zone.num_frames == BA);
    }

    MegaRingbuf::Zone &eth_zone = mega_ringbuf->et_host_zone;
    MegaRingbuf::Zone &etg_zone = mega_ringbuf->et_gpu_zone;

    xassert(eth_zone.segments_per_frame == etg_zone.segments_per_frame);
    xassert(eth_zone.num_frames == BA);
    xassert(etg_zone.num_frames == BA);

    // Index lags between kernels. Used both for the CudaEventRingbuf capacities
    // below, and for the kernel-launch synchronization later in this file. A
    // placeholder (2*nstreams) is used where a host ringbuf / early triggers are
    // absent. (host_seq_lag >= nstreams is asserted below, see prefetch logic.)

    bool has_host_ringbuf = (mega_ringbuf->host_global_nseg > 0);
    bool has_early_triggers = (mega_ringbuf->et_host_zone.segments_per_frame > 0);

    this->host_seq_lag = has_host_ringbuf ? (mega_ringbuf->min_host_clag * nbatches) : (2*nstreams);
    this->et_seq_headroom = has_early_triggers ? (mega_ringbuf->min_et_headroom * nbatches) : (2*nstreams);
    this->et_seq_lag = has_early_triggers ? (mega_ringbuf->min_et_clag * nbatches) : (2*nstreams);

    // Initialize CudaEventRingbufs. Each ring's max_size is the worst-case
    // host-side span = the max lag between the producer's record() and the
    // slowest consumer's wait()/synchronize(). See "general notes" at the
    // top of this file, and notes/cuda_event_ringbuf.md.
    //
    // Threads below:
    //   D = caller of acquire_input + release_input_and_launch_dd_kernels
    //   W = early-trigger worker (_worker_main)
    //   A/R = acquire_output/release_output caller(s).
    //
    // D and W run in lockstep (D <= W <= D+S, enforced by the blocking et_h2g/cdd2
    // waits in the launch code), so every D<->W cross-thread lag is bounded by S.
    //
    // A ring with a cross-thread consumer records with blocking=true (an
    // under-sized ring then throttles instead of throwing) and adds +S of
    // headroom so the producer does not block in steady state.

    const long S   = nstreams;             // = num_active_batches = #compute streams
    const long nb  = nbatches;             // batches per time chunk
    const long no  = params.nbatches_out;  // output ring depth in batches (>= S)
    const long hsl = host_seq_lag;
    const long esl = et_seq_lag;

    // tg: producer D; consumer acq_input (D, lag S). span = S.
    this->evrb_tree_gridding = make_shared<CudaEventRingbuf> ("tree_gridding", 1, S);

    // g2g: producer D; consumer g2h-launch (D, lag 0). span = 1.
    this->evrb_g2g = make_shared<CudaEventRingbuf> ("g2g", 1, 1);

    // g2h: producer D; consumers dd1 (D, lag S), h2g-launch (D, lag hsl-S),
    // et_h2h (W, lag esl). span = max(S, hsl-S, esl); +S for the cross-thread W.
    this->evrb_g2h = make_shared<CudaEventRingbuf> ("g2h", 3, max(max(S, hsl-S), esl) + S);

    // h2g: producer D records (seq_id+S) (prefetch); consumers cdd2-launch and
    // g2h-launch (both D), the latter at lag 2S behind the recorded index. span = 2S.
    this->evrb_h2g = make_shared<CudaEventRingbuf> ("h2g", 2, 2*S);

    // cdd2: producer D; consumers tg (D, lag nb), h2g-launch (D, lag 0),
    // et_h2g-launch (W, lag S), acquire_output x N (A, lag up to no when output
    // is batched, e.g. test_one). span = max(nb, no); +S for the cross-thread A/W.
    this->evrb_cdd2 = make_shared<CudaEventRingbuf> ("cdd2", params.num_consumers + 3, max(nb, no) + S);

    // et_h2g: producer W; consumers et_h2h (W, lag S), cdd2-launch (D, lag <= S
    // via lockstep). span = S; +S for the cross-thread D. (The g2h code's
    // synchronize_with_producer() on this ring does not count as a consumer.)
    this->evrb_et_h2g = make_shared<CudaEventRingbuf> ("et_h2g", 2, 2*S);

    // output_<k> (one per output consumer): producer release_output (R);
    // consumer cdd2-launch back-pressure (D, lag no). span = no; +S for the
    // cross-thread (R vs D) case.
    for (long c = 0; c < params.num_consumers; c++) {
        string name = "output_" + to_string(c);
        this->evrb_release_output[c] = make_shared<CudaEventRingbuf> (name, 1, no + S);
    }

    // grouper (only if params.grouper): producer D (the grouper launch); consumer cdd2-launch
    // (D, lag no). span = no, on thread D.
    if (params.grouper)
        this->evrb_grouper = make_shared<CudaEventRingbuf> ("grouper", 1, no);

    // Note special "prefetch" logic for h2g copies!!
    // I can't decide if this way of doing it is elegant or a hack :)
    //
    // When gpu kernels are queued (in GpuDedisperser::release_input_and_launch_dd_kernels()),
    // instead of queueing h2g(seq_id), we queue h2g(seq_id + nstreams).
    // This should improve throughput, by "prefetching" the h2g data for
    // the next batch of gpu kernels.

    // For h2g prefetching to work, the following assert must be satisfied.
    xassert_ge(host_seq_lag, nstreams);

    // To implement h2g prefetching, we pretend that the first (nstreams) batches
    // of h2g data have already been copied, by calling evrb_h2g.record(). Note
    // that this data is all-zeroes anyway, by the previous assert.
    for (long seq_id = 0; seq_id < nstreams; seq_id++) {
        cudaStream_t s = stream_pool->low_priority_h2g_stream;
        // blocking=false: all h2g consumers are on thread D (same thread).
        evrb_h2g->record(s, seq_id, /*blocking=*/false);
    }

    // Note that we don't implement any sort of prefetching for the et_h2g
    // copy, since it's launched asychronously in a worker thread anyway.
}


void GpuDedisperser::allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    // Per the strict stoppable-class policy (notes/stoppable_class.md), ANY
    // exception thrown from this entry point (including the precondition and
    // aflags checks) stops the GpuDedisperser.
    try {
        _allocate(gpu_allocator, host_allocator);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuDedisperser::_allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    // Stopped-check + double-call guard under the mutex. On an error-stopped
    // instance the saved root cause is rethrown, in preference to an
    // arbitrary downstream allocation failure.
    //
    // The guard flag is 'allocate_called' (set HERE), not 'is_allocated' (set
    // at the end): checking is_allocated alone would let two CONCURRENT
    // allocate() calls both pass and both spawn a worker, and the second
    // 'this->worker = ...' assignment would run on a joinable std::thread
    // (std::terminate). No reset on a throw path: any throw from this entry
    // point permanently stops the object, so later allocate() calls rethrow
    // the stored error before ever seeing the flag.
    {
        std::unique_lock<std::mutex> ul(mutex);
        _throw_if_stopped("allocate");
        if (this->allocate_called)
            throw runtime_error("double call to GpuDedisperser::allocate()");
        this->allocate_called = true;
    }

    if (!(gpu_allocator.aflags & af_gpu))
        throw runtime_error("GpuDedisperser::allocate(): gpu_allocator.aflags must contain af_gpu");
    if (!(gpu_allocator.aflags & af_zero))
        throw runtime_error("GpuDedisperser::allocate(): gpu_allocator.aflags must contain af_zero");

    if (!(host_allocator.aflags & af_rhost))
        throw runtime_error("GpuDedisperser::allocate(): host_allocator.aflags must contain af_rhost");
    if (!(host_allocator.aflags & af_zero))
        throw runtime_error("GpuDedisperser::allocate(): host_allocator.aflags must contain af_zero");

    long gpu_nbytes_before = gpu_allocator.get_nbytes_allocated();
    long host_nbytes_before = host_allocator.get_nbytes_allocated();

    // Note: we allocate the output_ringbuf first, so that it will be located as
    // close as possible to the gpu_allocator 'base' pointer. This seems preferable,
    // since we plan to share the output_ringbuf over cuda IPC (but I'm not sure if
    // it's really necessary.)
    //
    // Note: output_ringbuf shape metadata was initialized in the GpuDedisperser constructor.
    output_ringbuf.allocate(gpu_allocator);

    input_arrays = gpu_allocator.allocate_array<void>(dtype, {nstreams, beams_per_batch, nfreq, nt_in});

    for (DedispersionBuffer &buf: stage1_dd_bufs)
        buf.allocate(gpu_allocator);

    // wt_arrays
    for (long itree = 0; itree < ntrees; itree++) {
        const vector<long> &eshape = extended_wt_shapes.at(itree);
        const vector<long> &estrides = extended_wt_strides.at(itree);
        wt_arrays.push_back(gpu_allocator.allocate_array<void>(dtype, eshape, estrides));
    }

    this->tree_gridding_kernel->allocate(gpu_allocator);
    
    for (auto &kernel: this->stage1_dd_kernels)
        kernel->allocate(gpu_allocator);
    
    for (auto &kernel: this->cdd2_kernels)
        kernel->allocate(gpu_allocator);

    this->gpu_ringbuf = gpu_allocator.allocate_array<void>(dtype, { gpu_ringbuf_nelts });
    this->host_ringbuf = host_allocator.allocate_array<void>(dtype, { host_ringbuf_nelts });    

    this->lds_kernel->allocate(gpu_allocator);
    this->g2g_copy_kernel->allocate(gpu_allocator);

    // The grouper's persistent state, and one scratch array per compute stream (zeroed, since
    // gpu_allocator has af_zero). These go after all of our own allocations, so that
    // output_ringbuf stays first in the gpu_allocator (which GpuExternalGrouper's CUDA IPC
    // export requires), and the footprint checks below cover them.
    if (params.grouper) {
        params.grouper->allocate(gpu_allocator, host_allocator);
        if (params.grouper->scratch_nelts > 0)
            for (long i = 0; i < nstreams; i++)
                this->grouper_scratch.push_back(gpu_allocator.allocate_array<ulong> ({params.grouper->scratch_nelts}));
    }

    long gpu_nbytes_allocated = gpu_allocator.get_nbytes_allocated() - gpu_nbytes_before;
    long host_nbytes_allocated = host_allocator.get_nbytes_allocated() - host_nbytes_before;
    // cout << "GpuDedisperser: " << gpu_nbytes_allocated << " bytes allocated on GPU" << endl;
    // cout << "GpuDedisperser: " << host_nbytes_allocated << " bytes allocated on host" << endl;

    xassert_eq(gpu_nbytes_allocated, resource_tracker.get_gmem_footprint());

    // Cross-check the host allocator's bump-pointer advance against the
    // ResourceTracker's predicted hmem footprint. With a shared host allocator
    // (params.shared_host_allocator), other threads may have carved from it
    // between the two get_nbytes_allocated() snapshots above, so the delta can
    // legitimately exceed our own footprint -- assert only the inequality.
    // (The delta can't be less: our allocation advances the monotone counter
    // by exactly the footprint, and concurrent carves only add to it.)
    if (params.shared_host_allocator)
        xassert_ge(host_nbytes_allocated, resource_tracker.get_hmem_footprint());
    else
        xassert_eq(host_nbytes_allocated, resource_tracker.get_hmem_footprint());

    // Last step before the worker is spawned, since GpuExternalGrouper::init_ring() spawns its
    // own threads. If anything here throws, allocate()'s wrapper calls stop(), which cascades
    // into the grouper.
    if (params.grouper)
        params.grouper->init_ring(output_ringbuf);

    // Publish is_allocated and spawn the worker thread (thread-backed class
    // pattern) in one critical section: the thread handle is teardown state,
    // published under the mutex like the rest (see "Spawning, joining, and
    // teardown" in notes/cpp.md). The stopped-recheck closes the window where
    // a stop() lands mid-allocate: without it, allocate() would silently
    // succeed on a stopped instance and spawn the worker post-stop. (That
    // worker would exit promptly -- every call on a stopped CudaEventRingbuf
    // throws -- and ~GpuDedisperser joins unconditionally, so the recheck is
    // about correct entry-point semantics, not a leak.) Holding the lock
    // across the spawn is safe: we never wait on the worker, and the worker
    // takes this mutex only via stop() in its catch-all, blocking briefly at
    // worst.
    {
        std::unique_lock<std::mutex> ul(mutex);
        _throw_if_stopped("allocate");
        this->is_allocated = true;
        this->worker = std::thread(&GpuDedisperser::worker_main, this);
    }
}


GpuDedisperser::~GpuDedisperser()
{
    // Save the calling thread's current CUDA device so we can restore it
    // on exit. We switch to params.cuda_device_id for the CudaEventRingbuf::stop
    // and cudaStreamSynchronize calls below, since those interact with events
    // and streams that were created on that device. cudaGetDevice and
    // cudaSetDevice are called without CUDA_CALL so we never raise from
    // inside a destructor.
    int saved_device = -1;
    bool saved = (cudaGetDevice(&saved_device) == cudaSuccess);
    cudaSetDevice(params.cuda_device_id);

    // Stop the worker thread. GpuDedisperser::stop() cascades stop() to all the
    // internal CudaEventRingbufs, which unblocks any blocking wait/synchronize in
    // the worker thread so it exits before the worker.join() below. (stop() is
    // idempotent, so this is correct whether or not stop() already ran earlier.)
    this->stop();

    // Join the worker thread.
    if (worker.joinable())
        worker.join();

    // Synchronize all streams in stream_pool after joining the worker thread.
    // This ensures that before GPU arrays are freed (in subsequent destructors),
    // all kernels that perform IO on those arrays have completed. Without this
    // synchronization, we would have a race condition where array memory could
    // be freed while GPU kernels are still accessing it.
    //
    // Accepted risk: cudaStreamSynchronize (like cudaEventSynchronize --
    // see the blocking_sync note in CudaEventRingbuf.hpp) cannot be
    // interrupted by stop(); if the GPU itself hangs, this destructor
    // hangs rather than exiting with the error text.
    if (stream_pool) {
        cudaStreamSynchronize(stream_pool->low_priority_g2h_stream);
        cudaStreamSynchronize(stream_pool->low_priority_h2g_stream);
        cudaStreamSynchronize(stream_pool->high_priority_g2h_stream);
        cudaStreamSynchronize(stream_pool->high_priority_h2g_stream);
        for (auto &s : stream_pool->compute_streams)
            cudaStreamSynchronize(s);
    }

    // Restore the caller-thread's prior CUDA device. (Member destructors that
    // run after this point will see the restored device; if any of them
    // invoke CUDA APIs they'll do so on the caller's context.)
    if (saved)
        cudaSetDevice(saved_device);
}


void GpuDedisperser::stop(std::exception_ptr e) const
{
    std::lock_guard<std::mutex> lock(mutex);
    if (is_stopped) return;
    is_stopped = true;
    error = e;

    // Cascade stop() to the internal CudaEventRingbufs so that any thread
    // parked in a blocking wait / synchronize / synchronize_with_producer
    // (e.g. an external caller of release_input_and_launch_dd_kernels,
    // or our own et_h2h worker) throws and exits promptly. 'e' is forwarded
    // (see "Error reporting" in notes/stoppable_class.md): waiters rethrow
    // the root cause, or throw a generic "called on stopped instance"
    // message on a clean stop. This cascade is also what lets ~GpuDedisperser
    // unblock and join the worker thread by calling stop() alone. NOTE:
    // stopping an evrb does NOT cancel in-flight GPU work or destroy the cuda
    // events -- ~GpuDedisperser still synchronizes all streams before any GPU
    // array is freed.
    if (evrb_tree_gridding) evrb_tree_gridding->stop(e);
    if (evrb_g2g)           evrb_g2g->stop(e);
    if (evrb_g2h)           evrb_g2h->stop(e);
    if (evrb_h2g)           evrb_h2g->stop(e);
    if (evrb_cdd2)          evrb_cdd2->stop(e);
    if (evrb_et_h2g)        evrb_et_h2g->stop(e);
    for (auto &r : evrb_release_output)
        if (r) r->stop(e);
    if (evrb_grouper)       evrb_grouper->stop(e);

    // Cascade to the grouper (e.g. GpuExternalGrouper cancels its gRPC session, which unblocks
    // its threads, and GpuBowtieGrouper wakes its event thread). Safe under our mutex: the
    // grouper never calls back into us.
    if (params.grouper)
        params.grouper->stop(e);

    // GpuDedisperser doesn't currently need a condition_variable.
    // See comment in Dedisperser.hpp.
    // cv.notify_all();
}


void GpuDedisperser::_throw_if_stopped(const char *method_name)
{
    // Caller must hold mutex.
    if (error)
        std::rethrow_exception(error);

    if (is_stopped) {
        throw std::runtime_error(std::string("GpuDedisperser::") + method_name + " called on stopped instance");
    }
}


void GpuDedisperser::_throw_if_unallocated(const char *method_name)
{
    // Caller must hold mutex (is_allocated is mutex-protected). Besides
    // catching call-before-allocate bugs with a clean exception (an unlocked
    // read would be a data race in exactly that case), the locked check gives
    // the caller an acquire-fence that orders its reads of the allocated
    // members (input_arrays, wt_arrays, ...) after _allocate()'s writes,
    // which are released by the critical section that sets is_allocated.
    if (!is_allocated) {
        throw std::runtime_error(std::string("GpuDedisperser::") + method_name + " called before allocate()");
    }
}


void GpuDedisperser::worker_main()
{
    try {
        CUDA_CALL(cudaSetDevice(params.cuda_device_id));
        // _worker_main never returns normally: its for(;;) loop exits only
        // by throwing (an evrb wait throws once stop() cascades into the
        // internal ringbufs). The catch below makes that the normal
        // shutdown path -- stop() is a no-op if already stopped.
        _worker_main();
    } catch (...) {
        stop(std::current_exception());
    }
}


// ------------------------------------------------------------------------------------------


void GpuDedisperser::_launch_tree_gridding(long ichunk, long ibatch, cudaStream_t stream)
{
    long istream = (ichunk * nbatches + ibatch) % nstreams;
    Array<void> &dd_buf0 = stage1_dd_bufs.at(istream).bufs.at(0);
    tree_gridding_kernel->launch(dd_buf0, input_arrays.slice(0,istream), stream);
}


void GpuDedisperser::_launch_lagged_downsampler(long ichunk, long ibatch, cudaStream_t stream)
{
    long istream = (ichunk * nbatches + ibatch) % nstreams;
    lds_kernel->launch(stage1_dd_bufs.at(istream), ichunk, ibatch, stream);
}


void GpuDedisperser::_launch_dd_stage1(long ichunk, long ibatch, cudaStream_t stream)
{
    long istream = (ichunk * nbatches + ibatch) % nstreams;

    for (long ipri = 0; ipri < plan->num_primary_trees; ipri++) {
        shared_ptr<GpuDedispersionKernel> kernel = stage1_dd_kernels.at(ipri);
        const DedispersionKernelParams &kp = kernel->params;
        Array<void> dd_buf = stage1_dd_bufs.at(istream).bufs.at(ipri);

        // See comments in DedispersionKernel.hpp for an explanation of this reshape operation.
        dd_buf = dd_buf.reshape({ kp.beams_per_batch, pow2(kp.amb_rank), pow2(kp.dd_rank), kp.ntime });
        kernel->launch(dd_buf, this->gpu_ringbuf, ichunk, ibatch, stream);
    }
}


void GpuDedisperser::_launch_et_g2g(long ichunk, long ibatch, cudaStream_t stream)
{
    // copies from 'gpu' zones to 'g2h' zones
    this->g2g_copy_kernel->launch(this->gpu_ringbuf, ichunk, ibatch, stream);
}


void GpuDedisperser::_do_et_h2h(long ichunk, long ibatch)
{
    // copy host -> et_host
    //
    // No synchronization here: the caller (_worker_main) already synchronizes the
    // producer of this kernel's input (the g2h copy, via evrb_g2h->synchronize())
    // and the consumer of its output (the et_h2g copy, via evrb_et_h2g->synchronize())
    // before calling _do_et_h2h(). (This is a plain host-side memcpy, not a stream
    // kernel, so those host-blocking synchronize() calls are what make it safe.)
    this->h2h_copy_kernel->apply(this->host_ringbuf, ichunk, ibatch);
}


void GpuDedisperser::_launch_et_h2g(long ichunk, long ibatch, cudaStream_t stream)
{
    const long SB = constants::bytes_per_gpu_cache_line;   // bytes per segment
    const long iframe = (ichunk * total_beams) + (ibatch * beams_per_batch);

    MegaRingbuf::Zone &eth_zone = plan->mega_ringbuf->et_host_zone;
    MegaRingbuf::Zone &etg_zone = plan->mega_ringbuf->et_gpu_zone;

    // Note: there are some relevant asserts in the GpuDedisperser constructor.
    long soff = eth_zone.segment_offset_of_frame(iframe);
    long doff = etg_zone.segment_offset_of_frame(iframe);
    char *src = (char *) this->host_ringbuf.data + (soff * SB);
    char *dst = (char *) this->gpu_ringbuf.data + (doff * SB);
    long nbytes = beams_per_batch * etg_zone.segments_per_frame * SB;
    safe_memcpy_h2g_async(dst, src, nbytes, stream);
}


void GpuDedisperser::_launch_g2h(long ichunk, long ibatch, cudaStream_t stream)
{    
    const long SB = constants::bytes_per_gpu_cache_line;   // bytes per segment
    const long iframe = (ichunk * total_beams) + (ibatch * beams_per_batch);

    for (int clag = 0; clag <= plan->mega_ringbuf->max_clag; clag++) {
        // Note: there are some relevant asserts in the GpuDedisperser constructor.
        MegaRingbuf::Zone &host_zone = plan->mega_ringbuf->host_zones.at(clag);
        MegaRingbuf::Zone &g2h_zone = plan->mega_ringbuf->g2h_zones.at(clag);

        if (host_zone.segments_per_frame > 0) {
            long soff = g2h_zone.segment_offset_of_frame(iframe);
            long doff = host_zone.segment_offset_of_frame(iframe);
            char *src = reinterpret_cast<char *> (this->gpu_ringbuf.data) + (soff * SB);
            char *dst = reinterpret_cast<char *> (this->host_ringbuf.data) + (doff * SB);
            long nbytes = beams_per_batch * host_zone.segments_per_frame * SB;
            safe_memcpy_g2h_async(dst, src, nbytes, stream);
        }
    }
}


void GpuDedisperser::_launch_h2g(long ichunk, long ibatch, cudaStream_t stream)
{
    const long SB = constants::bytes_per_gpu_cache_line;   // bytes per segment
    const long iframe = (ichunk * total_beams) + (ibatch * beams_per_batch);

    for (int clag = 0; clag <= plan->mega_ringbuf->max_clag; clag++) {
        // Note: there are some relevant asserts in the GpuDedisperser constructor.
        MegaRingbuf::Zone &host_zone = plan->mega_ringbuf->host_zones.at(clag);
        MegaRingbuf::Zone &h2g_zone = plan->mega_ringbuf->h2g_zones.at(clag);

        if (host_zone.segments_per_frame > 0) {
            long soff = host_zone.segment_offset_of_frame(iframe -  clag * total_beams);
            long doff = h2g_zone.segment_offset_of_frame(iframe);
            char *src = reinterpret_cast<char *> (this->host_ringbuf.data) + (soff * SB);
            char *dst = reinterpret_cast<char *> (this->gpu_ringbuf.data) + (doff * SB);
            long nbytes = beams_per_batch * host_zone.segments_per_frame * SB;
            safe_memcpy_h2g_async(dst, src, nbytes, stream);
        }
    }
}


GpuDedisperser::Outputs GpuDedisperser::_output_batch(long seq_id) const
{
    xassert(seq_id >= 0);

    // Slot 'iout' is the beam range [iout*beams_per_batch, (iout+1)*beams_per_batch) of
    // output_ringbuf, whose axis 0 has length nbatches_out*beams_per_batch. slice() is
    // pointer arithmetic plus a metadata copy, with no allocation.
    long iout = seq_id % params.nbatches_out;
    Outputs ret = output_ringbuf.slice(iout * beams_per_batch, (iout+1) * beams_per_batch);

    // The chunk/beam identity fields override the values that slice() derived from the ring
    // slot, which is NOT the true chunk/beam index: seq_id = ichunk*nbatches + ibatch, so the
    // true chunk index is seq_id/nbatches and the first beam is (seq_id % nbatches) * beams_per_batch.
    ret.ichunk_zero_based = seq_id / nbatches;
    ret.ichunk_fpga_based = ret.ichunk_zero_based + params.initial_chunk;
    ret.ibeam = (seq_id % nbatches) * beams_per_batch;
    return ret;
}


void GpuDedisperser::_launch_cdd2(long ichunk, long ibatch, cudaStream_t stream)
{
    long seq_id = ichunk * nbatches + ibatch;
    long iwt = seq_id % params.nbatches_wt;
    Outputs batch_out = _output_batch(seq_id);

    for (long itree = 0; itree < ntrees; itree++) {
        Array<void> slice_max = batch_out.out_max.at(itree);
        Array<uint> slice_argmax = batch_out.out_argmax.at(itree);
        Array<void> slice_wt = wt_arrays.at(itree).slice(0,iwt);

        shared_ptr<CoalescedDdKernel2> cdd2_kernel = cdd2_kernels.at(itree);
        cdd2_kernel->launch(slice_max, slice_argmax, this->gpu_ringbuf, slice_wt, ichunk, ibatch, stream);
    }
}


// -------------------------------------------------------------------------------------------------


// The four progress-cursor entry points below are thin wrappers around
// _acquire_input() / _release_input_and_launch_dd_kernels() /
// _acquire_output() / _release_output(). Per the strict stoppable-class
// policy (notes/stoppable_class.md), ANY exception thrown from an entry
// point stops the GpuDedisperser -- including argument errors (bad seq_id
// ordering, double acquire, consumer_id out of range).

Array<void> GpuDedisperser::acquire_input(long seq_id, cudaStream_t stream)
{
    try {
        return _acquire_input(seq_id, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}

void GpuDedisperser::release_input_and_launch_dd_kernels(long seq_id, cudaStream_t stream)
{
    try {
        _release_input_and_launch_dd_kernels(seq_id, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}

GpuDedisperser::Outputs GpuDedisperser::acquire_output(long consumer_id, long seq_id, cudaStream_t stream,
                                                       bool sync, bool noreturn)
{
    try {
        return _acquire_output(consumer_id, seq_id, stream, sync, noreturn);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}

void GpuDedisperser::release_output(long consumer_id, long seq_id, cudaStream_t stream)
{
    try {
        _release_output(consumer_id, seq_id, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


Array<void> GpuDedisperser::_acquire_input(long seq_id, cudaStream_t stream)
{
    xassert(seq_id >= 0);

    long istream = seq_id % nstreams;
    Array<void> view;

    {
        std::unique_lock<std::mutex> lock(mutex);
        _throw_if_stopped("acquire_input");
        _throw_if_unallocated("acquire_input");

        if (seq_id != curr_input_seq_id) {
            stringstream ss;
            ss << "GpuDedisperser::acquire_input(): expected seq_id="
               << curr_input_seq_id << ", got seq_id=" << seq_id;
            throw runtime_error(ss.str());
        }

        if (curr_input_acquired) {
            stringstream ss;
            ss << "GpuDedisperser::acquire_input(): double call to acquire_input()"
               << " with seq_id=" << seq_id;
            throw runtime_error(ss.str());
        }

        curr_input_acquired = true;

        // Compute the view under the lock, matching the precondition checks
        // that the (now-removed) view_input() method used to do. Slicing is
        // pointer arithmetic + metadata copy, no allocation.
        view = input_arrays.slice(0, istream);
    }

    // This call to wait() can be nonblocking, since we know that the tree_gridding
    // kernel was successfully launched by a previous call to release_input_and_launch_dd_kernels().
    evrb_tree_gridding->wait(stream, seq_id - nstreams);

    return view;
}


void GpuDedisperser::_release_input_and_launch_dd_kernels(long seq_id, cudaStream_t stream)
{
    xassert(seq_id >= 0);

    std::unique_lock<std::mutex> lock(mutex);
    _throw_if_stopped("release_input_and_launch_dd_kernels");

    if (seq_id != curr_input_seq_id) {
        stringstream ss;
        ss << "GpuDedisperser::release_input_and_launch_dd_kernels(): expected seq_id="
           << curr_input_seq_id << ", got seq_id=" << seq_id;
        throw runtime_error(ss.str());
    }

    if (!curr_input_acquired) {
        stringstream ss;
        ss << "GpuDedisperser::release_input_and_launch_dd_kernels(): called without"
           << " acquire_input(), seq_id=" << seq_id;
        throw runtime_error(ss.str());
    }

    curr_input_seq_id++;
    curr_input_acquired = false;

    lock.unlock();

    // The rest of release_input_and_launch_dd_kernels() is in its own method
    // _launch_dedispersion_kernels().
    _launch_dedispersion_kernels(seq_id, stream);
}


GpuDedisperser::Outputs GpuDedisperser::_acquire_output(long consumer_id, long seq_id, cudaStream_t stream,
                                                        bool sync, bool noreturn)
{
    xassert(seq_id >= 0);

    Outputs outputs;

    {
        std::unique_lock<std::mutex> lock(mutex);
        _throw_if_stopped("acquire_output");
        _throw_if_unallocated("acquire_output");

        if ((consumer_id < 0) || (consumer_id >= params.num_consumers)) {
            stringstream ss;
            ss << "GpuDedisperser::acquire_output(): consumer_id=" << consumer_id
               << " out of range [0, " << params.num_consumers << ")";
            throw runtime_error(ss.str());
        }

        // acquire_output() seq_ids must be consecutive (0, 1, 2, ...) per consumer.
        if (seq_id != curr_output_acquire_seq_id[consumer_id]) {
            stringstream ss;
            ss << "GpuDedisperser::acquire_output(): consumer_id=" << consumer_id
               << ", expected seq_id=" << curr_output_acquire_seq_id[consumer_id]
               << ", got seq_id=" << seq_id;
            throw runtime_error(ss.str());
        }

        // In synchronous mode, acquire_output() and release_output() must
        // interleave: the previously-acquired batch must be released before the
        // next one is acquired (so the release cursor has caught up to acquire).
        if (params.synchronous &&
            (curr_output_release_seq_id[consumer_id] != curr_output_acquire_seq_id[consumer_id])) {
            stringstream ss;
            ss << "GpuDedisperser::acquire_output(): consumer_id=" << consumer_id
               << ", synchronous consumer called acquire_output() with seq_id=" << seq_id
               << " while batch seq_id=" << curr_output_release_seq_id[consumer_id]
               << " is acquired but not released (set Params::synchronous=false to allow this)";
            throw runtime_error(ss.str());
        }

        curr_output_acquire_seq_id[consumer_id]++;

        // Compute the per-batch output views under the lock (unless the caller
        // passed noreturn=true and doesn't need them).
        if (!noreturn)
            outputs = _output_batch(seq_id);
    }

    // Wait for 'cdd2' to produce the output for seq_id. By default this makes the
    // caller-specified 'stream' wait; if sync=true we instead block the host
    // thread (and ignore 'stream'). blocking=true because acquire_output() may
    // run on a different thread than release_input_and_launch_dd_kernels(), so
    // the cdd2 event may not have been recorded yet. (Same-thread callers --
    // test_one(), time() -- are fine too: there the record has already happened
    // and the wait returns immediately.)
    if (sync)
        evrb_cdd2->synchronize(seq_id, /*blocking=*/true);
    else
        evrb_cdd2->wait(stream, seq_id, /*blocking=*/true);

    return outputs;
}


void GpuDedisperser::_release_output(long consumer_id, long seq_id, cudaStream_t stream)
{
    xassert(seq_id >= 0);

    std::unique_lock<std::mutex> lock(mutex);
    _throw_if_stopped("release_output");

    if ((consumer_id < 0) || (consumer_id >= params.num_consumers)) {
        stringstream ss;
        ss << "GpuDedisperser::release_output(): consumer_id=" << consumer_id
           << " out of range [0, " << params.num_consumers << ")";
        throw runtime_error(ss.str());
    }

    // release_output() seq_ids must be consecutive (0, 1, 2, ...) per consumer.
    if (seq_id != curr_output_release_seq_id[consumer_id]) {
        stringstream ss;
        ss << "GpuDedisperser::release_output(): consumer_id=" << consumer_id
           << ", expected seq_id=" << curr_output_release_seq_id[consumer_id]
           << ", got seq_id=" << seq_id;
        throw runtime_error(ss.str());
    }

    // A consumer can't release a batch it hasn't acquired yet (the release cursor
    // must stay behind the acquire cursor). In synchronous mode this is exactly
    // "release_output() called without a preceding acquire_output()".
    if (curr_output_release_seq_id[consumer_id] >= curr_output_acquire_seq_id[consumer_id]) {
        stringstream ss;
        ss << "GpuDedisperser::release_output(): consumer_id=" << consumer_id
           << ", release_output() called for seq_id=" << seq_id
           << " which has not been acquired (next un-acquired seq_id="
           << curr_output_acquire_seq_id[consumer_id] << ")";
        throw runtime_error(ss.str());
    }

    curr_output_release_seq_id[consumer_id]++;

    lock.unlock();

    // We record an event from the caller-specified stream on the per-consumer
    // ringbuf evrb_release_output[consumer_id]. The cdd2 kernel waits on
    // ALL N rings before reusing the output slot.
    //
    // blocking=true: the consumer (cdd2-launch on thread D) is cross-thread
    // when release_output() runs on a separate thread R (e.g. FrbServer).
    evrb_release_output[consumer_id]->record(stream, seq_id, /*blocking=*/true);
}


// See "general notes" at the top of this file, when thinking through the
// synchronization logic in _launch_dedispersion_kernels().

void GpuDedisperser::_launch_dedispersion_kernels(long seq_id, cudaStream_t stream)
{
    // Argument-checking has already been done in release_input_and_launch_dd_kernels().
    // Translate seq_id -> (ichunk, ibatch) for the per-kernel _launch_* helpers below.
    long ichunk = seq_id / nbatches;
    long ibatch = seq_id % nbatches;
    cudaStream_t g2h_stream = stream_pool->low_priority_g2h_stream;
    cudaStream_t h2g_stream = stream_pool->low_priority_h2g_stream;
    cudaStream_t compute_stream = stream_pool->compute_streams.at(seq_id % nstreams);

    // Compute kernel waits on the caller-specified stream.
    // Note: caller-specified stream isn't used for anything besides creating this event.
    cudaEvent_t event;
    CUDA_CALL(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    CUDA_CALL(cudaEventRecord(event, stream));
    CUDA_CALL(cudaStreamWaitEvent(compute_stream, event, 0));
    CUDA_CALL(cudaEventDestroy(event));

    // This call to wait() ensures that all pstate is up-to-date.
    // (Note that the the previous chunk may have run on a different compute stream.)
    // In principle, one can do better by inserting per-kernel wait() calls below, for
    // every kernel which has pstate. I might revisit this later.
    evrb_cdd2->wait(compute_stream, seq_id - nbatches);

    // Now we can start launching kernels!

    _launch_tree_gridding(ichunk, ibatch, compute_stream);
    // blocking=false: only consumer (acquire_input) is on this thread (D).
    evrb_tree_gridding->record(compute_stream, seq_id, /*blocking=*/false);

    _launch_lagged_downsampler(ichunk, ibatch, compute_stream);

    // dd1 kernel: inbufs=[], outbufs=[gpu,g2h]
    //   gpu outbuf: consumers=[g2g,cdd2]
    //   g2h outbuf: consumers=[g2h]
    //
    // The [g2g,cdd2] consumers are automatic, since they run earlier on the same stream. 
    // but we need to wait for g2h, before launching dd1.

    evrb_g2h->wait(compute_stream, seq_id - nstreams);    // consumer (g2h)
    _launch_dd_stage1(ichunk, ibatch, compute_stream);

    // g2g kernel: inbufs=[gpu], outbufs=[g2h]
    //   gpu inbuf: producers=[dd1]
    //   g2h outbuf: consumers=[g2h]
    //
    // The dd1 producer is okay, since it's on the same stream.
    // The g2h consumer is okay, since dd1 waited on it (a few lines of code ago).

    _launch_et_g2g(ichunk, ibatch, compute_stream);
    // blocking=false: only consumer (g2h-launch) is on this thread (D).
    evrb_g2g->record(compute_stream, seq_id, /*blocking=*/false);

    // g2h kernel: inbufs=[g2h], outbufs=[host]
    //   g2h inbuf: producers=[dd1,g2g]  
    //   host outbuf: consumers=[h2g,et_h2h]
    //
    // The dd1 producer is okay, since it's (earlier) on the same stream as g2g.
    // Need to wait/synchronize with et_h2h consumer, h2g consumer, g2g producer.
    //
    // To synchronize with the et_h2h consumer, we use a hack: wait on et_h2g producer
    // instead. This is slightly suboptimal, but convenient since we can use CudaEventRingbuf
    // as the only synchronization mechanism. (In practice, I doubt that the suboptimality
    // matters at all.)

    long et_seq_id = seq_id - nstreams - et_seq_headroom;
    evrb_et_h2g->synchronize_with_producer(et_seq_id);   // consumer (et_h2g)
    evrb_h2g->wait(g2h_stream, seq_id - nstreams);       // consumer (h2g)
    evrb_g2g->wait(g2h_stream, seq_id);                  // producer (g2g)
    _launch_g2h(ichunk, ibatch, g2h_stream);
    // blocking=true: one consumer (et_h2h) is on the worker thread (W).
    evrb_g2h->record(g2h_stream, seq_id, /*blocking=*/true);

    // Note: h2g kernel postponed until the end -- see below!

    // cdd2 kernel: inbufs=[gpu,h2g,et_gpu], outbufs=[]
    //   gpu inbuf:    producers=[dd1]
    //   h2g inbuf:    producers=[h2g]
    //   et_gpu inbuf: producers=[et_h2g]
    //
    // The dd1 producer is okay, since it's earlier on the same stream.
    // We need to wait on the producers h2g and et_h2g. 
    //
    // Note also that we need to wait on ALL N 'evrb_release_output' events
    // (one per output consumer). These are produced in release_output().
    // If params.num_consumers == 0, the loop body doesn't execute and the
    // cdd2 kernel proceeds with no output-side back-pressure.
    //
    // The grouper (if any) is one more consumer of the output slot. Its release
    // has two parts (see "Overwriting a batch" in GpuGrouperBase.hpp): a
    // host-side wait, and the GPU work that its launch() queued, which
    // evrb_grouper tracks.

    evrb_h2g->wait(compute_stream, seq_id);                                          // producer (h2g)
    evrb_et_h2g->wait(compute_stream, seq_id, true);                                 // producer (et_h2g), blocking=true
    for (long c = 0; c < params.num_consumers; c++)
        evrb_release_output[c]->wait(compute_stream, seq_id - params.nbatches_out, /*blocking=*/true);   // consumer k
    if (params.grouper) {
        params.grouper->wait_until_released(seq_id - params.nbatches_out);         // consumer (grouper), host side
        evrb_grouper->wait(compute_stream, seq_id - params.nbatches_out);            // consumer (grouper), GPU side
    }
    _launch_cdd2(ichunk, ibatch, compute_stream);
    // blocking=true: consumers et_h2g-launch (W) and acquire_output (thread A)
    // are cross-thread.
    evrb_cdd2->record(compute_stream, seq_id, /*blocking=*/true);

    // Grouper, on the same compute stream as the cdd2 kernel it reads from. It goes after
    // evrb_cdd2->record(), so that the other output consumers and the h2g prefetch below don't
    // wait for it. It reads only the output slot and its scratch array: the grouper orders its
    // own state (e.g. the bowtie's history ring, and its host event ring) itself.
    //
    // grouper kernel: inbufs=[output slot iout], outbufs=[], plus scratch and grouper-owned state
    //   output slot: producers=[cdd2]   (same stream)
    //   scratch:     grouper_scratch[istream], used only by the grouper calls on this stream

    if (params.grouper) {
        static const Array<ulong> no_scratch;
        const Array<ulong> &scratch = grouper_scratch.empty() ? no_scratch : grouper_scratch.at(seq_id % nstreams);
        params.grouper->launch(_output_batch(seq_id), scratch, compute_stream);
        // blocking=false: the only consumer (cdd2-launch) is on this thread (D).
        evrb_grouper->record(compute_stream, seq_id, /*blocking=*/false);
    }

    // Now the h2g kernel. As explained in the constructor above,
    // instead of queueing h2g(seq_id), we queue h2g(seq_id + nstreams).
    // This should improve throughput, by "prefetching" the h2g data for
    // the next batch of gpu kernels.
    //
    // h2g kernel: inbufs=[host], outbufs=[h2g]
    //   host inbuf: producers=[g2h]    (need to wait on this)
    //   h2g outbuf: consumers=[cdd2]   (need to wait on this)

    long prefetch_ichunk = (seq_id + nstreams) / nbatches;
    long prefetch_ibatch = (seq_id + nstreams) % nbatches;
    long producer_seq_id = seq_id + nstreams - host_seq_lag;

    evrb_g2h->wait(h2g_stream, producer_seq_id);  // producer (g2h)
    evrb_cdd2->wait(h2g_stream, seq_id);          // consumer (cdd2)
    _launch_h2g(prefetch_ichunk, prefetch_ibatch, h2g_stream);
    // blocking=false: both consumers (g2h-launch, cdd2-launch) are on this thread (D).
    evrb_h2g->record(h2g_stream, seq_id + nstreams, /*blocking=*/false);
}


void GpuDedisperser::_worker_main()
{
    // Unlocked is_allocated read is safe here (unlike the entry points, which
    // check it under the mutex): the worker is spawned in _allocate() after
    // is_allocated is set, so the thread-creation edge orders this read.
    xassert(is_allocated);

    cudaStream_t h2g_stream = stream_pool->low_priority_h2g_stream;
    long seq_id = 0;

    // Note that the worker doesn't explicitly check GpuDedisperser::is_stopped.
    // This is okay because calling GpuDedisperser::stop() automatically calls stop()
    // in all the CudaEventRingbufs.

    for (;;) {
        long ichunk = seq_id / nbatches;
        long ibatch = seq_id % nbatches;

        // et_h2h kernel: inbufs=[host], outbufs=[et_host]
        //   host inbuf: producers=[g2h]
        //   et_host outbuf: consumers=[et_h2g]

        evrb_g2h->synchronize(seq_id - et_seq_lag, true);   // producer (blocking=true but farfetched)
        evrb_et_h2g->synchronize(seq_id - nstreams);        // consumer
        _do_et_h2h(ichunk, ibatch);

        // et_h2g kernel: inbufs=[et_host], outbufs=[et_gpu]
        //   et_host inbuf: producers=[et_h2h]
        //   et_gpu outbuf: consumers=[cdd2]
        //
        // The et_h2h producer is okay, since it runs synchronously in the same thread,
        // but we need to wait for the cdd2 consumer, before launching et_h2g.

        evrb_cdd2->wait(h2g_stream, seq_id - nstreams, true);  // consumer (blocking=true)
        _launch_et_h2g(ichunk, ibatch, h2g_stream);
        // blocking=true: one consumer (cdd2-launch) is on the main thread (D).
        evrb_et_h2g->record(h2g_stream, seq_id, /*blocking=*/true);
        
        seq_id++;
    }
}


// -------------------------------------------------------------------------------------------------
//
// GpuDedisperser::test()


// Fills every weight slot/beam with the SAME non-random analytic weights, computed from
// compute_detrender_free_varcoarse(). See Dedisperser.hpp.
//
// Entry point: per the strict stoppable-class policy (notes/stoppable_class.md),
// ANY exception from the body -- including compute_detrender_free_varcoarse()'s argument
// validation and CUDA_CALL failures -- stops the GpuDedisperser.
void GpuDedisperser::fill_analytic_weights(const Array<double> &freq_variances)
{
    try {
        _fill_analytic_weights(freq_variances);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuDedisperser::_fill_analytic_weights(const Array<double> &freq_variances)
{
    {
        std::unique_lock<std::mutex> ul(mutex);
        _throw_if_stopped("fill_analytic_weights");
        _throw_if_unallocated("fill_analytic_weights");
    }

    // Analytic per-(dm, subband, profile) variances for every tree (validates freq_variances).
    // Assumes no detrender!
    std::vector<Array<double>> tree_variance =
        compute_detrender_free_varcoarse(*plan, freq_variances);
    xassert_eq(long(tree_variance.size()), ntrees);

    const long nslots = params.nbatches_wt * beams_per_batch;

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        const long N = t.frequency_subbands.N;

        // Single-beam params (beams_per_batch = total_beams = 1) for the host weights.
        // We deliberately do NOT construct a ReferencePeakFindingKernel here: fill_host_weights()
        // needs only the params, and the kernel ctor would eagerly allocate large per-tree
        // apply()/eval_tokens() scratch buffers (several GB total) that we would never use.
        PeakFindingKernelParams pf_params = plan->stage2_pf_params.at(itree);   // copy
        pf_params.beams_per_batch = 1;
        pf_params.total_beams = 1;

        // Non-random weights from the analytic variances.
        Array<float> host_weights({1, t.ndm_wt, t.nt_wt, N, t.nprofiles}, af_rhost | af_zero);
        pf_params.fill_host_weights(host_weights, tree_variance.at(itree), /*randomize=*/ false);

        // Fill the first beam slot via to_gpu(), then duplicate it to all 'nslots' beam slots with
        // GPU->GPU memcopies. wt_arrays[itree] flattens its (nbatches_wt, beams_per_batch) axes into
        // 'nslots' back-to-back beam blocks, each 'beam_nelts' apart, so beam slot k starts at element
        // offset k*beam_nelts.
        const GpuPfWeightLayout &wl = cdd2_kernels.at(itree)->pf_weight_layout;
        Array<void> dst0 = wt_arrays.at(itree).slice(0, 0).slice(0, 0, 1);   // first beam slot, (1,ndm_wt,...)
        wl.to_gpu(dst0, host_weights);

        const long beam_nelts = extended_wt_strides.at(itree).at(1);   // slot-to-slot (per-beam) stride
        const long beam_nbytes = (beam_nelts * dtype.nbits) / 8;
        xassert_eq(extended_wt_strides.at(itree).at(0), beams_per_batch * beam_nelts);

        // Per-slot copy size = ONE beam block's VALID strided extent (1 + sum over the inner,
        // per-beam axes of (shape-1)*stride), which is <= beam_nelts. This is deliberately smaller
        // than the slot stride 'beam_nelts': the weight layout pads each beam block's trailing bytes
        // (touter_byte_stride is 128-byte aligned; see GpuPfWeightLayout), and wt_arrays is allocated
        // to the array's strided extent (Array.cpp _array_init_dchecked), which trims the LAST beam
        // block's trailing pad. Copying the full 'beam_nbytes' into the last slot would therefore
        // overrun the allocation (-> cudaMemcpy "invalid argument", or silent corruption of a
        // neighboring allocation). The pad bytes are never read by the cdd2 kernel, so copying only
        // the valid extent per slot -- with the dst still offset by the full beam_nbytes stride --
        // reproduces the weights exactly.
        const vector<long> &bshape   = cdd2_kernels.at(itree)->expected_wt_shape;    // [beams_per_batch, ...inner]
        const vector<long> &bstrides = cdd2_kernels.at(itree)->expected_wt_strides;
        long beam_valid_nelts = 1;
        for (size_t i = 1; i < bshape.size(); i++)   // inner (single-beam) axes only; skip axis 0 (beams)
            beam_valid_nelts += (bshape.at(i) - 1) * bstrides.at(i);
        const long beam_valid_nbytes = (beam_valid_nelts * dtype.nbits) / 8;

        char *base = (char *) wt_arrays.at(itree).data;
        for (long k = 1; k < nslots; k++)
            CUDA_CALL(cudaMemcpy(base + k * beam_nbytes, base, beam_valid_nbytes, cudaMemcpyDeviceToDevice));
    }

    // Ensure all GPU copies have completed before returning.
    CUDA_CALL(cudaDeviceSynchronize());
}


// Copies host-side peak-finding weights to the GPU for one tree, filling all nbatches_wt
// weight slots. See Dedisperser.hpp.
//
// Entry point: any exception from the body (including the argument/shape
// checks below) stops the GpuDedisperser (see notes/stoppable_class.md).
void GpuDedisperser::fill_all_weights(long itree, const Array<float> &pf_weights)
{
    try {
        _fill_all_weights(itree, pf_weights);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuDedisperser::_fill_all_weights(long itree, const Array<float> &pf_weights)
{
    {
        std::unique_lock<std::mutex> ul(mutex);
        _throw_if_stopped("fill_all_weights");
        _throw_if_unallocated("fill_all_weights");
    }

    xassert((itree >= 0) && (itree < ntrees));

    const DedispersionTree &t = plan->trees.at(itree);
    xassert_shape_eq(pf_weights, ({params.nbatches_wt, beams_per_batch, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles}));

    // wt_arrays[itree] flattens (nbatches_wt, beams_per_batch, ...inner); slot 's' is the
    // (beams_per_batch, ...inner) block, matching one pf_weights[s] of logical shape
    // (beams_per_batch, ndm_wt, nt_wt, N, nprofiles) after to_gpu()'s layout transform
    // (which also converts fp32 -> fp16 if needed).
    const GpuPfWeightLayout &wl = cdd2_kernels.at(itree)->pf_weight_layout;
    for (long s = 0; s < params.nbatches_wt; s++) {
        Array<void> wgpu = wt_arrays.at(itree).slice(0, s);
        wl.to_gpu(wgpu, pf_weights.slice(0, s));
    }
}


// Static member function.
// Coefficient in peak_finding_test_tolerance(). Calibrated, not guessed -- see below.
static constexpr double pf_tol_coeff = 3.0;


std::pair<double, double> peak_finding_test_tolerance(Dtype dtype, long n, double ref_max)
{
    xassert(n >= 0);
    xassert(ref_max >= 0.0);

    // Returns (epsabs, epsrel), so the per-element bound that assert_arrays_equal()
    // applies is  pf_tol_coeff * dtype.epsilon() * sqrt(n+2) * (ref_max + |x| + |y|).
    //
    // Each of the three factors is load-bearing:
    //
    //  - dtype.epsilon(), NOT dtype.precision(). precision() returns round numbers
    //    (float32 1e-6, float16 1e-3) sitting at very different multiples of true
    //    machine epsilon -- 8.4x for float32 but only 1.02x for float16 -- so a bound
    //    built on it would grant float32 eight times more slack than float16, and the
    //    two dtypes would not be held to the same standard. Measured, the coefficient
    //    float16 requires exceeds float32's by only 1.1-1.6x with epsilon().
    //
    //  - ref_max (max |value| over the REFERENCE array), NOT a bare constant 1.0. The
    //    error being bounded is roundoff in dedispersion sums whose TERMS are of order
    //    ref_max, whereas the out_max element being compared is usually much smaller
    //    (median ~8% of ref_max: out_max is a max over candidates, and most candidates
    //    are quiet). An absolute floor pinned to 1.0 would under-cover precisely the
    //    small elements, where relative error is largest. This is why the tolerance
    //    has to be recomputed per tree rather than hoisted out of the loop.
    //
    //  - sqrt(n+2), a random walk of (n+2) rounding steps down the tree. Measurement
    //    says it is doing its job: the required coefficient is then flat in n
    //    (0.37-0.95 over n = 5..12) and in array size N (0.24-0.59 over N = 64..49152),
    //    so no additional N-dependent factor is warranted.
    //
    // Calibration, over 35k instrumented comparisons from 'test --dd' and 'test --serv'
    // across both dtypes: the largest coefficient any single comparison required was
    // 0.95. Fitting the upper tail to a Gumbel and extrapolating, coefficient 3.0 gives
    // an expected 1.5e-5 assertion failures per 100-iteration run -- about one per
    // 65000 runs -- with 3.2x margin over the worst case actually seen.
    //
    // The bound is looser for float16 and tighter for float32 than a bare-constant one
    // of similar coefficient. That asymmetry is the correction, not lost detection
    // power: real errors are order-unity relative, and stay far above it.
    double u = pf_tol_coeff * dtype.epsilon() * sqrt(n+2);
    return { u * ref_max, u };
}


// Helper for test_one(): checks PeakFindingKernelParams::fill_host_weights() with
// randomize=false, element by element, against its definition in PeakFindingKernel.hpp:
// out[b,d,t,n,p] = 1/sqrt(variances[d,n,p]), or 1/sqrt(pf_var[p]) if 'variances' is empty.
//
// The other checks in test_one() give the GPU and reference dedispersers the same weights, so
// they would still pass with fill_host_weights() mapping (subband, profile) wrongly. Every
// draw with N > 1 can see a transposed mapping here.
static void check_fill_host_weights(const PeakFindingKernelParams &pf_params, const Array<double> &variances)
{
    const long B = pf_params.beams_per_batch;
    const long D = pf_params.ndm_wt;
    const long T = pf_params.nt_wt;
    const long P = 3 * integer_log2(pf_params.max_kernel_width) + 1;   // nprofiles
    const long N = FrequencySubbands(pf_params.subband_counts).N;

    xassert_shape_eq(variances, ({D,N,P}));
    xassert(variances.on_host());
    xassert(variances.is_fully_contiguous());

    // pf_var[p]: the output variance of profile p for a single unit sample.
    PfVarianceConvolver conv;
    double x = 1.0;
    vector<double> pf_var(P);
    conv.variance(&x, /*S=*/1, /*nt=*/1, P, pf_var.data());

    for (bool bare : {false, true}) {
        Array<float> out({B,D,T,N,P}, af_uhost | af_zero);
        pf_params.fill_host_weights(out, bare ? Array<double>() : variances, /*randomize=*/ false);

        // fill_host_weights() computes rsqrtf() of the variance rounded to float, so it agrees
        // with 1/sqrt() to float rounding, not exactly.
        const float *op = out.data;   // (B,D,T,N,P), fully contiguous
        for (long b = 0; b < B; b++) {
            for (long d = 0; d < D; d++) {
                for (long t = 0; t < T; t++) {
                    for (long n = 0; n < N; n++) {
                        for (long p = 0; p < P; p++) {
                            double v = bare ? pf_var[p] : variances.data[(d*N + n)*P + p];
                            double want = 1.0 / sqrt(v);
                            double got = *op++;
                            if (!(fabs(got - want) <= 1.0e-6 * want)) {
                                stringstream ss;
                                ss << "check_fill_host_weights(): bare=" << bare << ", (b,d,t,n,p)=("
                                   << b << "," << d << "," << t << "," << n << "," << p << "): got "
                                   << got << ", expected 1/sqrt(" << v << ") = " << want;
                                throw runtime_error(ss.str());
                            }
                        }
                    }
                }
            }
        }
    }
}


// Helpers for test_one()'s grouper checks.
namespace {

// The first K events of each beam. ('events' is sorted by beam, then best first, as
// ReferenceBowtieGrouper returns them.)
static vector<BowtieEvent> truncate_per_beam(const vector<BowtieEvent> &events, long K)
{
    vector<BowtieEvent> ret;
    long ibeam = -1;
    long n = 0;   // events of beam 'ibeam' so far

    for (const BowtieEvent &e: events) {
        if (e.ibeam != ibeam) {
            xassert_gt(e.ibeam, ibeam);
            ibeam = e.ibeam;
            n = 0;
        }
        if (n++ < K)
            ret.push_back(e);
    }

    return ret;
}


// The number of events beyond the first K of each beam. ('events' as in truncate_per_beam().)
static long count_dropped(const vector<BowtieEvent> &events, long K)
{
    return long(events.size()) - long(truncate_per_beam(events, K).size());
}


static void print_event_list(stringstream &ss, const FrbEventList &l)
{
    ss << "    coverage: ichunk=" << l.ichunk << ", beams [" << l.ibeam_start << ", " << l.ibeam_end
       << "), coarsegrain_snr size " << l.coarsegrain_snr.size << ", " << l.size << " events\n";

    for (long i = 0; i < l.size; i++) {
        ss << "    [" << i << "] beam_id=" << l.beam_ids.data[i] << ", fpga_timestamp=" << l.fpga_timestamps.data[i]
           << ", dm=" << l.dms.data[i] << ", snr=" << l.snrs.data[i] << ", rfi_prob=" << l.rfi_probs.data[i]
           << ", width_ms=" << l.widths_ms.data[i] << ", subband=[" << l.subband_freqs_lo_MHz.data[i]
           << "," << l.subband_freqs_hi_MHz.data[i] << "] MHz, tree_index=" << l.tree_indices.data[i] << "\n";
    }
}


template<typename T>
static bool same_elements(const Array<T> &a, const Array<T> &b, long n)
{
    for (long i = 0; i < n; i++)
        if (a.data[i] != b.data[i])
            return false;
    return true;
}


// Throws unless the two lists are exactly equal (every member, and the coverage), printing both.
static void assert_event_lists_equal(const FrbEventList &gpu, const FrbEventList &ref, long ichunk, long ibatch)
{
    gpu.check();
    ref.check();

    long n = gpu.size;
    bool ok = (gpu.size == ref.size)
        && (gpu.ichunk == ref.ichunk) && (gpu.ibeam_start == ref.ibeam_start) && (gpu.ibeam_end == ref.ibeam_end)
        && (gpu.coarsegrain_snr.size == ref.coarsegrain_snr.size)
        && same_elements(gpu.coarsegrain_snr, ref.coarsegrain_snr, gpu.coarsegrain_snr.size)
        && same_elements(gpu.beam_ids, ref.beam_ids, n)
        && same_elements(gpu.fpga_timestamps, ref.fpga_timestamps, n)
        && same_elements(gpu.dms, ref.dms, n)
        && same_elements(gpu.snrs, ref.snrs, n)
        && same_elements(gpu.rfi_probs, ref.rfi_probs, n)
        && same_elements(gpu.widths_ms, ref.widths_ms, n)
        && same_elements(gpu.subband_freqs_lo_MHz, ref.subband_freqs_lo_MHz, n)
        && same_elements(gpu.subband_freqs_hi_MHz, ref.subband_freqs_hi_MHz, n)
        && same_elements(gpu.tree_indices, ref.tree_indices, n);

    if (ok)
        return;

    stringstream ss;
    ss.precision(17);
    ss << "GpuDedisperser::test_one(): the grouper's event list for call (ichunk,ibatch)=(" << ichunk << "," << ibatch
       << ") differs from the reference's\n  GPU grouper (GpuBowtieGrouper::get_events()):\n";
    print_event_list(ss, gpu);
    ss << "  reference (ReferenceBowtieGrouper, through GpuBowtieGrouper::to_event_list()):\n";
    print_event_list(ss, ref);
    throw runtime_error(ss.str());
}


// Checks the grouper's next event list against the reference's events for call (ichunk, ibatch).
// Accumulates the reference's dropped events (beyond the first K of a beam) in 'ndropped_ref'.
static void check_grouper_call(GpuBowtieGrouper &grouper, const vector<BowtieEvent> &ref_events,
                               long ichunk, long ibatch, long &ndropped_ref)
{
    long K = grouper.max_events_per_beam;
    ndropped_ref += count_dropped(ref_events, K);

    // Both sides go through the same conversion (GpuBowtieGrouper::to_event_list()).
    std::optional<FrbEventList> ev = grouper.get_events();
    xassert_msg(ev.has_value(), "GpuBowtieGrouper::get_events() ended the stream early");
    FrbEventList ref = grouper.to_event_list(truncate_per_beam(ref_events, K), ichunk, ibatch);
    assert_event_lists_equal(*ev, ref, ichunk, ibatch);

    // An inequality: the event thread usually runs several calls ahead of this test (which
    // queues a whole group of batches, then checks them one by one), so its count may already
    // include later calls. The count is checked exactly at the end of the stream.
    xassert_ge(grouper.get_num_events_dropped(), ndropped_ref);
}


// Synchronizes a stream on scope exit (including a throw), so that the arrays that its kernels
// use aren't freed under them.
struct StreamSyncGuard
{
    cudaStream_t stream;
    ~StreamSyncGuard() { cudaStreamSynchronize(stream); }
};

}  // anonymous namespace


void GpuDedisperser::test_one(const DedispersionConfig &config, long nchunks, long nbatches_out, long nbatches_wt,
                              long num_consumers, bool host_only, bool use_grouper)
{
    cout << "\n" << "GpuDedisperser::test()" << endl;
    config.emit_cpp();
    config.test();  // calls config.validate()

    Dtype dtype = config.dtype;
    long beams_per_batch = config.beams_per_batch;
    long nbatches = xdiv(config.beams_per_gpu, config.beams_per_batch);
    long nstreams = config.num_active_batches;
    long nt_in = config.time_samples_per_chunk;
    long nfreq = config.get_total_nfreq();
    std::mt19937 &rng = ksgpu::default_rng();

    xassert_ge(num_consumers, 0L);
    xassert(!(host_only && use_grouper));
    xassert(config.has_grouper() || !use_grouper);

    cout << "    nchunks = " << nchunks << ";\n"
         << "    nbatches_out = " << nbatches_out << ";"
         << "       // nstreams = " << nstreams << ", (chunks * batches) = " << (nchunks*nbatches) << "\n"
         << "    nbatches_wt = " << nbatches_wt << ";\n"
         << "    num_consumers = " << num_consumers << ";\n"
         << "    host_only = " << host_only << ";\n"
         << "    use_grouper = " << use_grouper << ";" << endl;

    // initial_chunk only reaches Outputs::ichunk_fpga_based, and the grouper's event timestamps.
    long initial_chunk = ksgpu::rand_element({ 0L, ksgpu::rand_int(1,11), ksgpu::rand_int(1,1000000001) });
    cout << "    initial_chunk = " << initial_chunk << ";" << endl;

    // If use_grouper: X-engine metadata for the grouper's events. XEngineMetadata expresses the
    // sample time as an integer number of FPGA counts, which can't match config.time_sample_ms
    // exactly, so the metadata's timekeeping is drawn first, and the plan is built from a copy
    // of the config with the matching time_sample_ms. (Tree geometry doesn't depend on
    // time_sample_ms, so the rest of the test is unaffected.)
    DedispersionConfig plan_config = config;
    shared_ptr<XEngineMetadata> xmd;

    if (use_grouper) {
        // Distinct random beam ids.
        vector<long> beam_ids(config.beams_per_gpu);
        long beam_id = ksgpu::rand_int(0, 1000);
        for (long &b: beam_ids)
            b = (beam_id += ksgpu::rand_int(1, 100));
        ksgpu::randomly_permute(beam_ids);

        xmd = XEngineMetadata::make_fiducial(config.zone_nfreq, config.zone_freq_edges, beam_ids, 1.0);
        xmd->dt_ns_per_seq = ksgpu::rand_int(1000, 10001);
        xmd->seq_per_frb_time_sample = ksgpu::rand_int(1, 513);
        plan_config.time_sample_ms = xmd->dt_ns_per_seq * xmd->seq_per_frb_time_sample / 1.0e6;

        cout << "    // grouper metadata: dt_ns_per_seq=" << xmd->dt_ns_per_seq
             << ", seq_per_frb_time_sample=" << xmd->seq_per_frb_time_sample << ", beam_ids=[";
        for (long i = 0; i < long(beam_ids.size()); i++)
            cout << (i ? "," : "") << beam_ids[i];
        cout << "], so the plan's config has\n"
             << "    config.time_sample_ms = " << plan_config.time_sample_ms << ";" << endl;
    }

    // PER-CONSUMER OUTPUT CURSORS, and the schedule they follow is the whole point of drawing
    // num_consumers > 1. Consumer c lags consumer 0 by c batches, so the cdd2 kernel's
    // back-pressure wait resolves against the SLOWEST consumer instead of the only one; at
    // num_consumers == 1 the loop below does exactly what it always did, and at 0 there is no
    // output-side back-pressure at all (which is what FrbServer builds when it has no
    // grouper). Consumer 0 stays at the front so the array comparisons still happen at
    // 'seq_id' with no lookahead.
    //
    // EVERY CONSUMER MUST RECEIVE EVERY BATCH, exactly once: the cdd2 event ring is
    // constructed with (num_consumers + 3) consumers, so an acquire_output() that never
    // arrives leaves its event pinned forever. Hence the two drains below.
    vector<long> consumer_cursor(max(num_consumers, 0L), 0);
    long max_consumer_lag = 0;   // reported below: how far apart the cursors actually got

    if (host_only)
         cout << "    !!! Host-only test, GPU code will not be run !!!" << endl;

    if (nbatches_out == 0)
        nbatches_out = nstreams;
    if (nbatches_wt == 0)
        nbatches_wt = nbatches_out;

    xassert(nchunks > 0);
    xassert(nbatches_out > 0);
    xassert(nbatches_out <= nchunks * nbatches);
    xassert(nbatches_wt > 0);   // GpuDedisperser ctor additionally checks nbatches_wt >= nstreams

    Array<double> freq_variance({nfreq}, af_uhost | af_zero);  // for the analytic variances below
    for (long ifreq = 0; ifreq < nfreq; ifreq++)
        freq_variance.data[ifreq] = 1.0f;

    // Draw input_freq_descending. The input arrays are random noise, so they are valid in
    // either frequency order, and the rest of the test does not depend on the flag. The assert
    // is needed because the GPU and reference dedispersers share this plan, and would still
    // agree if its constructor ignored the flag.

    DedispersionPlan::Params plan_params;
    plan_params.input_freq_descending = ksgpu::rand_bool();
    cout << "    input_freq_descending = " << plan_params.input_freq_descending << ";" << endl;

    shared_ptr<DedispersionPlan> plan = make_shared<DedispersionPlan> (plan_config, plan_params);
    xassert_eq(plan->tree_gridding_kernel_params.input_freq_descending, plan_params.input_freq_descending);

    // Same source as _fill_analytic_weights() uses in production; see the long comment there.
    // Per-tree shape (ndm_wt, N, nprofiles).
    std::vector<Array<double>> tree_variance =
        compute_detrender_free_varcoarse(*plan, freq_variance);

    shared_ptr<GpuDedisperser> gdd;
    long ntrees = plan->ntrees;

    // If use_grouper: the GPU grouper is attached to the dedisperser, and its event lists (from
    // GpuBowtieGrouper::get_events()) are checked against a reference grouper, which runs on the
    // dedisperser's own GPU outputs. (So this checks the plumbing -- the dedisperser's calls, the
    // grouper's synchronization, its host event ring and event thread, and the conversion to
    // FrbEventLists -- rather than the grouping itself, which 'test --gbg' checks on data built
    // to exercise it.) 'nslots' is drawn so that the grouper's back-pressure wait is reached.
    shared_ptr<GpuBowtieGrouper> grouper;
    shared_ptr<ReferenceBowtieGrouper> ref_grouper;
    long nevents_checked = 0;
    long ndropped_ref = 0;   // reference events beyond the first K of a beam, in all calls so far

    if (use_grouper) {
        GpuGrouperBase::Params gp;
        gp.plan = plan;
        gp.cuda_device_id = 0;
        gp.initial_chunk = initial_chunk;
        gp.xmd = xmd;

        long nslots = ksgpu::rand_element({ 1L, 2L, nbatches, 0L });
        grouper = GpuBowtieGrouper::create(gp, nslots);
        ref_grouper = make_shared<ReferenceBowtieGrouper> (plan);

        cout << "    // grouper: nslots = " << nslots << " (" << grouper->nslots << " slots), nflush = " << grouper->nflush
             << ", max_events_per_beam = " << grouper->max_events_per_beam << endl;
    }

    for (long itree = 0; itree < ntrees; itree++)
        check_fill_host_weights(plan->stage2_pf_params.at(itree), tree_variance.at(itree));

    // Per-tree (primary_tree_index, early_trigger_level, K). Not an assertion -- coverage
    // reporting. K = log2(dm_downsampling) - pf_rank, the peak-finder's extra-DM bit count,
    // is nonzero only in early-trigger trees, and a random config which happens to produce
    // K = 0 everywhere exercises neither the cdd2 kernel's extra-DM path nor the reference
    // peak-finder's m_ext reindexing. That should be visible in the log rather than silent.
    {
        cout << "    trees (ipri,et_level,K) =";
        for (long itree = 0; itree < ntrees; itree++) {
            const DedispersionTree &t = plan->trees.at(itree);
            long K = integer_log2(t.dm_downsampling) - t.frequency_subbands.pf_rank;
            cout << " (" << t.primary_tree_index << "," << t.early_trigger_level << "," << K << ")";
        }
        cout << endl;
    }

    if (!host_only) {
        // We use compute_stream_priority=-1 so that cudaMemcpyAsync(..., compute_stream)
        // will fill the GpuDedisperser input arrays as quickly as possible. See below.
        int compute_stream_priority = -1;

        GpuDedisperser::Params params;
        params.plan = plan;
        params.stream_pool = CudaStreamPool::create(nstreams, compute_stream_priority);
        params.nbatches_out = nbatches_out;
        params.nbatches_wt = nbatches_wt;
        params.num_consumers = num_consumers;
        params.cuda_device_id = 0;
        params.initial_chunk = initial_chunk;
        params.grouper = grouper;   // may be null

        gdd = GpuDedisperser::create(params);
        BumpAllocator gpu_allocator(af_gpu | af_zero, -1);     // dummy allocator

        // The host allocator is a dummy (cudaHostAlloc() per array), or a real one sized from the
        // footprint (mmap + cudaHostRegister(), as in FrbServer), so that the grouper's host event
        // ring, which the GPU writes directly, is tested in both kinds of pinned memory.
        bool real_host_allocator = ksgpu::rand_bool();
        long host_capacity = real_host_allocator ? gdd->resource_tracker.get_hmem_footprint() : -1;
        cout << "    // host allocator: " << (real_host_allocator ? "real" : "dummy") << endl;

        BumpAllocator host_allocator(af_rhost | af_zero, host_capacity);
        gdd->allocate(gpu_allocator, host_allocator);
    }

    // pf_tmp: used to store output from ReferencePeakFindingKernel::eval_tokens().
    vector<Array<float>> pf_tmp(ntrees);
    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &tree = plan->trees.at(itree);
        pf_tmp.at(itree) = Array<float> ({beams_per_batch, tree.ndm_out, tree.nt_out}, af_uhost | af_zero);
    }

    // Create ReferenceDedispersers.
    ReferenceDedisperserBase::Params rdd_params;
    rdd_params.plan = plan;

    // Give the reference peak-finders the GPU kernels' compiled-in Dcores, so the two sides
    // emit identical out_argmax tokens. In host_only mode there is no GpuDedisperser to take
    // them from, and nothing compares tokens across the two, so the default is fine.
    if (!host_only)
        rdd_params.Dcores = gdd->Dcores;
    rdd_params.sophistication = 0;  shared_ptr<ReferenceDedisperserBase> rdd0 = ReferenceDedisperserBase::make(rdd_params);
    rdd_params.sophistication = 1;  shared_ptr<ReferenceDedisperserBase> rdd1 = ReferenceDedisperserBase::make(rdd_params);
    rdd_params.sophistication = 2;  shared_ptr<ReferenceDedisperserBase> rdd2 = ReferenceDedisperserBase::make(rdd_params);

    // Dedispersion input array. We randomly generate it (nbatches_out) batches at a time.
    Array<float> dd_in_cpu({nbatches_out, beams_per_batch, nfreq, nt_in}, af_rhost | af_zero);
    Array<void> dd_in_gpu(dtype, {nbatches_out, beams_per_batch, nfreq, nt_in}, af_gpu | af_zero);

    // Peak-finding weights arrays. The GPU weight ring has 'nbatches_wt' slots (independent of
    // nbatches_out); we hold a host copy of the whole ring and re-randomize it every group.
    vector<Array<float>> pf_wt_cpu(ntrees);
    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        long B = beams_per_batch;
        long D = t.ndm_wt;
        long T = t.nt_wt;
        long P = t.nprofiles;
        long N = t.frequency_subbands.N;
        pf_wt_cpu.at(itree) = Array<float> ({nbatches_wt,B,D,T,N,P}, af_rhost | af_zero);
    }
    
    for (long ichunk = 0; ichunk < nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            long seq_id = ichunk * nbatches + ibatch;
            long seq_base = (seq_id / nbatches_out) * nbatches_out;

            // DRAIN THE LAGGING CONSUMERS BEFORE THIS GROUP'S KERNELS ARE QUEUED, not after.
            // _launch_cdd2() waits on every consumer's release of (seq_id - nbatches_out)
            // with blocking=true, which blocks the HOST -- so queueing group g requires every
            // consumer to have released all of group g-1, and a consumer lagging further than
            // nbatches_out behind the launch cursor would deadlock this loop. That is not a
            // defensive worry: measured over 4000 draws, nbatches_out is 1 on 20% of configs
            // and 2 on another 18%, so this drain is load-bearing.
            if (!host_only && (seq_id == seq_base)) {
                for (long c = 1; c < num_consumers; c++) {
                    max_consumer_lag = max(max_consumer_lag, consumer_cursor[0] - consumer_cursor[c]);
                    while (consumer_cursor[c] < seq_base) {
                        long q = consumer_cursor[c]++;
                        gdd->acquire_output(c, q, nullptr, /*sync=*/false, /*noreturn=*/true);
                        gdd->release_output(c, q, nullptr);
                    }
                }
            }

            // Every (nbatches_out) batches, we do a large computation, to simulate
            // dd_in and pf_wt arrays, copy to the GPU, and launch all GPU compute.
            // This stress-tests the GPU synchronization logic.

            if (seq_id == seq_base) {
                long seq_end = min(seq_base + nbatches_out, nchunks * nbatches);
                long ns = seq_end - seq_base;

                // Simulate dedispersion input.
                // Random values uniform over [-1.0, 1.0].
                xassert(dd_in_cpu.is_fully_contiguous());
                for (long i = 0; i < ns * beams_per_batch * nfreq * nt_in; i++)
                    dd_in_cpu.data[i] = ksgpu::rand_uniform(-1.0, 1.0, rng);

                // Copy dedispersion input to GPU.
                if (!host_only) {
                    Array<void> src = dd_in_cpu.slice(0,0,ns);
                    Array<void> dst = dd_in_gpu.slice(0,0,ns);
                    dst.fill(src.convert(dtype));
                }

                // Simulate peak-finding weights (host-side), then copy to the GPU.
                // As noted in Dedisperser.hpp, there's no explicit API protecting
                // the weights, and the caller is responsible for thinking through race conditions.
                // Out of paranoia, we put cudaDeviceSynchronize() here, but it shouldn't be necessary.

                CUDA_CALL(cudaDeviceSynchronize());

                for (long itree = 0; itree < ntrees; itree++) {
                    Array<double> variances = tree_variance.at(itree);

                    // Re-randomize the entire weight ring (all nbatches_wt slots), so every slot
                    // that any batch in this group might select (seq_id % nbatches_wt) is valid.
                    for (long s = 0; s < nbatches_wt; s++) {
                        Array<float> wcpu = pf_wt_cpu.at(itree).slice(0,s);
                        plan->stage2_pf_params.at(itree).fill_host_weights(wcpu, variances, /*randomize=*/ true);
                    }

                    // Refresh the whole weight ring on the GPU (all nbatches_wt slots).
                    if (!host_only)
                        gdd->fill_all_weights(itree, pf_wt_cpu.at(itree));
                }

                if (!host_only) {

                    // After all this setup, launch all compute on GPU. This loop is intended
                    // to be fast, e.g. no activity on default stream, in order to stress-test
                    // the kernel-queueing logic.

                    for (long s = 0; s < ns; s++) {
                        long iseq_gpu = seq_base + s;

                        long istream = iseq_gpu % nstreams;
                        cudaStream_t compute_stream = gdd->stream_pool->compute_streams.at(istream);

                        Array<void> src = dd_in_gpu.slice(0,s);
                        Array<void> dst = gdd->acquire_input(iseq_gpu, compute_stream);

                        // Some paranoid asserts.
                        xassert(src.dtype == dst.dtype);
                        xassert_shape_eq(src, ({beams_per_batch, nfreq, nt_in}));
                        xassert_shape_eq(dst, ({beams_per_batch, nfreq, nt_in}));
                        xassert(src.is_fully_contiguous());
                        xassert(dst.is_fully_contiguous());
                        xassert(src.on_gpu());
                        xassert(dst.on_gpu());

                        // FIXME using cudaMemcpyAsync() here instead of ksgpu::launch_memcpy_kernel(),
                        // due to alignment issues.

                        long nbytes = dst.size * xdiv(dst.dtype.nbits, 8);
                        cudaMemcpyAsync(dst.data, src.data, nbytes, cudaMemcpyDeviceToDevice, compute_stream);
                        gdd->release_input_and_launch_dd_kernels(iseq_gpu, compute_stream);
                    }
                }
            }
            
            // End of "Every (nbatches_out) batches, we do a large computation...".
            // Back to the outer loops over (ichunk, ibatch).

            for (long itree = 0; itree < ntrees; itree++) {
                // Match the GPU's weight-slot selection in _launch_cdd2(): iwt = seq_id % nbatches_wt.
                Array<float> wt_cpu = pf_wt_cpu.at(itree).slice(0, seq_id % nbatches_wt);
                rdd0->wt_arrays.at(itree).fill(wt_cpu);
                rdd1->wt_arrays.at(itree).fill(wt_cpu);
                rdd2->wt_arrays.at(itree).fill(wt_cpu);
            }

            Array<float> dd_in = dd_in_cpu.slice(0, seq_id - seq_base);

            rdd0->input_array.fill(dd_in);
            rdd0->dedisperse(ichunk, ibatch);  // (ichunk, ibatch)

            rdd1->input_array.fill(dd_in);
            rdd1->dedisperse(ichunk, ibatch);  // (ichunk, ibatch)

            rdd2->input_array.fill(dd_in);
            rdd2->dedisperse(ichunk, ibatch);  // (ichunk, ibatch)
            
            if (!host_only && (num_consumers > 0))
                gdd->acquire_output(0, seq_id, nullptr, /*sync=*/false, /*noreturn=*/true);
            else if (!host_only) {
                // With no consumers there is no acquire_output() to order the host reads
                // below against the cdd2 kernel. This is the TEST's read ordering, not part
                // of what num_consumers == 0 exercises.
                //
                // The ONE stream that produced this seq_id, not cudaDeviceSynchronize(): a
                // device-wide sync would also drain the other streams, which is exactly the
                // overlap the loop above is built to stress (see its "intended to be fast"
                // comment).
                CUDA_CALL(cudaStreamSynchronize(
                    gdd->stream_pool->compute_streams.at(seq_id % nstreams)));
            }

            for (long itree = 0; itree < ntrees; itree++) {
                const DedispersionTree &tree = plan->trees.at(itree);

                // Compare peak-finding 'out_max'.
                assert_arrays_equal(rdd0->out_max.at(itree), rdd1->out_max.at(itree), "pfmax_ref0", "pfmax_ref1", {"beam","pfdm","pft"});
                assert_arrays_equal(rdd0->out_max.at(itree), rdd2->out_max.at(itree), "pfmax_ref0", "pfmax_ref2", {"beam","pfdm","pft"});
               
                // To check 'out_argmax', we need to jump through some hoops.
                shared_ptr<ReferencePeakFindingKernel> pf_kernel = rdd0->pf_kernels.at(itree);

                pf_kernel->eval_tokens(pf_tmp.at(itree), rdd1->out_argmax.at(itree), rdd0->wt_arrays.at(itree));
                assert_arrays_equal(rdd0->out_max.at(itree), pf_tmp.at(itree), "pfmax_ref0", "pf_tmp_ref1", {"beam","pfdm","pft"});

                pf_kernel->eval_tokens(pf_tmp.at(itree), rdd2->out_argmax.at(itree), rdd0->wt_arrays.at(itree));
                assert_arrays_equal(rdd0->out_max.at(itree), pf_tmp.at(itree), "pfmax_ref0", "pf_tmp_ref2", {"beam","pfdm","pft"});

                if (host_only)
                    continue;

                long iout = seq_id % nbatches_out;                
                Outputs gdd_out = gdd->output_ringbuf.slice(iout * beams_per_batch, (iout+1) * beams_per_batch);
                Array<void> gdd_max = gdd_out.out_max.at(itree);
                Array<uint> gpu_tokens = gdd_out.out_argmax.at(itree).to_host();

                long n = tree.primary_tree_index + tree.tree_rank;

                // The tolerance scales with the reference array's own magnitude, so it
                // must be recomputed per tree. Shared with test_server.py -- see
                // peak_finding_test_tolerance().
                const Array<float> &ref_max_arr = rdd0->out_max.at(itree);
                double ref_max = 0.0;
                for (auto ix = ref_max_arr.ix_start(); ref_max_arr.ix_valid(ix); ref_max_arr.ix_next(ix))
                    ref_max = std::max(ref_max, std::abs((double) ref_max_arr.at(ix)));

                auto [epsabs, epsrel] = peak_finding_test_tolerance(config.dtype, n, ref_max);
                assert_arrays_equal(rdd0->out_max.at(itree), gdd_max, "pfmax_ref0", "pfmax_gpu", {"beam","pfdm","pft"}, epsabs, epsrel);

                pf_kernel->eval_tokens(pf_tmp.at(itree), gpu_tokens, rdd0->wt_arrays.at(itree));
                assert_arrays_equal(rdd0->out_max.at(itree), pf_tmp.at(itree), "pfmax_ref0", "pf_tmp_gpu", {"beam","pfdm","pft"}, epsabs, epsrel);
            }

            // The grouper ran on this batch's compute stream, right after its cdd2 kernel, and its
            // event thread hands off the batch's list once the kernels have finished. The reference
            // runs on the GPU's own out_max (converted to float32, which is exact) and out_argmax,
            // which stay in output slot (seq_id % nbatches_out) until batch (seq_id + nbatches_out)
            // reuses it. The launch loop above doesn't get that far ahead until the next group,
            // i.e. after this batch has been checked.
            if (use_grouper) {
                CUDA_CALL(cudaStreamSynchronize(gdd->stream_pool->compute_streams.at(seq_id % nstreams)));

                Outputs gdd_out = gdd->_output_batch(seq_id);
                vector<Array<float>> ref_max(ntrees);
                vector<Array<uint>> ref_argmax(ntrees);
                for (long itree = 0; itree < ntrees; itree++) {
                    ref_max[itree] = gdd_out.out_max.at(itree).to_host(Dtype::native<float>()).cast<float>();
                    ref_argmax[itree] = gdd_out.out_argmax.at(itree).to_host();
                }

                vector<BowtieEvent> ref_events = ref_grouper->apply(ref_max, ref_argmax, ichunk, ibatch);
                check_grouper_call(*grouper, ref_events, ichunk, ibatch, ndropped_ref);
                nevents_checked += ref_events.size();
            }

            if (!host_only && (num_consumers > 0)) {
                gdd->release_output(0, seq_id, nullptr);
                consumer_cursor[0] = seq_id + 1;

                // The lagging consumers: consumer c handles (seq_id - c).
                for (long c = 1; c < num_consumers; c++) {
                    long q = seq_id - c;
                    if ((q >= 0) && (q >= consumer_cursor[c])) {
                        consumer_cursor[c] = q + 1;
                        gdd->acquire_output(c, q, nullptr, /*sync=*/false, /*noreturn=*/true);
                        gdd->release_output(c, q, nullptr);
                    }
                }
            }
        }
    }

    // The tail of the lag: every consumer catches up to the end of the stream.
    if (!host_only) {
        long nseq = nchunks * nbatches;
        for (long c = 1; c < num_consumers; c++) {
            max_consumer_lag = max(max_consumer_lag, consumer_cursor[0] - consumer_cursor[c]);
            while (consumer_cursor[c] < nseq) {
                long q = consumer_cursor[c]++;
                gdd->acquire_output(c, q, nullptr, /*sync=*/false, /*noreturn=*/true);
                gdd->release_output(c, q, nullptr);
            }
        }
    }

    // REPORTED, not asserted: it is a property of the draw. A zero here at num_consumers > 1
    // means the cursors never separated -- which happens legitimately at nbatches_out == 1,
    // where the output slot is reused immediately and no consumer can fall behind -- and a
    // zero at EVERY draw would mean the schedule above had stopped doing anything.
    if (!host_only && (num_consumers > 1))
        cout << "    max consumer lag = " << max_consumer_lag << " batches" << endl;

    // The end of the grouper's stream. These checks must come before the consumer_id probe
    // below, which stops the dedisperser with an error (and the error cascades into the grouper).
    if (use_grouper) {
        long nflush_calls = 0;

        if (grouper->nflush > 0) {
            // flush() through the pipeline (its only test), called from this thread, which also
            // made every launch() call (through release_input_and_launch_dd_kernels()), so the
            // calls are serialized, and the dedisperser makes no more grouper calls. On the GPU,
            // the grouper orders these calls after the last chunk's launch() calls (which ran on
            // the compute streams) itself.
            Array<ulong> test_scratch({grouper->scratch_nelts}, af_gpu | af_zero);
            CudaStreamWrapper test_stream = CudaStreamWrapper::create();
            StreamSyncGuard sync_guard{test_stream};   // declared last, so it runs first on scope exit

            for (long ichunk = nchunks; ichunk < nchunks + grouper->nflush; ichunk++) {
                for (long ibatch = 0; ibatch < nbatches; ibatch++) {
                    grouper->flush(ichunk, ibatch, test_scratch, test_stream);
                    vector<BowtieEvent> ref_events = ref_grouper->flush(ichunk, ibatch);
                    check_grouper_call(*grouper, ref_events, ichunk, ibatch, ndropped_ref);
                    nevents_checked += ref_events.size();
                    nflush_calls++;
                }
            }

            // The end of the stream.
            xassert_msg(!grouper->get_events().has_value(), "GpuBowtieGrouper::get_events() returned a list after the last flush() call");
        }
        else {
            // No flush() calls, so only stop() ends the stream. This clean-stops a dependency (the
            // grouper) under a still-running holder (the dedisperser), which notes/stoppable_class.md
            // warns against. It is safe here only because the dedisperser makes no further grouper
            // calls (this thread made them all). Stopping the dedisperser instead would make the
            // consumer_id probe below throw the wrong error.
            grouper->stop();
            xassert_msg(!grouper->get_events().has_value(), "GpuBowtieGrouper::get_events() returned a list after stop()");
        }

        // Exact at the end of the stream: the event thread has converted every call.
        xassert_eq(grouper->get_num_events_dropped(), ndropped_ref);

        cout << "    grouper: " << nevents_checked << " events (" << ndropped_ref << " beyond max_events_per_beam), "
             << nflush_calls << " flush calls, GPU == reference" << endl;
    }

    // Both output entry points range-check consumer_id. ONE probe, and it is the last thing
    // done with this instance: acquire_output() stops the GpuDedisperser on any throw, so
    // whichever of the two out-of-range values is drawn, nothing usable survives it.
    if (!host_only) {
        long bad = ksgpu::rand_bool() ? -1L : num_consumers;
        bool threw = false;
        try {
            gdd->acquire_output(bad, 0, nullptr, /*sync=*/false, /*noreturn=*/true);
        } catch (const std::exception &e) {
            threw = (string(e.what()).find("out of range") != string::npos);
        }
        xassert_msg(threw, "acquire_output() accepted an out-of-range consumer_id");
    }

    cout << endl;
}

// Helper for test_random(). Upper bound on the CPU work of the ReferenceBowtieGrouper in
// test_one(), if every cell were a candidate that beats all of its neighbours: the reference
// visits each candidate's neighbours, and the bowtie has about (2R+1)(R+2W+1) cells. Same as
// test_cost() in GpuBowtieGrouper.cu, except for the factor 2 there (its reference also runs an
// offline search), and that the row count isn't refined by DM seams.
static double grouper_test_cost(const DedispersionConfig &config, long nchunks)
{
    DedispersionPlan plan(config, DedispersionPlan::Params::minimal());
    long R = config.grouper_dm_reach;
    long W = config.grouper_waist_bins;

    double ret = 0;
    for (const DedispersionTree &t: plan.trees) {
        double nrows = std::min(2*R + 1, t.ndm_out + R);
        ret += double(t.ndm_out * t.nt_out) * nrows * double(R + 2*W + 1);
    }
    return ret * config.beams_per_gpu * nchunks;
}


// Static member function.
void GpuDedisperser::test_random()
{
    // On half the draws, a grouper (if one is drawn) gets a threshold that this test's noise
    // input crosses often. A realistic threshold (mostly 7.5 to 10) almost never fires here,
    // so the grouper check below would compare zero events against zero.
    DedispersionConfig::RandomArgs args;
    args.grouper_low_threshold = ksgpu::rand_bool();
    auto config = DedispersionConfig::make_random(args);
    config.validate();
    
    long ntree = pow2(config.toplevel_tree_rank);
    long nt_chunk = config.time_samples_per_chunk;

    // min_nchunks IS A FLOOR ON THE DRAW, not just on the range. It is the number of chunks
    // the DEEPEST tree lag needs to propagate all the way through the ring buffer, so a
    // shorter run ends with the deepest signal still in flight: every assertion still holds,
    // but the pipeline being checked is shallower than the one the test was sized for.
    // Drawing from 1 left that to chance -- measured, the floor was reached on 46% of
    // configs on average, and on under 20% of the worst tenth.
    //
    // THE DEEPEST LAG IS 2^(toplevel_tree_rank + npri - 1), not 2^toplevel_tree_rank:
    // primary tree p is time-downsampled by 2^p, so its delay in FULL-RESOLUTION samples
    // (which is what nt_chunk counts) carries that factor. Same 2^(npri-1) that appears in
    // DedispersionConfig::make_random()'s nt_divisor, for the same reason.
    long deepest_lag = pow2(config.toplevel_tree_rank + config.num_primary_trees() - 1);
    long min_nchunks = (deepest_lag / nt_chunk) + 2;

    // A MEMORY budget, and it loses to the floor when the two disagree: a test that does not
    // reach the deepest lag is not worth running cheaply.
    long max_nchunks = (1024*1024) / (ntree * nt_chunk * config.beams_per_gpu);
    max_nchunks = max(min_nchunks, max_nchunks);

    long nchunks = ksgpu::rand_int(min_nchunks, max_nchunks+1);

    long nfreq = config.get_total_nfreq();
    long beams_per_batch = config.beams_per_batch;
    long nbatches = xdiv(config.beams_per_gpu, config.beams_per_batch);
    long min_nbatches_out = config.num_active_batches;
    long max_nbatches_out = (1024*1024*1024) / (beams_per_batch * nfreq * nt_chunk);
    max_nbatches_out = min(max_nbatches_out, nchunks * nbatches);
    max_nbatches_out = max(min_nbatches_out, max_nbatches_out);

    double t = rand_uniform(log(min_nbatches_out) + 1.0e-3, log(max_nbatches_out) + 1.0);
    long nbatches_out = min(long(exp(t)), max_nbatches_out);

    // Independent weight-ring depth. Lower-bounded by nstreams (= min_nbatches_out), since the
    // GpuDedisperser ctor requires nbatches_wt >= num_active_batches.
    long nbatches_wt = ksgpu::rand_int(min_nbatches_out, 2*nbatches_out);

    // num_consumers is DRAWN. Pinned at 1, the per-consumer release cursors, the per-consumer
    // event rings and _launch_cdd2()'s "wait on ALL N of them" loop all run exactly once, so
    // "wait for the slowest of several" was never exercised. 0 is reachable in production
    // (FrbServer builds it when there is no grouper) and means no output-side back-pressure;
    // 2 and 3 are not reachable in production yet, and are covered here so that the machinery
    // is not mistaken for tested when a second consumer arrives.
    long num_consumers = ksgpu::rand_int(0, 4);

    // use_grouper: whenever the config has a grouper (make_random() gives one about half the
    // time), unless the CPU reference would be slow. The bound is pessimistic (see
    // grouper_test_cost()): a test at the bound takes about a second, and a typical one much less.
    static constexpr double grouper_cost_budget = 1.0e9;
    bool use_grouper = config.has_grouper() && (grouper_test_cost(config, nchunks) <= grouper_cost_budget);

    GpuDedisperser::test_one(config, nchunks, nbatches_out, nbatches_wt, num_consumers, /*host_only=*/ false, use_grouper);
}


// ------------------------------------------------------------------------------------------------
//
// Timing


// Entry point: any exception from the body stops the GpuDedisperser (see
// notes/stoppable_class.md). The entry points called inside the timing loop
// (acquire_input etc.) already stop it themselves; this wrapper covers the
// rest (precondition xasserts, allocator failures, CUDA_CALL failures).
void GpuDedisperser::time(BumpAllocator &gpu_allocator, BumpAllocator &cpu_allocator, long niterations)
{
    try {
        _time(gpu_allocator, cpu_allocator, niterations);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuDedisperser::_time(BumpAllocator &gpu_allocator, BumpAllocator &cpu_allocator, long niterations)
{
    {
        std::unique_lock<std::mutex> ul(mutex);
        _throw_if_stopped("time");
        _throw_if_unallocated("time");
    }

    xassert(niterations > 2*nstreams);

    long B = beams_per_batch;
    long F = nfreq;
    long T = nt_in;
    long S = nstreams;
    double Tc = 1.0e-3 * T * config.time_sample_ms;

    xassert_divisible(T, 256);

    Dtype dt_int4 = Dtype::from_str("int4");
    GpuDequantizationKernel dequantization_kernel(dtype, B, F, T);

    ResourceTracker rt = resource_tracker;  // copy
    rt += dequantization_kernel.resource_tracker;

    long raw_nbytes   = xdiv(B * F * T, 2);
    long scoff_nbytes = B * F * xdiv(T, 256) * 2 * sizeof(__half);
    rt.add_memcpy_h2g("raw_data",       raw_nbytes);
    rt.add_memcpy_h2g("scales_offsets", scoff_nbytes);

    double h2g_bw = rt.get_h2g_bw();
    double g2h_bw = rt.get_g2h_bw();
    double gmem_bw = rt.get_gmem_bw();
    double hmem_bw = rt.get_hmem_bw();

    // The "multi_" prefix means "one array per stream".
    cout << "GpuDedisperser::time(): allocating raw data + scales_offsets arrays" << endl;
    Array<void>   multi_raw_cpu   = cpu_allocator.allocate_array<void>(dt_int4, {S,B,F,T});
    Array<void>   multi_raw_gpu   = gpu_allocator.allocate_array<void>(dt_int4, {S,B,F,T});
    Array<__half> multi_scoff_cpu = cpu_allocator.allocate_array<__half>({S,B,F,T/256,2});
    Array<__half> multi_scoff_gpu = gpu_allocator.allocate_array<__half>({S,B,F,T/256,2});

    // max_size: raw has 2 lag-0 consumers on this thread (span 1); dq has one
    // consumer at lag S on this thread (span S). All records/waits here are
    // same-thread, so blocking stays false (the default).
    CudaEventRingbuf evrb_raw("raw", 2, 1);  // copy raw data + scales_offsets from cpu->gpu
    CudaEventRingbuf evrb_dq("dq", 1, S);    // dequantization kernel

    // We use a ksgpu::KernelTimer in the timing loop

    KernelTimer kt(niterations, S);

    cout << "GpuDedisperser::time(): running" << endl;
    while (kt.next()) {
        long seq_id = kt.curr_iteration;

        cudaStream_t h2g_stream = stream_pool->high_priority_h2g_stream;
        cudaStream_t compute_stream = stream_pool->compute_streams.at(kt.istream);

        Array<void>   raw_cpu   = multi_raw_cpu.slice(0, kt.istream);
        Array<void>   raw_gpu   = multi_raw_gpu.slice(0, kt.istream);
        Array<__half> scoff_cpu = multi_scoff_cpu.slice(0, kt.istream);
        Array<__half> scoff_gpu = multi_scoff_gpu.slice(0, kt.istream);

        // Copy raw data + scales_offsets cpu->gpu.
        // First, wait on the dequantization consumer.
        evrb_dq.wait(h2g_stream, seq_id - S);
        safe_memcpy_h2g_async(raw_gpu.data,   raw_cpu.data,   raw_nbytes,   h2g_stream);
        safe_memcpy_h2g_async(scoff_gpu.data, scoff_cpu.data, scoff_nbytes, h2g_stream);
        evrb_raw.record(h2g_stream, seq_id);

        // I decided to synchronize the KernelTimer stream at this point.
        // This is done by making the KernelTimer stream a consumer of 'evrb_raw' (a CudaEventRingbuf).
        evrb_raw.wait(kt.stream, seq_id);

        // Run dequantization kernel on compute stream.
        // First, wait on the producer (the cpu->gpu copy).
        // Then, wait on the consumer (the dedisperser), by calling this->acquire_input().
        evrb_raw.wait(compute_stream, seq_id);
        Array<void> dd_in = acquire_input(seq_id, compute_stream);
        dequantization_kernel.launch(dd_in, scoff_gpu, raw_gpu, compute_stream);
        evrb_dq.record(compute_stream, seq_id);

        // Launch all the dedispersion kernels.
        // (They will wait for the dequantization kernel.)
        release_input_and_launch_dd_kernels(seq_id, compute_stream);

        // Wait for dedispersion output (then throw it away).
        acquire_output(0, seq_id, compute_stream, /*sync=*/false, /*noreturn=*/true);
        release_output(0, seq_id, compute_stream);

        if (kt.warmed_up) {
            cout << "  iteration " << kt.curr_iteration
                 << ": real-time beams = " << (B * Tc / kt.dt)
                 << ", gmem_bw = " << (1.0e-9 * gmem_bw / kt.dt)
                 << ", hmem_bw = " << (1.0e-9 * hmem_bw / kt.dt)
                 << ", g2h_bw = " << (1.0e-9 * g2h_bw / kt.dt)
                 << ", h2g_bw = " << (1.0e-9 * h2g_bw / kt.dt)
                 << " GB/s" << endl;
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// GpuDedisperser::Outputs helpers


void GpuDedisperser::Outputs::allocate(BumpAllocator &gpu_allocator)
{
    long nt = ndm_out.size();
    xassert(nbeams > 0);
    xassert_eq(ndm_out.size(), nt_out.size());
    xassert(out_max.empty() && out_argmax.empty());   // not already allocated

    out_max.resize(nt);
    out_argmax.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        std::initializer_list<long> shape = { nbeams, ndm_out[itree], nt_out[itree] };
        out_max[itree]    = gpu_allocator.allocate_array<void>(dtype, shape);
        out_argmax[itree] = gpu_allocator.allocate_array<uint>(shape);
    }
}


GpuDedisperser::Outputs GpuDedisperser::Outputs::slice(long start_beam_index, long end_beam_index) const
{
    xassert(start_beam_index >= 0);
    xassert(start_beam_index <= end_beam_index);
    xassert(end_beam_index <= nbeams);

    long nt = out_max.size();

    Outputs ret;
    ret.dtype = dtype;
    ret.nbeams = end_beam_index - start_beam_index;

    // A beam-axis slice leaves the chunk indices unchanged and shifts the
    // first-beam index by start_beam_index. (Callers that slice by ring slot
    // rather than by true beam index -- GpuDedisperser::_output_batch() and
    // FrbGrouper::acquire_output() -- overwrite these fields afterwards.)
    ret.ichunk_zero_based = ichunk_zero_based;
    ret.ichunk_fpga_based = ichunk_fpga_based;
    ret.ibeam = ibeam + start_beam_index;

    ret.ndm_out = ndm_out;
    ret.nt_out = nt_out;
    ret.out_max.resize(nt);
    ret.out_argmax.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        ret.out_max[itree]    = out_max.at(itree).slice(0, start_beam_index, end_beam_index);
        ret.out_argmax[itree] = out_argmax.at(itree).slice(0, start_beam_index, end_beam_index);
    }

    return ret;
}


}  // namespace pirate

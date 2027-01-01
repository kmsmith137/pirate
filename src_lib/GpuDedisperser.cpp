#include "../include/pirate/Dedisperser.hpp"
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/CudaStreamPool.hpp"
#include "../include/pirate/CudaEventRingbuf.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/RingbufCopyKernel.hpp"
#include "../include/pirate/TreeGriddingKernel.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/CoalescedDdKernel2.hpp"
#include "../include/pirate/PeakFindingKernel.hpp"     // GpuPfSquare, GpuPfSquareAverager
#include "../include/pirate/GpuDequantizationKernel.hpp"
#include "../include/pirate/GpuBowtieGrouper.hpp"   // GpuGrouperBase, and test_one()'s grouper
#include "../include/pirate/XEngineMetadata.hpp"    // test_one()'s grouper
#include "../include/pirate/MegaRingbuf.hpp"
#include "../include/pirate/FrbSnrMap.hpp"
#include "../include/pirate/varmap.hpp"
#include "../include/pirate/constants.hpp"  // xdiv(), pow2()
#include "../include/pirate/inlines.hpp"  // xdiv(), pow2()
#include "../include/pirate/utils.hpp"    // safe_memcpy_*, GpuSyncGuard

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
//    If Params::unweighted_dd_variance is set, then "the cdd2 kernel" includes the kernels in
//    _launch_variance(). They have the same inbufs, and run right after it on the same stream.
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
// There are two threads:
//
//   - The "main" thread (D), i.e. the caller of launch(). (If launch() is called from different
//     threads, then it's still one thread at a time, and we don't distinguish between them.)
//
//   - The "worker" thread (W), which runs the early trigger kernels et_h2h and et_h2g. It's a
//     separate thread because et_h2h runs on the CPU, and must wait until its input has arrived
//     in host memory.
//
// Note that the synchronization between main thread and worker thread
// is entirely via CudaEventRingbufs:
//
//   - evrb_g2h: produced in main thread, consumed in worker
//   - evrb_cdd2: produced in main thread, consumed in worker
//   - evrb_et_h2g: produced in worker, consumed in main thread
//
// The g2h, h2g and et_h2g copies run on the three streams in GpuDedisperser::Params. All other
// kernels run on the stream which the caller passes to launch(). A launch is identified by
// seq_id = (ichunk * nbatches + ibatch). By the "stream rule" (see launch()), launches seq_id and
// (seq_id - nstreams) are on the same stream, so they run one after the other. We rely on this
// in the synchronization logic:
//
//   - Scratch buffers and MegaRingbuf zones in GPU memory: what launch seq_id overwrites was last
//     used by launch (seq_id - nstreams). No synchronization is needed between the kernels of
//     these two launches, only with the copies, which are on other streams.
//
//   - Persistent state of the kernels: last used by launch (seq_id - nbatches). That launch can be
//     on a different stream, so explicit synchronization is needed. The same is true for data
//     which the cdd2 kernel reads from the 'gpu' zone, if it was written in an earlier chunk.


// Number of elements between the first and last element of an array (including both), i.e. the
// number of elements that BumpAllocator::allocate_array() allocates. All axis lengths must be > 0.
static long strided_extent(const vector<long> &shape, const vector<long> &strides)
{
    xassert_eq(shape.size(), strides.size());

    long ret = 1;
    for (size_t i = 0; i < shape.size(); i++)
        ret += (shape[i] - 1) * strides[i];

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

    int num_devices = 0;
    CUDA_CALL(cudaGetDeviceCount(&num_devices));

    if ((params.cuda_device_id < 0) || (params.cuda_device_id >= num_devices)) {
        stringstream ss;
        ss << "GpuDedisperser constructor: params.cuda_device_id=" << params.cuda_device_id
           << " must be >= 0 and < " << num_devices << " (the number of cuda devices)";
        throw runtime_error(ss.str());
    }

    // The cuda streams and events that are created below must be on the dedisperser's device. The
    // caller's current device is restored at the end of the constructor (also if it throws).
    CudaSetDevice set_device(params.cuda_device_id);

    for (CudaStreamWrapper *stream: { &params.g2h_stream, &params.dd_h2g_stream, &params.et_h2g_stream }) {
        if (!*stream)
            *stream = CudaStreamWrapper::create();

        int stream_device = -1;
        CUDA_CALL(cudaStreamGetDevice(*stream, &stream_device));

        if (stream_device != params.cuda_device_id) {
            stringstream ss;
            ss << "GpuDedisperser constructor: a copy stream is on cuda device " << stream_device
               << ", but the dedisperser is on cuda device " << params.cuda_device_id;
            throw runtime_error(ss.str());
        }
    }

    this->plan = params.plan;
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

    if (params.unweighted_dd_variance)
        _init_variance();

    // Memory footprint of the caller's arrays. (These aren't in the resource_tracker.)
    const long nalign = BumpAllocator::nalign;
    this->input_nbytes = align_up(beams_per_batch * nfreq * nt_in * bytes_per_elt, nalign);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &tree = trees.at(itree);
        const shared_ptr<CoalescedDdKernel2> &kernel = cdd2_kernels.at(itree);

        long wt_nelts = strided_extent(kernel->expected_wt_shape, kernel->expected_wt_strides);
        this->weights_nbytes += align_up(wt_nelts * bytes_per_elt, nalign);

        long out_nelts = beams_per_batch * tree.ndm_out * tree.nt_out;
        this->snrmap_nbytes += align_up(out_nelts * bytes_per_elt, nalign);   // coarse_snr
        this->snrmap_nbytes += align_up(out_nelts * 4, nalign);               // argmax_token (uint)

        if (params.unweighted_dd_variance) {
            long var_nelts = beams_per_batch * tree.ndm_wt * tree.nt_wt * tree.frequency_subbands.N * tree.nprofiles;
            this->variance_nbytes += align_up(var_nelts * sizeof(float), nalign);
        }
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
    //   D = caller of launch()
    //   W = early-trigger worker (_worker_main)
    //
    // D and W run in lockstep (D <= W <= D+S, enforced by the blocking et_h2g/cdd2
    // waits in the launch code), so every D<->W cross-thread lag is bounded by S.
    //
    // A ring with a cross-thread consumer records with blocking=true (an
    // under-sized ring then throttles instead of throwing) and adds +S of
    // headroom so the producer does not block in steady state.

    const long S   = nstreams;             // = num_active_batches
    const long nb  = nbatches;             // batches per time chunk (>= S)
    const long hsl = host_seq_lag;
    const long esl = et_seq_lag;

    // g2g: producer D; consumer g2h-launch (D, lag 0). span = 1.
    this->evrb_g2g = make_shared<CudaEventRingbuf> ("g2g", 1, 1);

    // g2h: producer D; consumers dd1 (D, lag S), h2g-launch (D, lag hsl-S),
    // et_h2h (W, lag esl). span = max(S, hsl-S, esl); +S for the cross-thread W.
    this->evrb_g2h = make_shared<CudaEventRingbuf> ("g2h", 3, max(max(S, hsl-S), esl) + S);

    // h2g: producer D records (seq_id+S) (prefetch); consumers cdd2-launch and
    // g2h-launch (both D), the latter at lag 2S behind the recorded index. span = 2S.
    this->evrb_h2g = make_shared<CudaEventRingbuf> ("h2g", 2, 2*S);

    // cdd2: producer D; consumers start of launch() (D, lag nb), h2g-launch (D, lag 0),
    // et_h2g-launch (W, lag S). span = nb; +S for the cross-thread W.
    this->evrb_cdd2 = make_shared<CudaEventRingbuf> ("cdd2", 3, nb + S);

    // et_h2g: producer W; consumers et_h2h (W, lag S), cdd2-launch (D, lag <= S
    // via lockstep). span = S; +S for the cross-thread D. (The g2h code's
    // synchronize_with_producer() on this ring does not count as a consumer.)
    this->evrb_et_h2g = make_shared<CudaEventRingbuf> ("et_h2g", 2, 2*S);

    // Note special "prefetch" logic for h2g copies!!
    // I can't decide if this way of doing it is elegant or a hack :)
    //
    // When gpu kernels are queued (in GpuDedisperser::launch()),
    // instead of queueing h2g(seq_id), we queue h2g(seq_id + nstreams).
    // This should improve throughput, by "prefetching" the h2g data for
    // the next batch of gpu kernels.

    // For h2g prefetching to work, the following assert must be satisfied.
    xassert_ge(host_seq_lag, nstreams);

    // To implement h2g prefetching, we pretend that the first (nstreams) batches
    // of h2g data have already been copied, by calling evrb_h2g.record(). Note
    // that this data is all-zeroes anyway, by the previous assert.
    for (long seq_id = 0; seq_id < nstreams; seq_id++) {
        // blocking=false: all h2g consumers are on thread D (same thread).
        evrb_h2g->record(params.dd_h2g_stream, seq_id, /*blocking=*/false);
    }

    // Note that we don't implement any sort of prefetching for the et_h2g
    // copy, since it's launched asychronously in a worker thread anyway.

    this->launch_stream_ids.resize(nstreams, 0);
}


// Helper for constructor: makes the kernels which compute 'unweighted_dd_variance'.
void GpuDedisperser::_init_variance()
{
    if (dtype != Dtype::native<float>()) {
        throw runtime_error("GpuDedisperser constructor: params.unweighted_dd_variance=true needs a float32 config, got dtype="
                            + dtype.str());
    }

    // GpuPfSquare needs a multiple of 32 time samples for each peak-finding weight. We check this
    // here, for a better error message than in the GpuPfSquare constructor.
    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &tree = trees.at(itree);
        long nt_per_wt = xdiv(tree.nt_ds, tree.nt_wt);

        if (nt_per_wt % 32) {
            stringstream ss;
            ss << "GpuDedisperser constructor: params.unweighted_dd_variance=true needs a multiple of 32 time samples for each"
               << " peak-finding weight, but tree " << itree << " has " << nt_per_wt << ". In the dedispersion config, either raise"
               << " 'wt_time_downsampling' of primary tree " << tree.primary_tree_index << " to at least 32, or disable"
               << " unweighted_dd_variance";
            throw runtime_error(ss.str());
        }
    }

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &tree = trees.at(itree);
        const PeakFindingKernelParams &pf_params = plan->stage2_pf_params.at(itree);
        const FrequencySubbands &fs = tree.frequency_subbands;

        auto sb = make_shared<GpuSbDedispersionKernel> (plan->stage2_dd_kernel_params.at(itree), fs);
        const long ndm = sb->Dpf * fs.M;   // number of rows per beam in the array 'sb_out'

        auto sq = make_shared<GpuPfSquare> (pf_params.max_kernel_width, total_beams, beams_per_batch, ndm, tree.nt_ds, tree.nt_wt);
        auto avg = make_shared<GpuPfSquareAverager> (fs, tree.nprofiles, beams_per_batch, sb->Dpf, tree.ndm_wt, tree.nt_wt,
                                                     xdiv(tree.nt_ds, tree.nt_wt));

        this->resource_tracker += sb->resource_tracker;
        this->resource_tracker += sq->resource_tracker;
        this->resource_tracker += avg->resource_tracker;

        this->sb_kernels.push_back(sb);
        this->pf_square_kernels.push_back(sq);
        this->pf_square_averagers.push_back(avg);

        this->sb_scratch_nelts = max(sb_scratch_nelts, beams_per_batch * ndm * tree.nt_ds);
        this->pf_square_scratch_nelts = max(pf_square_scratch_nelts, beams_per_batch * ndm * tree.nt_wt * tree.nprofiles);
    }

    this->resource_tracker.add_gmem_footprint("sb_scratch", nstreams * sb_scratch_nelts * sizeof(float), true);
    this->resource_tracker.add_gmem_footprint("pf_square_scratch", nstreams * pf_square_scratch_nelts * sizeof(double), true);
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

    // For cudaDeviceSynchronize() below, and for allocators in dummy mode, which allocate on the
    // current device.
    CudaSetDevice set_device(params.cuda_device_id);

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

    for (DedispersionBuffer &buf: stage1_dd_bufs)
        buf.allocate(gpu_allocator);

    this->tree_gridding_kernel->allocate(gpu_allocator);
    
    for (auto &kernel: this->stage1_dd_kernels)
        kernel->allocate(gpu_allocator);
    
    for (auto &kernel: this->cdd2_kernels)
        kernel->allocate(gpu_allocator);

    this->gpu_ringbuf = gpu_allocator.allocate_array<void>(dtype, { gpu_ringbuf_nelts });
    this->host_ringbuf = host_allocator.allocate_array<void>(dtype, { host_ringbuf_nelts });    

    this->lds_kernel->allocate(gpu_allocator);
    this->g2g_copy_kernel->allocate(gpu_allocator);

    if (params.unweighted_dd_variance) {
        for (auto &kernel: this->sb_kernels)
            kernel->allocate(gpu_allocator);
        for (auto &kernel: this->pf_square_kernels)
            kernel->allocate(gpu_allocator);

        this->sb_scratch = gpu_allocator.allocate_array<float>({ nstreams, sb_scratch_nelts });
        this->pf_square_scratch = gpu_allocator.allocate_array<double>({ nstreams, pf_square_scratch_nelts });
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

    // Wait until the arrays are zeroed. BumpAllocator zeroes GPU memory with cudaMemset(), which
    // runs on the default stream, and returns before the GPU has finished. Ordinary streams wait for
    // the default stream, but streams created with cudaStreamNonBlocking don't. So without this wait,
    // the first kernels on such a stream could run before the memory is zeroed.
    CUDA_CALL(cudaDeviceSynchronize());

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
    // For cudaDeviceSynchronize() below. The caller's current device is restored at the end of this
    // function, i.e. before the members are destroyed. (Each array switches to its own device when
    // it is freed.)
    CudaSetDevice set_device(params.cuda_device_id);

    // Stop the worker thread. GpuDedisperser::stop() cascades stop() to all the
    // internal CudaEventRingbufs, which unblocks any blocking wait/synchronize in
    // the worker thread so it exits before the worker.join() below. (stop() is
    // idempotent, so this is correct whether or not stop() already ran earlier.)
    this->stop();

    // Join the worker thread.
    if (worker.joinable())
        worker.join();

    // After joining the worker thread, wait for the GPU. This ensures that before
    // GPU arrays are freed (in subsequent destructors), all kernels and copies that
    // perform IO on those arrays have completed. Waiting for the whole device also
    // waits for unrelated work, but it is simple, and covers every stream that our
    // kernels and copies may be on. (No CUDA_CALL, since a destructor must not throw.)
    //
    // Accepted risk: cudaDeviceSynchronize (like cudaEventSynchronize --
    // see the blocking_sync note in CudaEventRingbuf.hpp) cannot be
    // interrupted by stop(); if the GPU itself hangs, this destructor
    // hangs rather than exiting with the error text.
    cudaDeviceSynchronize();
}


void GpuDedisperser::stop(std::exception_ptr e) const
{
    std::lock_guard<std::mutex> lock(mutex);
    if (is_stopped) return;
    is_stopped = true;
    error = e;

    // Cascade stop() to the internal CudaEventRingbufs so that any thread
    // parked in a blocking wait / synchronize / synchronize_with_producer
    // (i.e. an external caller of launch(), or our own et_h2h worker)
    // throws and exits promptly. 'e' is forwarded
    // (see "Error reporting" in notes/stoppable_class.md): waiters rethrow
    // the root cause, or throw a generic "called on stopped instance"
    // message on a clean stop. This cascade is also what lets ~GpuDedisperser
    // unblock and join the worker thread by calling stop() alone. NOTE:
    // stopping an evrb does NOT cancel in-flight GPU work or destroy the cuda
    // events -- ~GpuDedisperser still waits for the GPU before any GPU array is
    // freed.
    if (evrb_g2g)    evrb_g2g->stop(e);
    if (evrb_g2h)    evrb_g2h->stop(e);
    if (evrb_h2g)    evrb_h2g->stop(e);
    if (evrb_cdd2)   evrb_cdd2->stop(e);
    if (evrb_et_h2g) evrb_et_h2g->stop(e);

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
    // members (gpu_ringbuf, host_ringbuf, ...) after _allocate()'s writes,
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


void GpuDedisperser::_launch_tree_gridding(const Array<void> &input, long ichunk, long ibatch, cudaStream_t stream)
{
    long istream = (ichunk * nbatches + ibatch) % nstreams;
    Array<void> &dd_buf0 = stage1_dd_bufs.at(istream).bufs.at(0);
    tree_gridding_kernel->launch(dd_buf0, input, stream);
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


void GpuDedisperser::_launch_cdd2(const vector<Array<void>> &weights, const vector<Array<void>> &coarse_snr,
                                  const vector<Array<uint>> &argmax_token, long ichunk, long ibatch, cudaStream_t stream)
{
    for (long itree = 0; itree < ntrees; itree++) {
        Array<void> snr = coarse_snr.at(itree);      // shallow copy, since the kernel's launch() takes a non-const reference
        Array<uint> token = argmax_token.at(itree);  // shallow copy
        cdd2_kernels.at(itree)->launch(snr, token, this->gpu_ringbuf, weights.at(itree), ichunk, ibatch, stream);
    }
}


// The kernels are explained in Dedisperser.hpp, where the members 'sb_kernels', etc. are declared.
void GpuDedisperser::_launch_variance(const vector<Array<float>> &unweighted_dd_variance, long ichunk, long ibatch, cudaStream_t stream)
{
    const long istream = (ichunk * nbatches + ibatch) % nstreams;
    const long B = beams_per_batch;
    const Array<float> ringbuf = this->gpu_ringbuf.cast<float>();   // dtype is float32, see _init_variance()

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = trees.at(itree);
        const long Dpf = sb_kernels.at(itree)->Dpf;
        const long M = t.frequency_subbands.M;
        const long P = t.nprofiles;

        // All trees use the same scratch memory, one after the other.
        Array<float> sb_out = sb_scratch.slice(0, istream).slice(0, 0, B*Dpf*M*t.nt_ds).reshape({B, Dpf, M, t.nt_ds});
        Array<double> sums = pf_square_scratch.slice(0, istream).slice(0, 0, B*Dpf*M*t.nt_wt*P).reshape({B, Dpf*M, t.nt_wt, P});
        Array<float> variance = unweighted_dd_variance.at(itree);   // shallow copy

        sb_kernels.at(itree)->launch(sb_out, ringbuf, ichunk, ibatch, stream);
        pf_square_kernels.at(itree)->launch(sums, sb_out.reshape({B, Dpf*M, t.nt_ds}), ibatch, stream, /*accumulate=*/ false);
        pf_square_averagers.at(itree)->launch(variance, sums, stream);
    }
}


// -------------------------------------------------------------------------------------------------
//
// Argument checking for launch() and the weight helpers.
//
// The kernels check their arguments too, but launch() must check everything before it queues the
// first kernel. These checks must be at least as strict as the ones in GpuTreeGriddingKernel::launch()
// and CoalescedDdKernel2::launch().


// Helper for the functions below. Checks everything except the strides. The dedisperser's cuda device
// must be the current one. The 'name' and 'axes' args are for the error message, e.g. name="coarse_snr[3]"
// and axes="(beams_per_batch, ndm_out, nt_out)".
template<typename T>
static void check_gpu_array(const Array<T> &arr, Dtype dtype, const vector<long> &shape,
                            const string &name, const char *axes, const char *method_name)
{
    string err;

    // The alignment matters for the float16 kernels, which read and write pairs of array elements.
    if (!arr.shape_equals(shape))
        err = "has shape " + arr.shape_str() + ", expected " + axes + " = " + ksgpu::tuple_str(shape);
    else if (arr.dtype != dtype)
        err = "has dtype " + arr.dtype.str() + ", expected " + dtype.str();
    else if (!arr.on_gpu())
        err = "is not on the GPU";
    else if (uintptr_t(arr.data) & 3)
        err = "is not aligned to 4 bytes (for float16, this happens if a view starts at an odd array index)";
    else {
        // A kernel that uses an array on another GPU would crash, in a way that makes all later cuda
        // calls in this process fail.
        int current_device = -1;
        cudaPointerAttributes attr;
        CUDA_CALL(cudaGetDevice(&current_device));
        CUDA_CALL(cudaPointerGetAttributes(&attr, arr.data));

        if (attr.device != current_device)
            err = "is on cuda device " + to_string(attr.device) + ", but the dedisperser is on cuda device " + to_string(current_device);
    }

    if (!err.empty())
        throw runtime_error(string("GpuDedisperser::") + method_name + "(): " + name + " " + err);
}


// Helper for the functions below.
static void check_length(long actual, long ntrees, const char *name, const char *method_name)
{
    if (actual != ntrees) {
        stringstream ss;
        ss << "GpuDedisperser::" << method_name << "(): '" << name << "' has length " << actual
           << ", expected one array per output tree (ntrees=" << ntrees << ")";
        throw runtime_error(ss.str());
    }
}


void GpuDedisperser::_check_input(const Array<void> &input, const char *method_name) const
{
    check_gpu_array(input, dtype, { beams_per_batch, nfreq, nt_in }, "input", "(beams_per_batch, nfreq, nt_in)", method_name);

    // The kernel's channel offsets are 32-bit integers, in units of 4 bytes.
    const long elts_per_word = xdiv(32, dtype.nbits);
    const long max_fstride = (elts_per_word << 31) / nfreq;
    const long bstride = input.strides[0];
    const long fstride = input.strides[1];

    bool valid = (input.strides[2] == 1) && (fstride >= nt_in) && (fstride < max_fstride);
    valid = valid && ((bstride % elts_per_word) == 0) && ((fstride % elts_per_word) == 0);

    if (!valid) {
        stringstream ss;
        ss << "GpuDedisperser::" << method_name << "(): input has strides " << input.stride_str() << " and shape " << input.shape_str()
           << ". The time axis must be contiguous, and the frequency stride must be >= " << nt_in << " and < " << max_fstride;
        if (elts_per_word > 1)
            ss << ". For dtype " << dtype << ", the beam and frequency strides must be multiples of " << elts_per_word;
        throw runtime_error(ss.str());
    }
}


void GpuDedisperser::_check_weights(const vector<Array<void>> &weights, const char *method_name) const
{
    check_length(weights.size(), ntrees, "weights", method_name);

    for (long itree = 0; itree < ntrees; itree++) {
        const Array<void> &wt = weights.at(itree);
        const vector<long> &wt_shape = cdd2_kernels.at(itree)->expected_wt_shape;
        const vector<long> &wt_strides = cdd2_kernels.at(itree)->expected_wt_strides;
        string name = "weights[" + to_string(itree) + "]";

        check_gpu_array(wt, dtype, wt_shape, name, "GpuPfWeightLayout::get_shape()", method_name);

        if (!wt.strides_equal(wt_strides)) {
            stringstream ss;
            ss << "GpuDedisperser::" << method_name << "(): " << name << " has strides " << wt.stride_str()
               << ", expected GpuPfWeightLayout::get_strides() = " << ksgpu::tuple_str(wt_strides)
               << " (to allocate weights, use GpuDedisperser::allocate_weights())";
            throw runtime_error(ss.str());
        }
    }
}


void GpuDedisperser::_check_outputs(const vector<Array<void>> &coarse_snr, const vector<Array<uint>> &argmax_token, const char *method_name) const
{
    check_length(coarse_snr.size(), ntrees, "coarse_snr", method_name);
    check_length(argmax_token.size(), ntrees, "argmax_token", method_name);

    const char *axes = "(beams_per_batch, ndm_out, nt_out)";
    const Dtype uint_dtype = Dtype::native<uint>();

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = trees.at(itree);
        const Array<void> &snr = coarse_snr.at(itree);
        const Array<uint> &token = argmax_token.at(itree);
        const vector<long> shape = { beams_per_batch, t.ndm_out, t.nt_out };
        const string suffix = "[" + to_string(itree) + "]";

        check_gpu_array(snr, dtype, shape, "coarse_snr" + suffix, axes, method_name);
        check_gpu_array(token, uint_dtype, shape, "argmax_token" + suffix, axes, method_name);

        if (!snr.is_fully_contiguous() || !token.is_fully_contiguous()) {
            stringstream ss;
            ss << "GpuDedisperser::" << method_name << "(): the output arrays must be contiguous. For tree " << itree
               << ", with shape " << snr.shape_str() << ", got coarse_snr strides " << snr.stride_str()
               << " and argmax_token strides " << token.stride_str();
            throw runtime_error(ss.str());
        }
    }
}


void GpuDedisperser::_check_variance(const vector<Array<float>> &unweighted_dd_variance, const char *method_name) const
{
    const string prefix = string("GpuDedisperser::") + method_name + "(): ";

    if (!params.unweighted_dd_variance) {
        if (unweighted_dd_variance.empty())
            return;
        throw runtime_error(prefix + "got arrays for 'unweighted_dd_variance', but the dedisperser was constructed with"
                            + " params.unweighted_dd_variance=false");
    }

    if (unweighted_dd_variance.empty()) {
        throw runtime_error(prefix + "the argument 'unweighted_dd_variance' is missing (the dedisperser was constructed with"
                            + " params.unweighted_dd_variance=true)");
    }

    check_length(unweighted_dd_variance.size(), ntrees, "unweighted_dd_variance", method_name);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = trees.at(itree);
        const Array<float> &arr = unweighted_dd_variance.at(itree);
        const string name = "unweighted_dd_variance[" + to_string(itree) + "]";

        check_gpu_array(arr, Dtype::native<float>(), { beams_per_batch, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles }, name,
                        "(beams_per_batch, ndm_wt, nt_wt, N, nprofiles)", method_name);

        if (!arr.is_fully_contiguous())
            throw runtime_error(prefix + name + " must be contiguous, got shape " + arr.shape_str() + " and strides " + arr.stride_str());
    }
}


// -------------------------------------------------------------------------------------------------
//
// launch()


// Entry point: per the strict stoppable-class policy (notes/stoppable_class.md), ANY exception
// (including argument errors) stops the GpuDedisperser. An exception halfway through the launch
// can leave some kernels queued. This is harmless: no later launch is possible, and the destructor
// waits for the GPU.
void GpuDedisperser::launch(const Array<void> &input, const vector<Array<void>> &weights,
                            const vector<Array<void>> &coarse_snr, const vector<Array<uint>> &argmax_token,
                            long ichunk, long ibatch, cudaStream_t stream, const vector<Array<float>> &unweighted_dd_variance)
{
    try {
        CudaSetDevice set_device(params.cuda_device_id);

        _begin_launch(ichunk, ibatch);
        _check_launch_stream(ichunk * nbatches + ibatch, stream);
        _check_input(input, "launch");
        _check_weights(weights, "launch");
        _check_outputs(coarse_snr, argmax_token, "launch");
        _check_variance(unweighted_dd_variance, "launch");

        _launch(input, weights, coarse_snr, argmax_token, unweighted_dd_variance, ichunk, ibatch, stream);

        std::lock_guard<std::mutex> lock(mutex);
        this->launch_in_progress = false;
    } catch (...) {
        // No need to reset 'launch_in_progress', since stop() is permanent.
        stop(std::current_exception());
        throw;
    }
}


void GpuDedisperser::_begin_launch(long ichunk, long ibatch)
{
    std::lock_guard<std::mutex> lock(mutex);
    _throw_if_stopped("launch");
    _throw_if_unallocated("launch");

    if (launch_in_progress)
        throw runtime_error("GpuDedisperser::launch() was called while another thread was in launch()");

    long expected_ichunk = next_seq_id / nbatches;
    long expected_ibatch = next_seq_id % nbatches;

    if ((ichunk != expected_ichunk) || (ibatch != expected_ibatch)) {
        stringstream ss;
        ss << "GpuDedisperser::launch(): expected (ichunk,ibatch)=(" << expected_ichunk << "," << expected_ibatch
           << "), got (" << ichunk << "," << ibatch << "). Each batch must be launched once, in order"
           << " (nbatches=" << nbatches << ")";
        throw runtime_error(ss.str());
    }

    this->launch_in_progress = true;
    this->next_seq_id++;
}


void GpuDedisperser::_check_launch_stream(long seq_id, cudaStream_t stream)
{
    unsigned long long stream_id = 0;
    CUDA_CALL(cudaStreamGetId(stream, &stream_id));

    unsigned long long &expected_id = launch_stream_ids.at(seq_id % nstreams);

    if (seq_id < nstreams) {
        // First use of this stream. Kernels on a stream of another GPU would crash, in a way that
        // makes all later cuda calls in this process fail.
        int stream_device = -1;
        CUDA_CALL(cudaStreamGetDevice(stream, &stream_device));

        if (stream_device != params.cuda_device_id) {
            stringstream ss;
            ss << "GpuDedisperser::launch(): the stream is on cuda device " << stream_device
               << ", but the dedisperser is on cuda device " << params.cuda_device_id;
            throw runtime_error(ss.str());
        }

        expected_id = stream_id;
    }

    if (stream_id != expected_id) {
        stringstream ss;
        ss << "GpuDedisperser::launch(): launch " << seq_id << " must be on the same cuda stream as launch " << (seq_id - nstreams)
           << ", but the stream ids are " << stream_id << " and " << expected_id << ". Use either one stream for all launches, or "
           << nstreams << " streams in rotation (the plan's num_active_batches), and don't create new streams between launches";
        throw runtime_error(ss.str());
    }
}


// See "general notes" at the top of this file, when thinking through the
// synchronization logic in _launch().

void GpuDedisperser::_launch(const Array<void> &input, const vector<Array<void>> &weights,
                             const vector<Array<void>> &coarse_snr, const vector<Array<uint>> &argmax_token,
                             const vector<Array<float>> &unweighted_dd_variance,
                             long ichunk, long ibatch, cudaStream_t stream)
{
    // Argument-checking has already been done in launch().
    long seq_id = ichunk * nbatches + ibatch;
    cudaStream_t g2h_stream = params.g2h_stream;
    cudaStream_t h2g_stream = params.dd_h2g_stream;

    // This call to wait() ensures that all pstate is up-to-date, and that all data from
    // previous chunks is in the 'gpu' zone of the MegaRingbuf.
    // (Note that the previous chunk may have run on a different stream.)
    // In principle, one can do better by inserting per-kernel wait() calls below, for
    // every kernel which has pstate. I might revisit this later.
    evrb_cdd2->wait(stream, seq_id - nbatches);

    // Now we can start launching kernels!

    // Tree gridding kernel and lagged downsampler. These read the caller's 'input' array, and write
    // stage1_dd_bufs[seq_id % nstreams]. The stage1_dd_bufs are only used by kernels on 'stream',
    // so no synchronization is needed.

    _launch_tree_gridding(input, ichunk, ibatch, stream);
    _launch_lagged_downsampler(ichunk, ibatch, stream);

    // dd1 kernel: inbufs=[], outbufs=[gpu,g2h]
    //   gpu outbuf: consumers=[g2g,cdd2]
    //   g2h outbuf: consumers=[g2h]
    //
    // The [g2g,cdd2] consumers are automatic, since they run earlier on the same stream. 
    // but we need to wait for g2h, before launching dd1.

    evrb_g2h->wait(stream, seq_id - nstreams);    // consumer (g2h)
    _launch_dd_stage1(ichunk, ibatch, stream);

    // g2g kernel: inbufs=[gpu], outbufs=[g2h]
    //   gpu inbuf: producers=[dd1]
    //   g2h outbuf: consumers=[g2h]
    //
    // The dd1 producer is okay, since it's on the same stream.
    // The g2h consumer is okay, since dd1 waited on it (a few lines of code ago).

    _launch_et_g2g(ichunk, ibatch, stream);
    // blocking=false: only consumer (g2h-launch) is on this thread (D).
    evrb_g2g->record(stream, seq_id, /*blocking=*/false);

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
    // The kernel also reads the caller's 'weights', and writes 'coarse_snr' and 'argmax_token'.
    // These arrays are synchronized by the caller, see launch().
    //
    // The optional kernels in _launch_variance() need no synchronization of their own. They read the
    // same inbufs as the cdd2 kernel, on the same stream, before evrb_cdd2->record(). Their persistent
    // state and scratch buffers are covered by the "general notes" at the top of this file.

    evrb_h2g->wait(stream, seq_id);                       // producer (h2g)
    evrb_et_h2g->wait(stream, seq_id, /*blocking=*/true); // producer (et_h2g), on the worker thread (W)
    _launch_cdd2(weights, coarse_snr, argmax_token, ichunk, ibatch, stream);
    if (params.unweighted_dd_variance)
        _launch_variance(unweighted_dd_variance, ichunk, ibatch, stream);
    // blocking=true: one consumer (et_h2g-launch) is on the worker thread (W).
    evrb_cdd2->record(stream, seq_id, /*blocking=*/true);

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

    // For good throughput, this should not be the stream that the main thread uses for its h2g
    // copies (params.dd_h2g_stream). See CudaStreamPool.hpp for an explanation.
    cudaStream_t h2g_stream = params.et_h2g_stream;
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
// Helper functions for peak-finding weights.
//
// These are not entry points: they only read members which are constant after construction, and
// don't stop the GpuDedisperser if they throw.


vector<Array<void>> GpuDedisperser::allocate_weights(BumpAllocator &gpu_allocator) const
{
    if (!(gpu_allocator.aflags & af_gpu))
        throw runtime_error("GpuDedisperser::allocate_weights(): gpu_allocator.aflags must contain af_gpu");

    // For allocators in dummy mode, which allocate on the current device.
    CudaSetDevice set_device(params.cuda_device_id);

    vector<Array<void>> weights;
    for (const shared_ptr<CoalescedDdKernel2> &kernel: cdd2_kernels)
        weights.push_back(gpu_allocator.allocate_array<void> (dtype, kernel->expected_wt_shape, kernel->expected_wt_strides));

    return weights;
}


void GpuDedisperser::fill_analytic_weights(const vector<Array<void>> &weights, const Array<double> &freq_variances) const
{
    _check_weights(weights, "fill_analytic_weights");
    CudaSetDevice set_device(params.cuda_device_id);

    // Analytic per-(dm, subband, profile) variances for every tree (validates freq_variances).
    // Assumes no detrender!
    std::vector<Array<double>> tree_variance =
        compute_detrender_free_varcoarse(*plan, freq_variances);
    xassert_eq(long(tree_variance.size()), ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        const shared_ptr<CoalescedDdKernel2> &kernel = cdd2_kernels.at(itree);

        // Single-beam params (beams_per_batch = total_beams = 1) for the host weights.
        // We deliberately do NOT construct a ReferencePeakFindingKernel here: fill_host_weights()
        // needs only the params, and the kernel ctor would eagerly allocate large per-tree
        // apply()/eval_tokens() scratch buffers (several GB total) that we would never use.
        PeakFindingKernelParams pf_params = plan->stage2_pf_params.at(itree);   // copy
        pf_params.beams_per_batch = 1;
        pf_params.total_beams = 1;

        // Non-random weights from the analytic variances.
        Array<float> host_weights({1, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles}, af_rhost | af_zero);
        pf_params.fill_host_weights(host_weights, tree_variance.at(itree), /*randomize=*/ false);

        // Fill the first beam with to_gpu() (slow), then copy it to the other beams on the GPU.
        Array<void> beam0 = weights.at(itree).slice(0, 0, 1);
        kernel->pf_weight_layout.to_gpu(beam0, host_weights);

        // Copy size = ONE beam's strided extent, which can be smaller than the stride between beams,
        // since the weight layout has padding at the end of each beam (see GpuPfWeightLayout). We can't
        // copy the padding, since it isn't allocated for the last beam: the array's allocation ends
        // at the last valid element (see strided_extent()).
        vector<long> beam_shape = kernel->expected_wt_shape;
        beam_shape.at(0) = 1;

        const long bytes_per_elt = xdiv(dtype.nbits, 8);
        const long copy_nbytes = strided_extent(beam_shape, kernel->expected_wt_strides) * bytes_per_elt;
        const long stride_nbytes = kernel->expected_wt_strides.at(0) * bytes_per_elt;
        char *base = (char *) beam0.data;

        for (long b = 1; b < beams_per_batch; b++)
            CUDA_CALL(cudaMemcpy(base + b * stride_nbytes, base, copy_nbytes, cudaMemcpyDeviceToDevice));
    }

    // All copies above are on the default stream, and may still be running.
    CUDA_CALL(cudaStreamSynchronize(nullptr));
}


void GpuDedisperser::fill_weights(const vector<Array<void>> &weights, long itree, const Array<float> &host_weights) const
{
    _check_weights(weights, "fill_weights");
    CudaSetDevice set_device(params.cuda_device_id);

    if ((itree < 0) || (itree >= ntrees)) {
        stringstream ss;
        ss << "GpuDedisperser::fill_weights(): got itree=" << itree << ", expected 0 <= itree < " << ntrees;
        throw runtime_error(ss.str());
    }

    const DedispersionTree &t = plan->trees.at(itree);
    xassert_shape_eq(host_weights, ({beams_per_batch, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles}));

    // Note that to_gpu() also converts fp32 -> fp16 if needed.
    Array<void> wt = weights.at(itree);
    cdd2_kernels.at(itree)->pf_weight_layout.to_gpu(wt, host_weights);

    // The copy in to_gpu() is on the default stream, and may still be running.
    CUDA_CALL(cudaStreamSynchronize(nullptr));
}


// -------------------------------------------------------------------------------------------------
//
// GpuDedisperser::test()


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
    //    ref_max, whereas the coarse_snr element being compared is usually much smaller
    //    (median ~8% of ref_max: coarse_snr is a max over candidates, and most candidates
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


// Helpers for test_one().
namespace {

// Runs a second GpuBowtieGrouper on the batches that the test's first grouper has processed, with
// the low-level call process_batch_raw(), one batch at a time. It checks the plumbing around the
// kernels, which process_batch_raw() doesn't use: see the comment in test_one().
struct GrouperChecker
{
    shared_ptr<GpuBowtieGrouper> raw;
    CudaStreamWrapper stream = CudaStreamWrapper::create();
    Array<ulong> zeroed_scratch;
    long nevents = 0;    // events in all calls so far, including the dropped ones
    long ndropped = 0;   // events beyond the first max_events_per_beam of a beam, in all calls so far

    GrouperChecker(const GpuGrouperBase::Params &params)
    {
        BumpAllocator gpu_allocator(af_gpu | af_zero, -1);   // dummy allocator
        BumpAllocator host_allocator(af_rhost, -1);          // dummy allocator (for the unused host event ring)
        raw = GpuBowtieGrouper::create(params);
        raw->allocate(gpu_allocator, host_allocator);
        zeroed_scratch = Array<ulong> ({raw->zeroed_scratch_nelts}, af_gpu | af_zero);
    }

    // Checks the first grouper's next event list, given the call's batch (whose arrays must be
    // ready). The batches must come in call order.
    void check_call(GpuBowtieGrouper &grouper, const FrbSnrMap &batch)
    {
        long ichunk = batch.ichunk_zero_based;
        long ibatch = xdiv(batch.ibeam, raw->beams_per_batch);
        long bpb = raw->beams_per_batch;
        long K = raw->max_events_per_beam;

        Array<uint> out_events({bpb,K,4}, af_rhost | af_zero);
        Array<uint> out_nevents({bpb}, af_rhost | af_zero);
        Array<float> out_coarse_snr_max({bpb}, af_rhost | af_zero);

        raw->process_batch_raw(batch, zeroed_scratch, out_events, out_nevents, out_coarse_snr_max, stream);
        CUDA_CALL(cudaStreamSynchronize(stream));

        for (long b = 0; b < bpb; b++) {
            long n = out_nevents.at({b});
            nevents += n;
            ndropped += std::max(n - K, 0L);
        }

        // FrbEventList's == compares the coarse_snr_max too.
        std::optional<FrbEventList> ev = grouper.get_events();
        xassert_msg(ev.has_value(), "GpuBowtieGrouper::get_events() ended the stream early");
        FrbEventList expected = raw->to_event_list(raw->unpack_events(out_events, ichunk, ibatch), out_coarse_snr_max, ichunk, ibatch);

        if (*ev != expected) {
            stringstream ss;
            ss << "GpuDedisperser::test_one(): the grouper's event list for call (ichunk,ibatch)=(" << ichunk << "," << ibatch
               << ") differs from a second grouper's\n  first grouper (GpuBowtieGrouper::get_events()):\n";
            ev->print(ss, "    ");
            ss << "  second grouper (GpuBowtieGrouper::process_batch_raw()):\n";
            expected.print(ss, "    ");
            throw runtime_error(ss.str());
        }

        // An inequality: the event thread usually runs several calls ahead of this test (which
        // queues a whole group of batches, then checks them one by one), so its count may already
        // include later calls. The count is checked exactly at the end of the stream.
        xassert_ge(grouper.get_num_events_dropped(), ndropped);
    }

    // Ends the first grouper's stream with GpuGrouperBase::flush(), and checks the remaining event
    // lists. Called after the grouper has processed 'nchunks' chunks, and the GPU has finished.
    //
    // 'scratch_batch' is passed to flush(), which zeroes it. The caller should pass a batch which
    // contains real S/N data: if flush() failed to zero it, then the event lists would differ.
    void check_end_of_stream(GpuBowtieGrouper &grouper, const FrbSnrMap &scratch_batch, long nchunks)
    {
        const long bpb = raw->beams_per_batch;
        const long nflush = grouper.flush_nchunks;

        Array<ulong> flush_zeroed_scratch({grouper.zeroed_scratch_nelts}, af_gpu | af_zero);
        CudaStreamWrapper flush_stream = CudaStreamWrapper::create();

        BumpAllocator zero_allocator(af_gpu | af_zero, -1);   // dummy allocator
        FrbSnrMap zero_batch = FrbSnrMap::make_unallocated(*raw->plan, bpb);
        zero_batch.allocate(zero_allocator);

        GpuSyncGuard sync_guard(grouper.cuda_device_id);   // must come after the GPU arrays

        grouper.flush(scratch_batch, flush_zeroed_scratch, flush_stream);

        // The second grouper processes the same number of zero chunks, in its own arrays.
        for (long n = nchunks * raw->nbatches; n < (nchunks + nflush) * raw->nbatches; n++)
            check_call(grouper, zero_batch.get_batch(n, raw->nbatches, bpb, raw->initial_chunk));

        xassert_msg(!grouper.get_events().has_value(), "GpuBowtieGrouper::get_events() returned a list after the end of the stream");

        // Exact at the end of the stream: the event thread has converted every call.
        xassert_eq(grouper.get_num_events_dropped(), ndropped);

        // After flush(), process_batch() throws (and stops the grouper with that error), even
        // for the batch that would come next.
        FrbSnrMap next_batch = zero_batch.get_batch((nchunks + nflush) * raw->nbatches, raw->nbatches, bpb, raw->initial_chunk);

        bool threw = false;
        try {
            grouper.process_batch(next_batch, flush_zeroed_scratch, flush_stream);
        } catch (const std::exception &e) {
            threw = (string(e.what()).find("after flush()") != string::npos);
        }
        xassert_msg(threw, "GpuGrouperBase::process_batch() didn't throw after flush()");

        cout << "    grouper: " << nevents << " events (" << ndropped << " beyond max_events_per_beam), "
             << (nflush * raw->nbatches) << " calls in flush(), checked against a second grouper" << endl;
    }
};


// Checks the optional output 'unweighted_dd_variance' against its definition.
// The reference is computed on the CPU, from the dedispersed arrays of a ReferenceDedisperser. It
// doesn't depend on the weights.
struct VarianceChecker
{
    shared_ptr<ReferenceDedisperserBase> rdd;
    vector<shared_ptr<ReferencePfSquare>> pf_squares;   // length ntrees

    // Largest |gpu - ref| / max(ref), over all arrays so far.
    double max_error = 0.0;

    VarianceChecker(const shared_ptr<ReferenceDedisperserBase> &rdd_) : rdd(rdd_)
    {
        for (long itree = 0; itree < rdd->ntrees; itree++) {
            const DedispersionTree &t = rdd->trees.at(itree);
            const Array<float> &sb = rdd->out_sb.at(itree);    // shape (beams_per_batch, Dpf, M, nt_ds)
            long ndm = sb.shape[1] * sb.shape[2];
            pf_squares.push_back(make_shared<ReferencePfSquare> (t.primary_tree.max_width, rdd->total_beams, rdd->beams_per_batch, ndm, t.nt_ds, t.nt_wt));
        }
    }

    // Can a GpuDedisperser be constructed with Params::unweighted_dd_variance=true?
    static bool is_possible(const DedispersionPlan &plan)
    {
        bool ret = (plan.dtype == Dtype::native<float>());
        for (const DedispersionTree &t: plan.trees)
            ret = ret && ((xdiv(t.nt_ds, t.nt_wt) % 32) == 0);
        return ret;
    }

    // If is_possible() is false, then the GpuDedisperser constructor must throw an exception.
    static void test_constructor_error(const shared_ptr<DedispersionPlan> &plan, int cuda_device_id)
    {
        GpuDedisperser::Params params;
        params.plan = plan;
        params.cuda_device_id = cuda_device_id;
        params.unweighted_dd_variance = true;
        string error;

        try {
            GpuDedisperser::create(params);
        } catch (const std::exception &e) {
            error = e.what();
        }

        if (error.find("params.unweighted_dd_variance=true needs a") == string::npos)
            throw runtime_error("GpuDedisperser::test_one(): expected an exception from the constructor with unweighted_dd_variance=true, got '" + error + "'");
    }

    // Checks the GPU arrays for one batch (length ntrees). Must be called for every batch, in order,
    // after rdd->dedisperse().
    void check(const vector<Array<float>> &gpu_variance, long ibatch)
    {
        xassert_eq(long(gpu_variance.size()), rdd->ntrees);

        for (long itree = 0; itree < rdd->ntrees; itree++) {
            const DedispersionTree &t = rdd->trees.at(itree);
            const Array<float> &sb = rdd->out_sb.at(itree);
            long B = rdd->beams_per_batch;
            long ndm = sb.shape[1] * sb.shape[2];

            Array<double> sums({B, ndm, t.nt_wt, t.nprofiles}, af_uhost | af_zero);
            pf_squares.at(itree)->apply(sums, sb.reshape({B, ndm, t.nt_ds}), ibatch, /*accumulate=*/ false);

            Array<float> ref({B, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles}, af_uhost | af_zero);
            reference_pf_square_average(ref, sums, t.frequency_subbands, xdiv(t.nt_ds, t.nt_wt));

            // Both sides add the same nonnegative squares in float32, but their dedispersed arrays have
            // different roundoff errors. This error is relative to the largest values, since an
            // element can be much smaller than the terms of its dedispersion sums.
            double ref_max = 0.0;
            for (long i = 0; i < ref.size; i++)
                ref_max = max(ref_max, double(ref.data[i]));

            const double eps = 1.0e-5;
            Array<float> gpu = gpu_variance.at(itree).to_host();
            assert_arrays_equal(ref, gpu, "variance_ref", "variance_gpu", {"beam","dm_wt","t_wt","n","p"}, eps * ref_max, eps);

            for (long i = 0; (i < ref.size) && (ref_max > 0.0); i++)
                max_error = max(max_error, fabs(double(ref.data[i]) - double(gpu.data[i])) / ref_max);
        }
    }
};


// The arguments of one call to GpuDedisperser::launch().
struct LaunchArgs
{
    Array<void> input;
    vector<Array<void>> weights;
    vector<Array<void>> coarse_snr;
    vector<Array<uint>> argmax_token;
    vector<Array<float>> unweighted_dd_variance;   // empty, if the dedisperser was constructed without this output
    long ichunk = 0;
    long ibatch = 0;
    cudaStream_t stream = nullptr;

    void launch(GpuDedisperser &gdd) const
    {
        gdd.launch(input, weights, coarse_snr, argmax_token, ichunk, ibatch, stream, unweighted_dd_variance);
    }
};


// The GPU part of test_one(): a caller of GpuDedisperser::launch(), which makes random (but valid)
// choices wherever the interface gives the caller a choice. For example, the streams, and the
// number of "slots" (copies) of the input, weights and output arrays. Everything is printed, so
// that a failure can be understood.
//
// The batches are processed in groups. First, fill_staging_arrays() puts the input and weights of
// the whole group on the GPU. Then launch_group() queues the following for each batch, all on the
// batch's stream:
//
//   - Copy the batch's input and weights from the "staging" arrays to its slots.
//   - GpuDedisperser::launch(), and optionally a grouper.
//   - Copy the outputs from the batch's slot to a staging array, to be checked later.
//
// This design makes the test sensitive to missing synchronization, for two reasons. First, the host
// doesn't wait for the GPU until the whole group has been queued, so many batches are in progress at
// once. (The size of the group isn't limited by the number of slots.) Second, we queue a slow kernel
// before some of the launches, in order to delay one stream relative to the others. If a wait is
// missing somewhere, then this usually leads to wrong results.

struct LaunchTester
{
    const int cuda_device_id;
    const long S;           // num_active_batches
    const long B;           // beams_per_batch
    const long F;           // number of frequency channels
    const long T;           // time samples per chunk
    const long nbatches;    // batches per chunk
    const long max_group;   // max number of batches in a group
    const long initial_chunk;
    const bool new_weights; // if false, all batches in a group use the same weights
    const bool use_variance;   // GpuDedisperser::Params::unweighted_dd_variance

    shared_ptr<GpuDedisperser> gdd;
    shared_ptr<GpuGrouperBase> grouper;   // may be null
    Array<ulong> grouper_scratch;         // shape (S, grouper->zeroed_scratch_nelts)

    // Launch n is on stream (n % S). These aren't always different streams.
    vector<CudaStreamWrapper> streams;

    // Staging arrays: one element per batch in the group.
    Array<void> input_staging;                  // shape (max_group, B, F, T)
    vector<vector<Array<void>>> wt_staging;     // length max_group (or 1, if new_weights=false)
    FrbSnrMap out_staging;                      // (max_group * B) beams
    vector<vector<Array<float>>> var_staging;   // length max_group. Elements are empty if use_variance=false.

    // The arrays which are passed to launch(). Launch n uses slot (n % num_slots).
    long num_input_slots = 0;
    long num_wt_slots = 0;
    long num_out_slots = 0;
    Array<void> input_slots;                    // shape (num_input_slots, B, F, T), not contiguous
    vector<vector<Array<void>>> wt_slots;       // length num_wt_slots
    FrbSnrMap out_slots;                        // (num_out_slots * B) beams
    vector<vector<Array<float>>> var_slots;     // length num_out_slots. Elements are empty if use_variance=false.

    // Element (n % launch_events.size()) is recorded after the last GPU work that uses launch n's slots.
    vector<CudaEventWrapper> launch_events;

    double slow_kernel_prob = 0.0;
    double slow_kernel_seconds = 0.0;
    Array<uint> slow_kernel_arr;    // needed by ksgpu::launch_busy_wait_kernel(), contents don't matter

    // Waits for the GPU before the members above are destroyed, so it must be the last member.
    GpuSyncGuard sync_guard;

    // If 'grouper' is non-null, then the LaunchTester allocates it, and calls its process_batch()
    // on the output of every launch.
    LaunchTester(const shared_ptr<DedispersionPlan> &plan, const shared_ptr<GpuGrouperBase> &grouper_, long nchunks,
                 long max_group_, long initial_chunk_, bool new_weights_, bool use_variance_, int cuda_device_id_) :
        cuda_device_id(cuda_device_id_),
        S(plan->num_active_batches),
        B(plan->beams_per_batch),
        F(plan->nfreq),
        T(plan->nt_in),
        nbatches(xdiv(plan->beams_per_gpu, plan->beams_per_batch)),
        max_group(max_group_),
        initial_chunk(initial_chunk_),
        new_weights(new_weights_),
        use_variance(use_variance_),
        grouper(grouper_),
        sync_guard(cuda_device_id_)
    {
        _init_streams();

        GpuDedisperser::Params params;
        params.plan = plan;
        params.cuda_device_id = cuda_device_id;
        params.unweighted_dd_variance = use_variance;
        _init_copy_streams(params);
        gdd = GpuDedisperser::create(params);

        // The host allocator is a dummy (cudaHostAlloc() per array), or a real one (mmap +
        // cudaHostRegister(), as in FrbServer), so that the grouper's host event ring, which the GPU
        // writes directly, is tested in both kinds of pinned memory.
        bool real_host_allocator = ksgpu::rand_bool();
        long host_nbytes = gdd->resource_tracker.get_hmem_footprint();
        if (grouper)
            host_nbytes += grouper->resource_tracker.get_hmem_footprint();

        BumpAllocator gpu_allocator(af_gpu | af_zero, -1);   // dummy allocator
        BumpAllocator host_allocator(af_rhost | af_zero, real_host_allocator ? host_nbytes : -1);
        gdd->allocate(gpu_allocator, host_allocator);

        _init_arrays(gpu_allocator);

        if (grouper) {
            grouper->allocate(gpu_allocator, host_allocator);
            grouper->init_ring(out_slots);
            grouper_scratch = Array<ulong> ({S, grouper->zeroed_scratch_nelts}, af_gpu | af_zero);
        }

        // The expected total time in slow kernels is at most 0.3 seconds. (The rest of test_one()
        // takes a few seconds.)
        double nlaunch = nchunks * nbatches;
        slow_kernel_seconds = exp(ksgpu::rand_uniform(log(0.002), log(0.02)));
        slow_kernel_prob = min(0.5, 0.3 / (nlaunch * slow_kernel_seconds));
        slow_kernel_arr = Array<uint> ({32}, af_gpu | af_zero);

        cout << "    // host allocator: " << (real_host_allocator ? "real" : "dummy") << "\n"
             << "    // slots: " << num_input_slots << " input, " << num_wt_slots << " weights, " << num_out_slots << " output\n"
             << "    // input strides = " << input_slots.stride_str() << "\n"
             << "    // slow kernels: probability " << slow_kernel_prob << ", " << (1000. * slow_kernel_seconds) << " ms" << endl;

        // The memsets for af_zero may still be running, and non-blocking streams don't wait for them.
        CUDA_CALL(cudaDeviceSynchronize());
    }

    // Draws 'streams': usually S different streams in rotation, but sometimes there are fewer.
    void _init_streams()
    {
        string mode = ksgpu::rand_element<string> ({ "rotation", "rotation", "one stream", "random" });
        vector<CudaStreamWrapper> candidates(S);
        vector<string> names(S);

        for (long i = 0; i < S; i++) {
            bool non_blocking = ksgpu::rand_bool(0.3);
            unsigned int flags = non_blocking ? cudaStreamNonBlocking : cudaStreamDefault;
            cudaStream_t s = nullptr;
            CUDA_CALL(cudaStreamCreateWithFlags(&s, flags));
            candidates[i].p = shared_ptr<CUstream_st> (s, cudaStreamDestroy);
            names[i] = to_string(i) + (non_blocking ? " (non-blocking)" : "");
        }

        // The default stream must work, but it makes the test less sensitive: all streams wait for
        // it, and it waits for all streams (except non-blocking ones).
        if (ksgpu::rand_bool(0.1)) {
            long i = ksgpu::rand_int(0,S);
            candidates[i] = CudaStreamWrapper();   // empty = default stream
            names[i] = to_string(i) + " (default stream)";
        }

        cout << "    // streams (" << mode << "):";

        for (long i = 0; i < S; i++) {
            long j = (mode == "rotation") ? i : (mode == "one stream") ? 0 : ksgpu::rand_int(0,S);
            streams.push_back(candidates[j]);
            cout << (i ? ", " : " ") << names[j];
        }

        cout << endl;
    }

    // Draws the dedisperser's streams for copies between GPU and host.
    void _init_copy_streams(GpuDedisperser::Params &params)
    {
        // All choices must work, but the test is more sensitive if the copies are on different streams.
        string mode = ksgpu::rand_bool(0.7)
            ? ksgpu::rand_element<string> ({ "created by GpuDedisperser", "CudaStreamPool" })
            : ksgpu::rand_element<string> ({ "one stream", "same as launch 0" });

        if (mode == "CudaStreamPool") {
            auto pool = CudaStreamPool::create(1);
            params.g2h_stream = pool->g2h_stream;
            params.dd_h2g_stream = pool->low_priority_h2g_stream;
            params.et_h2g_stream = pool->high_priority_h2g_stream;
        }
        else if (mode == "one stream")
            params.g2h_stream = params.dd_h2g_stream = params.et_h2g_stream = CudaStreamWrapper::create();
        else if (mode == "same as launch 0")   // if this is the default stream, then GpuDedisperser creates its own streams
            params.g2h_stream = params.dd_h2g_stream = params.et_h2g_stream = streams.at(0);

        cout << "    // copy streams: " << mode << endl;
    }

    // Helper for the constructor: draws the number of slots, and allocates all arrays.
    void _init_arrays(BumpAllocator &gpu_allocator)
    {
        // If the number of slots is a multiple of S, then a slot is always reused on the same stream.
        // Otherwise, launch_group() needs extra waits. These can hide a missing wait in the
        // dedisperser, so half of the time, all numbers are multiples of S.
        bool multiples = ksgpu::rand_bool();
        for (long *p: { &num_input_slots, &num_wt_slots, &num_out_slots })
            *p = multiples ? (S * ksgpu::rand_int(1,4)) : ksgpu::rand_int(1, 2*S+2);

        // Input. Half of the time, the slots have gaps between frequency channels. The gaps (and
        // the initial contents of the slots) are filled with huge numbers, which would give wrong
        // results if the dedisperser read them. Strides must be even, for float16.
        const Dtype dtype = gdd->dtype;
        const long fstride = T + (ksgpu::rand_bool() ? (2 * ksgpu::rand_int(1,T+1)) : 0);
        Array<void> a(dtype, {num_input_slots,B,F,fstride}, af_gpu);
        CUDA_CALL(cudaMemset(a.data, 0x7b, a.nbytes()));

        input_slots = a.slice(3, 0, T);
        input_staging = Array<void> (dtype, {max_group,B,F,T}, af_gpu);
        xassert_le(B * F * T * xdiv(dtype.nbits,8), gdd->input_nbytes);

        // Weights. If new_weights=false, then there is one set of weights, which is filled by
        // fill_staging_arrays(), and used directly (without a copy) by all batches.
        long nbytes0 = gpu_allocator.get_nbytes_allocated();
        for (long i = 0; i < (new_weights ? max_group : 1); i++)
            wt_staging.push_back(gdd->allocate_weights(gpu_allocator));

        long nbytes1 = gpu_allocator.get_nbytes_allocated();
        xassert_eq(nbytes1 - nbytes0, long(wt_staging.size()) * gdd->weights_nbytes);

        if (!new_weights) {
            num_wt_slots = 1;
            wt_slots = wt_staging;
        }
        else {
            for (long i = 0; i < num_wt_slots; i++)
                wt_slots.push_back(gdd->allocate_weights(gpu_allocator));
        }

        // Outputs.
        nbytes0 = gpu_allocator.get_nbytes_allocated();
        out_slots = FrbSnrMap::make_unallocated(*gdd->plan, num_out_slots * B);
        out_slots.allocate(gpu_allocator);

        nbytes1 = gpu_allocator.get_nbytes_allocated();
        xassert_le(nbytes1 - nbytes0, num_out_slots * gdd->snrmap_nbytes);

        out_staging = FrbSnrMap::make_unallocated(*gdd->plan, max_group * B);
        out_staging.allocate(gpu_allocator);

        var_slots = _allocate_variance(num_out_slots, gpu_allocator);
        var_staging = _allocate_variance(max_group, gpu_allocator);

        for (long i = 0; i < max({num_input_slots, num_wt_slots, num_out_slots}); i++)
            launch_events.push_back(CudaEventWrapper::create(ev_block));
    }

    // Helper for _init_arrays(): returns arrays for the output 'unweighted_dd_variance' of 'n' batches.
    vector<vector<Array<float>>> _allocate_variance(long n, BumpAllocator &gpu_allocator) const
    {
        vector<vector<Array<float>>> ret(n);
        long nbytes0 = gpu_allocator.get_nbytes_allocated();

        if (use_variance)
            for (vector<Array<float>> &v: ret)
                for (const DedispersionTree &t: gdd->trees)
                    v.push_back(gpu_allocator.allocate_array<float> ({B, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles}));

        xassert_eq(gpu_allocator.get_nbytes_allocated() - nbytes0, n * gdd->variance_nbytes);
        return ret;
    }

    // Returns the arguments for launch number n (a valid call).
    LaunchArgs get_launch_args(long n) const
    {
        FrbSnrMap out = out_slots.get_batch(n, nbatches, B, initial_chunk);

        LaunchArgs ret;
        ret.input = input_slots.slice(0, n % num_input_slots);
        ret.weights = wt_slots.at(n % num_wt_slots);
        ret.coarse_snr = out.coarse_snr;
        ret.argmax_token = out.argmax_token;
        ret.unweighted_dd_variance = var_slots.at(n % num_out_slots);
        ret.ichunk = n / nbatches;
        ret.ibatch = n % nbatches;
        ret.stream = streams.at(n % S);
        return ret;
    }

    // Copies the inputs and weights for one group of batches to the GPU. The GPU must be idle.
    //   input: shape (ngroup, B, F, T)
    //   weights[itree]: shape (ngroup, B, ...), where ngroup is replaced by 1 if new_weights=false
    void fill_staging_arrays(const Array<float> &input, const vector<Array<float>> &weights)
    {
        Array<void> dst = input_staging.slice(0, 0, input.shape[0]);
        dst.fill(input.convert(dst.dtype));

        for (long itree = 0; itree < gdd->ntrees; itree++)
            for (long i = 0; i < weights.at(itree).shape[0]; i++)
                gdd->fill_weights(wt_staging.at(i), itree, weights.at(itree).slice(0,i));

        CUDA_CALL(cudaDeviceSynchronize());
    }

    // Queues launches n0 <= n < (n0 + ngroup), then waits for the GPU. Must be called after
    // fill_staging_arrays(). The loop is intended to be fast, to stress-test the synchronization.
    void launch_group(long n0, long ngroup)
    {
        xassert_divisible(n0, max_group);   // so that launch n uses element (n % max_group) of the staging arrays
        xassert((ngroup > 0) && (ngroup <= max_group));
        const long bytes_per_elt = xdiv(gdd->dtype.nbits, 8);

        for (long n = n0; n < n0 + ngroup; n++) {
            const LaunchArgs args = get_launch_args(n);
            const cudaStream_t stream = args.stream;

            // Sometimes delay the launch, or the dedisperser's copies.
            if (ksgpu::rand_bool(slow_kernel_prob)) {
                const GpuDedisperser::Params &p = gdd->params;
                cudaStream_t s = ksgpu::rand_element<cudaStream_t> ({ stream, p.g2h_stream, p.dd_h2g_stream, p.et_h2g_stream });
                ksgpu::launch_busy_wait_kernel(slow_kernel_arr, slow_kernel_seconds, s);
            }

            _wait_for_slot(n, num_input_slots);
            Array<void> src = input_staging.slice(0, n % max_group);
            CUDA_CALL(cudaMemcpy2DAsync(args.input.data, args.input.strides[1] * bytes_per_elt,
                                        src.data, T * bytes_per_elt, T * bytes_per_elt, B*F,
                                        cudaMemcpyDeviceToDevice, stream));

            if (new_weights) {
                _wait_for_slot(n, num_wt_slots);
                for (long itree = 0; itree < gdd->ntrees; itree++) {
                    // Copy the whole allocation, including padding.
                    const shared_ptr<CoalescedDdKernel2> &kernel = gdd->cdd2_kernels.at(itree);
                    long nbytes = strided_extent(kernel->expected_wt_shape, kernel->expected_wt_strides) * bytes_per_elt;
                    CUDA_CALL(cudaMemcpyAsync(args.weights.at(itree).data, wt_staging.at(n % max_group).at(itree).data,
                                              nbytes, cudaMemcpyDeviceToDevice, stream));
                }
            }

            _wait_for_slot(n, num_out_slots);
            args.launch(*gdd);

            FrbSnrMap out = out_slots.get_batch(n, nbatches, B, initial_chunk);
            FrbSnrMap saved_out = get_saved_output(n);

            if (grouper)
                grouper->process_batch(out, grouper_scratch.slice(0, n % S), stream);

            for (long itree = 0; itree < gdd->ntrees; itree++) {
                const Array<void> &snr = out.coarse_snr.at(itree);
                const Array<uint> &token = out.argmax_token.at(itree);
                CUDA_CALL(cudaMemcpyAsync(saved_out.coarse_snr.at(itree).data, snr.data, snr.nbytes(), cudaMemcpyDeviceToDevice, stream));
                CUDA_CALL(cudaMemcpyAsync(saved_out.argmax_token.at(itree).data, token.data, token.nbytes(), cudaMemcpyDeviceToDevice, stream));

                if (use_variance) {
                    const Array<float> &var = args.unweighted_dd_variance.at(itree);
                    CUDA_CALL(cudaMemcpyAsync(get_saved_variance(n).at(itree).data, var.data, var.nbytes(), cudaMemcpyDeviceToDevice, stream));
                }
            }

            CUDA_CALL(cudaEventRecord(launch_events.at(n % launch_events.size()), stream));
        }

        CUDA_CALL(cudaDeviceSynchronize());
    }

    // Called by launch_group(), before launch n overwrites one of its slots. If the slot was last
    // used on a different stream, then launch n's stream must wait for that launch. (See "Otherwise,
    // synchronization is the caller's job" in Dedisperser.hpp.)
    void _wait_for_slot(long n, long num_slots)
    {
        long m = n - num_slots;   // the last launch which used the same slot
        cudaStream_t stream = streams.at(n % S);

        if ((m >= 0) && (streams.at(m % S) != stream))
            CUDA_CALL(cudaStreamWaitEvent(stream, launch_events.at(m % launch_events.size()), 0));
    }

    // Returns the outputs of launch n. Valid after launch_group(), until the next group.
    FrbSnrMap get_saved_output(long n) const
    {
        return out_staging.get_batch(n, nbatches, B, initial_chunk);
    }

    // Same for the optional output 'unweighted_dd_variance' (empty if use_variance=false).
    const vector<Array<float>> &get_saved_variance(long n) const
    {
        return var_staging.at(n % max_group);
    }

    // Calls launch() with one random mistake in its arguments, and checks that it throws the right
    // exception. Then checks that the next (correct) call throws too. Must be called after the last
    // group, since the dedisperser can't be used afterwards. 'n' is the next launch number.
    void check_mistake(long n)
    {
        LaunchArgs good = get_launch_args(n);
        LaunchArgs bad = good;
        string expected;                // must be part of the error message
        string details;                 // for printing
        CudaStreamWrapper new_stream;   // declared here, to keep the stream alive

        string mistake = ksgpu::rand_element<string> ({
            "skipped batch", "repeated batch", "wrong stream", "recreated stream",
            "number of arrays", "shape", "strides", "dtype", "host array", "unweighted_dd_variance"
        });

        if ((mistake == "skipped batch") || (mistake == "repeated batch")) {
            long m = (mistake == "skipped batch") ? (n+1) : (n-1);
            bad.ichunk = m / nbatches;
            bad.ibatch = m % nbatches;
            expected = "Each batch must be launched once, in order";
        }
        else if (mistake == "wrong stream") {
            // Another launch's stream if there is one, otherwise a new stream.
            bad.stream = streams.at(ksgpu::rand_int(0,S));
            if (bad.stream == good.stream)
                bad.stream = new_stream = CudaStreamWrapper::create();
            expected = "must be on the same cuda stream as launch";
        }
        else if (mistake == "recreated stream") {
            // Destroy the stream and create a new one, which usually gets the same cudaStream_t.
            for (long i = 0; i < S; i++)
                if (streams[i] == good.stream)
                    streams[i] = CudaStreamWrapper();
            bad.stream = new_stream = CudaStreamWrapper::create();
            details = (bad.stream == good.stream) ? "same cudaStream_t" : "different cudaStream_t";
            expected = "must be on the same cuda stream as launch";
            good.stream = bad.stream;   // since the old stream doesn't exist any more
        }
        else if (mistake == "unweighted_dd_variance") {
            // This argument must be given if the dedisperser was constructed with the option, and not otherwise.
            if (use_variance)
                bad.unweighted_dd_variance.clear();
            else
                bad.unweighted_dd_variance.resize(gdd->ntrees);
            details = use_variance ? "missing" : "unexpected";
            expected = use_variance ? "the argument 'unweighted_dd_variance' is missing" : "got arrays for 'unweighted_dd_variance'";
        }
        else
            _make_array_mistake(bad, mistake, details, expected);

        cout << "    // mistake: " << mistake << (details.size() ? (", " + details) : "") << endl;

        string error1 = _get_launch_error(bad);
        string error2 = _get_launch_error(good);

        if (error1.find(expected) == string::npos) {
            throw runtime_error("GpuDedisperser::test_one(): expected launch() to throw an exception which contains '"
                                + expected + "', got '" + error1 + "'");
        }

        if (error2 != error1) {
            throw runtime_error("GpuDedisperser::test_one(): after launch() threw the exception '" + error1
                                + "', expected the same exception in the next call, got '" + error2 + "'");
        }
    }

    // Helper for check_mistake(): makes a mistake in one of the array arguments.
    void _make_array_mistake(LaunchArgs &args, const string &mistake, string &details, string &expected) const
    {
        vector<string> names = { "weights", "coarse_snr", "argmax_token" };
        if (mistake != "number of arrays")
            names.push_back("input");
        if (mistake == "dtype")
            names = { "input", "weights", "coarse_snr" };   // the other arrays can't have the wrong dtype, in C++
        else if (use_variance)
            names.push_back("unweighted_dd_variance");

        const string name = ksgpu::rand_element(names);

        if (mistake == "number of arrays") {
            bool too_many = ksgpu::rand_bool();
            if ((name == "unweighted_dd_variance") && (gdd->ntrees == 1))
                too_many = true;   // since an empty vector is a different mistake, see check_mistake()

            auto change_length = [&](auto &v) { v.resize(v.size() + (too_many ? 1 : -1), v.at(0)); };

            if (name == "weights")
                change_length(args.weights);
            else if (name == "coarse_snr")
                change_length(args.coarse_snr);
            else if (name == "argmax_token")
                change_length(args.argmax_token);
            else
                change_length(args.unweighted_dd_variance);

            details = name + (too_many ? ", one too many" : ", one missing");
            expected = "'" + name + "' has length";
            return;
        }

        // Replace one array by a new array with the wrong shape, strides, dtype or location.
        const long itree = ksgpu::rand_int(0, gdd->ntrees);
        const Array<void> old = (name == "input") ? args.input
            : (name == "weights") ? args.weights.at(itree)
            : (name == "coarse_snr") ? args.coarse_snr.at(itree)
            : (name == "argmax_token") ? Array<void> (args.argmax_token.at(itree))
            : Array<void> (args.unweighted_dd_variance.at(itree));

        vector<long> shape(old.shape, old.shape + old.ndim);
        vector<long> strides(old.strides, old.strides + old.ndim);
        Dtype dtype = old.dtype;
        int aflags = af_gpu;

        details = (name == "input") ? name : (name + "[" + to_string(itree) + "]");

        if (mistake == "shape") {
            long axis = ksgpu::rand_int(0, old.ndim);
            shape.at(axis)++;
            strides.clear();   // contiguous, see below
            expected = details + " has shape";
            details += ", axis " + to_string(axis);
        }
        else if (mistake == "strides") {
            xassert_gt(old.size, 1);   // otherwise, all strides are valid for the output arrays
            for (long &s: strides)
                s *= 2;
            bool is_output = (name == "coarse_snr") || (name == "argmax_token");
            expected = is_output ? ("the output arrays must be contiguous. For tree " + to_string(itree))
                : (name == "unweighted_dd_variance") ? (details + " must be contiguous")
                : (details + " has strides");
        }
        else if (mistake == "dtype") {
            dtype = (dtype.nbits == 16) ? Dtype::native<float>() : Dtype::native<__half>();
            expected = details + " has dtype";
        }
        else {
            xassert(mistake == "host array");
            aflags = af_rhost;
            expected = details + " is not on the GPU";
        }

        Array<void> arr = strides.size() ? Array<void> (dtype, shape, strides, aflags) : Array<void> (dtype, shape, aflags);

        if (name == "input")
            args.input = arr;
        else if (name == "weights")
            args.weights.at(itree) = arr;
        else if (name == "coarse_snr")
            args.coarse_snr.at(itree) = arr;
        else if (name == "argmax_token")
            args.argmax_token.at(itree) = arr.cast<uint>();
        else
            args.unweighted_dd_variance.at(itree) = arr.cast<float>();
    }

    // Helper for check_mistake(): calls launch(), which must throw an exception, and returns its text.
    string _get_launch_error(const LaunchArgs &args) const
    {
        try {
            args.launch(*gdd);
        } catch (const std::exception &e) {
            return e.what();
        }
        return "(no exception)";
    }
};

}  // anonymous namespace


void GpuDedisperser::test_one(const DedispersionConfig &config, long nchunks, bool host_only, bool use_grouper)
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
    long nseq = nchunks * nbatches;   // total number of calls to launch()
    std::mt19937 &rng = ksgpu::default_rng();

    xassert(nchunks > 0);
    xassert(!(host_only && use_grouper));
    xassert(config.has_grouper() || !use_grouper);

    // The batches are processed in groups, see LaunchTester. Usually, the groups are as large as
    // the memory budget allows, since large groups are more sensitive to race conditions.
    long max_group = (1L << 28) / (beams_per_batch * nfreq * nt_in);
    max_group = max(min(max_group, nseq), nstreams);

    if (ksgpu::rand_bool(0.25)) {
        double t = ksgpu::rand_uniform(log(nstreams), log(max_group+1));
        max_group = max(min(long(exp(t)), max_group), nstreams);
    }

    // If new_weights=true, then each batch has different peak-finding weights. Otherwise, the
    // weights only change between groups.
    bool new_weights = ksgpu::rand_bool();

    // initial_chunk only reaches FrbSnrMap::ichunk_fpga_based, and the grouper's event timestamps.
    long initial_chunk = ksgpu::rand_element({ 0L, ksgpu::rand_int(1,11), ksgpu::rand_int(1,1000000001) });

    cout << "    nchunks = " << nchunks << ";\n"
         << "    host_only = " << host_only << ";\n"
         << "    use_grouper = " << use_grouper << ";\n"
         << "    // S = " << nstreams << ", nbatches = " << nbatches << ", launches = " << nseq << ", launches per group = " << max_group << "\n"
         << "    // new_weights = " << new_weights << ", initial_chunk = " << initial_chunk << endl;

    if (host_only)
         cout << "    !!! Host-only test, GPU code will not be run !!!" << endl;

    // The dedisperser and grouper go on the current device (which 'python -m pirate_frb test -g'
    // selects), not device 0.
    int cuda_device_id = -1;
    CUDA_CALL(cudaGetDevice(&cuda_device_id));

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

        xmd = XEngineMetadata::make_fiducial(config.zone_nfreq, config.zone_nfreq_coarse, config.zone_freq_edges, beam_ids, 1.0);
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

    Array<double> freq_variance({nfreq}, af_uhost | af_zero);  // for the analytic variances below
    for (long ifreq = 0; ifreq < nfreq; ifreq++)
        freq_variance.data[ifreq] = 1.0f;

    // Draw input_freq_descending. The input arrays are random noise, so they are valid in
    // either frequency order, and the rest of the test does not depend on the flag. The assert
    // is needed because the GPU and reference dedispersers share this plan, and would still
    // agree if its constructor ignored the flag.

    DedispersionPlan::Params plan_params;
    plan_params.input_freq_descending = ksgpu::rand_bool();
    cout << "    // input_freq_descending = " << plan_params.input_freq_descending << endl;

    shared_ptr<DedispersionPlan> plan = make_shared<DedispersionPlan> (plan_config, plan_params);
    xassert_eq(plan->tree_gridding_kernel_params.input_freq_descending, plan_params.input_freq_descending);

    // Same source as fill_analytic_weights() uses in production; see the comment there.
    // Per-tree shape (ndm_wt, N, nprofiles).
    std::vector<Array<double>> tree_variance =
        compute_detrender_free_varcoarse(*plan, freq_variance);

    long ntrees = plan->ntrees;

    for (long itree = 0; itree < ntrees; itree++)
        check_fill_host_weights(plan->stage2_pf_params.at(itree), tree_variance.at(itree));

    // Per-tree (primary_tree_index, early_trigger_level, K). Not an assertion -- coverage
    // reporting. K = log2(dm_downsampling) - pf_rank, the peak-finder's extra-DM bit count,
    // is nonzero only in early-trigger trees, and a random config which happens to produce
    // K = 0 everywhere exercises neither the cdd2 kernel's extra-DM path nor the reference
    // peak-finder's m_ext reindexing. That should be visible in the log rather than silent.
    {
        cout << "    // trees (ipri,et_level,K) =";
        for (long itree = 0; itree < ntrees; itree++) {
            const DedispersionTree &t = plan->trees.at(itree);
            long K = integer_log2(t.dm_downsampling) - t.frequency_subbands.pf_rank;
            cout << " (" << t.primary_tree_index << "," << t.early_trigger_level << "," << K << ")";
        }
        cout << endl;
    }

    // Half of the time (if the plan allows it), the dedisperser computes the optional output
    // 'unweighted_dd_variance'.
    bool variance_possible = VarianceChecker::is_possible(*plan);
    bool use_variance = variance_possible && !host_only && ksgpu::rand_bool();
    cout << "    // unweighted_dd_variance: " << (use_variance ? "true" : variance_possible ? "false" : "not possible") << endl;

    if (!variance_possible && !host_only)
        VarianceChecker::test_constructor_error(plan, cuda_device_id);

    // If use_grouper: a GPU grouper runs after every launch, and its event lists (from
    // GpuBowtieGrouper::get_events()) are checked against a second GPU grouper, which runs on the
    // same outputs, one batch at a time, with the low-level call process_batch_raw(). This checks
    // the plumbing: that a grouper can run on the stream of the launch, the grouper's
    // synchronization, its host event ring and event thread, and flush(). It doesn't check the
    // grouping itself, which 'test --gbg' compares with a numpy reference, or to_event_list(),
    // which 'test --snrmap' checks.
    shared_ptr<GpuBowtieGrouper> grouper;
    shared_ptr<GrouperChecker> grouper_checker;

    if (use_grouper) {
        GpuGrouperBase::Params gp;
        gp.plan = plan;
        gp.cuda_device_id = cuda_device_id;
        gp.initial_chunk = initial_chunk;
        gp.xmd = xmd;

        // make_cpp_grouper() builds the config's grouper, which this test draws as a bowtie.
        // 'nevent_slots' is sometimes small, so that the grouper's back-pressure wait is reached.
        // (Not always, since this wait makes the test less sensitive to races in the dedisperser.)
        long nevent_slots = ksgpu::rand_element({ 1L, 2L, nbatches, 0L, 0L, 0L });
        grouper = dynamic_pointer_cast<GpuBowtieGrouper> (make_cpp_grouper(gp, nevent_slots));
        xassert(grouper);
        grouper_checker = make_shared<GrouperChecker> (gp);

        cout << "    // grouper: nevent_slots = " << nevent_slots << " (" << grouper->nevent_slots << " slots), flush_nchunks = " << grouper->flush_nchunks
             << ", max_events_per_beam = " << grouper->max_events_per_beam << endl;
    }

    // The GpuDedisperser, and everything that its caller needs. (Null if host_only=true.)
    shared_ptr<LaunchTester> tester;
    if (!host_only)
        tester = make_shared<LaunchTester> (plan, grouper, nchunks, max_group, initial_chunk, new_weights, use_variance, cuda_device_id);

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
    // emit identical argmax tokens. In host_only mode there is no GpuDedisperser to take
    // them from, and nothing compares tokens across the two, so the default is fine.
    if (!host_only)
        rdd_params.Dcores = tester->gdd->Dcores;
    rdd_params.sophistication = 0;  shared_ptr<ReferenceDedisperserBase> rdd0 = ReferenceDedisperserBase::make(rdd_params);
    rdd_params.sophistication = 1;  shared_ptr<ReferenceDedisperserBase> rdd1 = ReferenceDedisperserBase::make(rdd_params);
    rdd_params.sophistication = 2;  shared_ptr<ReferenceDedisperserBase> rdd2 = ReferenceDedisperserBase::make(rdd_params);

    shared_ptr<VarianceChecker> variance_checker;
    if (use_variance)
        variance_checker = make_shared<VarianceChecker> (rdd1);

    // Input and peak-finding weights for one group of batches, on the host. The weights have one
    // element per tree. Their first axis has length 1 if new_weights=false.
    Array<float> dd_in_cpu({max_group, beams_per_batch, nfreq, nt_in}, af_rhost | af_zero);
    vector<Array<float>> pf_wt_cpu(ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        long W = new_weights ? max_group : 1;
        pf_wt_cpu.at(itree) = Array<float> ({W, beams_per_batch, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles}, af_rhost | af_zero);
    }

    for (long seq_id = 0; seq_id < nseq; seq_id++) {
        long ichunk = seq_id / nbatches;
        long ibatch = seq_id % nbatches;
        long igroup = seq_id % max_group;   // index within group

        if (igroup == 0) {
            // First batch in a group. Simulate the input and the weights for the whole group,
            // and run the GpuDedisperser (and grouper) on the whole group.
            long ngroup = min(max_group, nseq - seq_id);

            // Random values uniform over [-1.0, 1.0].
            xassert(dd_in_cpu.is_fully_contiguous());
            for (long i = 0; i < ngroup * beams_per_batch * nfreq * nt_in; i++)
                dd_in_cpu.data[i] = ksgpu::rand_uniform(-1.0, 1.0, rng);

            for (long itree = 0; itree < ntrees; itree++) {
                for (long i = 0; i < pf_wt_cpu.at(itree).shape[0]; i++) {
                    Array<float> wt = pf_wt_cpu.at(itree).slice(0,i);
                    plan->stage2_pf_params.at(itree).fill_host_weights(wt, tree_variance.at(itree), /*randomize=*/ true);
                }
            }

            if (!host_only) {
                tester->fill_staging_arrays(dd_in_cpu.slice(0,0,ngroup), pf_wt_cpu);
                tester->launch_group(seq_id, ngroup);
            }
        }

        // Run the reference dedispersers on one batch.

        Array<float> dd_in = dd_in_cpu.slice(0, igroup);

        for (const shared_ptr<ReferenceDedisperserBase> &rdd: { rdd0, rdd1, rdd2 }) {
            for (long itree = 0; itree < ntrees; itree++)
                rdd->wt_arrays.at(itree).fill(pf_wt_cpu.at(itree).slice(0, new_weights ? igroup : 0));
            rdd->input_array.fill(dd_in);
            rdd->dedisperse(ichunk, ibatch);
        }

        FrbSnrMap gpu_out;
        if (!host_only)
            gpu_out = tester->get_saved_output(seq_id);

        for (long itree = 0; itree < ntrees; itree++) {
            const DedispersionTree &tree = plan->trees.at(itree);

            // Compare peak-finding 'coarse_snr'.
            assert_arrays_equal(rdd0->coarse_snr.at(itree), rdd1->coarse_snr.at(itree), "coarse_snr_ref0", "coarse_snr_ref1", {"beam","pfdm","pft"});
            assert_arrays_equal(rdd0->coarse_snr.at(itree), rdd2->coarse_snr.at(itree), "coarse_snr_ref0", "coarse_snr_ref2", {"beam","pfdm","pft"});

            // To check 'argmax_token', we need to jump through some hoops.
            shared_ptr<ReferencePeakFindingKernel> pf_kernel = rdd0->pf_kernels.at(itree);

            pf_kernel->eval_tokens(pf_tmp.at(itree), rdd1->argmax_token.at(itree), rdd0->wt_arrays.at(itree));
            assert_arrays_equal(rdd0->coarse_snr.at(itree), pf_tmp.at(itree), "coarse_snr_ref0", "pf_tmp_ref1", {"beam","pfdm","pft"});

            pf_kernel->eval_tokens(pf_tmp.at(itree), rdd2->argmax_token.at(itree), rdd0->wt_arrays.at(itree));
            assert_arrays_equal(rdd0->coarse_snr.at(itree), pf_tmp.at(itree), "coarse_snr_ref0", "pf_tmp_ref2", {"beam","pfdm","pft"});

            if (host_only)
                continue;

            Array<void> gpu_coarse_snr = gpu_out.coarse_snr.at(itree);
            Array<uint> gpu_argmax_token = gpu_out.argmax_token.at(itree).to_host();

            long n = tree.primary_tree_index + tree.tree_rank;

            // The tolerance scales with the reference array's own magnitude, so it
            // must be recomputed per tree. Shared with test_server.py -- see
            // peak_finding_test_tolerance().
            const Array<float> &ref_coarse_snr = rdd0->coarse_snr.at(itree);
            double ref_max = 0.0;
            for (auto ix = ref_coarse_snr.ix_start(); ref_coarse_snr.ix_valid(ix); ref_coarse_snr.ix_next(ix))
                ref_max = std::max(ref_max, std::abs((double) ref_coarse_snr.at(ix)));

            auto [epsabs, epsrel] = peak_finding_test_tolerance(dtype, n, ref_max);
            assert_arrays_equal(rdd0->coarse_snr.at(itree), gpu_coarse_snr, "coarse_snr_ref0", "coarse_snr_gpu", {"beam","pfdm","pft"}, epsabs, epsrel);

            pf_kernel->eval_tokens(pf_tmp.at(itree), gpu_argmax_token, rdd0->wt_arrays.at(itree));
            assert_arrays_equal(rdd0->coarse_snr.at(itree), pf_tmp.at(itree), "coarse_snr_ref0", "pf_tmp_gpu", {"beam","pfdm","pft"}, epsabs, epsrel);
        }

        if (use_variance)
            variance_checker->check(tester->get_saved_variance(seq_id), ibatch);

        if (use_grouper)
            grouper_checker->check_call(*grouper, gpu_out);
    }

    // The end of the grouper's stream. We pass an output slot which still holds real S/N data.
    if (use_grouper)
        grouper_checker->check_end_of_stream(*grouper, tester->out_slots.slice(0, beams_per_batch), nchunks);

    if (use_variance)
        cout << "    unweighted_dd_variance: largest error = " << variance_checker->max_error << endl;

    // Must come last, since it stops the dedisperser.
    if (!host_only)
        tester->check_mistake(nseq);

    cout << endl;
}


// Static member function.
void GpuDedisperser::test_random()
{
    auto config = DedispersionConfig::make_random();

    // Half the time, a bowtie grouper. Its params are drawn once the trees are known (their limits
    // depend on the tree geometry). On half the draws, it gets a threshold that this test's noise
    // input crosses often. A realistic threshold (mostly 7.5 to 10) almost never fires here, so
    // the grouper check in test_one() would compare zero events against zero.
    if (ksgpu::rand_bool()) {
        bool low_threshold = ksgpu::rand_bool();
        DedispersionPlan plan0(config, DedispersionPlan::Params::minimal());
        config.grouper = GpuBowtieGrouper::make_random_config(plan0, low_threshold);
    }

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

    // use_grouper: whenever the config has a grouper (drawn above, half the time).
    bool use_grouper = config.has_grouper();

    GpuDedisperser::test_one(config, nchunks, /*host_only=*/ false, use_grouper);
}


// ------------------------------------------------------------------------------------------------
//
// Timing


// Entry point: any exception from the body stops the GpuDedisperser (see
// notes/stoppable_class.md). In the timing loop, launch() already stops it by
// itself; this wrapper covers the rest (precondition xasserts, allocator
// failures, CUDA_CALL failures).
void GpuDedisperser::time(const CudaStreamPool &stream_pool, BumpAllocator &gpu_allocator, BumpAllocator &cpu_allocator, long niterations)
{
    try {
        _time(stream_pool, gpu_allocator, cpu_allocator, niterations);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuDedisperser::_time(const CudaStreamPool &stream_pool, BumpAllocator &gpu_allocator, BumpAllocator &cpu_allocator, long niterations)
{
    {
        std::unique_lock<std::mutex> ul(mutex);
        _throw_if_stopped("time");
        _throw_if_unallocated("time");

        if (next_seq_id != 0)
            throw runtime_error("GpuDedisperser::time() must be called before the first call to launch()");
    }

    xassert(niterations > 2*nstreams);
    xassert_eq(stream_pool.num_compute_streams, nstreams);

    CudaSetDevice set_device(params.cuda_device_id);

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

    // The "multi_" prefix means "one array per stream". All streams share the same peak-finding weights.
    cout << "GpuDedisperser::time(): allocating arrays" << endl;
    Array<void>   multi_raw_cpu   = cpu_allocator.allocate_array<void>(dt_int4, {S,B,F,T});
    Array<void>   multi_raw_gpu   = gpu_allocator.allocate_array<void>(dt_int4, {S,B,F,T});
    Array<__half> multi_scoff_cpu = cpu_allocator.allocate_array<__half>({S,B,F,T/256,2});
    Array<__half> multi_scoff_gpu = gpu_allocator.allocate_array<__half>({S,B,F,T/256,2});
    Array<void>   multi_dd_in     = gpu_allocator.allocate_array<void>(dtype, {S,B,F,T});

    vector<Array<void>> weights = allocate_weights(gpu_allocator);
    FrbSnrMap multi_snrmap = FrbSnrMap::make_unallocated(*plan, S*B);
    multi_snrmap.allocate(gpu_allocator);

    vector<vector<Array<float>>> multi_variance(S);   // S empty vectors, if params.unweighted_dd_variance=false
    if (params.unweighted_dd_variance)
        for (long s = 0; s < S; s++)
            for (const DedispersionTree &t: trees)
                multi_variance.at(s).push_back(gpu_allocator.allocate_array<float>({ B, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles }));

    // Wait until the GPU has finished zeroing the arrays (if the allocator has af_zero).
    CUDA_CALL(cudaDeviceSynchronize());

    // max_size: raw has 2 lag-0 consumers on this thread (span 1); dq has one
    // consumer at lag S on this thread (span S). All records/waits here are
    // same-thread, so blocking stays false (the default).
    CudaEventRingbuf evrb_raw("raw", 2, 1);  // copy raw data + scales_offsets from cpu->gpu
    CudaEventRingbuf evrb_dq("dq", 1, S);    // dequantization kernel

    // We use a ksgpu::KernelTimer in the timing loop

    KernelTimer kt(niterations, S);

    // Declared last, in order to wait for the GPU before any arrays are freed.
    GpuSyncGuard sync_guard(params.cuda_device_id);

    cout << "GpuDedisperser::time(): running" << endl;
    while (kt.next()) {
        long seq_id = kt.curr_iteration;

        cudaStream_t h2g_stream = stream_pool.high_priority_h2g_stream;
        cudaStream_t compute_stream = stream_pool.compute_streams.at(kt.istream);

        Array<void>   raw_cpu   = multi_raw_cpu.slice(0, kt.istream);
        Array<void>   raw_gpu   = multi_raw_gpu.slice(0, kt.istream);
        Array<__half> scoff_cpu = multi_scoff_cpu.slice(0, kt.istream);
        Array<__half> scoff_gpu = multi_scoff_gpu.slice(0, kt.istream);
        Array<void>   dd_in     = multi_dd_in.slice(0, kt.istream);
        FrbSnrMap     snrmap    = multi_snrmap.slice(kt.istream * B, (kt.istream+1) * B);

        // Copy raw data + scales_offsets cpu->gpu.
        // First, wait on the dequantization consumer.
        evrb_dq.wait(h2g_stream, seq_id - S);
        safe_memcpy_h2g_async(raw_gpu.data,   raw_cpu.data,   raw_nbytes,   h2g_stream);
        safe_memcpy_h2g_async(scoff_gpu.data, scoff_cpu.data, scoff_nbytes, h2g_stream);
        evrb_raw.record(h2g_stream, seq_id);

        // I decided to synchronize the KernelTimer stream at this point.
        // This is done by making the KernelTimer stream a consumer of 'evrb_raw' (a CudaEventRingbuf).
        evrb_raw.wait(kt.stream, seq_id);

        // Run dequantization and dedispersion kernels on the compute stream. We only need to wait
        // for the cpu->gpu copy, since everything else is on the same stream.
        evrb_raw.wait(compute_stream, seq_id);
        dequantization_kernel.launch(dd_in, scoff_gpu, raw_gpu, compute_stream);
        evrb_dq.record(compute_stream, seq_id);
        launch(dd_in, weights, snrmap.coarse_snr, snrmap.argmax_token, seq_id / nbatches, seq_id % nbatches, compute_stream,
               multi_variance.at(kt.istream));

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


}  // namespace pirate

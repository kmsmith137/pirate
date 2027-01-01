#ifndef _PIRATE_DEDISPERSER_HPP
#define _PIRATE_DEDISPERSER_HPP

#include "DedispersionConfig.hpp"
#include "DedispersionBuffer.hpp"
#include "DedispersionTree.hpp"
#include "ResourceTracker.hpp"

#include <mutex>
#include <thread>
#include <vector>
#include <utility>
#include <memory>
#include <iostream>
#include <condition_variable>

#include <ksgpu/Array.hpp>
#include <ksgpu/cuda_utils.hpp>  // CudaStreamWrapper

namespace pirate {
#if 0
}  // editor auto-indent
#endif


struct DedispersionPlan;              // defined in DedispersionPlan.hpp
struct GpuDedispersionKernel;         // defined in DedispersionKernel.hpp
struct GpuLaggedDownsamplingKernel;   // defined in LaggedDownsamplingKernel.hpp
struct CpuRingbufCopyKernel;          // defined in RingbufCopyKernel.hpp
struct GpuRingbufCopyKernel;          // defined in RingbufCopyKernel.hpp
struct ReferenceTreeGriddingKernel;   // defined in TreeGriddingKernel.hpp
struct GpuTreeGriddingKernel;         // defined in TreeGriddingKernel.hpp
struct ReferencePeakFindingKernel;    // defined in PeakFindingKernel.hpp
struct GpuSbDedispersionKernel;       // defined in DedispersionKernel.hpp
struct GpuPfSquare;                   // defined in PeakFindingKernel.hpp
struct GpuPfSquareAverager;           // defined in PeakFindingKernel.hpp
struct CoalescedDdKernel2;            // defined in CoalescedDdKernel2.hpp
struct CudaEventRingbuf;              // defined in CudaEventRingbuf.hpp
struct CudaStreamPool;                // defined in CudaStreamPool.hpp
struct BumpAllocator;                 // defined in BumpAllocator.hpp
struct MegaRingbuf;                   // defined in MegaRingbuf.hpp


// -------------------------------------------------------------------------------------------------
//
// GpuDedisperser (defined in src_lib/GpuDedisperser.cpp)
//
// Dedisperses intensity data, and computes the coarse_snr and argmax_token arrays (see
// FrbSnrMap.hpp), for one beam batch and one time chunk at a time. Used like a GPU kernel: each call
// to launch() queues the work for one batch on the caller's cuda stream, and returns without
// waiting for the GPU.
//
//   - The caller owns the stream, and the input, weights and output arrays.
//
//   - The dedisperser owns everything that persists between batches, or is only needed internally
//     (usually tens of GB, on the GPU and the host). It does all synchronization for this memory,
//     including copies between GPU and host, which run on streams of their own.
//
// A typical caller uses S = num_active_batches streams in rotation, and S copies ("slots") of each
// array that changes from batch to batch:
//
//   for (long n = 0; n < nchunks * nbatches; n++) {
//       long i = n % S;
//       fill_input(input[i], stream[i]);    // queues GPU work on stream[i]
//       dedisperser->launch(input[i], weights, coarse_snr[i], argmax_token[i],
//                           n / nbatches, n % nbatches, stream[i]);
//       use_outputs(coarse_snr[i], argmax_token[i], stream[i]);
//   }
//
// This needs no synchronization, since a slot is always used on the same stream. The same is true
// for one stream and one copy of each array. Otherwise, synchronization is the caller's job:
//
//   - If a slot is reused on a different stream, then the new stream must wait for the old one. This
//     happens if there are S streams, and the number of slots is not a multiple of S.
//
//   - If another stream writes the input or reads the outputs, then two waits are needed: one before
//     the data is used, and one before the slot is overwritten. If this is done by another thread,
//     use a CudaEventRingbuf, since a stream can only wait for an event that was already recorded.
//
//   - Weights which never change can be shared by all batches, as above. Otherwise, they need slots
//     too, since batch n-1 may still be reading its weights when the weights for batch n are written.
//
//   - launch() doesn't hold references to the arrays. The caller must keep them alive until the GPU
//     has finished, also if there is an exception: see GpuSyncGuard in utils.hpp. (The streams can
//     be destroyed after the last launch.)
//
// GpuDedisperser is a thread-backed class (see notes/thread_backed_class.md). The entry points are
// allocate(), launch() and time(): if one of them throws an exception, then the dedisperser is
// stopped, and all later calls to entry points throw the same exception.


struct GpuDedisperser
{
    struct Params
    {
        // The plan must be complete, i.e. built with DedispersionPlan::Params::mega_ringbuf
        // and gpu_kernels both true: the constructor asserts it, since it reads the plan's
        // kernel params.
        std::shared_ptr<DedispersionPlan> plan;

        // CUDA device id. Required (the constructor throws if there is no such device). All methods
        // temporarily switch to this device, so it doesn't need to be the caller's current device.
        int cuda_device_id = -1;

        // The streams for the copies between the ring buffers on the GPU and on the host. If one is
        // empty, then the constructor creates a new stream.
        //
        // All streams on cuda_device_id give correct results, even one stream for everything, but
        // some choices are slow. We recommend either leaving all three empty, or using these streams
        // from a CudaStreamPool (see CudaStreamPool.hpp for an explanation):
        //
        //   g2h_stream = CudaStreamPool::g2h_stream
        //   dd_h2g_stream = CudaStreamPool::low_priority_h2g_stream
        //   et_h2g_stream = CudaStreamPool::high_priority_h2g_stream
        //
        // The caller can use 'et_h2g_stream' for other copies (e.g. uploading raw data), but for
        // good performance, 'dd_h2g_stream' should not be used for anything else.

        ksgpu::CudaStreamWrapper g2h_stream;
        ksgpu::CudaStreamWrapper dd_h2g_stream;   // all h2g copies except early triggers
        ksgpu::CudaStreamWrapper et_h2g_stream;   // early triggers

        // Set to true if other threads may allocate CONCURRENTLY from the
        // host_allocator passed to allocate() (e.g. in run_server, the host
        // BumpAllocator is shared with the frame ring buffer's SlabAllocator).
        // allocate() cross-checks the allocator's bump-pointer advance against
        // the ResourceTracker's predicted hmem footprint; concurrent carves
        // would make the exact check fail spuriously, so when this flag is set
        // the check is weakened to an inequality (see _allocate()). The
        // gpu_allocator needs no analogous flag: no context shares it.
        bool shared_host_allocator = false;

        // If true, then launch() computes an extra output 'unweighted_dd_variance' (see launch()),
        // and the other outputs don't change. This is slow, and needs several GB of GPU memory for
        // large configs: the dedisperser runs a second set of kernels, and writes the full
        // dedispersed array.
        //
        // The dtype must be float32, and each element of the peak-finding weights must cover a
        // multiple of 32 time samples of its tree (i.e. all 'wt_time_downsampling' in the config
        // must be >= 32). Otherwise, the constructor throws.
        bool unweighted_dd_variance = false;
    };


    // Factory function to create GpuDedisperser (preferred over direct construction).
    static std::shared_ptr<GpuDedisperser> create(const Params &params);
    
    // Noncopyable and nonmoveable
    GpuDedisperser(const GpuDedisperser&) = delete;
    GpuDedisperser& operator=(const GpuDedisperser&) = delete;
    GpuDedisperser(GpuDedisperser&&) = delete;
    GpuDedisperser& operator=(GpuDedisperser&&) = delete;

    // Waits for all GPU work on cuda_device_id, before the dedisperser's memory is freed.
    ~GpuDedisperser();
    
    Params params;   // After construction, all three streams are non-empty

    DedispersionConfig config;
    std::shared_ptr<DedispersionPlan> plan;
    std::shared_ptr<MegaRingbuf> mega_ringbuf;
 
    // Some key members of DedispersionPlan, copied into GpuDedisperser for convenience.
    ksgpu::Dtype dtype;                    // same as plan->dtype
    long nfreq = 0;                        // same as plan->freq
    long nt_in = 0;                        // same as plan->nt_in
    long total_beams = 0;                  // same as plan->beams_per_gpu
    long beams_per_batch = 0;              // same as plan->beams_per_batch
    long nstreams = 0;                     // same as plan->num_active_batches
    long nbatches = 0;                     // = (total_beams / beams_per_batch)
    long ntrees = 0;                       // same as plan->ntrees
    std::vector<DedispersionTree> trees;   // same as plan->trees

    // --------------------------  High-level API ---------------------------

    // Allocates the dedisperser's own memory. Both allocators must have af_zero. When allocate()
    // returns, the GPU has finished zeroing the arrays (for this, it waits for all GPU work on
    // cuda_device_id).
    void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator);

    // Dedisperses one beam batch, for one time chunk. Asynchronous: the input and the weights must
    // be ready on 'stream' before the call, and the outputs are ready on 'stream' after the call.
    //
    //   input          shape (beams_per_batch, nfreq, nt_in). The time axis must be contiguous, but
    //                  the other axes can have larger strides, e.g. a view of the first nt_in
    //                  samples of a longer array. (For float16, these strides must be even.)
    //                  Frequency channel 0 is the lowest frequency, or the highest if
    //                  DedispersionPlan::Params::input_freq_descending is set.
    //
    //   weights        peak-finding weights, length ntrees. These arrays have a complicated memory
    //                  layout (GpuPfWeightLayout), see the helper functions below.
    //
    //   coarse_snr     length ntrees. Array shapes are (beams_per_batch, trees[i].ndm_out,
    //                  trees[i].nt_out), contiguous.
    //
    //   argmax_token   same lengths and shapes as 'coarse_snr'.
    //
    //   unweighted_dd_variance   optional output. Must be specified if Params::unweighted_dd_variance
    //                  is set, and not otherwise. Length ntrees. With t = trees[i], the array shapes
    //                  are (beams_per_batch, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles),
    //                  contiguous. There is one element for each peak-finding weight: the mean of x^2
    //                  over all trials that are multiplied by this weight, where x is the trial's value
    //                  before the weight is applied. The mean is over all time samples, although the
    //                  peak-finder skips some of them if the profile is wide.
    //
    // All arrays except 'argmax_token' have the dedisperser's dtype, and all arrays are on the GPU.
    //
    // launch() must be called for (ichunk, ibatch) = (0,0), (0,1), ..., (0,nbatches-1), (1,0), ...,
    // by one thread at a time.
    //
    // The n-th call must use the same stream as call (n - nstreams). The usual choices are one
    // stream for all calls, or 'nstreams' streams in rotation. (The default stream is allowed, but
    // slow: copies between GPU and host can't overlap with kernels on the default stream.)
    //
    // All arguments are checked before any GPU work is queued. launch() may block, but only until
    // the GPU has made progress with previous batches. Calling stop() from another thread unblocks
    // it, except if it's blocked inside a cuda call (e.g. if too much work is queued on a stream).

    void launch(const ksgpu::Array<void> &input,
                const std::vector<ksgpu::Array<void>> &weights,
                const std::vector<ksgpu::Array<void>> &coarse_snr,
                const std::vector<ksgpu::Array<uint>> &argmax_token,
                long ichunk, long ibatch, cudaStream_t stream,
                const std::vector<ksgpu::Array<float>> &unweighted_dd_variance = {});

    // ---------------  Helper functions for peak-finding weights  ---------------
    //
    // These functions don't change the state of the dedisperser. They can be called at any time
    // (e.g. before allocate()), from any thread, and they don't stop the dedisperser if they throw.
    //
    // The fill_*() functions return after the weights have been copied to the GPU. They don't wait
    // for previous launches which use the same weights. The caller must do this before calling them.

    // Returns weight arrays for one beam batch (length ntrees), to be filled by the caller.
    // The allocator must have af_gpu.
    std::vector<ksgpu::Array<void>> allocate_weights(BumpAllocator &gpu_allocator) const;

    // Fills the weights for all trees with NON-random analytic weights, which are the same for all
    // beams. They are derived from compute_detrender_free_varcoarse(*plan, freq_variances), which
    // assumes NO DETRENDER (see varmap.hpp).
    //
    // FOOTGUN: 'freq_variances' (length nfreq, on the host) is ordered from lowest to highest
    // frequency, even if the input array is not (i.e. if DedispersionPlan::Params::input_freq_descending
    // is set).
    void fill_analytic_weights(const std::vector<ksgpu::Array<void>> &weights,
                               const ksgpu::Array<double> &freq_variances) const;

    // Fills the weights for one tree from an array on the host, with shape (beams_per_batch, t.ndm_wt,
    // t.nt_wt, t.frequency_subbands.N, t.nprofiles), where t = trees[itree]. Slow, see GpuPfWeightLayout.
    void fill_weights(const std::vector<ksgpu::Array<void>> &weights, long itree,
                      const ksgpu::Array<float> &host_weights) const;

    // GPU memory needed for the arrays which the caller passes to launch(), in bytes, for one beam
    // batch. They are not included in 'resource_tracker'. Each array is rounded up to a multiple of
    // BumpAllocator::nalign, so N slots fit into N times these numbers.
    long input_nbytes = 0;     // 'input' (contiguous)
    long weights_nbytes = 0;   // 'weights', i.e. allocate_weights()
    long snrmap_nbytes = 0;    // 'coarse_snr' and 'argmax_token', e.g. FrbSnrMap::make_unallocated() and allocate()
    long variance_nbytes = 0;  // 'unweighted_dd_variance' (zero, if Params::unweighted_dd_variance is not set)

    // ----------------------------------------------------------------------

    // Thread-backed class pattern: stop the worker thread and put the object
    // into a "stopped" state. The first caller sets 'error'. If e is null,
    // represents normal termination; if non-null, represents an error.
    // Entry points called after stop() will rethrow the stored exception.
    void stop(std::exception_ptr e = std::exception_ptr()) const;

    // Static member function: runs one randomized test iteration.
    static void test_random();

    // Static member function: do one test run with specified configuration.
    // If use_grouper is true, the config must have a bowtie grouper (DedispersionConfig::grouper),
    // and host_only must be false: the test runs a GpuBowtieGrouper on the dedisperser's outputs,
    // and checks its event lists (GpuGrouperBase::get_events()) against a second one.
    static void test_one(const DedispersionConfig &config, long nchunks,
                         bool host_only=false, bool use_grouper=false);

    // Run timing benchmark (C++ version). Must be called after allocate(), and before the first
    // launch(). Allocates all arrays that it needs: raw data on the GPU and the host, one set of
    // weights, and nstreams inputs and outputs (including 'unweighted_dd_variance', if it is
    // enabled in Params). The stream pool must have nstreams compute streams.
    // For realistic timings, the copy streams in Params should be from the same stream pool.
    //
    // To run from command line: 'python -m pirate_frb time_dedisperser config.yml'.
    // (Note that the --python flag will run the python version of the timing benchmark, 
    //  which is in pirate_frb.utils.time_cupy_dedisperser().)
    void time(const CudaStreamPool &stream_pool, BumpAllocator &gpu_allocator,
              BumpAllocator &cpu_allocator, long niterations);

protected:
    // Constructor is protected - use create() factory function instead.
    GpuDedisperser(const Params &params);

public:

    // --------------------------  Public members  --------------------------

    // allocate() bookkeeping, both protected by 'mutex'. allocate_called is
    // set at the START of allocate() (double-call guard -- correct even for
    // concurrent calls); is_allocated is set at the END, once the buffers
    // exist and the worker thread is spawned.
    bool allocate_called = false;
    bool is_allocated = false;

    // All rates are "per batch". Doesn't include the arrays which are owned by the caller of launch().
    ResourceTracker resource_tracker;
    
    // -----------------------------  Internals  -----------------------------

    std::vector<DedispersionBuffer> stage1_dd_bufs;  // length nstreams
    
    long gpu_ringbuf_nelts = 0;
    long host_ringbuf_nelts = 0;
    ksgpu::Array<void> gpu_ringbuf;
    ksgpu::Array<void> host_ringbuf;

    // Length ntrees. The layout of the peak-finding weights for one beam batch is described by
    // cdd2_kernels[itree]->{pf_weight_layout, expected_wt_shape, expected_wt_strides}.
    std::vector<std::shared_ptr<CoalescedDdKernel2>> cdd2_kernels;

    // Per-tree peak-finder core factors, = cdd2_kernels[i]->Dcore (length ntrees). These are
    // compiled into the cdd2 kernels and cannot be predicted from the plan. Pass them to
    // ReferenceDedisperserBase::Params::Dcores to reproduce this dedisperser's outputs
    // (coarse_snr and argmax_token). Decoding an argmax token does not need them: every token
    // records its own Dcore (see PeakFindingKernel.hpp). Filled by the constructor, so readable
    // before allocate().
    std::vector<long> Dcores;

    std::shared_ptr<GpuTreeGriddingKernel> tree_gridding_kernel;
    std::vector<std::shared_ptr<GpuDedispersionKernel>> stage1_dd_kernels;
    std::shared_ptr<GpuLaggedDownsamplingKernel> lds_kernel;
    std::shared_ptr<GpuRingbufCopyKernel> g2g_copy_kernel;
    std::shared_ptr<CpuRingbufCopyKernel> h2h_copy_kernel;

    // Only used if Params::unweighted_dd_variance is set (otherwise, all of these are empty). For each
    // tree, three kernels run after the cdd2 kernel: the first computes the dedispersed array
    // 'sb_out', from the same input as the cdd2 kernel. The second computes sums of squares, after
    // convolving 'sb_out' with the peak-finding profiles. The third averages over the rows of 'sb_out'
    // which share a peak-finding weight.
    //
    // The two scratch arrays have shape (nstreams, N), where N is large enough for all trees.

    std::vector<std::shared_ptr<GpuSbDedispersionKernel>> sb_kernels;              // length ntrees
    std::vector<std::shared_ptr<GpuPfSquare>> pf_square_kernels;                   // length ntrees
    std::vector<std::shared_ptr<GpuPfSquareAverager>> pf_square_averagers;         // length ntrees
    long sb_scratch_nelts = 0;         // per stream
    long pf_square_scratch_nelts = 0;  // per stream
    ksgpu::Array<float> sb_scratch;
    ksgpu::Array<double> pf_square_scratch;

    // Helpers for individual compute steps. 
    // (These are called once each, so are logically unncecessary, but I like the separation
    // between "compute logic" and "synchronization logic".)

    void _launch_tree_gridding(const ksgpu::Array<void> &input, long ichunk, long ibatch, cudaStream_t stream);
    void _launch_lagged_downsampler(long ichunk, long ibatch, cudaStream_t stream);
    void _launch_dd_stage1(long ichunk, long ibatch, cudaStream_t stream);
    void _launch_et_g2g(long ichunk, long ibatch, cudaStream_t stream);
    void _launch_g2h(long ichunk, long ibatch, cudaStream_t stream);
    void _launch_h2g(long ichunk, long ibatch, cudaStream_t stream);
    void _launch_cdd2(const std::vector<ksgpu::Array<void>> &weights,
                      const std::vector<ksgpu::Array<void>> &coarse_snr,
                      const std::vector<ksgpu::Array<uint>> &argmax_token,
                      long ichunk, long ibatch, cudaStream_t stream);
    void _launch_variance(const std::vector<ksgpu::Array<float>> &unweighted_dd_variance, long ichunk, long ibatch, cudaStream_t stream);

    // These helpers will run from the et_h2h thread, not the main thread.
    void _do_et_h2h(long ichunk, long ibatch);     // CPU kernel, not GPU kernel
    void _launch_et_h2g(long ichunk, long ibatch, cudaStream_t stream);

    // These methods contain the difficult code :)
    void _launch(const ksgpu::Array<void> &input,
                 const std::vector<ksgpu::Array<void>> &weights,
                 const std::vector<ksgpu::Array<void>> &coarse_snr,
                 const std::vector<ksgpu::Array<uint>> &argmax_token,
                 const std::vector<ksgpu::Array<float>> &unweighted_dd_variance,
                 long ichunk, long ibatch, cudaStream_t stream);
    void _worker_main();
    void worker_main();

    // Helper for constructor, called if Params::unweighted_dd_variance is set.
    void _init_variance();

    // Entry-point bodies. The public methods are thin wrappers that stop the
    // GpuDedisperser if the body throws (see notes/stoppable_class.md).
    // (The body of launch() is _launch(), see above.)
    void _allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator);
    void _time(const CudaStreamPool &stream_pool, BumpAllocator &gpu_allocator, BumpAllocator &cpu_allocator, long niterations);

    // Argument checking. These don't look at the dedisperser's state, and 'method_name' is only used
    // in error messages.
    void _check_input(const ksgpu::Array<void> &input, const char *method_name) const;
    void _check_weights(const std::vector<ksgpu::Array<void>> &weights, const char *method_name) const;
    void _check_outputs(const std::vector<ksgpu::Array<void>> &coarse_snr, const std::vector<ksgpu::Array<uint>> &argmax_token, const char *method_name) const;
    void _check_variance(const std::vector<ksgpu::Array<float>> &unweighted_dd_variance, const char *method_name) const;

    // Called by launch(), before any GPU work is queued. Checks that the call is allowed (e.g. not
    // stopped, and in the right order), and sets 'launch_in_progress'.
    void _begin_launch(long ichunk, long ibatch);

    // Called by launch(), before any GPU work is queued. Checks the rule that each launch must use
    // the same stream as launch (seq_id - nstreams).
    void _check_launch_stream(long seq_id, cudaStream_t stream);

    // Thread-backed class pattern: helpers. Both must be called with 'mutex' held.
    void _throw_if_stopped(const char *method_name);
    void _throw_if_unallocated(const char *method_name);

    // The CudaEventRingbufs keep track of lagged dependencies between kernels.
    std::shared_ptr<CudaEventRingbuf> evrb_g2g;
    std::shared_ptr<CudaEventRingbuf> evrb_g2h;
    std::shared_ptr<CudaEventRingbuf> evrb_h2g;
    std::shared_ptr<CudaEventRingbuf> evrb_cdd2;
    std::shared_ptr<CudaEventRingbuf> evrb_et_h2g;

    // These members help keep track of lags between kernels.
    long host_seq_lag = 0;     // has_host_ringbuf ? (mega_ringbuf->min_host_clag * nbatches) : (2*nstreams)
    long et_seq_headroom = 0;  // has_early_triggers ? (mega_ringbuf->min_et_headroom * nbatches) : (2*nstreams)
    long et_seq_lag = 0;       // has_early_triggers ? (mega_ringbuf->min_et_clag * nbatches) : (2*nstreams)

    // Stop-pattern state ('mutable' since stop() is const -- see
    // notes/stoppable_class.md). is_stopped/error are protected by 'mutex'.
    mutable std::mutex mutex;
    mutable bool is_stopped = false;
    mutable std::exception_ptr error;

    // State of launch(), protected by 'mutex'. Calls to launch() are counted by
    // seq_id = (ichunk * nbatches + ibatch).
    long next_seq_id = 0;              // expected in the next call to launch()
    bool launch_in_progress = false;   // true while a thread is in launch()

    // Length nstreams. Element (seq_id % nstreams) is the cudaStreamGetId() of the stream. We don't
    // save the cudaStream_t, since it can be reused by cuda, after the caller destroys the stream.
    // Not protected by 'mutex': only used by the thread which has set 'launch_in_progress'.
    std::vector<unsigned long long> launch_stream_ids;

    // Thread-backed class pattern: worker thread. Spawned at the end of
    // allocate(), with the handle published under 'mutex' (see "Spawning,
    // joining, and teardown" in notes/cpp.md); joined in ~GpuDedisperser.
    // Note: no condition_variable needed to wake up worker thread, since the worker does
    // all of its waiting on condition_variables which are members of CudaEventRingbuf.
    std::thread worker;
};


// -------------------------------------------------------------------------------------------------
//
// ReferenceDedisperser (defined in src_lib/ReferenceDedisperser.cpp)
//
// Sophistication == 0:
//
//   - Uses one-stage dedispersion instead of two stages.
//   - In downsampled trees, compute twice as many DMs as necessary, then drop the bottom half.
//   - Each early trigger is computed in an independent tree, by disregarding some input channels.
//
// Sophistication == 1:
//
//   - Uses same two-stage tree/lag structure as plan.
//   - Lags are applied with a per-tree ReferenceLagbuf, rather than using ring/staging buffers.
//   - Lags are split into segments + residuals, but not further split into chunks.
//
// Sophistication == 2:
//
//   - As close to GPU implementation as possible!
//
struct ReferenceDedisperserBase
{
    struct Params {
        std::shared_ptr<DedispersionPlan> plan;
        int sophistication = -1;        // 0, 1, or 2 (see above)

        // If true, the tree gridding kernel is skipped: 'input_array' has shape
        // (beams_per_batch, pow2(toplevel_tree_rank), nt_in) and is interpreted as an
        // already-gridded toplevel tree-domain array. Used by unit tests that need to
        // inject probes into specific tree-freq channels (see test_decode_argmax).
        bool tree_domain_input = false;

        // Per-tree peak-finder core factors (length ntrees), or empty for the default
        // Dcores[i] = trees[i].time_downsampling, i.e. one profile evaluation per output
        // bin at the coarsest level. To reproduce a GpuDedisperser's outputs (coarse_snr and
        // argmax_token), pass its Dcores: the GPU value is a property of the compiled cdd2
        // kernel and cannot be predicted from the plan.
        std::vector<long> Dcores;
    };

    // Constructor not intended to be called directly -- use make() below, which
    // dispatches on Params::sophistication.
    ReferenceDedisperserBase(const Params &params);

    Params params;   // construction parameters

    // Some key members of DedispersionPlan, copied in for convenience.
    DedispersionConfig config;             // same as params.plan->config
    ksgpu::Dtype dtype;                    // same as params.plan->dtype
    long nfreq = 0;                        // same as params.plan->nfreq
    long nt_in = 0;                        // same as params.plan->nt_in
    long total_beams = 0;                  // same as params.plan->beams_per_gpu
    long beams_per_batch = 0;              // same as params.plan->beams_per_batch
    long num_primary_trees = 0;      // same as params.plan->num_primary_trees
    long nbatches = 0;                     // = (total_beams / beams_per_batch)
    long ntrees = 0;                       // same as params.plan->ntrees
    std::vector<DedispersionTree> trees;   // same as params.plan->trees

    // Resolved Params::Dcores: either the caller's vector, or the default described there.
    std::vector<long> Dcores;              // length ntrees

    std::shared_ptr<ReferenceTreeGriddingKernel> tree_gridding_kernel;

    // Length ntrees, constructed from plan->stage2_pf_params verbatim. NOTE their argmax
    // tokens carry an extra-DM index 'mu' (K = pf_kernels[itree]->K bits, in the token's
    // fourth byte) alongside the tree's own multiplet index m -- which is what makes the
    // tokens identical to a cdd2 kernel's. K can be nonzero in any tree: early
    // triggers raise it, and so does a short config.frequency_subband_counts.
    std::vector<std::shared_ptr<ReferencePeakFindingKernel>> pf_kernels;

    // To process multiple chunks, call the dedisperse() method in a loop.
    // Reminder: a "chunk" is a range of time indices, and a "batch" is a range of beam indices.
    virtual void dedisperse(long ichunk, long ibatch) = 0;

    // Before calling dedisperse(), caller should fill 'input_array'.
    // Shape is (beams_per_batch, nfreq, nt_in), or (beams_per_batch,
    // pow2(toplevel_tree_rank), nt_in) if Params::tree_domain_input is set.
    ksgpu::Array<float> input_array;

    // Befre calling dedisperse(), caller should fill 'wt_arrays' (peak-finding weights).
    // Shape is (beams_per_batch, t.ndm_wt, t.nt_wt, t.frequency_subbands.N, t.nprofiles)
    //   where t = plan->trees.at(itree).
    std::vector<ksgpu::Array<float>> wt_arrays;    // length ntrees

    // After dedisperse() completes, peak-finding output is stored in 'coarse_snr', 'argmax_token'.
    // Shape is (beams_per_batch, t.ndm_out, t.nt_out)
    //   where t = plan->trees.at(itree)
    std::vector<ksgpu::Array<float>> coarse_snr;    // length ntrees
    std::vector<ksgpu::Array<uint>> argmax_token;   // length ntrees

    // After dedisperse() completes, the subband array of tree 'itree' -- the dedispersion
    // output that the peak-finder reads. Shape is
    //
    //   (beams_per_batch, Dpf, t.frequency_subbands.M, t.nt_ds)   with t = trees[itree]
    //
    // where Dpf = (t.ndm_out << K) = 2^(r-R) is the tree's FULL coarse-DM count, with
    // K = pf_kernels[itree]->K. This is the same layout as GpuSbDedispersionKernel's 'sb_out',
    // which is what lets a CPU variance sweep mirror a GPU one line for line. Its row order
    // (coarse dm, multiplet) does not depend on K, unlike the peak-finder's m_ext multiplet
    // index -- which is why a variance calculation should run a ReferencePfSquare over THIS
    // array rather than resolving anything by the peak-finder's convention.
    //
    // A view into internal storage, which the next dedisperse() overwrites. It IS the array
    // handed to pf_kernels[itree] -- the peak-finder reads the extra DM bits in place.
    std::vector<ksgpu::Array<float>> out_sb;      // length ntrees

    // Allocates the subband ('sb_out') buffer for tree 'itree': the array that
    // ReferenceDedispersionKernel writes and the peak-finder reads, and publishes the
    // peak-finder's view of it as out_sb[itree].
    //
    // 'ndm' is the DM count the caller wants at the peak-finder's output granularity --
    // trees[itree].ndm_out, or twice that at sophistication 0, which computes twice as many
    // DMs in a downsampled tree and then drops the bottom half. The returned array has shape
    //
    //   (beams_per_batch, ndm << K, trees[itree].frequency_subbands.M, trees[itree].nt_ds)
    //
    // with K = pf_kernels[itree]->K (the peak-finder's extra-DM bits; at the tree level the
    // same fact reads dm_downsampling = 2^(pf_rank + K)), since the dedispersion kernel emits
    // 2^K DM channels per peak-finder DM channel.
    //
    // Allocating here rather than at each call site is what lets the out_sb[itree] view --
    // the top (trees[itree].ndm_out << K) rows of the returned array -- be published from the
    // one place that knows the shape.
    ksgpu::Array<float> alloc_subband_buffer(long itree, long ndm);

    // Factory function -- constructs ReferenceDedisperser of the sophistication in 'params'.
    static std::shared_ptr<ReferenceDedisperserBase> make(const Params &params);
};


// Tolerance for comparing a peak-finding 'coarse_snr' array against a reference, as the
// (epsabs, epsrel) pair that ksgpu::assert_arrays_equal() expects. Arguments are the
// dedisperser dtype, n = (primary_tree_index + tree_rank) of the tree being compared,
// and ref_max = max |value| over the REFERENCE array.
//
// Two tests make this same comparison and must use the same tolerance:
// GpuDedisperser::test_one() ('pirate_frb test --dd') and the end-to-end server test
// (pirate_frb/tests/test_server.py, which calls this through the pybind11 binding of
// the same name). Keeping the tolerance here is what stops the two from drifting apart.
std::pair<double, double> peak_finding_test_tolerance(ksgpu::Dtype dtype, long n, double ref_max);


}  // namespace pirate

#endif // _PIRATE_DEDISPERSER_HPP

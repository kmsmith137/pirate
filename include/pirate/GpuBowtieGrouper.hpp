#ifndef _PIRATE_GPU_BOWTIE_GROUPER_HPP
#define _PIRATE_GPU_BOWTIE_GROUPER_HPP

#include <vector>
#include <memory>
#include <cuda_runtime.h>   // cudaStream_t
#include <ksgpu/Dtype.hpp>
#include <ksgpu/Array.hpp>

#include "BumpAllocator.hpp"
#include "GpuGrouperBase.hpp"

#include <condition_variable>
#include <exception>
#include <thread>


namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct DedispersionPlan;        // defined in DedispersionPlan.hpp
struct CudaEventRingbuf;        // defined in CudaEventRingbuf.hpp
struct BowtieGrouperGeometry;   // defined in GpuBowtieGrouper.cu (implementation detail)
struct BowtieGpuLayout;         // defined in GpuBowtieGrouper.cu (implementation detail)


// The bowtie grouper reduces the dedisperser's coarse SNR arrays to a short list of "events"
// per beam. Its four params (snr_threshold, dm_reach, waist_bins and max_events_per_beam) are a
// GrouperConfig of type 'bowtie' (GrouperConfig.hpp), by default the plan's
// (DedispersionConfig::grouper), so the grouping is determined by the DedispersionPlan alone.
// For example:
//
//   grouper:
//       type: bowtie
//       snr_threshold: 9.0
//       dm_reach: 16           # R, in DM rows of each tree, 0 <= R <= constants::bowtie_max_dm_reach
//       waist_bins: 2          # W, in time columns of each tree, 0 <= W <= constants::bowtie_max_waist_bins
//       max_events_per_beam: 10    # K, per beam per chunk, 1 <= K <= constants::bowtie_max_events
//
// INPUT. For each beam and each dedispersion tree 'itree' (DedispersionPlan::trees), the
// dedisperser produces one time chunk of two arrays with shape (ndm_out, nt_out): coarse_snr
// (S/N) and argmax_token (a uint32 argmax token, see PeakFindingKernel.hpp). A "cell" is one
// element (itree, idm, it), where 'it' is a GLOBAL column: column j of chunk 'ichunk' has
// it = ichunk * nt_out + j. Columns before chunk 0 count as S/N 0.
//
// CANDIDATES. A cell is a candidate if its S/N is finite and >= snr_threshold (compared in
// float32, after widening float16 exactly). Its argmax token is not looked at: an event's token
// is decoded later (DedispersionPlan::decode_argmax(), which rejects a token that no
// peak-finder wrote).
//
// NEIGHBOURS. Two cells A, B of the same tree are neighbours if the offset B-A = (dy,dt),
// in (DM rows, time columns) of that tree, lies in the "bowtie"
//
//    |dy| <= R   and   min(0,dy) - W <= dt <= max(0,dy) + W,
//
// where R = dm_reach and W = waist_bins. The bowtie is a band of half-width W around the
// diagonal dt = dy (a DM error and an arrival-time error that go together), plus the
// horizontal and vertical arms; it is symmetric under (dy,dt) -> (-dy,-dt).
//
// DM SEAMS. Trees with the same early_trigger_level 'e' form a group, ordered by
// primary_tree_index 'p', and each tree covers the DM range just above the previous one. Where
// trees (p,e) and (p+1,e) both exist, the coarser tree's cells are 'fac' times larger in each
// direction (fac = 1 or 2). A cell A = (i,j) of the finer tree, which has N rows, is assigned
// the coarse-grid cell P(A) = (floor((i-N)/fac), floor(j/fac)), whose row index is negative
// (the coarse grid extended below the seam). A and a coarser-tree cell B are neighbours if
// B - P(A) lies in the bowtie (in coarse cells). Trees in different groups are never
// neighbours.
//
// ORDER. Cells are compared by: higher S/N; then earlier time; then lower DM; then lower e.
// Time and DM are measured at the cell centres, in units of half a native sample (so that they
// are integers): with cell side s = 2^p * time_downsampling, the time is (2*it+1)*s and the DM
// coordinate is 2*y_lo + (2*idm+1)*s, where y_lo is the dispersion delay (in native samples,
// across the group's band) at the bottom of the tree's DM range. Within a group no two cells
// tie, so the order is strict; the last comparison (e) only orders events from different
// groups.
//
// EVENTS. A candidate is an event if it beats every one of its neighbours.
//
// WHEN EVENTS ARE REPORTED. A cell is decided as soon as every neighbour has arrived. Each row
// has a "lag" of L = R+W columns, except the top fac*R rows of a tree with a coarser neighbour,
// where the lag is fac*L. The call for chunk 'ichunk' decides exactly the cells with
// floor((it + lag) / nt_out) == ichunk. So one call's events come from different times in
// different trees and rows, and each event carries its own (itree, idm, it). At the end of the
// stream, the last cells are decided by flush_nchunks more chunks of zeros (which
// GpuGrouperBase::flush() processes). Zero data is never a candidate (its S/N is below the
// threshold, which is > 0), so these calls decide the remaining cells as if the stream
// continued with S/N 0, and report no events of their own.
//
// COARSE SNR MAX. For each beam, each call also reports 'coarse_snr_max': the largest S/N
// among the cells that the call decides, over all trees. Those are the cells that the call's
// events come from, so the value is at least the S/N of each of the call's events. Only
// finite, positive S/N values count (the argmax token is ignored), so the value is >= 0,
// and 0 if no decided cell has a positive S/N. Like the events, it covers the global columns
// [ichunk*nt_out - lag, (ichunk+1)*nt_out - lag) of each row, i.e. it lags the chunk by L
// columns (more near DM seams). The first flush calls report the tail of the real data, and
// later ones report 0.
//
// OUTPUT. For each beam, each call returns the best events it decided (at most K =
// max_events_per_beam, sorted best first), the number decided before truncation, and
// coarse_snr_max. The kernel writes them, for the beams of one batch, in a packed format:
//
//   out_events: shape (beams_per_batch, K, 4), uint32. Each beam's best events, best first;
//     unused slots are all-zero. An event is 4 words:
//       word 0: S/N as float32 bits
//       word 1: argmax token
//       word 2: (itree << 24) | idm
//       word 3: it - ichunk * nt_out[itree], as int32 (the event's column relative to the
//               first column of this call's chunk; usually negative)
//     unpack_events() converts this to BowtieEvents.
//
//   out_nevents: shape (beams_per_batch,), uint32. The number of events decided in this
//     call, before truncation to K.
//
//   out_coarse_snr_max: shape (beams_per_batch,), float32. Each beam's coarse_snr_max (see
//     "COARSE SNR MAX" above).
//
// API. GpuBowtieGrouper implements GpuGrouperBase (GpuGrouperBase.hpp): each process_batch()
// takes one batch (an FrbSnrMap). Its kernels write the packed output straight into
// one slot of a small ring of pinned host memory (no cudaMemcpy). An event thread waits for
// each call's kernels, converts the slot to an FrbEventList (unpack_events(), then
// to_event_list()), and hands it off (GpuGrouperBase::_put_events()): to the sifter client,
// or to get_events(). The low-level call process_batch_raw() instead writes the packed output
// to the caller's arrays, for tests and timing.
//
// Thread-backed class (notes/thread_backed_class.md). Entry points: allocate(),
// process_batch_raw(), and (in GpuGrouperBase) process_batch(), flush() and get_events().
// Stopped-tolerant accessor: get_num_events_dropped(). unpack_events() and to_event_list() are
// pure conversions, which don't check the stopped state.


// The bowtie's params, as GpuBowtieGrouper::validate_config() returns them.
struct BowtieGrouperParams
{
    double snr_threshold = 0;
    long dm_reach = 0;              // R
    long waist_bins = 0;            // W
    long max_events_per_beam = 0;   // K
};


// One event, unpacked on the host.
struct BowtieEvent
{
    long ibeam = 0;      // global beam index
    float snr = 0;
    uint argmax_token = 0;   // argmax token; decode with DedispersionPlan::decode_argmax()
    long itree = 0;
    long idm = 0;        // coarse DM index (row of coarse_snr)
    long it = 0;         // coarse time index, as a global column (see above)
};


struct GpuBowtieGrouper : public GpuGrouperBase
{
    // The grouper params are params.grouper, or the plan's (plan->config.grouper) if that is
    // empty. The plan (params.plan) also supplies the tree geometry (plan->trees), the dtype of
    // coarse_snr (plan->dtype) and the beam layout (beams_per_gpu, beams_per_batch). A "minimal"
    // plan is enough (DedispersionPlan::Params::minimal()).
    //
    // params.xmd may be empty if only the low-level call (process_batch_raw()) is used. The
    // pipeline calls (process_batch() and flush()) need it, to convert events to physical units.
    //
    // 'nevent_slots' is the number of slots in the host event ring (one slot per process_batch()
    // call, including those made by flush()). The default, 0, means 4 * nbatches (four chunks'
    // worth).
    //
    // Throws unless the grouper params pass validate_config() with the plan.
    static std::shared_ptr<GpuBowtieGrouper> create(const GpuGrouperBase::Params &params, long nevent_slots = 0);

    // Checks a GrouperConfig of type 'bowtie', and returns its params. Always: the type, the
    // keys (exactly dm_reach, waist_bins and max_events_per_beam, besides snr_threshold), and
    // their ranges (see the example at the top of this file). If 'plan' is non-null, also the
    // limits that depend on it: dm_reach <= max_dm_reach(*plan); dtype float16 or float32;
    // beams_per_batch <= constants::cuda_max_y_blocks; ntrees <= constants::bowtie_max_trees;
    // and room in the GPU's sort key for the plan's time and DM ranges (which only fails for
    // configs far larger than CHORD). Called by GrouperConfig::validate() and by the
    // constructors of both grouper classes. Throws on any failure.
    static BowtieGrouperParams validate_config(const GrouperConfig &grouper_config, const DedispersionPlan *plan = nullptr);

    // The largest dm_reach that the plan's DM seams allow: constants::bowtie_max_dm_reach, or less
    // if the trees on either side of a seam are small. At a seam between trees (p,e) and (p+1,e),
    // the finer tree needs at least fac*dm_reach rows and the coarser tree at least dm_reach, where
    // fac = 1 or 2 is the ratio of their cell sizes (see "DM SEAMS" above).
    static long max_dm_reach(const DedispersionPlan &plan);

    // For tests: a random GrouperConfig of type 'bowtie', valid for 'plan'. If 'low_threshold'
    // is true, snr_threshold is drawn from a low range, which a dedisperser's output crosses
    // often when its input is noise, as in GpuDedisperser::test_random(). Otherwise it is drawn
    // from a realistic range (mostly 7.5 to 10), which noise input rarely crosses.
    static GrouperConfig make_random_config(const DedispersionPlan &plan, bool low_threshold = false);

    // Calls stop(), then joins the event thread. As for any grouper, the GPU work queued by
    // process_batch() must have finished first: its kernels write this object's GPU and host
    // memory.
    ~GpuBowtieGrouper() override;

    // Entry point. Allocates the history ring (one per beam, holding the recent columns that the
    // next calls will need) and some small static tables from gpu_allocator (flags af_gpu |
    // af_zero), and the host event ring from host_allocator (flags af_rhost), then starts the
    // event thread. The host allocator may be shared with other threads.
    void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) override;

    // Not declared here: process_batch() is inherited from GpuGrouperBase, and implemented by
    // _process_batch() (protected, below). For this grouper, it processes one chunk of one
    // batch of beams, and produces its events (see "OUTPUT" above), which the event thread
    // converts and hands off (GpuGrouperBase::_put_events()). The batch's per-tree arrays have
    // shape (beams_per_batch, ndm_out, nt_out), with coarse_snr in dtype plan->dtype. Each
    // beam's (ndm_out, nt_out) block must be contiguous; the stride between beams may be
    // anything. 'zeroed_scratch' has shape (zeroed_scratch_nelts,). The stream must belong to
    // cuda_device_id. Requires Params::xmd.
    //
    // Blocks only if the event thread is 'nevent_slots' calls behind (back-pressure).
    //
    // Lifetimes. The batch must stay valid until the work queued on 'stream' has finished
    // (process_batch() queues two kernels, and the second one reads the batch too).
    //
    // The NULL stream is allowed, but is not the default.

    // Entry point. Low-level call: processes one batch like process_batch(), but writes its
    // outputs to the caller's arrays: out_events (bpb, K, 4), out_nevents (bpb) and
    // out_coarse_snr_max (bpb), on the GPU or in pinned host memory (af_rhost), contiguous, with
    // out_events 16-byte aligned (see "OUTPUT" above). Same call-order rules as process_batch(),
    // but the CALLER orders a batch's consecutive chunks on the GPU (same stream, or an event),
    // and reads the outputs once the stream has finished. There is no end of stream: a caller
    // who wants every event processes flush_nchunks chunks of zeros itself. Can't be mixed with
    // process_batch() and flush() on one object (throws). Used by test_random() and
    // time_selected().
    void process_batch_raw(const FrbSnrMap &batch, const ksgpu::Array<ulong> &zeroed_scratch,
                           const ksgpu::Array<uint> &out_events, const ksgpu::Array<uint> &out_nevents,
                           const ksgpu::Array<float> &out_coarse_snr_max, cudaStream_t stream);

    // Unpacks one call's 'out_events' (shape (bpb, K, 4), on the host). Returns at most
    // max_events_per_beam events per beam, beam by beam, best first.
    std::vector<BowtieEvent> unpack_events(const ksgpu::Array<uint> &out_events, long ichunk, long ibatch) const;

    // Converts one call's unpacked events to an FrbEventList (FrbEventList::
    // from_dedisperser_output()), with coverage: chunk ichunk + initial_chunk, the beams of batch
    // ibatch, and the call's 'coarse_snr_max' (a host array of shape (beams_per_batch,), copied
    // to the list's float64 array). Order is preserved: beam by beam, best first. Requires
    // Params::xmd.
    FrbEventList to_event_list(const std::vector<BowtieEvent> &events, const ksgpu::Array<float> &coarse_snr_max,
                               long ichunk, long ibatch) const;

    // Stopped-tolerant accessor: the number of events lost to the max_events_per_beam cap so
    // far, in the calls that the event thread has converted.
    long get_num_events_dropped() const;

    // For tests: checks the depths of the history ring, which BowtieGpuLayout gets by enumerating
    // reads, against a closed form. Throws if they differ. Returns false if the closed form doesn't
    // apply (some tree has too few rows).
    bool check_ring_depths() const;

    // Static member function: runs one randomized test iteration.
    static void test_random();

    // Static member function: timing for a CHORD-like config.
    static void time_selected();

    // ------------------------  Members  ------------------------

    // Members inherited from GpuGrouperBase: plan, grouper_config, cuda_device_id, initial_chunk,
    // xmd, sifter_client, total_beams, beams_per_batch, nbatches, ntrees, flush_nchunks,
    // zeroed_scratch_nelts, and resource_tracker (rates "per call to process_batch()").

    long max_events_per_beam = 0;   // K, from grouper_config
    double snr_threshold = 0;       // from grouper_config
    ksgpu::Dtype dtype;             // = plan->dtype (float16 or float32)
    long nevent_slots = 0;          // slots in the host event ring

    std::shared_ptr<BowtieGrouperGeometry> geometry;   // tree geometry, seams and lags
    std::shared_ptr<BowtieGpuLayout> layout;           // ring layout, tiles and sort key

    // History ring: shape (total_beams, ring_nelts_per_beam). See BowtieGpuLayout.
    long ring_nelts_per_beam = 0;

    // The arrays below are set by allocate(), before the event thread starts, and immutable
    // afterwards.
    ksgpu::Array<void> ring_coarse_snr;     // history ring, dtype
    ksgpu::Array<uint> ring_argmax_token;   // history ring
    ksgpu::Array<int> gpu_tables;           // static tables used by the kernels

    // Host event ring, in pinned host memory: slot (seq_id % nevent_slots) holds the outputs of
    // process_batch() call seq_id, until the event thread has converted them.
    ksgpu::Array<uint> host_events;            // shape (nevent_slots, beams_per_batch, K, 4)
    ksgpu::Array<uint> host_nevents;           // shape (nevent_slots, beams_per_batch)
    ksgpu::Array<float> host_coarse_snr_max;   // shape (nevent_slots, beams_per_batch)

protected:
    GpuBowtieGrouper(const GpuGrouperBase::Params &params, long nevent_slots);

    // Which calls the object takes: process_batch_raw(), or process_batch() and flush().
    enum class Mode { unset, raw, pipeline };

    // Protected by the base class 'mutex'.
    bool allocate_called = false;   // allocate() called-once guard, set at entry
    bool is_allocated = false;      // set at the end of allocate(), with the event thread
    Mode mode = Mode::unset;        // set by the first process_batch() or process_batch_raw()
    long nconsumed = 0;             // calls converted by the event thread
    long nrecorded = 0;             // calls 0 .. nrecorded-1 have recorded their evrb event
    long nseq_end = -1;             // set by _end_of_stream(): the total number of calls
    long num_events_dropped = 0;    // see get_num_events_dropped()

    // slot_cv -- waiters: _process_batch() (predicate: seq_id - nconsumed < nevent_slots, or
    //   stopped). Signaled on: each update of nconsumed by the event thread, and _on_stop().
    //
    // record_cv -- waiter: the event thread (predicate: seq_id < nrecorded, or seq_id ==
    //   nseq_end, or stopped). Signaled on: _process_batch() after each record (notify_one: the
    //   event thread is the only waiter), _end_of_stream(), and _on_stop() (notify_all).
    mutable std::condition_variable slot_cv;
    mutable std::condition_variable record_cv;

    // Ordering of process_batch() calls on the GPU, created by the constructor. Producer: each
    // call (record(seq_id)). Consumers: (1) the call for the same batch in the next chunk, whose
    // stream waits for it, so that chunks reach the history ring in order; (2) the event thread,
    // which waits for each call's kernels before reading its host slot.
    std::shared_ptr<CudaEventRingbuf> evrb;

    // The event thread, spawned by allocate() (with the handle published under 'mutex'), and
    // joined by the destructor. It waits for each call's record() on record_cv, which stop()
    // wakes. The only wait that stop() can't interrupt is the cudaEventSynchronize() in
    // CudaEventRingbuf::synchronize() (the accepted trade-off documented in
    // CudaEventRingbuf.hpp), which returns when the GPU finishes that call's kernels, which
    // depend only on work already queued.
    std::thread worker;

    // Called by GpuGrouperBase::process_batch() (see the comment in the public section above).
    void _process_batch(const FrbSnrMap &batch, long seq_id,
                        const ksgpu::Array<ulong> &zeroed_scratch, cudaStream_t stream) override;

    // Called by GpuGrouperBase::flush() after its last call. Sets nseq_end, so that the event
    // thread ends the stream after converting every call.
    void _end_of_stream() override;

    // Entry-point body. The public method stops the object if the body throws.
    void _allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator);

    // Helper for _process_batch() and process_batch_raw(): under 'mutex', checks the stopped
    // state, that allocate() has been called, and the mode (setting it on the first call).
    void _start_call(Mode m, const char *method_name);

    // Queues the kernels of one call. The caller has checked the inputs' shapes
    // (GpuGrouperBase::_check_batch()) and the call order (GpuGrouperBase::_advance_seq_id()).
    void _launch_kernels(const std::vector<ksgpu::Array<void>> &coarse_snr, const std::vector<ksgpu::Array<uint>> &argmax_token,
                         const ksgpu::Array<ulong> &zeroed_scratch, const ksgpu::Array<uint> &out_events,
                         const ksgpu::Array<uint> &out_nevents, const ksgpu::Array<float> &out_coarse_snr_max,
                         long ichunk, long ibatch, cudaStream_t stream);

    void worker_main();
    void _worker_main();

    void _on_stop(std::exception_ptr e) const override;
};


// CPU reference for GpuBowtieGrouper, written for readability rather than speed. It is
// float32 only: inputs from a float16 dedisperser must be converted by the caller (the
// conversion is exact). Persistent state is allocated in the constructor.
struct ReferenceBowtieGrouper
{
    // As for GpuBowtieGrouper: the grouper params are 'grouper_config', or the plan's if that is
    // empty.
    ReferenceBowtieGrouper(const std::shared_ptr<DedispersionPlan> &plan, const GrouperConfig &grouper_config = GrouperConfig());

    // Inputs (host, length ntrees): coarse_snr[itree], argmax_token[itree] with shape
    // (beams_per_batch, ndm_out, nt_out). Returns EVERY event decided in this call (not
    // truncated to max_events_per_beam), sorted by beam and then best first, and writes each
    // beam's coarse_snr_max (see "COARSE SNR MAX" in the GpuBowtieGrouper comment) to
    // 'out_coarse_snr_max', a host array of shape (beams_per_batch,). Calls must come in the
    // order (ichunk, ibatch) = (0,0), (0,1), ..., (1,0), ... (throws otherwise). To end the
    // stream, the caller processes flush_nchunks more chunks of zeros, as
    // GpuGrouperBase::flush() does.
    std::vector<BowtieEvent> process_batch(const std::vector<ksgpu::Array<float>> &coarse_snr,
                                           const std::vector<ksgpu::Array<uint>> &argmax_token,
                                           long ichunk, long ibatch,
                                           const ksgpu::Array<float> &out_coarse_snr_max);

    // ------------------------  Members  ------------------------

    std::shared_ptr<DedispersionPlan> plan;
    long max_events_per_beam = 0;   // K, from the grouper params
    double snr_threshold = 0;       // from the grouper params
    long flush_nchunks = 0;         // same as GpuGrouperBase::flush_nchunks
    long ntrees = 0;
    long total_beams = 0;
    long beams_per_batch = 0;
    long nbatches = 0;
    std::shared_ptr<BowtieGrouperGeometry> geometry;

    // History: for each tree, the last 'nhist[itree]' chunks of coarse_snr and argmax_token,
    // with shape (total_beams, ndm_out, nhist[itree] * nt_out), oldest column first.
    std::vector<long> nhist;
    std::vector<ksgpu::Array<float>> hist_coarse_snr;
    std::vector<ksgpu::Array<uint>> hist_argmax_token;

    long next_seq_id = 0;   // (ichunk * nbatches + ibatch) of the next process_batch() call

    // Helper for process_batch(): shifts the batch's history by one chunk, appending 'coarse_snr'
    // and 'argmax_token'.
    void _shift_history(const std::vector<ksgpu::Array<float>> &coarse_snr,
                        const std::vector<ksgpu::Array<uint>> &argmax_token,
                        long ibatch);

    // Helper for process_batch(): returns the events decided in call (ichunk, ibatch), and
    // writes each beam's coarse_snr_max.
    std::vector<BowtieEvent> _decide(long ichunk, long ibatch, const ksgpu::Array<float> &out_coarse_snr_max) const;
};


}  // namespace pirate

#endif // _PIRATE_GPU_BOWTIE_GROUPER_HPP

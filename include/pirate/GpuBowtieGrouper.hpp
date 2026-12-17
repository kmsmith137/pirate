#ifndef _PIRATE_GPU_BOWTIE_GROUPER_HPP
#define _PIRATE_GPU_BOWTIE_GROUPER_HPP

#include <vector>
#include <memory>
#include <cuda_runtime.h>   // cudaStream_t
#include <ksgpu/Dtype.hpp>
#include <ksgpu/Array.hpp>

#include "BumpAllocator.hpp"
#include "GpuGrouperBase.hpp"


namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct DedispersionPlan;        // defined in DedispersionPlan.hpp
struct BowtieGrouperGeometry;   // defined in GpuBowtieGrouper.cu (implementation detail)
struct BowtieGpuLayout;         // defined in GpuBowtieGrouper.cu (implementation detail)


// The bowtie grouper reduces the dedisperser's S/N maps to a short list of "events" per beam.
// Its four params are DedispersionConfig::grouper_* (snr_threshold, dm_reach, waist_bins and
// max_events_per_beam), so a grouper is constructed from a DedispersionPlan alone.
//
// INPUT. For each beam and each dedispersion tree 'itree' (DedispersionPlan::trees), the
// dedisperser produces one time chunk of two arrays with shape (ndm_out, nt_out): out_max
// (S/N) and out_argmax (a uint32 token, see PeakFindingKernel.hpp). A "cell" is one element
// (itree, idm, it), where 'it' is a GLOBAL column: column j of chunk 'ichunk' has
// it = ichunk * nt_out + j. Columns before chunk 0 count as S/N 0.
//
// CANDIDATES. A cell is a candidate if its S/N is finite and >= snr_threshold (compared in
// float32, after widening float16 exactly), and its token's Dcore field is nonzero (Dcore 0
// marks an out_argmax element that no peak-finder wrote).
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
// Time and DM are measured in native samples at the cell centres: with cell side
// s = 2^p * time_downsampling, the time is (2*it+1)*s and the DM coordinate is
// 2*y_lo + (2*idm+1)*s, where y_lo is the dispersion delay (in samples, across the group's
// band) at the bottom of the tree's DM range. Within a group no two cells tie, so the order is
// strict; the last comparison (e) only orders events from different groups.
//
// EVENTS. A candidate is an event if it beats every one of its neighbours.
//
// WHEN EVENTS ARE REPORTED. A cell is decided as soon as every neighbour has arrived. Each row
// has a "lag" of L = R+W columns, except the top fac*R rows of a tree with a coarser neighbour,
// where the lag is fac*L. The call for chunk 'ichunk' decides exactly the cells with
// floor((it + lag) / nt_out) == ichunk. So one call's events come from different times in
// different trees and rows, and each event carries its own (itree, idm, it). At the end of the
// stream, flush() decides the remaining cells (treating all later columns as S/N 0).
//
// OUTPUT. For each beam, each call returns the best events it decided (at most
// max_events_per_beam, sorted best first), plus the number decided before truncation.
//
// API. GpuBowtieGrouper implements GpuGrouperBase (GpuGrouperBase.hpp): each launch() takes
// one batch of GpuDedisperser::Outputs, and writes its events to the caller's Workspace.


// One event, unpacked on the host.
struct BowtieEvent
{
    long ibeam = 0;      // global beam index
    float snr = 0;
    uint token = 0;      // out_argmax token; decode with DedispersionPlan::decode_argmax()
    long itree = 0;
    long idm = 0;        // coarse DM index (row of out_max)
    long it = 0;         // coarse time index, as a global column (see above)
};


// Call-order bookkeeping, shared by GpuBowtieGrouper and ReferenceBowtieGrouper. Calls must
// come in the order (ichunk, ibatch) = (0,0), (0,1), ..., (1,0), ..., and flush() calls continue
// the same sequence after the last launch(). Throws on any other order, and after the last
// flush() call.
struct BowtieCallOrder
{
    long nbatches = 0;
    long nflush = 0;              // number of flush() chunks
    long expected_ichunk = 0;
    long expected_ibatch = 0;
    long nchunks = -1;            // set by the first flush() call: the number of chunks of data
    bool finished = false;        // true after the last flush() call

    void check(long ichunk, long ibatch, bool is_flush) const;   // throws if the call is out of order
    void advance(bool is_flush);                                 // call after a successful call
};


struct GpuBowtieGrouper : public GpuGrouperBase
{
    // The plan supplies the grouper params (plan->config.grouper_*), the tree geometry
    // (plan->trees), the dtype of out_max (plan->dtype) and the beam layout (beams_per_gpu,
    // beams_per_batch). A "minimal" plan is enough (DedispersionPlan::Params::minimal()).
    //
    // Throws if the config has no grouper (DedispersionConfig::has_grouper()). The grouper
    // params are checked by DedispersionConfig::validate(), except for one limit of the GPU
    // implementation, checked here: the GPU's sort key must have room for the config's time
    // and DM ranges. (This only fails for configs far larger than CHORD.)
    GpuBowtieGrouper(const std::shared_ptr<DedispersionPlan> &plan);

    // Allocates the history ring (one per beam, holding the recent columns that the next calls
    // will need) and some small static tables. The allocator must have flags af_gpu | af_zero.
    void allocate(BumpAllocator &gpu_allocator) override;

    // Allocates one Workspace (see GpuGrouperWorkspace in GpuGrouperBase.hpp):
    //
    //   scratch: shape (scratch_nelts,), sized for one batch.
    //
    //   out_events: shape (beams_per_batch, max_events_per_beam, 4), uint32. Each beam's best
    //     events, best first; unused slots are all-zero. An event is 4 words:
    //       word 0: S/N as float32 bits
    //       word 1: out_argmax token
    //       word 2: (itree << 24) | idm
    //       word 3: it - ichunk * nt_out[itree], as int32 (the event's column relative to the
    //               first column of this call's chunk; usually negative)
    //     unpack_events() converts this to BowtieEvents.
    //
    //   out_nevents: shape (beams_per_batch,), uint32. The number of events decided in this
    //     call, before truncation to max_events_per_beam.
    long scratch_nelts = 0;
    Workspace allocate_workspace(BumpAllocator &gpu_allocator) const override;

    // Processes one chunk of one batch of beams (see GpuGrouperBase::launch()). The batch's
    // per-tree arrays have shape (beams_per_batch, ndm_out, nt_out), with out_max in dtype
    // plan->dtype. Each beam's (ndm_out, nt_out) block must be contiguous; the stride between
    // beams may be anything.
    //
    // Lifetimes. The batch must stay valid until the work queued on 'stream' has finished
    // (launch() queues two kernels, and the second one reads the batch too).
    //
    // The NULL stream is allowed, but is not the default.
    void launch(const GpuDedisperser::Outputs &batch, Workspace &ws, cudaStream_t stream) override;

    // End of stream (see GpuGrouperBase::flush()). After the last flush() call, launch() and
    // flush() throw.
    void flush(Workspace &ws, long ichunk, long ibatch, cudaStream_t stream) override;

    // Low-level calls. Process one batch (or one flush() call), writing its events to the
    // caller's arrays: out_events (bpb, K, 4) and out_nevents (bpb), on the GPU or in pinned host
    // memory (af_rhost), contiguous, 16-byte aligned. Same call-order rules as launch(), and the
    // CALLER orders a batch's consecutive chunks on the GPU (same stream, or an event), and reads
    // the outputs once the stream has finished.
    void launch_raw(const GpuDedisperser::Outputs &batch, const ksgpu::Array<ulong> &scratch,
                    const ksgpu::Array<uint> &out_events, const ksgpu::Array<uint> &out_nevents,
                    cudaStream_t stream);
    void flush_raw(long ichunk, long ibatch, const ksgpu::Array<ulong> &scratch,
                   const ksgpu::Array<uint> &out_events, const ksgpu::Array<uint> &out_nevents,
                   cudaStream_t stream);

    // Unpacks one call's 'out_events', after the caller has copied it to the host. Returns at
    // most max_events_per_beam events per beam, beam by beam, best first.
    std::vector<BowtieEvent> unpack_events(const ksgpu::Array<uint> &out_events, long ichunk, long ibatch) const;

    // Checks one call's GPU output (after unpack_events()) against ReferenceBowtieGrouper's events
    // for the same call: for each beam, the GPU's events must be the first K of the reference's
    // events, and its count must be the reference's count. Throws on any difference. Used by
    // test_random() and GpuDedisperser::test_one().
    static void _compare_events(const std::vector<BowtieEvent> &gpu_events, const ksgpu::Array<uint> &gpu_nevents,
                                const std::vector<BowtieEvent> &ref_events, long ichunk, long ibatch, long bpb, long K);

    // Static member function: runs one randomized test iteration.
    static void test_random();

    // Static member function: timing for a CHORD-like config.
    static void time_selected();

    // ------------------------  Members  ------------------------

    // Members inherited from GpuGrouperBase: plan, total_beams, beams_per_batch, nbatches, ntrees,
    // max_events_per_beam (= plan->config.grouper_max_events_per_beam), nflush, and the two
    // resource trackers (all rates "per call to launch()").

    double snr_threshold = 0;       // = plan->config.grouper_snr_threshold
    ksgpu::Dtype dtype;             // = plan->dtype (float16 or float32)

    std::shared_ptr<BowtieGrouperGeometry> geometry;   // tree geometry, seams and lags
    std::shared_ptr<BowtieGpuLayout> layout;           // ring layout, tiles and sort key

    // History ring: shape (total_beams, ring_nelts_per_beam). See BowtieGpuLayout.
    long ring_nelts_per_beam = 0;
    ksgpu::Array<void> ring_max;     // dtype
    ksgpu::Array<uint> ring_argmax;

    ksgpu::Array<int> gpu_tables;    // static tables used by the kernels
    bool is_allocated = false;

    BowtieCallOrder call_order;

    // Queues the kernels of one call. The input vectors are empty in a flush call. The caller
    // checks and advances call_order.
    void _launch_kernels(const std::vector<ksgpu::Array<void>> &out_max, const std::vector<ksgpu::Array<uint>> &out_argmax,
                         const ksgpu::Array<ulong> &scratch, const ksgpu::Array<uint> &out_events,
                         const ksgpu::Array<uint> &out_nevents, long ichunk, long ibatch, cudaStream_t stream, bool is_flush);
};


// CPU reference for GpuBowtieGrouper, written for readability rather than speed. It is
// float32 only: inputs from a float16 dedisperser must be converted by the caller (the
// conversion is exact). Persistent state is allocated in the constructor.
struct ReferenceBowtieGrouper
{
    // Same as the GpuBowtieGrouper constructor.
    ReferenceBowtieGrouper(const std::shared_ptr<DedispersionPlan> &plan);

    // Inputs (host, length ntrees): out_max[itree], out_argmax[itree] with shape
    // (beams_per_batch, ndm_out, nt_out). Returns EVERY event decided in this call (not
    // truncated to max_events_per_beam), sorted by beam and then best first. Same call-order
    // rules as GpuBowtieGrouper::launch().
    std::vector<BowtieEvent> apply(const std::vector<ksgpu::Array<float>> &out_max,
                                   const std::vector<ksgpu::Array<uint>> &out_argmax,
                                   long ichunk, long ibatch);

    // Same as GpuBowtieGrouper::flush().
    long nflush = 0;
    std::vector<BowtieEvent> flush(long ichunk, long ibatch);

    // ------------------------  Members  ------------------------

    std::shared_ptr<DedispersionPlan> plan;
    long max_events_per_beam = 0;   // = plan->config.grouper_max_events_per_beam
    double snr_threshold = 0;       // = plan->config.grouper_snr_threshold
    long ntrees = 0;
    long total_beams = 0;
    long beams_per_batch = 0;
    long nbatches = 0;
    std::shared_ptr<BowtieGrouperGeometry> geometry;

    // History: for each tree, the last 'nhist[itree]' chunks of out_max and out_argmax,
    // with shape (total_beams, ndm_out, nhist[itree] * nt_out), oldest column first.
    std::vector<long> nhist;
    std::vector<ksgpu::Array<float>> hist_max;
    std::vector<ksgpu::Array<uint>> hist_argmax;

    BowtieCallOrder call_order;

    // Helper for apply() and flush(): shifts the batch's history by one chunk, appending
    // 'out_max' and 'out_argmax' (or zeros, if the vectors are empty).
    void _shift_history(const std::vector<ksgpu::Array<float>> &out_max,
                        const std::vector<ksgpu::Array<uint>> &out_argmax,
                        long ibatch);

    // Helper for apply() and flush(): returns the events decided in call (ichunk, ibatch).
    std::vector<BowtieEvent> _decide(long ichunk, long ibatch) const;
};


}  // namespace pirate

#endif // _PIRATE_GPU_BOWTIE_GROUPER_HPP

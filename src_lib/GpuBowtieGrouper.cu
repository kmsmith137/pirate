#include "../include/pirate/GpuBowtieGrouper.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/PeakFindingKernel.hpp"   // parse_argmax_token()
#include "../include/pirate/constants.hpp"
#include "../include/pirate/inlines.hpp"             // pow2(), bit_length(), xdiv()

#include <map>
#include <tuple>
#include <cmath>
#include <cstring>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cuda_fp16.h>

#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/rand_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// Threadblock shape of the GPU step kernel. The shared-memory limit in
// BowtieGrouperParams::validate() depends on these values.
static constexpr int bg_nwarps = 8;
static constexpr int bg_nthreads = 32 * bg_nwarps;
static constexpr int bg_cells_per_thread = 2;           // cells decided per thread
static constexpr int bg_update_items_per_thread = 8;    // ring-update kernel

// Upper bound on the step kernel's static shared memory (the per-warp top-k lists and a few
// counters). The constructor checks it against the compiled kernel.
static constexpr long bg_static_shmem_bound = 2 * bg_nwarps * constants::bowtie_max_events * 8 + 256;


// Floor division for a possibly negative numerator.
static inline long floor_div(long a, long b)
{
    return (a >= 0) ? (a / b) : -((-a + b - 1) / b);
}


// -------------------------------------------------------------------------------------------------
//
// BowtieGrouperGeometry: the plain facts about the trees that both grouper classes need (sizes,
// cell sides, DM seams, lags). See the long comment in GpuBowtieGrouper.hpp for the definitions.


struct BowtieGrouperGeometry
{
    struct Tree
    {
        long ndm = 0;          // rows (= DedispersionTree::ndm_out)
        long nt = 0;           // columns per chunk (= DedispersionTree::nt_out)
        long p = 0;            // primary_tree_index
        long e = 0;            // early_trigger_level, which identifies the tree's group
        long s = 0;            // cell side in native samples, 2^p * time_downsampling
        long y2lo = 0;         // 2 * y_lo, where y_lo is the delay (native samples) at the bottom of the DM range
        long finer = -1;       // tree just below in the same group (primary_tree_index p-1), or -1
        long fac_dn = 0;       // s / (finer tree's s), 1 or 2
        long coarser = -1;     // tree just above in the same group (primary_tree_index p+1), or -1
        long fac_up = 0;       // (coarser tree's s) / s, 1 or 2
        long nseam = 0;        // the top 'nseam' rows have lag 'lag_seam': fac_up * R if coarser >= 0, else 0
        long lag_seam = 0;     // fac_up * L
    };

    long R = 0;
    long W = 0;
    long L = 0;            // R + W
    long ntrees = 0;
    long nt_in = 0;        // native samples per chunk (= config.time_samples_per_chunk)
    long smin = 0;         // smallest cell side over all trees
    long emax = 0;         // largest early_trigger_level
    long nflush = 0;       // max over rows of ceil(lag / nt): see GpuBowtieGrouper::flush()
    vector<Tree> trees;

    explicit BowtieGrouperGeometry(const BowtieGrouperParams &params);

    // Lag of row 'idm' of tree 'itree', in columns of that tree.
    long lag(long itree, long idm) const
    {
        const Tree &t = trees.at(itree);
        return (idm >= t.ndm - t.nseam) ? t.lag_seam : L;
    }
};


BowtieGrouperGeometry::BowtieGrouperGeometry(const BowtieGrouperParams &params)
{
    xassert(params.plan);
    const DedispersionPlan &plan = *params.plan;
    xassert_ge(params.dm_reach, 0);
    xassert_ge(params.waist_bins, 0);

    this->R = params.dm_reach;
    this->W = params.waist_bins;
    this->L = R + W;
    this->ntrees = plan.ntrees;
    this->nt_in = plan.config.time_samples_per_chunk;
    xassert_gt(ntrees, 0);
    xassert_eq(long(plan.trees.size()), ntrees);

    long r = plan.config.toplevel_tree_rank;
    trees.resize(ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &dt = plan.trees.at(itree);
        Tree &t = trees.at(itree);

        t.ndm = dt.ndm_out;
        t.nt = dt.nt_out;
        t.p = dt.primary_tree_index;
        t.e = dt.early_trigger_level;
        t.s = pow2(t.p) * dt.time_downsampling;
        t.y2lo = (t.p > 0) ? (2 * pow2(r - t.e + t.p - 1)) : 0;

        // Cells are square in (delay, time), so that the bowtie and rule-A seams make sense in
        // native samples. Each tree's cells tile its delay range, and its columns tile the chunk.
        xassert_eq(dt.dm_downsampling, dt.time_downsampling);
        xassert_eq(t.ndm * t.s, (t.p > 0) ? pow2(r - t.e + t.p - 1) : pow2(r - t.e));
        xassert_eq(t.nt * t.s, nt_in);

        // Bounds that keep the GPU's integer arithmetic in range.
        xassert_lt(t.ndm, 1L << 24);
        xassert_lt(t.nt, 1L << 24);
    }

    // DM seams: tree (p,e) and tree (p+1,e).
    for (long i = 0; i < ntrees; i++) {
        for (long j = 0; j < ntrees; j++) {
            Tree &a = trees.at(i);
            Tree &b = trees.at(j);
            if ((a.e != b.e) || (b.p != a.p + 1))
                continue;

            long fac = b.s / a.s;
            xassert((fac == 1) || (fac == 2));
            xassert_eq(fac * a.s, b.s);
            xassert_eq(a.y2lo + 2 * a.ndm * a.s, b.y2lo);   // b's DM range starts where a's ends

            // Each footprint reaches across at most one seam: rule A's coarse-grid parents of
            // the finer tree's top fac*R rows lie in the coarser tree's bottom R rows, and vice versa.
            if ((a.ndm < fac * R) || (b.ndm < R)) {
                stringstream ss;
                ss << "BowtieGrouperParams: dm_reach=" << R << " is too large for the DM seam between trees "
                   << i << " and " << j << " (with " << a.ndm << " and " << b.ndm << " rows, and seam factor "
                   << fac << "). The finer tree needs at least fac*dm_reach rows, and the coarser tree at least dm_reach.";
                throw runtime_error(ss.str());
            }

            a.coarser = j;
            a.fac_up = fac;
            a.nseam = fac * R;
            a.lag_seam = fac * L;
            b.finer = i;
            b.fac_dn = fac;
        }
    }

    smin = trees.at(0).s;
    for (const Tree &t: trees) {
        smin = std::min(smin, t.s);
        emax = std::max(emax, t.e);
    }

    // Every cell side and every y_lo is a multiple of smin (they are all powers of two, and
    // y_lo >= s), so the GPU's sort key can use smin as its unit of time and DM without rounding.
    for (const Tree &t: trees) {
        xassert_divisible(t.s, smin);
        xassert_divisible(t.y2lo, smin);
    }

    // nflush = max ceil(lag/nt): the last real column of a row is decided this many chunks
    // after the last chunk of data.
    nflush = 0;
    for (const Tree &t: trees) {
        long lag_max = (t.nseam > 0) ? t.lag_seam : L;
        nflush = std::max(nflush, (lag_max + t.nt - 1) / t.nt);
    }
}


// -------------------------------------------------------------------------------------------------
//
// BowtieGpuLayout: everything the GPU kernels derive from the geometry.
//
// Tiles. A "segment" is the rows of one tree that share a lag (at most 2 per tree). The step
// kernel decides one chunk's worth of columns of each segment, i.e. relative columns
// [-lag, nt-lag), where relative column rc=0 is the first column of the current chunk. These
// are tiled into threadblocks of TC columns by TR rows, where TC = min(32, nt).
//
// History ring. Each beam keeps, for each tree, the last D columns of out_max and out_argmax,
// at slot (global column) mod D. Each tree's rows are split into two bands [0,B) and [B,ndm)
// with depths D0, D1, because the rows near a seam need deeper history than the rest. The
// depths are computed by enumerating every history read that one call makes (see
// _enumerate_ring_depths()). Columns of the current chunk are read in place from the inputs.
//
// Sort key. Each candidate cell gets a 64-bit key Q, such that "A beats B" is "Q_A > Q_B":
//
//   bits 63-33: float32 bit pattern of the S/N (which is positive, so its sign bit is dropped)
//   bits 32-0:  (tmask - t') << tsh  |  (ymask - y') << ysh  |  (emask - e)
//
// where t' and y' are the time and DM coordinates (defined in GpuBowtieGrouper.hpp), divided by
// the smallest cell side 'smin', and t' is counted from a reference column Hc chunks before the
// current one. Non-candidates get Q = 0. All trees use the same units, so keys of different
// groups compare in the same order as the definition.


struct BowtieGpuLayout
{
    struct Segment
    {
        long itree = 0;
        long row_lo = 0;
        long row_hi = 0;
        long lag = 0;
        long TC = 0;      // tile columns
        long RPP = 0;     // rows per pass (= bg_nthreads / TC); the tile has TR = bg_cells_per_thread * RPP rows
        long NTC = 0;     // number of tiles across the segment's nt columns
        long blk0 = 0;    // index of the segment's first threadblock
        long nblk = 0;
    };

    struct Update
    {
        long itree = 0;
        long row_lo = 0;
        long row_hi = 0;
        long w = 0;        // columns copied per row: min(nt, band depth)
        long blk0 = 0;     // index of the entry's first threadblock
        long nitems = 0;   // (row_hi - row_lo) * w
    };

    vector<Segment> segments;
    long nblk_tiles = 0;
    long smem_nbytes = 0;   // dynamic shared memory per threadblock of the step kernel

    vector<vector<long>> row_depth;   // per tree and row: columns of history read (before the current chunk)
    vector<long> band_B;              // per tree: first row of band 1
    vector<long> band_D0;             // per tree: depth of band 0 (rows [0,B))
    vector<long> band_D1;             // per tree: depth of band 1 (rows [B,ndm))
    vector<long> ring_off;            // per tree: offset of the tree's ring within one beam's ring
    long ring_nelts_per_beam = 0;
    long Hc = 0;                      // max over trees of ceil(depth / nt)

    int tbits = 0, ybits = 0, ebits = 0;
    int tsh = 0, ysh = 0;
    uint tmask = 0, ymask = 0, emask = 0;

    vector<Update> updates;
    long nupd_blk = 0;

    explicit BowtieGpuLayout(const BowtieGrouperGeometry &g);

    void _enumerate_ring_depths(const BowtieGrouperGeometry &g);
};


// Computes row_depth: for every row, the number of columns before the current chunk that one
// call reads. A decided cell at relative column rc >= -lag reads:
//
//   - its own tree's bowtie: rows idm+dy, back to column rc + min(0,dy) - W;
//   - below a seam (as the coarser tree): "ghost cells" in rows -R..-1 of the extended coarse
//     grid, i.e. the fac x fac finer-tree cells under each ghost cell;
//   - above a seam (as the finer tree, top fac*R rows only): the coarser tree's bowtie around
//     the parent P(A), coarse rows 0..I_A+R, back to coarse column floor(rc/fac) - W.

void BowtieGpuLayout::_enumerate_ring_depths(const BowtieGrouperGeometry &g)
{
    long R = g.R, W = g.W;
    row_depth.resize(g.ntrees);
    for (long itree = 0; itree < g.ntrees; itree++)
        row_depth[itree].assign(g.trees[itree].ndm, 0);

    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];

        for (long j = 0; j < t.ndm; j++) {
            long lag = g.lag(itree, j);

            for (long dy = -R; dy <= R; dy++) {
                long r = j + dy;
                long depth = lag + W - std::min(0L, dy);

                if ((r >= 0) && (r < t.ndm))
                    row_depth[itree][r] = std::max(row_depth[itree][r], depth);

                if ((r < 0) && (t.finer >= 0)) {
                    // Ghost cell in coarse row r: covers rows ndm_f + f*r + [0,f) of the finer tree.
                    long f = t.fac_dn;
                    vector<long> &d = row_depth[t.finer];
                    for (long a = 0; a < f; a++) {
                        long rf = long(d.size()) + f*r + a;
                        xassert(rf >= 0);
                        d[rf] = std::max(d[rf], f * depth);
                    }
                }
            }

            if ((t.coarser >= 0) && (j >= t.ndm - t.nseam)) {
                long f = t.fac_up;
                long IA = floor_div(j - t.ndm, f);
                long depth = (lag + f - 1) / f + W;
                vector<long> &d = row_depth[t.coarser];
                for (long I = 0; I <= IA + R; I++)
                    d.at(I) = std::max(d.at(I), depth);
            }
        }
    }
}


BowtieGpuLayout::BowtieGpuLayout(const BowtieGrouperGeometry &g)
{
    long R = g.R, L = g.L;

    // Segments: runs of rows with equal lag, tiled by TC x TR.
    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        long r0 = 0;

        for (long r = 1; r <= t.ndm; r++) {
            if ((r < t.ndm) && (g.lag(itree, r) == g.lag(itree, r0)))
                continue;

            Segment s;
            s.itree = itree;
            s.row_lo = r0;
            s.row_hi = r;
            s.lag = g.lag(itree, r0);
            s.TC = std::min(32L, t.nt);
            s.RPP = bg_nthreads / s.TC;
            long TR = bg_cells_per_thread * s.RPP;
            s.NTC = (t.nt + s.TC - 1) / s.TC;
            s.blk0 = nblk_tiles;
            s.nblk = s.NTC * ((r - r0 + TR - 1) / TR);
            segments.push_back(s);

            nblk_tiles += s.nblk;
            long nr = std::min(TR, r - r0);
            smem_nbytes = std::max(smem_nbytes, (nr + 2*R) * (s.TC + 2*L) * 8);
            r0 = r;
        }
    }

    // Ring bands. Band 1 starts at the first row needing more than 2L columns (rows near a seam);
    // depths are at least 1 for simplicity (R = W = 0 reads no history).
    _enumerate_ring_depths(g);

    band_B.resize(g.ntrees);
    band_D0.resize(g.ntrees);
    band_D1.resize(g.ntrees);
    ring_off.resize(g.ntrees);

    for (long itree = 0; itree < g.ntrees; itree++) {
        const vector<long> &d = row_depth[itree];
        long ndm = d.size();
        long B = 0;
        while ((B < ndm) && (d[B] <= std::max(2*L, 1L)))
            B++;

        long D0 = 1, D1 = 1;
        for (long r = 0; r < ndm; r++) {
            if (r < B)
                D0 = std::max(D0, d[r]);
            else
                D1 = std::max(D1, d[r]);
        }

        band_B[itree] = B;
        band_D0[itree] = D0;
        band_D1[itree] = D1;
        ring_off[itree] = ring_nelts_per_beam;
        ring_nelts_per_beam += B * D0 + (ndm - B) * D1;

        long nt = g.trees[itree].nt;
        Hc = std::max(Hc, (std::max(D0,D1) + nt - 1) / nt);
    }

    // Sort key. The time coordinate t' = (2*(rc + Hc*nt) + 1) * (s/smin) is nonnegative for every
    // column the ring holds (rc >= -Hc*nt), and the largest value is at rc = nt-1. Note that
    // (Hc+1) * nt * s is the same for all trees.
    long t2max = 0, y2max = 0;
    for (const BowtieGrouperGeometry::Tree &t: g.trees) {
        t2max = std::max(t2max, (2 * (Hc+1) * t.nt - 1) * (t.s / g.smin));
        y2max = std::max(y2max, (t.y2lo + (2*t.ndm - 1) * t.s) / g.smin);
    }

    tbits = bit_length(t2max);
    ybits = bit_length(y2max);
    ebits = bit_length(g.emax);

    if (tbits + ybits + ebits > 33) {
        stringstream ss;
        ss << "BowtieGrouperParams: the GPU sort key needs " << tbits << " + " << ybits << " + " << ebits
           << " bits for (time, DM, early trigger level), but only 33 are available. Try a smaller dm_reach"
           << " or waist_bins (which set the history depth, and hence the range of the time field).";
        throw runtime_error(ss.str());
    }

    ysh = ebits;
    tsh = ebits + ybits;
    tmask = uint((1UL << tbits) - 1);
    ymask = uint((1UL << ybits) - 1);
    emask = uint((1UL << ebits) - 1);

    // Ring-update work: for each (tree, band), copy the newest min(nt, D) columns of every row.
    long items_per_block = bg_nthreads * bg_update_items_per_thread;

    for (long itree = 0; itree < g.ntrees; itree++) {
        long ndm = g.trees[itree].ndm;
        long nt = g.trees[itree].nt;
        long B = band_B[itree];

        for (int band = 0; band < 2; band++) {
            Update u;
            u.itree = itree;
            u.row_lo = band ? B : 0;
            u.row_hi = band ? ndm : B;
            u.w = std::min(nt, band ? band_D1[itree] : band_D0[itree]);
            u.blk0 = nupd_blk;
            u.nitems = (u.row_hi - u.row_lo) * u.w;

            if (u.nitems == 0)
                continue;

            updates.push_back(u);
            nupd_blk += (u.nitems + items_per_block - 1) / items_per_block;
        }
    }

    // Bounds that keep the GPU's integer arithmetic in range.
    xassert_lt(ring_nelts_per_beam, 1L << 31);
    xassert_lt(Hc * g.nt_in, 1L << 30);
    xassert_lt(nblk_tiles, 1L << 31);
}


// -------------------------------------------------------------------------------------------------
//
// BowtieGrouperParams


void BowtieGrouperParams::validate() const
{
    xassert(plan);
    xassert_ge(dm_reach, 0);
    xassert_ge(waist_bins, 0);
    xassert_ge(max_events_per_beam, 1);
    xassert_le(max_events_per_beam, constants::bowtie_max_events);

    float tau = float(snr_threshold);
    xassert(std::isfinite(tau) && (tau > 0.0f));

    xassert((plan->dtype == Dtype::native<float>()) || (plan->dtype == Dtype::native<__half>()));
    xassert_gt(plan->beams_per_batch, 0);
    xassert_le(plan->beams_per_batch, constants::cuda_max_y_blocks);
    xassert_divisible(plan->beams_per_gpu, plan->beams_per_batch);

    // The event format packs itree into 8 bits; the kernel arguments have room for bowtie_max_trees.
    xassert_le(plan->ntrees, constants::bowtie_max_trees);

    // The geometry and layout constructors throw if the DM seams, the sort key, or the integer
    // ranges don't fit.
    BowtieGrouperGeometry g(*this);
    BowtieGpuLayout layout(g);

    long smem = layout.smem_nbytes + bg_static_shmem_bound;
    if (smem > constants::cuda_max_dynamic_shmem_bytes) {
        stringstream ss;
        ss << "BowtieGrouperParams: the GPU grouper would need " << smem << " bytes of shared memory per"
           << " threadblock (limit " << constants::cuda_max_dynamic_shmem_bytes << ")."
           << " Try a smaller dm_reach or waist_bins.";
        throw runtime_error(ss.str());
    }
}


// -------------------------------------------------------------------------------------------------
//
// BowtieCallOrder


void BowtieCallOrder::check(long ichunk, long ibatch, bool is_flush) const
{
    const char *name = is_flush ? "flush()" : "launch()";

    if (finished) {
        stringstream ss;
        ss << "Bowtie grouper: " << name << " called after the last flush() call";
        throw runtime_error(ss.str());
    }

    if ((ichunk != expected_ichunk) || (ibatch != expected_ibatch)) {
        stringstream ss;
        ss << "Bowtie grouper: " << name << " called with (ichunk,ibatch)=(" << ichunk << "," << ibatch
           << "), expected (" << expected_ichunk << "," << expected_ibatch << ")";
        throw runtime_error(ss.str());
    }

    if (!is_flush && (nchunks >= 0))
        throw runtime_error("Bowtie grouper: launch() called after flush()");

    if (is_flush && (nflush == 0))
        throw runtime_error("Bowtie grouper: flush() called, but nflush == 0 (every cell has already been decided)");

    if (is_flush && (nchunks < 0) && (ibatch != 0))
        throw runtime_error("Bowtie grouper: the first flush() call must have ibatch=0 (i.e. come after every batch of the last chunk)");
}


void BowtieCallOrder::advance(bool is_flush)
{
    if (is_flush && (nchunks < 0))
        nchunks = expected_ichunk;

    expected_ibatch++;
    if (expected_ibatch == nbatches) {
        expected_ibatch = 0;
        expected_ichunk++;
    }

    if ((nchunks >= 0) && (expected_ichunk == nchunks + nflush))
        finished = true;
}


// -------------------------------------------------------------------------------------------------
//
// ReferenceBowtieGrouper, and the helper functions that spell out the definitions in
// GpuBowtieGrouper.hpp. Written for a reader: no tiles, keys or ghost cells.


namespace {

// A cell's value, as the grouper sees it. Outside the data it is S/N 0, which is never a candidate.
struct BgCell
{
    float snr = 0.0f;
    uint token = 0;
};

// A cell's position in the strict order.
struct BgRank
{
    float snr = 0.0f;
    long t = 0;    // time coordinate: (2*it+1) * s
    long y = 0;    // DM coordinate: 2*y_lo + (2*idm+1) * s
    long e = 0;    // early_trigger_level
};

}  // anonymous namespace


static bool is_candidate(const BgCell &c, float tau)
{
    return std::isfinite(c.snr) && (c.snr >= tau) && (parse_argmax_token(c.token).Dcore != 0);
}


static BgRank rank_of(const BowtieGrouperGeometry &g, long itree, long idm, long it, float snr)
{
    const BowtieGrouperGeometry::Tree &t = g.trees[itree];

    BgRank ret;
    ret.snr = snr;
    ret.t = (2*it + 1) * t.s;
    ret.y = t.y2lo + (2*idm + 1) * t.s;
    ret.e = t.e;
    return ret;
}


// Returns true if 'a' beats 'b': higher S/N, then earlier time, then lower DM, then lower e.
static bool beats(const BgRank &a, const BgRank &b)
{
    if (a.snr != b.snr)
        return a.snr > b.snr;
    if (a.t != b.t)
        return a.t < b.t;
    if (a.y != b.y)
        return a.y < b.y;
    return a.e < b.e;
}


static bool in_bowtie(long dy, long dt, long R, long W)
{
    return (std::abs(dy) <= R) && (dt >= std::min(0L,dy) - W) && (dt <= std::max(0L,dy) + W);
}


// The coarse-grid cell P(A) = (I,J) of cell A = (idm, it) in tree 'ifine', in units of the
// coarser tree's cells. The row I is negative.
static void parent(const BowtieGrouperGeometry &g, long ifine, long idm, long it, long &I, long &J)
{
    const BowtieGrouperGeometry::Tree &t = g.trees[ifine];
    xassert(t.coarser >= 0);
    I = floor_div(idm - t.ndm, t.fac_up);
    J = floor_div(it, t.fac_up);
}


// The columns [lo,hi) of row (itree, idm) that the call for chunk 'ichunk' decides.
// (Negative columns are before the data, and are never decided.)
static void decided_columns(const BowtieGrouperGeometry &g, long itree, long idm, long ichunk, long &lo, long &hi)
{
    long nt = g.trees[itree].nt;
    long lag = g.lag(itree, idm);
    lo = std::max(ichunk * nt - lag, 0L);
    hi = std::max((ichunk+1) * nt - lag, 0L);
}


// Returns true if cell A = (itree, idm, it) is an event: a candidate that beats each of its
// neighbours. The callable 'cell(itree, idm, it)' returns any cell's value (S/N 0 outside the
// data). Used by ReferenceBowtieGrouper, and by the offline check in test_random().
template<typename CellFn>
static bool is_event(const BowtieGrouperGeometry &g, float tau, const CellFn &cell, long itree, long idm, long it)
{
    const BowtieGrouperGeometry::Tree &ta = g.trees[itree];
    long R = g.R, W = g.W, L = g.L;

    BgCell a = cell(itree, idm, it);
    if (!is_candidate(a, tau))
        return false;

    BgRank rank_a = rank_of(g, itree, idm, it, a.snr);

    // Returns true if cell B = (jtree, jdm, jt) is a candidate that beats A.
    auto beaten_by = [&](long jtree, long jdm, long jt) -> bool {
        BgCell b = cell(jtree, jdm, jt);
        return is_candidate(b, tau) && beats(rank_of(g, jtree, jdm, jt, b.snr), rank_a);
    };

    // Neighbours in the same tree: every offset (dy,dt) in the bowtie.
    for (long dy = -R; dy <= R; dy++) {
        if ((idm + dy < 0) || (idm + dy >= ta.ndm))
            continue;
        for (long dt = std::min(0L,dy) - W; dt <= std::max(0L,dy) + W; dt++)
            if (((dy != 0) || (dt != 0)) && beaten_by(itree, idm+dy, it+dt))
                return false;
    }

    // Neighbours in the coarser tree (rule A): every coarse cell B with B - P(A) in the bowtie.
    if (ta.coarser >= 0) {
        const BowtieGrouperGeometry::Tree &tc = g.trees[ta.coarser];
        long I, J;
        parent(g, itree, idm, it, I, J);

        for (long dy = -R; dy <= R; dy++) {
            if ((I + dy < 0) || (I + dy >= tc.ndm))
                continue;
            for (long dt = std::min(0L,dy) - W; dt <= std::max(0L,dy) + W; dt++)
                if (beaten_by(ta.coarser, I+dy, J+dt))
                    return false;
        }
    }

    // Neighbours in the finer tree (rule A): every fine cell A' with P(A') - A in the bowtie.
    // P(A') has row index in [-R,-1], so only A's bottom R rows have such neighbours. We loop over
    // a bounding box of fine cells, and test each one's parent.
    if ((ta.finer >= 0) && (idm < R)) {
        const BowtieGrouperGeometry::Tree &tf = g.trees[ta.finer];
        long f = ta.fac_dn;
        xassert(tf.ndm >= f*R);   // checked in BowtieGrouperGeometry constructor

        for (long fdm = tf.ndm - f*R; fdm < tf.ndm; fdm++) {
            for (long ft = f*(it-L); ft < f*(it+L+1); ft++) {
                long I, J;
                parent(g, ta.finer, fdm, ft, I, J);
                if (in_bowtie(I - idm, J - it, R, W) && beaten_by(ta.finer, fdm, ft))
                    return false;
            }
        }
    }

    return true;
}


// Sorts 'events' (all from one beam) best first, and appends them to 'out'.
static void append_sorted(const BowtieGrouperGeometry &g, vector<BowtieEvent> &events, vector<BowtieEvent> &out)
{
    std::sort(events.begin(), events.end(), [&g](const BowtieEvent &a, const BowtieEvent &b) {
        return beats(rank_of(g, a.itree, a.idm, a.it, a.snr), rank_of(g, b.itree, b.idm, b.it, b.snr));
    });
    out.insert(out.end(), events.begin(), events.end());
}


ReferenceBowtieGrouper::ReferenceBowtieGrouper(const BowtieGrouperParams &params_) :
    params(params_)
{
    params.validate();

    const DedispersionPlan &plan = *params.plan;
    this->ntrees = plan.ntrees;
    this->total_beams = plan.beams_per_gpu;
    this->beams_per_batch = plan.beams_per_batch;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->geometry = make_shared<BowtieGrouperGeometry> (params);
    this->nflush = geometry->nflush;

    call_order.nbatches = nbatches;
    call_order.nflush = nflush;

    // History depth. A call for chunk s decides columns >= s*nt - lag, with lag <= fac_up*L <= 2L.
    // Reading back from there: a bowtie reaches L columns further back; a finer neighbour's parent
    // is in the same coarse columns. So every read of tree t is at column >= s*nt - 3L in the
    // reader's own tree, which is s*nt - 3L*fac_up in tree t if the reader is t's coarser
    // neighbour. ('_decide' asserts that every read is inside the kept history.)

    const BowtieGrouperGeometry &g = *geometry;
    nhist.resize(ntrees);
    hist_max.resize(ntrees);
    hist_argmax.resize(ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        long lookback = 3 * g.L * std::max(1L, t.fac_up);
        nhist[itree] = 1 + (lookback + t.nt - 1) / t.nt;
        hist_max[itree] = Array<float> ({total_beams, t.ndm, nhist[itree] * t.nt}, af_uhost | af_zero);
        hist_argmax[itree] = Array<uint> ({total_beams, t.ndm, nhist[itree] * t.nt}, af_uhost | af_zero);
    }
}


void ReferenceBowtieGrouper::_shift_history(const vector<Array<float>> &out_max, const vector<Array<uint>> &out_argmax, long ibatch)
{
    bool zero = (out_max.size() == 0);

    for (long itree = 0; itree < ntrees; itree++) {
        long ndm = geometry->trees[itree].ndm;
        long nt = geometry->trees[itree].nt;
        long nh = nhist[itree] * nt;

        for (long b = 0; b < beams_per_batch; b++) {
            long ibeam = ibatch * beams_per_batch + b;

            for (long idm = 0; idm < ndm; idm++) {
                float *hm = hist_max[itree].data + (ibeam * ndm + idm) * nh;
                uint *ha = hist_argmax[itree].data + (ibeam * ndm + idm) * nh;
                memmove(hm, hm + nt, (nh - nt) * sizeof(float));
                memmove(ha, ha + nt, (nh - nt) * sizeof(uint));

                for (long j = 0; j < nt; j++) {
                    hm[nh-nt+j] = zero ? 0.0f : out_max[itree].at({b,idm,j});
                    ha[nh-nt+j] = zero ? 0 : out_argmax[itree].at({b,idm,j});
                }
            }
        }
    }
}


vector<BowtieEvent> ReferenceBowtieGrouper::_decide(long ichunk, long ibatch) const
{
    const BowtieGrouperGeometry &g = *geometry;
    float tau = float(params.snr_threshold);
    vector<BowtieEvent> ret;

    for (long b = 0; b < beams_per_batch; b++) {
        long ibeam = ibatch * beams_per_batch + b;

        // History accessor. Column 'it' is before the data if it < 0; otherwise it must be in the
        // kept history (chunks ichunk-nhist+1 .. ichunk), which flush() fills with zeros.
        auto cell = [&](long itree, long idm, long it) -> BgCell {
            if (it < 0)
                return BgCell();
            long nt = g.trees[itree].nt;
            long nh = nhist[itree] * nt;
            long c = it - (ichunk + 1) * nt + nh;
            xassert((c >= 0) && (c < nh));
            long i = (ibeam * g.trees[itree].ndm + idm) * nh + c;
            BgCell ret;
            ret.snr = hist_max[itree].data[i];
            ret.token = hist_argmax[itree].data[i];
            return ret;
        };

        vector<BowtieEvent> events;

        for (long itree = 0; itree < ntrees; itree++) {
            for (long idm = 0; idm < g.trees[itree].ndm; idm++) {
                long lo, hi;
                decided_columns(g, itree, idm, ichunk, lo, hi);

                for (long it = lo; it < hi; it++) {
                    if (!is_event(g, tau, cell, itree, idm, it))
                        continue;

                    BgCell c = cell(itree, idm, it);
                    BowtieEvent e;
                    e.ibeam = ibeam;
                    e.snr = c.snr;
                    e.token = c.token;
                    e.itree = itree;
                    e.idm = idm;
                    e.it = it;
                    events.push_back(e);
                }
            }
        }

        append_sorted(g, events, ret);
    }

    return ret;
}


vector<BowtieEvent> ReferenceBowtieGrouper::apply(const vector<Array<float>> &out_max, const vector<Array<uint>> &out_argmax, long ichunk, long ibatch)
{
    xassert_eq(long(out_max.size()), ntrees);
    xassert_eq(long(out_argmax.size()), ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        long ndm = geometry->trees[itree].ndm;
        long nt = geometry->trees[itree].nt;
        xassert_shape_eq(out_max[itree], ({beams_per_batch, ndm, nt}));
        xassert_shape_eq(out_argmax[itree], ({beams_per_batch, ndm, nt}));
        xassert(out_max[itree].on_host());
        xassert(out_argmax[itree].on_host());
    }

    call_order.check(ichunk, ibatch, false);
    _shift_history(out_max, out_argmax, ibatch);
    vector<BowtieEvent> ret = _decide(ichunk, ibatch);
    call_order.advance(false);
    return ret;
}


vector<BowtieEvent> ReferenceBowtieGrouper::flush(long ichunk, long ibatch)
{
    call_order.check(ichunk, ibatch, true);
    _shift_history({}, {}, ibatch);   // columns after the end of the data are S/N 0
    vector<BowtieEvent> ret = _decide(ichunk, ibatch);
    call_order.advance(true);
    return ret;
}


// -------------------------------------------------------------------------------------------------
//
// GpuBowtieGrouper::test_random()


namespace {

struct BowtieTestInstance
{
    BowtieGrouperParams params;
    long nchunks = 0;
    long nstreams = 0;

    // Input data, drawn below. Per tree: whole-stream maps of shape
    // (total_beams, ndm_out, nchunks * nt_out). For float16 configs, the values are float16
    // values converted exactly to float32.
    string mode;
    vector<Array<float>> snr;
    vector<Array<uint>> token;

    static BowtieTestInstance make_random();
    void print(ostream &os) const;
};


// Upper bound on the test's CPU work, if every cell were a candidate that beats all of its
// neighbours: the reference visits each candidate's neighbours, once while streaming and once
// offline. The bowtie has about (2R+1)(R+2W+1) cells, clipped to the tree's rows.
static double test_cost(const BowtieGrouperGeometry &g, long total_beams, long nchunks)
{
    double ret = 0;
    for (const BowtieGrouperGeometry::Tree &t: g.trees) {
        double nrows = std::min(2*g.R + 1, t.ndm + ((t.coarser >= 0) || (t.finer >= 0) ? g.R : 0));
        ret += double(t.ndm * t.nt) * nrows * double(g.R + 2*g.W + 1);
    }
    return 2.0 * ret * total_beams * nchunks;
}


static float round_to_dtype(float x, bool fp16)
{
    return fp16 ? __half2float(__float2half_rn(x)) : x;
}


// Fills the whole-stream maps. A mixture of the cases that matter for the grouper: exact ties
// (discrete S/N levels, plateaus, all-equal maps), blobs placed on seam rows and chunk edges,
// invalid tokens, and non-finite or negative S/N.
static void make_random_data(BowtieTestInstance &ti, const BowtieGrouperGeometry &g, long total_beams, bool fp16)
{
    std::mt19937 &rng = default_rng();
    float tau = float(ti.params.snr_threshold);

    double u = rand_uniform();
    ti.mode = (u < 0.7) ? "mixed" : (u < 0.8) ? "allequal" : (u < 0.9) ? "twolevel" : "storm";

    // Discrete levels (some exactly at the threshold), for exact ties.
    vector<float> levels;
    for (double c: { 1.0, 1.0, 1.0 + 1.0/128, 1.0625, 1.25, 1.5, 2.0, 3.0 })
        levels.push_back(round_to_dtype(c * tau, fp16));

    // Background density of above-threshold cells: sometimes 0, sometimes 1, usually small.
    double density = std::clamp(rand_uniform(-0.15, 1.15), 0.0, 1.0);
    density = density * density * density;

    double p_invalid = rand_element({ 0.0, 0.0, 0.01, 0.3, rand_uniform() });
    double p_special = rand_element({ 0.0, 0.003, 0.03 });
    float level0 = rand_element(levels);
    float level1 = rand_element(levels);

    ti.snr.resize(g.ntrees);
    ti.token.resize(g.ntrees);

    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        long ncols = ti.nchunks * t.nt;
        Array<float> &snr = ti.snr[itree];
        Array<uint> &token = ti.token[itree];
        snr = Array<float> ({total_beams, t.ndm, ncols}, af_uhost | af_zero);
        token = Array<uint> ({total_beams, t.ndm, ncols}, af_uhost | af_zero);

        for (long i = 0; i < snr.size; i++) {
            float x;
            if (ti.mode == "allequal")
                x = level0;
            else if (ti.mode == "twolevel")
                x = rand_bool() ? level0 : level1;
            else if (ti.mode == "storm")
                x = rand_uniform(tau, 3*tau);
            else if (rand_uniform() < density)
                x = rand_bool() ? rand_element(levels) : rand_uniform(tau, 4*tau);
            else
                x = rand_uniform(-0.3*tau, tau);
            snr.data[i] = x;
            token.data[i] = rng();
        }

        // Blobs, often on the rows next to a DM seam and on chunk edges.
        long nblobs = (ti.mode == "mixed") ? (total_beams * rand_int(0,6)) : 0;

        for (long iblob = 0; iblob < nblobs; iblob++) {
            long ibeam = rand_int(0, total_beams);
            long r0 = rand_int(0, t.ndm);
            if ((t.nseam > 0) && rand_bool())
                r0 = std::max(t.ndm - t.nseam - 4 + rand_int(0, t.nseam + 4), 0L);
            else if ((t.finer >= 0) && rand_bool())
                r0 = std::min(rand_int(0, g.R + 4), t.ndm - 1);

            long c0 = rand_int(0, ncols);
            if (rand_bool())
                c0 = std::clamp(rand_int(0, ti.nchunks + 1) * t.nt + rand_int(-4, 5), 0L, ncols - 1);

            long hr = rand_int(1, 2*g.R + 3);
            long hc = rand_int(1, g.L + 3);
            double amp = rand_uniform(1.1*tau, 6*tau);
            bool plateau = rand_bool(0.3);

            for (long r = std::max(r0-hr, 0L); r < std::min(r0+hr+1, t.ndm); r++) {
                for (long c = std::max(c0-hc, 0L); c < std::min(c0+hc+1, ncols); c++) {
                    double dr = double(r-r0) / std::max(hr/2.0, 1.0);
                    double dc = double(c-c0) / std::max(hc/2.0, 1.0);
                    double x = amp * exp(-0.5 * (dr*dr + dc*dc)) + rand_uniform(-0.05*tau, 0.05*tau);
                    if (plateau && (x > 0.7 * amp))
                        x = amp;
                    float &s = snr.at({ibeam,r,c});
                    s = std::max(s, float(x));
                }
            }
        }

        // Invalid tokens (Dcore field 0), and special S/N values.
        for (long i = 0; i < snr.size; i++) {
            uint dcore = rand_bool(p_invalid) ? 0 : rand_int(1,8);
            token.data[i] = (token.data[i] & ~(7u << 13)) | (dcore << 13);

            if (rand_bool(p_special)) {
                float specials[4] = { NAN, INFINITY, -INFINITY, -20.0f * tau };
                snr.data[i] = specials[rand_int(0,4)];
            }

            snr.data[i] = round_to_dtype(snr.data[i], fp16);
        }
    }
}


BowtieTestInstance BowtieTestInstance::make_random()
{
    // Bound on test_cost(). The bound is pessimistic: most candidates are beaten by an early
    // neighbour, so a test at the bound takes about a second, and a typical one ~20 ms.
    static constexpr double cost_budget = 3.0e9;

    for (;;) {
        BowtieTestInstance ti;

        // Config. Usually 2 or more primary trees, so that DM seams appear (factor-1 seams need
        // an odd toplevel_tree_rank, which max_toplevel_rank=9 makes common). Note that
        // 'pirate_frb dev coverage --config' reports seam rates for these args, and must be
        // kept in sync.
        DedispersionConfig::RandomArgs args;
        args.max_toplevel_rank = 9;
        args.min_primary_trees = rand_bool(0.8) ? 2 : 1;
        DedispersionConfig config = DedispersionConfig::make_random(args);

        // 1-4 beams in total, 1-2 beams per batch.
        config.beams_per_batch = rand_int(1,3);
        config.beams_per_gpu = config.beams_per_batch * rand_int(1, 4 / config.beams_per_batch + 1);
        config.num_active_batches = 1;
        config.validate();

        BowtieGrouperParams &p = ti.params;
        p.plan = make_shared<DedispersionPlan> (config, DedispersionPlan::Params::minimal());
        p.waist_bins = rand_int(0,7);
        p.max_events_per_beam = rand_int(1, constants::bowtie_max_events + 1);

        // A threshold on a float16-representable value makes exact ties at the threshold
        // possible (see the discrete levels in make_random_data()).
        p.snr_threshold = rand_element({ 8.0, 8.0, 7.5, 8.0078125, 10.0, 0.25, rand_uniform(0.5, 20.0) });

        // dm_reach: up to the seam limit (or a bit beyond the largest tree, if there are no
        // seams), then halved until the params validate and the CPU work fits the budget.
        long rmax = 41;
        long ndm_max = 0;
        for (const DedispersionTree &t: p.plan->trees)
            ndm_max = std::max(ndm_max, t.ndm_out);
        rmax = std::min(rmax, ndm_max + 2);

        p.dm_reach = 0;
        BowtieGrouperGeometry g0(p);
        for (const BowtieGrouperGeometry::Tree &t: g0.trees)
            if (t.coarser >= 0)
                rmax = std::min(rmax, std::min(t.ndm / t.fac_up, g0.trees[t.coarser].ndm));

        p.dm_reach = rand_int(0, rmax+1);
        bool ok = false;

        for (;;) {
            try {
                p.validate();
                BowtieGrouperGeometry g(p);
                BowtieGpuLayout layout(g);
                ti.nchunks = layout.Hc + rand_int(1,5);   // so that every ring band wraps around
                ok = (test_cost(g, config.beams_per_gpu, ti.nchunks) <= cost_budget);
            } catch (const std::exception &) {
                ok = false;
            }

            if (ok || (p.dm_reach == 0))
                break;
            p.dm_reach /= 2;
        }

        if (!ok)
            continue;   // redraw the config

        ti.nstreams = rand_int(1,3);
        BowtieGrouperGeometry g(p);
        make_random_data(ti, g, config.beams_per_gpu, (config.dtype == Dtype::native<__half>()));
        return ti;
    }
}


void BowtieTestInstance::print(ostream &os) const
{
    const DedispersionPlan &plan = *params.plan;
    BowtieGrouperGeometry g(params);

    os << "GpuBowtieGrouper::test_random(): dtype=" << plan.dtype
       << ", dm_reach=" << params.dm_reach << ", waist_bins=" << params.waist_bins
       << ", max_events_per_beam=" << params.max_events_per_beam
       << ", snr_threshold=" << params.snr_threshold
       << ", total_beams=" << plan.beams_per_gpu << ", beams_per_batch=" << plan.beams_per_batch
       << ", nchunks=" << nchunks << ", nflush=" << g.nflush << ", nstreams=" << nstreams
       << ", data=" << mode << "\n";

    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        os << "    tree " << itree << ": (p,e)=(" << t.p << "," << t.e << "), ndm=" << t.ndm << ", nt=" << t.nt
           << ", s=" << t.s;
        if (t.coarser >= 0)
            os << ", coarser tree " << t.coarser << " (factor " << t.fac_up << ")";
        os << "\n";
    }
}


// Checks the ring depths that BowtieGpuLayout gets by enumerating reads, against a closed
// form. The closed form needs every tree to have more than (fac_up+1)*R rows (fac_up=0 if
// there is no coarser tree), and is not checked otherwise. Then a tree with a factor-2 seam
// above it keeps 4L columns in its top 3R rows (the coarser tree's ghost cells reach 2L coarse
// columns back, and the late-decided seam rows reach R rows down), and 2L columns elsewhere.
//
// Returns true if the check applied.
static bool check_ring_depths(const BowtieGrouperGeometry &g, const BowtieGpuLayout &layout)
{
    long R = g.R, L = g.L;

    for (const BowtieGrouperGeometry::Tree &t: g.trees)
        if (t.ndm <= (t.fac_up + 1) * R)
            return false;

    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        bool deep = (t.fac_up == 2) && (R > 0);

        long expected_B = deep ? (t.ndm - 3*R) : t.ndm;
        xassert_eq(layout.band_B[itree], expected_B);
        xassert_eq(layout.band_D0[itree], std::max(2*L, 1L));
        if (deep)
            xassert_eq(layout.band_D1[itree], 4*L);
    }

    return true;
}

}  // anonymous namespace


void GpuBowtieGrouper::test_random()
{
    BowtieTestInstance ti = BowtieTestInstance::make_random();
    ti.print(cout);

    const BowtieGrouperParams &params = ti.params;
    const DedispersionPlan &plan = *params.plan;
    long total_beams = plan.beams_per_gpu;
    long bpb = plan.beams_per_batch;
    long nbatches = xdiv(total_beams, bpb);
    float tau = float(params.snr_threshold);

    BowtieGrouperGeometry g(params);
    BowtieGpuLayout layout(g);
    bool ring_checked = check_ring_depths(g, layout);

    // Stream the data through the reference, chunk by chunk, then flush.
    ReferenceBowtieGrouper ref(params);
    xassert_eq(ref.nflush, g.nflush);

    // Every event of every call, as (ibeam, itree, idm, it), and the call that decided it.
    using Cell = std::tuple<long,long,long,long>;
    std::map<Cell, long> decided_by;
    long nevents = 0;

    for (long ichunk = 0; ichunk < ti.nchunks + g.nflush; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            vector<BowtieEvent> ref_events;

            if (ichunk < ti.nchunks) {
                vector<Array<float>> in_max(g.ntrees);
                vector<Array<uint>> in_argmax(g.ntrees);
                for (long itree = 0; itree < g.ntrees; itree++) {
                    long nt = g.trees[itree].nt;
                    in_max[itree] = ti.snr[itree].slice(0, ibatch*bpb, (ibatch+1)*bpb).slice(2, ichunk*nt, (ichunk+1)*nt);
                    in_argmax[itree] = ti.token[itree].slice(0, ibatch*bpb, (ibatch+1)*bpb).slice(2, ichunk*nt, (ichunk+1)*nt);
                }
                ref_events = ref.apply(in_max, in_argmax, ichunk, ibatch);
            }
            else
                ref_events = ref.flush(ichunk, ibatch);

            for (const BowtieEvent &e: ref_events) {
                // The decision rule: each event is decided by the call for chunk floor((it+lag)/nt).
                long nt = g.trees[e.itree].nt;
                xassert_eq((e.it + g.lag(e.itree, e.idm)) / nt, ichunk);
                xassert((e.ibeam >= ibatch*bpb) && (e.ibeam < (ibatch+1)*bpb));

                Cell c = { e.ibeam, e.itree, e.idm, e.it };
                xassert(decided_by.find(c) == decided_by.end());
                decided_by[c] = ichunk;
                nevents++;
            }
        }
    }

    // After the last flush() call, launch() and flush() throw.
    xassert(ref.call_order.finished || (g.nflush == 0));
    bool threw = false;
    try {
        ref.flush(ti.nchunks + g.nflush, 0);
    } catch (const std::exception &) {
        threw = true;
    }
    xassert(threw);

    // Offline: the events of the whole stream, by brute force, with no history, lag or flush logic.
    long noffline = 0;

    for (long ibeam = 0; ibeam < total_beams; ibeam++) {
        auto cell = [&](long itree, long idm, long it) -> BgCell {
            BgCell ret;
            if ((it >= 0) && (it < ti.nchunks * g.trees[itree].nt)) {
                ret.snr = ti.snr[itree].at({ibeam,idm,it});
                ret.token = ti.token[itree].at({ibeam,idm,it});
            }
            return ret;
        };

        for (long itree = 0; itree < g.ntrees; itree++) {
            for (long idm = 0; idm < g.trees[itree].ndm; idm++) {
                for (long it = 0; it < ti.nchunks * g.trees[itree].nt; it++) {
                    if (!is_event(g, tau, cell, itree, idm, it))
                        continue;
                    Cell c = { ibeam, itree, idm, it };
                    xassert(decided_by.find(c) != decided_by.end());
                    noffline++;
                }
            }
        }
    }

    xassert_eq(noffline, nevents);
    cout << "    " << nevents << " events, reference streaming == offline"
         << (ring_checked ? ", ring depths == closed form" : "") << endl;
}


}  // namespace pirate

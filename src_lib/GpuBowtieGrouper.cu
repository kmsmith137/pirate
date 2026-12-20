#include "../include/pirate/GpuBowtieGrouper.hpp"
#include "../include/pirate/CudaEventRingbuf.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/XEngineMetadata.hpp"
#include "../include/pirate/PeakFindingKernel.hpp"   // parse_argmax_token()
#include "../include/pirate/constants.hpp"
#include "../include/pirate/inlines.hpp"             // pow2(), bit_length(), xdiv()

#include <map>
#include <tuple>
#include <cmath>
#include <cstdint>     // uintptr_t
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


// Threadblock shape of the GPU step kernel. The shared-memory static_assert below depends on
// these values.
static constexpr int bg_nwarps = 8;
static constexpr int bg_nthreads = 32 * bg_nwarps;
static constexpr int bg_cells_per_thread = 2;           // cells decided per thread
static constexpr int bg_update_items_per_thread = 8;    // ring-update kernel

// Upper bound on the step kernel's static shared memory (the per-warp top-k lists and a few
// counters). The constructor checks it against the compiled kernel.
static constexpr long bg_static_shmem_bound = 2 * bg_nwarps * constants::bowtie_max_events * 8 + 256;

// Tile width (TC) of the step kernel, for a tree with nt columns per chunk: 32, or 16 if
// nt < 32. The tile height is TR = bg_cells_per_thread * bg_nthreads / TC rows. Tiles are never
// narrower than 16 columns (columns past nt are masked), so that they are never taller than 32
// rows, and the shared memory depends only on dm_reach and waist_bins.
static constexpr long bg_tile_cols(long nt) { return (nt >= 32) ? 32 : 16; }

// Upper bound on the step kernel's dynamic shared memory, for tile width TC: an 8-byte sort key
// for each cell of the tile, plus a halo of R rows and L = R+W columns on each side.
static constexpr long bg_smem_bound(long TC, long R, long W)
{
    return (bg_cells_per_thread * (bg_nthreads / TC) + 2*R) * (TC + 2*(R+W)) * 8;
}

// Shared memory fits for every dm_reach and waist_bins that GpuBowtieGrouper::validate_config()
// allows (it grows with both).
static_assert(std::max(bg_smem_bound(16, constants::bowtie_max_dm_reach, constants::bowtie_max_waist_bins),
                       bg_smem_bound(32, constants::bowtie_max_dm_reach, constants::bowtie_max_waist_bins))
              + bg_static_shmem_bound <= constants::cuda_max_dynamic_shmem_bytes,
              "GpuBowtieGrouper: shared memory does not fit at constants::bowtie_max_{dm_reach,waist_bins}");

// Bits of the 64-bit sort key that hold a cell's (time, DM, early trigger level): the low 33,
// below the 31 bits of the (positive) S/N. The kernels hardcode the shift (see bg_key()).
static constexpr int bg_key_position_bits = 33;

// Number of uint64 words per beam at the start of the zeroed scratch array: number of lists,
// number of events, number of blocks done, and coarse_snr_max (see bg_block_epilogue()).
static constexpr int bg_nbeam_words = 4;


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
    long flush_nchunks = 0;       // max over rows of ceil(lag / nt): see GpuGrouperBase::flush()
    vector<Tree> trees;

    // R and W are the grouper's dm_reach and waist_bins, which the caller has checked
    // (GpuBowtieGrouper::validate_config()).
    BowtieGrouperGeometry(const DedispersionPlan &plan, long R, long W);

    // Lag of row 'idm' of tree 'itree', in columns of that tree.
    long lag(long itree, long idm) const
    {
        const Tree &t = trees.at(itree);
        return (idm >= t.ndm - t.nseam) ? t.lag_seam : L;
    }
};


BowtieGrouperGeometry::BowtieGrouperGeometry(const DedispersionPlan &plan, long R_, long W_)
{
    xassert_ge(R_, 0);
    xassert_ge(W_, 0);

    this->R = R_;
    this->W = W_;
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
            // the finer tree's top fac*R rows lie in the coarser tree's bottom R rows, and vice
            // versa. (GpuBowtieGrouper::validate_config() checks this, with max_dm_reach().)
            xassert_ge(a.ndm, fac * R);
            xassert_ge(b.ndm, R);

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

    // flush_nchunks = max ceil(lag/nt): the last real column of a row is decided this many
    // chunks after the last chunk of data.
    flush_nchunks = 0;
    for (const Tree &t: trees) {
        long lag_max = (t.nseam > 0) ? t.lag_seam : L;
        flush_nchunks = std::max(flush_nchunks, (lag_max + t.nt - 1) / t.nt);
    }
}


// -------------------------------------------------------------------------------------------------
//
// BowtieGpuLayout: everything the GPU kernels derive from the geometry.
//
// Tiles. A "segment" is the rows of one tree that share a lag (at most 2 per tree). The step
// kernel decides one chunk's worth of columns of each segment, i.e. relative columns
// [-lag, nt-lag), where relative column rc=0 is the first column of the current chunk. These
// are tiled into threadblocks of TC columns by TR rows, where TC = bg_tile_cols(nt).
//
// History ring. Each beam keeps, for each tree, the last D columns of coarse_snr and argmax_token,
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

    // Static tables for the kernels, as one int array (built by build_gpu_tables(), not by the
    // constructor), and the offsets of its parts.
    vector<int> tables;
    long tab_trees = 0;
    long tab_segments = 0;
    long tab_blkseg = 0;
    long tab_updates = 0;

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
            s.TC = bg_tile_cols(t.nt);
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

    if (tbits + ybits + ebits > bg_key_position_bits) {
        stringstream ss;
        ss << "GpuBowtieGrouper: the GPU sort key needs " << tbits << " + " << ybits << " + " << ebits
           << " bits for (time, DM, early trigger level), but only " << bg_key_position_bits << " are available."
           << " Try a smaller dm_reach or waist_bins (which set the history depth, and hence the"
           << " range of the time field), or a smaller time_samples_per_chunk.";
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
// GpuBowtieGrouper::validate_config(), max_dm_reach() and make_random_config()


// Helper for validate_config(): throws if the GrouperConfig of a bowtie has bad keys.
static void _check_bowtie_keys(const GrouperConfig &gc)
{
    static const char *keys[] = { "dm_reach", "waist_bins", "max_events_per_beam" };

    for (const auto &kv: gc.params) {
        bool known = false;
        for (const char *k: keys)
            known = known || (kv.first == k);

        if (!known) {
            stringstream ss;
            ss << "GpuBowtieGrouper: unexpected key '" << kv.first << "' in the grouper config (a bowtie's keys are"
               << " type, snr_threshold, dm_reach, waist_bins and max_events_per_beam)";
            throw runtime_error(ss.str());
        }
    }

    // Checks that each key is present, and parses (GrouperConfig::get_long() throws, naming the
    // key). A duplicate key makes params longer than 3.
    for (const char *k: keys)
        gc.get_long(k);

    if (gc.params.size() != 3)
        throw runtime_error("GpuBowtieGrouper: duplicate key in the grouper config");
}


// static member function
BowtieGrouperParams GpuBowtieGrouper::validate_config(const GrouperConfig &gc, const DedispersionPlan *plan)
{
    if (gc.type != "bowtie") {
        stringstream ss;
        if (gc.empty())
            ss << "GpuBowtieGrouper: no grouper config (neither the constructor's nor the plan's config has a"
               << " 'grouper:' block)";
        else
            ss << "GpuBowtieGrouper: expected a grouper config of type 'bowtie', got type '" << gc.type << "'";
        throw runtime_error(ss.str());
    }

    _check_bowtie_keys(gc);

    BowtieGrouperParams ret;
    ret.snr_threshold = gc.snr_threshold;
    ret.dm_reach = gc.get_long("dm_reach");
    ret.waist_bins = gc.get_long("waist_bins");
    ret.max_events_per_beam = gc.get_long("max_events_per_beam");

    long R = ret.dm_reach;
    long W = ret.waist_bins;
    long K = ret.max_events_per_beam;
    float tau = float(ret.snr_threshold);   // the grouper compares S/N in float32

    bool in_range = std::isfinite(tau) && (tau > 0.0f)
        && (R >= 0) && (R <= constants::bowtie_max_dm_reach)
        && (W >= 0) && (W <= constants::bowtie_max_waist_bins)
        && (K >= 1) && (K <= constants::bowtie_max_events);

    if (!in_range) {
        stringstream ss;
        ss << "GpuBowtieGrouper: the grouper params must satisfy"
           << " snr_threshold > 0 and finite in float32 (got " << ret.snr_threshold << "),"
           << " 0 <= dm_reach <= " << constants::bowtie_max_dm_reach << " (got " << R << "),"
           << " 0 <= waist_bins <= " << constants::bowtie_max_waist_bins << " (got " << W << "),"
           << " 1 <= max_events_per_beam <= " << constants::bowtie_max_events << " (got " << K << ")";
        throw runtime_error(ss.str());
    }

    if (!plan)
        return ret;

    long rmax = max_dm_reach(*plan);

    if (R > rmax) {
        stringstream ss;
        ss << "GpuBowtieGrouper: dm_reach=" << R << " is too large for this config's DM seams"
           << " (the largest allowed value is " << rmax << "). At a DM seam between trees"
           << " (primary_tree_index, early_trigger_level) = (p,e) and (p+1,e), the finer tree needs at"
           << " least fac*dm_reach rows, and the coarser tree at least dm_reach, where"
           << " fac = 1 or 2 is the ratio of their cell sizes.";
        throw runtime_error(ss.str());
    }

    Dtype f16 = Dtype::from_str("float16");
    Dtype f32 = Dtype::from_str("float32");

    if ((plan->dtype != f16) && (plan->dtype != f32))
        throw runtime_error("GpuBowtieGrouper: the bowtie grouper needs dtype float16 or float32");

    if (plan->beams_per_batch > constants::cuda_max_y_blocks) {
        stringstream ss;
        ss << "GpuBowtieGrouper: the bowtie grouper needs beams_per_batch <= " << constants::cuda_max_y_blocks
           << " (got " << plan->beams_per_batch << ")";
        throw runtime_error(ss.str());
    }

    if (plan->ntrees > constants::bowtie_max_trees) {
        stringstream ss;
        ss << "GpuBowtieGrouper: the bowtie grouper supports at most " << constants::bowtie_max_trees
           << " dedispersion trees (got " << plan->ntrees << ")";
        throw runtime_error(ss.str());
    }

    // The geometry constructor asserts the DM-seam rule (checked just above), and the layout
    // constructor throws if the sort key is too narrow.
    BowtieGrouperGeometry g(*plan, R, W);
    BowtieGpuLayout layout(g);
    xassert_le(layout.smem_nbytes + bg_static_shmem_bound, constants::cuda_max_dynamic_shmem_bytes);

    return ret;
}


// static member function
long GpuBowtieGrouper::max_dm_reach(const DedispersionPlan &plan)
{
    long ret = constants::bowtie_max_dm_reach;

    // A DM seam joins trees (p,e) and (p+1,e). The cell side of a tree is 2^p * time_downsampling,
    // in native samples (as in BowtieGrouperGeometry).
    for (const DedispersionTree &a: plan.trees) {
        for (const DedispersionTree &b: plan.trees) {
            if ((a.early_trigger_level != b.early_trigger_level) || (b.primary_tree_index != a.primary_tree_index + 1))
                continue;

            long sa = pow2(a.primary_tree_index) * a.time_downsampling;
            long sb = pow2(b.primary_tree_index) * b.time_downsampling;
            long fac = xdiv(sb, sa);   // ratio of cell sides, 1 or 2
            ret = std::min(ret, std::min(a.ndm_out / fac, b.ndm_out));
        }
    }

    return ret;
}


// static member function
GrouperConfig GpuBowtieGrouper::make_random_config(const DedispersionPlan &plan, bool low_threshold)
{
    GrouperConfig ret;
    ret.type = "bowtie";

    // Realistic range: a threshold on a float16-representable value makes exact ties at the
    // threshold possible (GpuBowtieGrouper::test_random() draws S/N values on discrete levels,
    // starting at the threshold).
    //
    // Low range: on the noise input of GpuDedisperser::test_one(), about half of the
    // dedisperser's output cells reach 0.75, and about 0.1% reach 2 (the largest value in a
    // run is typically 2.5 to 3).
    if (low_threshold)
        ret.snr_threshold = rand_uniform(0.75, 2.0);
    else
        ret.snr_threshold = rand_element({ 8.0, 8.0, 7.5, 8.0078125, 10.0, 0.25, rand_uniform(0.5, 20.0) });

    long K = rand_int(1, constants::bowtie_max_events + 1);

    // waist_bins: usually small (the cost of GpuBowtieGrouper::test_random() grows with it), and
    // sometimes up to the cap.
    long wmax = rand_bool(0.8) ? 6 : constants::bowtie_max_waist_bins;
    long W = rand_int(0, wmax+1);

    // dm_reach: uniform up to the largest value that the DM seams allow.
    long R = rand_int(0, max_dm_reach(plan) + 1);

    ret.params = { { "dm_reach", to_string(R) }, { "waist_bins", to_string(W) }, { "max_events_per_beam", to_string(K) } };
    ret.validate(&plan);
    return ret;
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
    uint argmax_token = 0;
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
    return std::isfinite(c.snr) && (c.snr >= tau) && (parse_argmax_token(c.argmax_token).Dcore != 0);
}


// A decided cell's contribution to coarse_snr_max ("COARSE SNR MAX" in GpuBowtieGrouper.hpp):
// its S/N if finite and positive, else 0. The argmax token is ignored.
static float coarse_snr_max_term(const BgCell &c)
{
    return (std::isfinite(c.snr) && (c.snr > 0.0f)) ? c.snr : 0.0f;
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


ReferenceBowtieGrouper::ReferenceBowtieGrouper(const shared_ptr<DedispersionPlan> &plan_, const GrouperConfig &grouper_config) :
    plan(plan_)
{
    xassert(plan);
    const GrouperConfig &gc = grouper_config.empty() ? plan->config.grouper : grouper_config;
    BowtieGrouperParams bp = GpuBowtieGrouper::validate_config(gc, plan.get());

    this->max_events_per_beam = bp.max_events_per_beam;
    this->snr_threshold = bp.snr_threshold;
    this->ntrees = plan->ntrees;
    this->total_beams = plan->beams_per_gpu;
    this->beams_per_batch = plan->beams_per_batch;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->geometry = make_shared<BowtieGrouperGeometry> (*plan, bp.dm_reach, bp.waist_bins);
    this->flush_nchunks = geometry->flush_nchunks;

    // History depth. A call for chunk s decides columns >= s*nt - lag, with lag <= fac_up*L <= 2L.
    // Reading back from there: a bowtie reaches L columns further back; a finer neighbour's parent
    // is in the same coarse columns. So every read of tree t is at column >= s*nt - 3L in the
    // reader's own tree, which is s*nt - 3L*fac_up in tree t if the reader is t's coarser
    // neighbour. ('_decide' asserts that every read is inside the kept history.)

    const BowtieGrouperGeometry &g = *geometry;
    nhist.resize(ntrees);
    hist_coarse_snr.resize(ntrees);
    hist_argmax_token.resize(ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        long lookback = 3 * g.L * std::max(1L, t.fac_up);
        nhist[itree] = 1 + (lookback + t.nt - 1) / t.nt;
        hist_coarse_snr[itree] = Array<float> ({total_beams, t.ndm, nhist[itree] * t.nt}, af_uhost | af_zero);
        hist_argmax_token[itree] = Array<uint> ({total_beams, t.ndm, nhist[itree] * t.nt}, af_uhost | af_zero);
    }
}


void ReferenceBowtieGrouper::_shift_history(const vector<Array<float>> &coarse_snr, const vector<Array<uint>> &argmax_token, long ibatch)
{
    for (long itree = 0; itree < ntrees; itree++) {
        long ndm = geometry->trees[itree].ndm;
        long nt = geometry->trees[itree].nt;
        long nh = nhist[itree] * nt;

        for (long b = 0; b < beams_per_batch; b++) {
            long ibeam = ibatch * beams_per_batch + b;

            for (long idm = 0; idm < ndm; idm++) {
                float *hm = hist_coarse_snr[itree].data + (ibeam * ndm + idm) * nh;
                uint *ha = hist_argmax_token[itree].data + (ibeam * ndm + idm) * nh;
                memmove(hm, hm + nt, (nh - nt) * sizeof(float));
                memmove(ha, ha + nt, (nh - nt) * sizeof(uint));

                for (long j = 0; j < nt; j++) {
                    hm[nh-nt+j] = coarse_snr[itree].at({b,idm,j});
                    ha[nh-nt+j] = argmax_token[itree].at({b,idm,j});
                }
            }
        }
    }
}


vector<BowtieEvent> ReferenceBowtieGrouper::_decide(long ichunk, long ibatch, const Array<float> &out_coarse_snr_max) const
{
    const BowtieGrouperGeometry &g = *geometry;
    float tau = float(snr_threshold);
    vector<BowtieEvent> ret;

    for (long b = 0; b < beams_per_batch; b++) {
        long ibeam = ibatch * beams_per_batch + b;

        // History accessor. Column 'it' is before the data if it < 0; otherwise it must be in the
        // kept history (chunks ichunk-nhist+1 .. ichunk), which the zero calls at the end fill
        // with zeros.
        auto cell = [&](long itree, long idm, long it) -> BgCell {
            if (it < 0)
                return BgCell();
            long nt = g.trees[itree].nt;
            long nh = nhist[itree] * nt;
            long c = it - (ichunk + 1) * nt + nh;
            xassert((c >= 0) && (c < nh));
            long i = (ibeam * g.trees[itree].ndm + idm) * nh + c;
            BgCell ret;
            ret.snr = hist_coarse_snr[itree].data[i];
            ret.argmax_token = hist_argmax_token[itree].data[i];
            return ret;
        };

        vector<BowtieEvent> events;
        float cg = 0.0f;

        for (long itree = 0; itree < ntrees; itree++) {
            for (long idm = 0; idm < g.trees[itree].ndm; idm++) {
                long lo, hi;
                decided_columns(g, itree, idm, ichunk, lo, hi);

                for (long it = lo; it < hi; it++) {
                    cg = std::max(cg, coarse_snr_max_term(cell(itree, idm, it)));

                    if (!is_event(g, tau, cell, itree, idm, it))
                        continue;

                    BgCell c = cell(itree, idm, it);
                    BowtieEvent e;
                    e.ibeam = ibeam;
                    e.snr = c.snr;
                    e.argmax_token = c.argmax_token;
                    e.itree = itree;
                    e.idm = idm;
                    e.it = it;
                    events.push_back(e);
                }
            }
        }

        append_sorted(g, events, ret);
        out_coarse_snr_max.data[b * out_coarse_snr_max.strides[0]] = cg;
    }

    return ret;
}


vector<BowtieEvent> ReferenceBowtieGrouper::process_batch(const vector<Array<float>> &coarse_snr, const vector<Array<uint>> &argmax_token,
                                                          long ichunk, long ibatch, const Array<float> &out_coarse_snr_max)
{
    xassert_eq(long(coarse_snr.size()), ntrees);
    xassert_eq(long(argmax_token.size()), ntrees);
    xassert_shape_eq(out_coarse_snr_max, ({beams_per_batch}));
    xassert(out_coarse_snr_max.on_host());

    for (long itree = 0; itree < ntrees; itree++) {
        long ndm = geometry->trees[itree].ndm;
        long nt = geometry->trees[itree].nt;
        xassert_shape_eq(coarse_snr[itree], ({beams_per_batch, ndm, nt}));
        xassert_shape_eq(argmax_token[itree], ({beams_per_batch, ndm, nt}));
        xassert(coarse_snr[itree].on_host());
        xassert(argmax_token[itree].on_host());
    }

    if ((ibatch < 0) || (ibatch >= nbatches) || (ichunk * nbatches + ibatch != next_seq_id)) {
        stringstream ss;
        ss << "ReferenceBowtieGrouper::process_batch(): called with (ichunk,ibatch)=(" << ichunk << "," << ibatch
           << "), expected (" << (next_seq_id / nbatches) << "," << (next_seq_id % nbatches) << ")";
        throw runtime_error(ss.str());
    }

    _shift_history(coarse_snr, argmax_token, ibatch);
    vector<BowtieEvent> ret = _decide(ichunk, ibatch, out_coarse_snr_max);
    next_seq_id++;
    return ret;
}


// -------------------------------------------------------------------------------------------------
//
// GPU kernels.
//
// Each process_batch() queues two kernels on the caller's stream:
//
//   bowtie_grouper_step: decides this call's cells and writes the outputs. One threadblock per
//     tile (see BowtieGpuLayout), and one grid row per beam of the batch.
//
//   bowtie_grouper_ring_update: copies the newest columns of each tree from the inputs into
//     the history ring. It is a separate kernel because the step kernel reads the history that
//     it overwrites. (A single kernel would need a ring that holds D + nt columns instead of D,
//     so that no slot written in a call is read in the same call.)


// Per-tree entry of the static tables (all ints, so that the tables are one int array).
struct BgTreeEntry
{
    int ndm, nt;
    int mt;           // s / smin: cell side in units of the key
    int y2;           // 2*y_lo / smin
    int e;            // early_trigger_level
    int finer, fac_dn, coarser, fac_up, nseam;
    int B, D0, D1;    // ring bands: rows [0,B) keep D0 columns, rows [B,ndm) keep D1
    int ring_off;     // offset of the tree's ring within one beam's ring
    int hcn;          // Hc * nt: relative column -hcn has key time coordinate t' = mt
    int pad;
};

struct BgSegmentEntry
{
    int itree, row_lo, row_hi, lag, TC, RPP, NTC, blk0;
};

struct BgUpdateEntry
{
    int itree, row_lo, row_hi, w, blk0, nitems, pad0, pad1;
};

// Pointers into GpuBowtieGrouper::gpu_tables.
struct BgTables
{
    const BgTreeEntry *trees;
    const BgSegmentEntry *segments;
    const int *blkseg;              // tile threadblock -> index in 'segments'
    const BgUpdateEntry *updates;
    int nupdates;
};

// Per-call inputs, passed by value. The kernels declare this argument __grid_constant__, so that
// indexing it by tree reads the kernel's parameter space in place, rather than making a
// per-thread copy.
struct BgInputs
{
    const void *coarse_snr[constants::bowtie_max_trees];   // first beam of the batch, shape (ndm, nt) contiguous
    const uint *argmax_token[constants::bowtie_max_trees];
    long coarse_snr_bstride[constants::bowtie_max_trees];   // beam strides, in elements
    long argmax_token_bstride[constants::bowtie_max_trees];
};

// Per-call scalars, passed by value.
struct BgCallArgs
{
    long ichunk;
    long beam0;                // global index of the batch's first beam
    long ring_nelts_per_beam;
    int R, W, K;
    float tau;
    int tsh, ysh;
    uint tmask, ymask, emask;
};


__device__ __forceinline__ float bg_load(const float *p) { return __ldg(p); }

__device__ __forceinline__ float bg_load(const __half *p)
{
    return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *> (p))));
}

__device__ __forceinline__ ulong bg_max(ulong a, ulong b) { return (a > b) ? a : b; }


// One beam's view of one tree: where its cells are, and the constants for its keys.
template<typename T>
struct BgView
{
    const T *in_coarse_snr;        // this beam's input, shape (ndm, nt) contiguous
    const uint *in_argmax_token;
    const T *ring_coarse_snr;      // this beam's ring for this tree (layout: see bg_offset())
    const uint *ring_argmax_token;
    int ndm, nt, mt, y2, e, B, D0, D1, hcn;
    int s0, s1;               // ring slot of relative column 0, in band 0 and band 1
    int rc_lo, rc_hi;         // relative columns [rc_lo, rc_hi) hold data
};


template<typename T>
__device__ __forceinline__ BgView<T> bg_make_view(const BgTables &tab, const BgInputs &inp, const BgCallArgs &ca,
                                                  int itree, int bs, const T *ring_coarse_snr, const uint *ring_argmax_token)
{
    const BgTreeEntry &P = tab.trees[itree];

    BgView<T> v;
    v.ndm = P.ndm;
    v.nt = P.nt;
    v.mt = P.mt;
    v.y2 = P.y2;
    v.e = P.e;
    v.B = P.B;
    v.D0 = P.D0;
    v.D1 = P.D1;
    v.hcn = P.hcn;

    const T *im = reinterpret_cast<const T *> (inp.coarse_snr[itree]);
    const uint *ia = inp.argmax_token[itree];
    v.in_coarse_snr = im + bs * inp.coarse_snr_bstride[itree];
    v.in_argmax_token = ia + bs * inp.argmax_token_bstride[itree];

    long roff = (ca.beam0 + bs) * ca.ring_nelts_per_beam + P.ring_off;
    v.ring_coarse_snr = ring_coarse_snr + roff;
    v.ring_argmax_token = ring_argmax_token + roff;

    long sn = ca.ichunk * P.nt;   // global column of relative column 0
    v.s0 = int(sn % P.D0);
    v.s1 = int(sn % P.D1);
    v.rc_lo = -int(min(sn, 1L << 30));
    v.rc_hi = P.nt;
    return v;
}


// Offset of cell (row r, relative column rc) in the input (rc >= 0) or in the ring (rc < 0), or
// -1 if the cell reads as S/N 0. That is the case outside the data (before chunk 0, or after the
// current chunk), and deeper in the past than the ring keeps. (The ring keeps every
// column that a bowtie reads; deeper cells are only read to fill the rectangular tile halo.)
//
// Ring layout, for one beam and tree: rows [0,B) with D0 slots each, then rows [B,ndm) with D1
// slots each. Global column c is in slot (c mod D).

template<typename T>
__device__ __forceinline__ int bg_offset(const BgView<T> &v, int r, int rc, bool &in_ring)
{
    in_ring = (rc < 0);

    if ((rc < v.rc_lo) || (rc >= v.rc_hi))
        return -1;
    if (rc >= 0)
        return r * v.nt + rc;

    if (r < v.B) {
        if (rc < -v.D0)
            return -1;
        int slot = v.s0 + rc;
        slot += (slot < 0) ? v.D0 : 0;
        return r * v.D0 + slot;
    }

    if (rc < -v.D1)
        return -1;
    int slot = v.s1 + rc;
    slot += (slot < 0) ? v.D1 : 0;
    return v.B * v.D0 + (r - v.B) * v.D1 + slot;
}


// The key Q of cell (r, rc), or 0 if it is not a candidate (see BowtieGpuLayout). Also returns
// the cell's S/N in 'snr' (0 if the cell reads as S/N 0, see bg_offset()).
template<typename T>
__device__ __forceinline__ ulong bg_key(const BgView<T> &v, int r, int rc, const BgCallArgs &ca, float &snr)
{
    bool in_ring;
    int i = bg_offset(v, r, rc, in_ring);
    snr = 0.0f;
    if (i < 0)
        return 0;

    float s = in_ring ? bg_load(v.ring_coarse_snr + i) : bg_load(v.in_coarse_snr + i);
    snr = s;
    if (!((s >= ca.tau) && (s <= 3.402823466e38f)))   // excludes NaN and +inf
        return 0;

    uint token = in_ring ? __ldg(v.ring_argmax_token + i) : __ldg(v.in_argmax_token + i);
    if (((token >> 13) & 7u) == 0)   // Dcore field
        return 0;

    uint t2 = (2u * uint(rc + v.hcn) + 1u) * uint(v.mt);
    uint y2 = uint(v.y2) + (2u * uint(r) + 1u) * uint(v.mt);
    ulong low = (ulong(ca.tmask - t2) << ca.tsh) | (ulong(ca.ymask - y2) << ca.ysh) | ulong(ca.emask - uint(v.e));
    return (ulong(__float_as_uint(s)) << 33) | low;
}


// The key Q of cell (r, rc), or 0 if it is not a candidate.
template<typename T>
__device__ __forceinline__ ulong bg_key(const BgView<T> &v, int r, int rc, const BgCallArgs &ca)
{
    float snr;
    return bg_key(v, r, rc, ca, snr);
}


// The bits of S/N 's' if it counts toward coarse_snr_max (see "COARSE SNR MAX" in
// GpuBowtieGrouper.hpp), else 0. Only finite, positive values count. Their bit patterns are
// 1 .. 0x7f7fffff (the bits of FLT_MAX), which order like the values, so coarse_snr_max
// is a max over uints. The test is on the bits, so that flush-to-zero (--use_fast_math) can't
// drop a positive denormal.
__device__ __forceinline__ uint bg_coarse_snr_max_bits(float s)
{
    uint b = __float_as_uint(s);
    return ((b - 1u) < 0x7f7fffffu) ? b : 0u;
}


// The argmax token of a cell that bg_key() reported as a candidate.
template<typename T>
__device__ __forceinline__ uint bg_token(const BgView<T> &v, int r, int rc)
{
    bool in_ring;
    int i = bg_offset(v, r, rc, in_ring);
    return in_ring ? __ldg(v.ring_argmax_token + i) : __ldg(v.in_argmax_token + i);
}


// Ghost cell (I, J) of a coarse tree, with I < 0 (below the seam): the largest key among the
// f x f cells of the finer tree 'fv' that it covers. By rule A, a coarse cell beats all of its
// finer-tree neighbours iff it beats every ghost cell in its bowtie.
template<typename T>
__device__ __forceinline__ ulong bg_ghost(const BgView<T> &fv, int f, int I, int J, const BgCallArgs &ca)
{
    int r0 = fv.ndm + f*I;
    int c0 = f*J;
    ulong q = bg_key(fv, r0, c0, ca);

    if (f == 2) {
        q = bg_max(q, bg_key(fv, r0, c0+1, ca));
        q = bg_max(q, bg_key(fv, r0+1, c0, ca));
        q = bg_max(q, bg_key(fv, r0+1, c0+1, ca));
    }

    return q;
}


// For a cell A = (j, rc) in the top f*R rows of a finer tree with 'ndm' rows: the largest key
// over the coarser tree's cells B with B - P(A) in the bowtie. Here P(A) = (IA, JA) =
// (floor((j-ndm)/f), floor(rc/f)), and only coarse rows I >= 0 exist (the rows below are A's
// own tree, which the caller has already scanned).
template<typename T>
__device__ __forceinline__ ulong bg_seam_scan(const BgView<T> &cv, int f, int j, int ndm, int rc, int R, int W, const BgCallArgs &ca)
{
    // Arithmetic right shift is floor division by 2, also for negative values.
    int IA = (f == 2) ? ((j - ndm) >> 1) : (j - ndm);
    int JA = (f == 2) ? (rc >> 1) : rc;
    ulong q = 0;

    for (int I = 0; I <= IA + R; I++)
        for (int J = JA - W; J <= JA + (I - IA) + W; J++)
            q = bg_max(q, bg_key(cv, I, J, ca));

    return q;
}


// Top-k lists. A warp holds a list of up to K <= 32 keys sorted in decreasing order, one per
// lane (lane i holds the i-th largest, or 0 if the list has fewer entries), with a 64-bit
// payload per key. bg_topk_insert() inserts key x (warp-uniform, and distinct from the keys
// already held) into the list.

__device__ __forceinline__ void bg_topk_insert(ulong &mk, ulong &mp, ulong x, ulong xp, int lane, int K)
{
    ulong pk = __shfl_up_sync(~0u, mk, 1);
    ulong pp = __shfl_up_sync(~0u, mp, 1);
    if (lane == 0)
        pk = ~0UL;

    bool keep = (mk > x);
    bool take_x = !keep && (pk > x);
    ulong nk = keep ? mk : (take_x ? x : pk);
    ulong np = keep ? mp : (take_x ? xp : pp);

    if (lane < K) {
        mk = nk;
        mp = np;
    }
}


// Adds this warp's events (at most one per lane) to the warp's list, and counts them.
__device__ __forceinline__ void bg_warp_collect(bool ev, ulong q, ulong pay, ulong &mk, ulong &mp, uint &wcount, int lane, int K)
{
    uint bal = __ballot_sync(~0u, ev);
    wcount += __popc(bal);

    while (bal) {
        int l = __ffs(bal) - 1;
        bal &= bal - 1;
        ulong x = __shfl_sync(~0u, q, l);
        ulong xp = __shfl_sync(~0u, pay, l);
        ulong kth = __shfl_sync(~0u, mk, K-1);
        if (x > kth)
            bg_topk_insert(mk, mp, x, xp, lane, K);
    }
}


// Merges the per-warp lists s_k[w][*], s_p[w][*] (in shared memory) into one list, held in the
// calling warp's registers.
__device__ __forceinline__ void bg_merge_warp_lists(const ulong *s_k, const ulong *s_p, ulong &bk, ulong &bp, int lane, int K)
{
    for (int w = 0; w < bg_nwarps; w++) {
        for (int k = 0; k < K; k++) {
            ulong x = s_k[w * constants::bowtie_max_events + k];
            if (x == 0)
                break;
            ulong kth = __shfl_sync(~0u, bk, K-1);
            if (x > kth)
                bg_topk_insert(bk, bp, x, s_p[w * constants::bowtie_max_events + k], lane, K);
        }
    }
}


// Step kernel epilogue, called by all threads of the block. (mk, mp) is the warp's list,
// 'wcount' its number of events, and 'cg' the thread's coarse_snr_max bits (see
// bg_coarse_snr_max_bits()).
//
// The block merges its warps' lists. If the block has events, it appends its list to its beam's
// region of the scratch array, and adds its event count to the beam's counter. It also merges
// its coarse_snr_max into the beam's word (an atomic max). The last block to finish for each
// beam (detected with __threadfence() and an atomic counter) then merges all of the beam's lists,
// writes the beam's outputs, and resets the beam's words to zero for the next call.
//
// Scratch layout, in uint64 words, with nb = beams_per_batch, nl = number of tile blocks and
// nw = bg_nbeam_words:
//   [0, nw*nb)                     per beam: number of lists, number of events, number of blocks
//                                  done, coarse_snr_max bits
//   [nw*nb, nw*nb + nb*nl*K)       list keys, shape (nb, nl, K)
//   [nw*nb + nb*nl*K, ...)         list payloads, shape (nb, nl, K)

__device__ void bg_block_epilogue(ulong mk, ulong mp, uint wcount, uint cg, const BgTables &tab, const BgCallArgs &ca,
                                  uint *out_events, uint *out_nevents, float *out_coarse_snr_max, ulong *scratch)
{
    constexpr int kmax = constants::bowtie_max_events;
    __shared__ ulong s_k[bg_nwarps * kmax];
    __shared__ ulong s_p[bg_nwarps * kmax];
    __shared__ uint s_wcount[bg_nwarps];
    __shared__ uint s_cg[bg_nwarps];
    __shared__ int s_last;

    const int K = ca.K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bs = blockIdx.y;
    const long nl = gridDim.x;
    const long nb = gridDim.y;

    // Apply per-beam offsets to the scratch array.
    unsigned long long *counters = reinterpret_cast<unsigned long long *> (scratch) + bg_nbeam_words*bs;
    ulong *list_key = scratch + bg_nbeam_words*nb + bs * nl * K;               // shape (nl, K)
    ulong *list_pay = scratch + bg_nbeam_words*nb + (nb + bs) * nl * K;        // shape (nl, K)

    // Warp max of the coarse_snr_max bits.
    cg = __reduce_max_sync(~0u, cg);

    s_k[warp * kmax + lane] = (lane < K) ? mk : 0;
    s_p[warp * kmax + lane] = mp;
    if (lane == 0) {
        s_wcount[warp] = wcount;
        s_cg[warp] = cg;
    }
    __syncthreads();

    if (warp == 0) {
        uint bcount = 0;
        uint bcg = 0;
        for (int w = 0; w < bg_nwarps; w++) {
            bcount += s_wcount[w];
            bcg = max(bcg, s_cg[w]);
        }

        if (bcount > 0) {
            ulong bk = 0, bp = 0;
            bg_merge_warp_lists(s_k, s_p, bk, bp, lane, K);

            ulong slot = 0;
            if (lane == 0)
                slot = atomicAdd(counters, 1ULL);
            slot = __shfl_sync(~0u, slot, 0);

            if (lane < K) {
                list_key[slot*K + lane] = bk;
                list_pay[slot*K + lane] = bp;
            }
            if (lane == 0)
                atomicAdd(counters + 1, (unsigned long long) bcount);
        }

        // Before the __threadfence() below, so that the last block sees every block's value.
        if ((lane == 0) && (bcg != 0))
            atomicMax(counters + 3, (unsigned long long) bcg);

        __threadfence();
        if (lane == 0)
            s_last = (atomicAdd(counters + 2, 1ULL) == ulong(nl - 1));
    }

    __syncthreads();
    if (!s_last)
        return;

    // Last block for this beam: merge all lists. Each warp takes a share of the entries, and
    // a ballot against the warp's current k-th key skips most of them cheaply.
    __threadfence();
    const long n = long(atomicAdd(counters, 0ULL)) * K;
    mk = 0;
    mp = 0;
    ulong kth = 0;

    for (long i0 = warp * 32; i0 < n; i0 += bg_nthreads) {
        ulong x = (i0 + lane < n) ? __ldcg(list_key + i0 + lane) : 0;
        uint mask = __ballot_sync(~0u, x > kth);

        while (mask) {
            int l = __ffs(mask) - 1;
            mask &= mask - 1;
            ulong xl = __shfl_sync(~0u, x, l);
            if (xl > kth) {
                ulong xpl = __ldcg(list_pay + i0 + l);
                bg_topk_insert(mk, mp, xl, xpl, lane, K);
                kth = __shfl_sync(~0u, mk, K-1);
            }
        }
    }

    __syncthreads();
    s_k[warp * kmax + lane] = (lane < K) ? mk : 0;
    s_p[warp * kmax + lane] = mp;
    __syncthreads();

    if (warp != 0)
        return;

    ulong bk = 0, bp = 0;
    bg_merge_warp_lists(s_k, s_p, bk, bp, lane, K);

    // Write the beam's events. The payload is (argmax token << 32) | (itree << 24) | idm, and the
    // event's relative column is recovered from the key's time field t' = (2*(rc + hcn) + 1) * mt.
    //
    // Each event is one 16-byte store (out_events is 16-byte aligned, and each event is 4 uints),
    // since out_events may be in pinned host memory, where each store is a PCIe write. Lanes
    // 0..K-1 write K*16 contiguous bytes, fewer than one cache line per warp when K < 8, which
    // is fine at this volume (one store per event, once per beam and call).
    if (lane < K) {
        uint4 w = make_uint4(0, 0, 0, 0);

        if (bk != 0) {
            const BgTreeEntry &P = tab.trees[(bp >> 24) & 0xff];
            uint t2 = ca.tmask - uint((bk >> ca.tsh) & ca.tmask);
            int rc = int((t2 / uint(P.mt) - 1) / 2) - P.hcn;
            w = make_uint4(uint(bk >> 33), uint(bp >> 32), uint(bp), uint(rc));
        }

        // Per-block offset (beam bs), then per-thread offset (event 'lane'):
        //   before: shape (gridDim.y, K, 4), contiguous
        //   after: shape (4,), contiguous
        uint *e = out_events + (long(bs) * K + lane) * 4;
        *reinterpret_cast<uint4 *> (e) = w;
    }

    if (lane == 0) {
        out_nevents[bs] = uint(atomicExch(counters + 1, 0ULL));
        out_coarse_snr_max[bs] = __uint_as_float(uint(atomicExch(counters + 3, 0ULL)));
        atomicExch(counters, 0ULL);
        atomicExch(counters + 2, 0ULL);
    }
}


// The step kernel. Grid (nblk_tiles, beams_per_batch), bg_nthreads threads per block, and
// BowtieGpuLayout::smem_nbytes of dynamic shared memory. The minimum of 3 blocks per SM caps the
// kernel at 80 registers per thread, which was about twice as fast as the uncapped kernel on
// typical data.

template<typename T>
__global__ void __launch_bounds__(bg_nthreads, 3)
bowtie_grouper_step(BgTables tab, const __grid_constant__ BgInputs inp, BgCallArgs ca, const T *ring_coarse_snr, const uint *ring_argmax_token,
                    uint *out_events, uint *out_nevents, float *out_coarse_snr_max, ulong *scratch)
{
    extern __shared__ ulong sQ[];

    const int lane = threadIdx.x & 31;
    const int bs = blockIdx.y;
    const int R = ca.R;
    const int W = ca.W;
    const int L = R + W;

    const BgSegmentEntry seg = tab.segments[tab.blkseg[blockIdx.x]];
    const BgTreeEntry P = tab.trees[seg.itree];
    const BgView<T> V = bg_make_view(tab, inp, ca, seg.itree, bs, ring_coarse_snr, ring_argmax_token);
    const int TR = bg_cells_per_thread * seg.RPP;

    // This block's tile: rows [row0, row0+nr), relative columns [rc0, rc0 + TC).
    const int tile = blockIdx.x - seg.blk0;
    const int row0 = seg.row_lo + (tile / seg.NTC) * TR;
    const int cc0 = (tile % seg.NTC) * seg.TC;
    const int nr = min(TR, seg.row_hi - row0);
    const int rc0 = cc0 - seg.lag;

    // Thread (tx,ty) decides cells (row0 + ty + k*RPP, rc0 + tx), for k < bg_cells_per_thread.
    // Columns past nt (in a partial tile) and columns before chunk 0 are not decided.
    const int tx = threadIdx.x % seg.TC;
    const int ty = threadIdx.x / seg.TC;
    const int rc = rc0 + tx;
    const bool colok = (ty < seg.RPP) && (cc0 + tx < V.nt) && (rc >= V.rc_lo);

    ulong qA[bg_cells_per_thread];
    bool ev[bg_cells_per_thread];
    bool any = false;
    uint cg = 0;   // max over this thread's decided cells of bg_coarse_snr_max_bits()

    #pragma unroll
    for (int k = 0; k < bg_cells_per_thread; k++) {
        int j = row0 + ty + k * seg.RPP;
        bool live = colok && (ty + k * seg.RPP < nr);
        float snr = 0.0f;
        qA[k] = live ? bg_key(V, j, rc, ca, snr) : 0;
        cg = max(cg, bg_coarse_snr_max_bits(snr));
        ev[k] = false;
        any = any || (qA[k] != 0);
    }

    // Blocks with no candidates skip the rest.
    if (__syncthreads_or(any)) {
        // Fill shared memory with the keys of the tile plus a halo of R rows and L columns on
        // each side: shape (nr + 2R, TC + 2L). Rows above the tree read as zero (the coarser
        // tree is handled by bg_seam_scan() below); rows below it are ghost cells, if the tree
        // has a finer neighbour.
        const int SR = nr + 2*R;
        const int SW = seg.TC + 2*L;

        BgView<T> Vf;
        if (P.finer >= 0)
            Vf = bg_make_view(tab, inp, ca, P.finer, bs, ring_coarse_snr, ring_argmax_token);

        for (int i = threadIdx.x; i < SR * SW; i += bg_nthreads) {
            int sr = i / SW;
            int sc = i - sr * SW;
            int r = row0 - R + sr;
            int c = rc0 - L + sc;
            ulong q = 0;
            if ((r >= 0) && (r < V.ndm))
                q = bg_key(V, r, c, ca);
            else if ((r < 0) && (P.finer >= 0))
                q = bg_ghost(Vf, P.fac_dn, r, c, ca);
            sQ[i] = q;
        }

        __syncthreads();

        // A candidate is an event iff its key is the largest in its bowtie (which contains the
        // cell itself), including the coarser tree's cells for the top fac_up*R rows.
        #pragma unroll
        for (int k = 0; k < bg_cells_per_thread; k++) {
            if (qA[k] == 0)
                continue;

            const int j = row0 + ty + k * seg.RPP;
            const ulong *base = sQ + (ty + k * seg.RPP + R) * SW + (tx + L);
            ulong q = 0;

            for (int dy = -R; dy <= R; dy++) {
                const ulong *row = base + dy * SW;
                int lo = min(dy,0) - W;
                int hi = max(dy,0) + W;
                for (int dt = lo; dt <= hi; dt++)
                    q = bg_max(q, row[dt]);
            }

            if ((P.coarser >= 0) && (j >= V.ndm - P.nseam)) {
                BgView<T> Vc = bg_make_view(tab, inp, ca, P.coarser, bs, ring_coarse_snr, ring_argmax_token);
                q = bg_max(q, bg_seam_scan(Vc, P.fac_up, j, V.ndm, rc, R, W, ca));
            }

            ev[k] = (q == qA[k]);
        }
    }

    ulong mk = 0, mp = 0;
    uint wcount = 0;

    #pragma unroll
    for (int k = 0; k < bg_cells_per_thread; k++) {
        int j = row0 + ty + k * seg.RPP;
        ulong pay = 0;
        if (ev[k])
            pay = (ulong(bg_token(V, j, rc)) << 32) | (ulong(seg.itree) << 24) | ulong(j);
        bg_warp_collect(ev[k], qA[k], pay, mk, mp, wcount, lane, ca.K);
    }

    bg_block_epilogue(mk, mp, wcount, cg, tab, ca, out_events, out_nevents, out_coarse_snr_max, scratch);
}


// The ring update kernel. Grid (nupd_blk, beams_per_batch), bg_nthreads threads per block. Each
// block copies up to bg_nthreads * bg_update_items_per_thread cells of one entry of the update
// table: the newest w = min(nt, D) columns of a band of rows, into slot (global column) mod D.

template<typename T>
__global__ void __launch_bounds__(bg_nthreads)
bowtie_grouper_ring_update(BgTables tab, const __grid_constant__ BgInputs inp, BgCallArgs ca, T *__restrict__ ring_coarse_snr, uint *__restrict__ ring_argmax_token)
{
    constexpr int items_per_block = bg_nthreads * bg_update_items_per_thread;
    const int bs = blockIdx.y;

    int iu = 0;
    while ((iu + 1 < tab.nupdates) && (tab.updates[iu+1].blk0 <= int(blockIdx.x)))
        iu++;

    // Copies of the table entries, so that the compiler need not reload them after each store
    // to the ring.
    const BgUpdateEntry U = tab.updates[iu];
    const BgTreeEntry P = tab.trees[U.itree];

    // Apply per-beam offsets.
    const T *__restrict__ in_coarse_snr = reinterpret_cast<const T *> (inp.coarse_snr[U.itree]) + bs * inp.coarse_snr_bstride[U.itree];
    const uint *__restrict__ in_argmax_token = inp.argmax_token[U.itree] + bs * inp.argmax_token_bstride[U.itree];
    long roff = (ca.beam0 + bs) * ca.ring_nelts_per_beam + P.ring_off;
    ring_coarse_snr += roff;
    ring_argmax_token += roff;

    const bool band1 = (U.row_lo >= P.B);
    const int D = band1 ? P.D1 : P.D0;
    const int band_off = band1 ? (P.B * P.D0 - P.B * P.D1) : 0;   // row r starts at band_off + r*D
    const int slot0 = int((ca.ichunk * P.nt) % D);                // slot of relative column 0

    const int i0 = (blockIdx.x - U.blk0) * items_per_block;
    const int i1 = min(i0 + items_per_block, U.nitems);

    for (int i = i0 + threadIdx.x; i < i1; i += bg_nthreads) {
        int r = U.row_lo + i / U.w;
        int rc = P.nt - U.w + i % U.w;
        int dst = band_off + r * D + (slot0 + rc) % D;
        ring_coarse_snr[dst] = in_coarse_snr[r * P.nt + rc];
        ring_argmax_token[dst] = in_argmax_token[r * P.nt + rc];
    }
}


// -------------------------------------------------------------------------------------------------
//
// GpuBowtieGrouper host code.


// Builds the static tables (BowtieGpuLayout::tables), in the formats the kernels expect.
static void build_gpu_tables(const BowtieGrouperGeometry &g, BowtieGpuLayout &lay)
{
    vector<int> &tab = lay.tables;
    tab.clear();

    // Appends a struct of ints.
    auto append = [&tab](const void *p, long nbytes) {
        xassert_divisible(nbytes, long(sizeof(int)));
        const int *q = reinterpret_cast<const int *> (p);
        tab.insert(tab.end(), q, q + nbytes / sizeof(int));
    };

    lay.tab_trees = tab.size();
    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        BgTreeEntry e;
        memset(&e, 0, sizeof(e));
        e.ndm = t.ndm;
        e.nt = t.nt;
        e.mt = xdiv(t.s, g.smin);
        e.y2 = xdiv(t.y2lo, g.smin);
        e.e = t.e;
        e.finer = t.finer;
        e.fac_dn = t.fac_dn;
        e.coarser = t.coarser;
        e.fac_up = t.fac_up;
        e.nseam = t.nseam;
        e.B = lay.band_B[itree];
        e.D0 = lay.band_D0[itree];
        e.D1 = lay.band_D1[itree];
        e.ring_off = lay.ring_off[itree];
        e.hcn = lay.Hc * t.nt;
        append(&e, sizeof(e));
    }

    lay.tab_segments = tab.size();
    for (const BowtieGpuLayout::Segment &s: lay.segments) {
        BgSegmentEntry e = { int(s.itree), int(s.row_lo), int(s.row_hi), int(s.lag), int(s.TC), int(s.RPP), int(s.NTC), int(s.blk0) };
        append(&e, sizeof(e));
    }

    lay.tab_blkseg = tab.size();
    for (long iseg = 0; iseg < long(lay.segments.size()); iseg++)
        for (long i = 0; i < lay.segments[iseg].nblk; i++)
            tab.push_back(iseg);

    lay.tab_updates = tab.size();
    for (const BowtieGpuLayout::Update &u: lay.updates) {
        BgUpdateEntry e = { int(u.itree), int(u.row_lo), int(u.row_hi), int(u.w), int(u.blk0), int(u.nitems), 0, 0 };
        append(&e, sizeof(e));
    }

    // Struct entries are read as 4-byte aligned structs of ints.
    static_assert(sizeof(BgTreeEntry) == 16 * sizeof(int));
    static_assert(sizeof(BgSegmentEntry) == 8 * sizeof(int));
    static_assert(sizeof(BgUpdateEntry) == 8 * sizeof(int));
}


shared_ptr<GpuBowtieGrouper> GpuBowtieGrouper::create(const GpuGrouperBase::Params &params, long nevent_slots)
{
    xassert_ge(nevent_slots, 0L);

    // Note: can't use make_shared since the constructor is protected.
    return shared_ptr<GpuBowtieGrouper> (new GpuBowtieGrouper(params, nevent_slots));
}


GpuBowtieGrouper::GpuBowtieGrouper(const GpuGrouperBase::Params &params, long nevent_slots_) :
    GpuGrouperBase(params)
{
    // The base class constructor has checked the plan pointer, cuda_device_id and the metadata
    // (if any), and set grouper_config, ntrees and the beam layout.
    BowtieGrouperParams bp = validate_config(grouper_config, plan.get());
    xassert_ge(nevent_slots_, 0L);

    // cudaFuncSetAttribute() below, and the CUDA events that CudaEventRingbuf creates (at the
    // end of this constructor), apply to the current device.
    ksgpu::CudaSetDevice set_device(cuda_device_id);

    this->max_events_per_beam = bp.max_events_per_beam;
    this->snr_threshold = bp.snr_threshold;
    this->dtype = plan->dtype;
    this->nevent_slots = (nevent_slots_ > 0) ? nevent_slots_ : (4 * nbatches);
    this->geometry = make_shared<BowtieGrouperGeometry> (*plan, bp.dm_reach, bp.waist_bins);
    this->layout = make_shared<BowtieGpuLayout> (*geometry);
    build_gpu_tables(*geometry, *layout);
    this->flush_nchunks = geometry->flush_nchunks;
    this->ring_nelts_per_beam = layout->ring_nelts_per_beam;

    long K = max_events_per_beam;
    this->zeroed_scratch_nelts = bg_nbeam_words * beams_per_batch + 2 * beams_per_batch * layout->nblk_tiles * K;

    // Shared memory. The attribute is per-kernel (shared by all GpuBowtieGrouper instances on
    // the device), so we set it to the largest value that any instance can need, not to this
    // instance's requirement.
    bool fp32 = (dtype == Dtype::native<float>());
    const void *kernel = fp32 ? (const void *) bowtie_grouper_step<float> : (const void *) bowtie_grouper_step<__half>;

    cudaFuncAttributes attr;
    CUDA_CALL(cudaFuncGetAttributes(&attr, kernel));
    xassert_le(long(attr.sharedSizeBytes), bg_static_shmem_bound);
    long smem_max = constants::cuda_max_dynamic_shmem_bytes - attr.sharedSizeBytes;
    xassert_le(layout->smem_nbytes, smem_max);
    CUDA_CALL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));

    // Resource tracking. The step kernel's input and history reads are estimated as one read of
    // each tile's halo-padded rectangle, which is an overestimate on sparse data (blocks with no
    // candidates read only their tile). Its outputs go to the host event ring.
    long ST = xdiv(dtype.nbits, 8);
    long step_bytes = 0;
    for (const BowtieGpuLayout::Segment &s: layout->segments) {
        long TR = bg_cells_per_thread * s.RPP;
        long nr = std::min(TR, s.row_hi - s.row_lo);
        step_bytes += s.nblk * (nr + 2*geometry->R) * (s.TC + 2*geometry->L) * (ST + 4);
    }

    long update_bytes = 0;
    for (const BowtieGpuLayout::Update &u: layout->updates)
        update_bytes += 2 * u.nitems * (ST + 4);   // read inputs, write ring

    resource_tracker.add_kernel("bowtie_grouper_step", beams_per_batch * step_bytes);
    resource_tracker.add_kernel("bowtie_grouper_ring_update", beams_per_batch * update_bytes);
    resource_tracker.add_hmem_bw("bowtie_host_events", beams_per_batch * (K*16 + 8));
    resource_tracker.add_gmem_footprint("bowtie_ring_coarse_snr", total_beams * ring_nelts_per_beam * ST, true);
    resource_tracker.add_gmem_footprint("bowtie_ring_argmax_token", total_beams * ring_nelts_per_beam * 4, true);
    resource_tracker.add_gmem_footprint("bowtie_tables", long(layout->tables.size()) * 4, true);
    resource_tracker.add_hmem_footprint("bowtie_host_events", nevent_slots * beams_per_batch * K * 16, true);
    resource_tracker.add_hmem_footprint("bowtie_host_nevents", nevent_slots * beams_per_batch * 4, true);
    resource_tracker.add_hmem_footprint("bowtie_host_coarse_snr_max", nevent_slots * beams_per_batch * 4, true);

    // Consumers: see the declaration of 'evrb'. For max_size, see the record() in
    // _process_batch(). Created in the constructor body, after 'set_device' (a member
    // initializer would run before it).
    this->evrb = make_shared<CudaEventRingbuf> ("bowtie", /*nconsumers=*/ 2, /*max_size=*/ std::max(nbatches, nevent_slots));
}


GpuBowtieGrouper::~GpuBowtieGrouper()
{
    this->stop();

    // Synchronize with allocate(), which publishes the thread handle under the mutex. Join with
    // the mutex released, since the event thread takes it.
    { std::lock_guard<std::mutex> lock(mutex); }

    if (worker.joinable())
        worker.join();
}


void GpuBowtieGrouper::_on_stop(std::exception_ptr e) const
{
    // Wakes a process_batch() waiting for a host slot, and the event thread if it is waiting
    // for a call's record() (but not if it is parked in cudaEventSynchronize(), see the
    // declaration of 'worker').
    slot_cv.notify_all();
    record_cv.notify_all();

    // Makes every later evrb call throw.
    evrb->stop(e);
}


// True if 'p' points to pinned host memory which a kernel can write through the same pointer:
// allocated by (or registered with) the CUDA runtime, with device pointer == host pointer,
// as seen from the current device. A kernel write to any other host pointer is an
// illegal-address error on a driver without HMM, which kills the CUDA context (and with HMM,
// it works, slowly).
static bool is_kernel_writable_host_memory(const void *p)
{
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
        cudaGetLastError();   // clear the (non-sticky) error
        return false;
    }
    return (attr.type == cudaMemoryTypeHost) && (attr.devicePointer == p);
}


void GpuBowtieGrouper::allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    try {
        _allocate(gpu_allocator, host_allocator);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuBowtieGrouper::_allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    // Double-call guard, set at entry: checking is_allocated (set at the end) instead would let
    // two concurrent calls both pass, and the second assignment to the joinable 'worker' would
    // be std::terminate. Never reset: any throw stops the object.
    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuBowtieGrouper::allocate");
        if (allocate_called)
            throw runtime_error("GpuBowtieGrouper: double call to allocate()");
        allocate_called = true;
    }

    ksgpu::CudaSetDevice set_device(cuda_device_id);

    if (!(gpu_allocator.aflags & af_gpu))
        throw runtime_error("GpuBowtieGrouper::allocate(): gpu_allocator.aflags must contain af_gpu");
    if (!(gpu_allocator.aflags & af_zero))
        throw runtime_error("GpuBowtieGrouper::allocate(): gpu_allocator.aflags must contain af_zero");
    if (!(host_allocator.aflags & af_rhost))
        throw runtime_error("GpuBowtieGrouper::allocate(): host_allocator.aflags must contain af_rhost");

    // GPU side: the history ring (which must start zeroed) and the static tables.
    long gpu_nbytes_before = gpu_allocator.get_nbytes_allocated();

    this->ring_coarse_snr = gpu_allocator.allocate_array<void> (dtype, {total_beams, ring_nelts_per_beam});
    this->ring_argmax_token = gpu_allocator.allocate_array<uint> ({total_beams, ring_nelts_per_beam});

    long ntab = layout->tables.size();
    Array<int> host_tables({ntab}, af_uhost);
    memcpy(host_tables.data, layout->tables.data(), ntab * sizeof(int));
    this->gpu_tables = gpu_allocator.allocate_array<int> ({ntab});
    this->gpu_tables.fill(host_tables);

    long gpu_nbytes_allocated = gpu_allocator.get_nbytes_allocated() - gpu_nbytes_before;
    xassert_eq(gpu_nbytes_allocated, resource_tracker.get_gmem_footprint());

    // Host side: the host event ring. The footprint check is an inequality, since other threads
    // may carve from the host allocator concurrently (e.g. FrbServer shares it).
    long K = max_events_per_beam;
    long host_nbytes_before = host_allocator.get_nbytes_allocated();

    this->host_events = host_allocator.allocate_array<uint> ({nevent_slots, beams_per_batch, K, 4});
    this->host_nevents = host_allocator.allocate_array<uint> ({nevent_slots, beams_per_batch});
    this->host_coarse_snr_max = host_allocator.allocate_array<float> ({nevent_slots, beams_per_batch});

    long host_nbytes_allocated = host_allocator.get_nbytes_allocated() - host_nbytes_before;
    xassert_ge(host_nbytes_allocated, resource_tracker.get_hmem_footprint());

    // The kernels write the host event ring directly, through its host pointer.
    for (const void *p: { (const void *) host_events.data, (const void *) host_nevents.data, (const void *) host_coarse_snr_max.data }) {
        if (!is_kernel_writable_host_memory(p))
            throw runtime_error("GpuBowtieGrouper::allocate(): the host_allocator's memory is not pinned memory"
                                " that the GPU can write through its host pointer (expected memory allocated with"
                                " cudaHostAlloc() or registered with cudaHostRegister())");
    }

    // Publish is_allocated and spawn the event thread in one critical section (see "Spawning,
    // joining, and teardown" in notes/cpp.md). The stopped-recheck covers a stop() that lands
    // during the allocations above. Holding the lock across the spawn is safe, since we never
    // wait on the thread.
    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuBowtieGrouper::allocate");
        this->is_allocated = true;
        this->worker = std::thread(&GpuBowtieGrouper::worker_main, this);
    }
}


void GpuBowtieGrouper::_launch_kernels(const vector<Array<void>> &coarse_snr, const vector<Array<uint>> &argmax_token,
                                       const Array<ulong> &zeroed_scratch, const Array<uint> &out_events, const Array<uint> &out_nevents,
                                       const Array<float> &out_coarse_snr_max, long ichunk, long ibatch, cudaStream_t stream)
{
    long K = max_events_per_beam;

    xassert(is_allocated);
    xassert_shape_eq(out_events, ({beams_per_batch, K, 4}));
    xassert_shape_eq(out_nevents, ({beams_per_batch}));
    xassert_shape_eq(out_coarse_snr_max, ({beams_per_batch}));
    xassert_shape_eq(zeroed_scratch, ({zeroed_scratch_nelts}));
    xassert(zeroed_scratch.on_gpu() && zeroed_scratch.is_fully_contiguous());

    // The outputs may be on the GPU, or in pinned host memory, which the kernel writes directly.
    xassert(out_events.on_gpu() || (out_events.aflags & af_rhost));
    xassert(out_nevents.on_gpu() || (out_nevents.aflags & af_rhost));
    xassert(out_coarse_snr_max.on_gpu() || (out_coarse_snr_max.aflags & af_rhost));
    xassert(out_events.is_fully_contiguous() && out_nevents.is_fully_contiguous() && out_coarse_snr_max.is_fully_contiguous());

    // bg_block_epilogue() writes each event with one 16-byte store.
    xassert_eq(reinterpret_cast<uintptr_t> (out_events.data) % 16, uintptr_t(0));

    BgInputs inp;
    memset(&inp, 0, sizeof(inp));

    xassert_eq(long(coarse_snr.size()), ntrees);
    xassert_eq(long(argmax_token.size()), ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const Array<void> &m = coarse_snr[itree];
        const Array<uint> &a = argmax_token[itree];

        // Each beam's (ndm, nt) block must be contiguous.
        xassert(m.slice(0,0).is_fully_contiguous());
        xassert(a.slice(0,0).is_fully_contiguous());

        inp.coarse_snr[itree] = m.data;
        inp.argmax_token[itree] = a.data;
        inp.coarse_snr_bstride[itree] = m.strides[0];
        inp.argmax_token_bstride[itree] = a.strides[0];
    }

    const BowtieGpuLayout &lay = *layout;
    const int *tp = gpu_tables.data;

    BgTables tab;
    tab.trees = reinterpret_cast<const BgTreeEntry *> (tp + lay.tab_trees);
    tab.segments = reinterpret_cast<const BgSegmentEntry *> (tp + lay.tab_segments);
    tab.blkseg = tp + lay.tab_blkseg;
    tab.updates = reinterpret_cast<const BgUpdateEntry *> (tp + lay.tab_updates);
    tab.nupdates = lay.updates.size();

    BgCallArgs ca;
    ca.ichunk = ichunk;
    ca.beam0 = ibatch * beams_per_batch;
    ca.ring_nelts_per_beam = ring_nelts_per_beam;
    ca.R = geometry->R;
    ca.W = geometry->W;
    ca.K = K;
    ca.tau = float(snr_threshold);
    ca.tsh = lay.tsh;
    ca.ysh = lay.ysh;
    ca.tmask = lay.tmask;
    ca.ymask = lay.ymask;
    ca.emask = lay.emask;

    dim3 step_grid = { uint(lay.nblk_tiles), uint(beams_per_batch), 1 };
    dim3 update_grid = { uint(lay.nupd_blk), uint(beams_per_batch), 1 };

    if (dtype == Dtype::native<float>()) {
        bowtie_grouper_step<float> <<< step_grid, bg_nthreads, lay.smem_nbytes, stream >>>
            (tab, inp, ca, (const float *) ring_coarse_snr.data, ring_argmax_token.data, out_events.data, out_nevents.data,
             out_coarse_snr_max.data, zeroed_scratch.data);
        CUDA_PEEK("bowtie_grouper_step<float>");
        bowtie_grouper_ring_update<float> <<< update_grid, bg_nthreads, 0, stream >>>
            (tab, inp, ca, (float *) ring_coarse_snr.data, ring_argmax_token.data);
        CUDA_PEEK("bowtie_grouper_ring_update<float>");
    }
    else {
        bowtie_grouper_step<__half> <<< step_grid, bg_nthreads, lay.smem_nbytes, stream >>>
            (tab, inp, ca, (const __half *) ring_coarse_snr.data, ring_argmax_token.data, out_events.data, out_nevents.data,
             out_coarse_snr_max.data, zeroed_scratch.data);
        CUDA_PEEK("bowtie_grouper_step<__half>");
        bowtie_grouper_ring_update<__half> <<< update_grid, bg_nthreads, 0, stream >>>
            (tab, inp, ca, (__half *) ring_coarse_snr.data, ring_argmax_token.data);
        CUDA_PEEK("bowtie_grouper_ring_update<__half>");
    }
}


void GpuBowtieGrouper::_start_call(Mode m, const char *method_name)
{
    std::lock_guard<std::mutex> lock(mutex);
    _throw_if_stopped(method_name);

    if (!is_allocated)
        throw runtime_error(string(method_name) + "() called before allocate()");

    if (mode == Mode::unset)
        mode = m;
    else if (mode != m)
        throw runtime_error(string(method_name) + "(): the low-level call (process_batch_raw()) and"
                            " the pipeline calls (process_batch(), flush()) can't be mixed on one GpuBowtieGrouper");

    if ((m == Mode::pipeline) && !xmd)
        throw runtime_error(string(method_name) + "(): requires GpuGrouperBase::Params::xmd, to convert events"
                            " to physical units (the low-level call process_batch_raw() doesn't)");
}


// The call's kernels write host slot (seq_id % nevent_slots), and the event thread converts the
// slot once the kernels have finished (_worker_main()). The order of the steps below matters,
// see comments.
void GpuBowtieGrouper::_process_batch(const FrbSnrMap &batch, long seq_id,
                                      const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    const char *method_name = "GpuBowtieGrouper::process_batch";

    // A kernel launched into a stream of another device fails, so a caller whose current device
    // differs (e.g. python) needs this. (The stream must belong to cuda_device_id.)
    ksgpu::CudaSetDevice set_device(cuda_device_id);

    _start_call(Mode::pipeline, method_name);

    long ichunk = seq_id / nbatches;
    long ibatch = seq_id % nbatches;
    long slot = seq_id % nevent_slots;

    // Back-pressure. The kernels below write host slot 'slot', so the event thread must have
    // converted its previous contents (call seq_id - nevent_slots). This blocks only if the event
    // thread is nevent_slots calls behind.
    {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            _throw_if_stopped(method_name);
            if (seq_id - nconsumed < nevent_slots)
                break;
            slot_cv.wait(lock);
        }
    }

    // History order: the previous chunk's call for this batch updates the history ring that
    // this call reads, and may have run on another stream. A no-op for the first chunk. Never
    // blocks the host: that call has already recorded its event (calls are serialized, and in
    // order).
    evrb->wait(stream, seq_id - nbatches, /*blocking=*/ false);

    _launch_kernels(batch.coarse_snr, batch.argmax_token, zeroed_scratch, host_events.slice(0, slot),
                    host_nevents.slice(0, slot), host_coarse_snr_max.slice(0, slot), ichunk, ibatch, stream);

    // blocking=false, although one consumer (the event thread) is on another thread
    // (notes/cuda_event_ringbuf.md recommends blocking=true then), because the ring can't
    // overflow: when call seq_id records, consumer (1) has consumed seq_id - nbatches (the
    // wait() above), and the event thread has consumed at least seq_id - nevent_slots (the
    // back-pressure wait above). So at most max(nbatches, nevent_slots) = evrb->max_size events
    // are in the ring.
    evrb->record(stream, seq_id, /*blocking=*/ false);

    // The event thread waits for this, before its (non-blocking) evrb->synchronize(seq_id).
    {
        std::lock_guard<std::mutex> lock(mutex);
        nrecorded = seq_id + 1;
    }

    // notify_one is sound: the event thread is the only waiter.
    record_cv.notify_one();
}


void GpuBowtieGrouper::_end_of_stream()
{
    // Every call has recorded by now: flush() makes its calls on the caller's thread, and
    // returns from each one after its record().
    {
        std::lock_guard<std::mutex> lock(mutex);
        nseq_end = nrecorded;
    }

    record_cv.notify_all();
}


void GpuBowtieGrouper::process_batch_raw(const FrbSnrMap &batch, const Array<ulong> &zeroed_scratch,
                                         const Array<uint> &out_events, const Array<uint> &out_nevents,
                                         const Array<float> &out_coarse_snr_max, cudaStream_t stream)
{
    const char *method_name = "GpuBowtieGrouper::process_batch_raw";

    try {
        // See _process_batch().
        ksgpu::CudaSetDevice set_device(cuda_device_id);

        long seq_id = _check_batch(batch);
        _advance_seq_id(seq_id, method_name);
        _start_call(Mode::raw, method_name);
        _launch_kernels(batch.coarse_snr, batch.argmax_token, zeroed_scratch, out_events, out_nevents,
                        out_coarse_snr_max, seq_id / nbatches, seq_id % nbatches, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


// -------------------------------------------------------------------------------------------------
//
// The event thread, and event conversion.


void GpuBowtieGrouper::worker_main()
{
    try {
        // Returns at the end of the stream (see _end_of_stream()), and otherwise exits by
        // throwing once stopped (from _throw_if_stopped(), or from an evrb call).
        _worker_main();
    } catch (...) {
        stop(std::current_exception());
    }
}


void GpuBowtieGrouper::_worker_main()
{
    // Otherwise a CUDA call on this thread could create a context on device 0.
    CUDA_CALL(cudaSetDevice(cuda_device_id));

    for (long seq_id = 0; ; seq_id++) {
        // Waits for call seq_id to record its evrb event, or for the end of the stream.
        {
            std::unique_lock<std::mutex> lock(mutex);
            for (;;) {
                _throw_if_stopped("GpuBowtieGrouper::_worker_main");
                if (seq_id < nrecorded)
                    break;
                if (seq_id == nseq_end) {
                    lock.unlock();
                    _finish_events();
                    return;
                }
                record_cv.wait(lock);
            }
        }

        // Waits for the call's kernels. The event has been recorded, so this waits only for the
        // GPU (in cudaEventSynchronize(), see the declaration of 'worker').
        evrb->synchronize(seq_id, /*blocking=*/ false);

        long slot = seq_id % nevent_slots;
        long ichunk = seq_id / nbatches;
        long ibatch = seq_id % nbatches;

        // Everything is copied out of the slot here, before the slot is released below.
        vector<BowtieEvent> events = unpack_events(host_events.slice(0, slot), ichunk, ibatch);
        FrbEventList list = to_event_list(events, host_coarse_snr_max.slice(0, slot), ichunk, ibatch);

        long ndropped = 0;
        for (long b = 0; b < beams_per_batch; b++)
            ndropped += std::max(long(host_nevents.at({slot,b})) - max_events_per_beam, 0L);

        {
            std::lock_guard<std::mutex> lock(mutex);
            nconsumed = seq_id + 1;
            num_events_dropped += ndropped;
        }

        // notify_all, although at most one thread waits (process_batch() calls are serialized),
        // so it costs nothing extra.
        slot_cv.notify_all();

        // The sifter client (which doesn't block), or the unbounded queue.
        _put_events(list);
    }
}


FrbEventList GpuBowtieGrouper::to_event_list(const vector<BowtieEvent> &events, const Array<float> &coarse_snr_max,
                                             long ichunk, long ibatch) const
{
    if (!xmd)
        throw runtime_error("GpuBowtieGrouper::to_event_list(): requires GpuGrouperBase::Params::xmd");

    xassert_ge(ichunk, 0L);
    xassert((ibatch >= 0) && (ibatch < nbatches));
    xassert_shape_eq(coarse_snr_max, ({beams_per_batch}));
    xassert(coarse_snr_max.on_host());

    long n = events.size();
    long b0 = ibatch * beams_per_batch;
    long b1 = b0 + beams_per_batch;

    Array<long> itree({n}, af_uhost);
    Array<long> ibeam({n}, af_uhost);
    Array<long> idm({n}, af_uhost);
    Array<long> it({n}, af_uhost);
    Array<uint> argmax_token({n}, af_uhost);
    Array<double> snr({n}, af_uhost);

    for (long i = 0; i < n; i++) {
        const BowtieEvent &e = events[i];
        xassert((e.ibeam >= b0) && (e.ibeam < b1));
        itree.data[i] = e.itree;
        ibeam.data[i] = e.ibeam;
        idm.data[i] = e.idm;
        it.data[i] = e.it;
        argmax_token.data[i] = e.argmax_token;
        snr.data[i] = e.snr;   // float32 -> float64 (exact)
    }

    Array<double> cg({beams_per_batch}, af_uhost);
    for (long b = 0; b < beams_per_batch; b++)
        cg.data[b] = coarse_snr_max.at({b});   // float32 -> float64 (exact)

    FrbEventList ret = FrbEventList::from_dedisperser_output(*plan, *xmd, initial_chunk, itree, ibeam, idm, it, argmax_token, snr);
    ret.set_coverage(ichunk + initial_chunk, b0, b1, cg);
    return ret;
}


long GpuBowtieGrouper::get_num_events_dropped() const
{
    // Stopped-tolerant accessor: deliberately no _throw_if_stopped().
    std::lock_guard<std::mutex> lock(mutex);
    return num_events_dropped;
}


vector<BowtieEvent> GpuBowtieGrouper::unpack_events(const Array<uint> &out_events, long ichunk, long ibatch) const
{
    long K = max_events_per_beam;
    xassert_shape_eq(out_events, ({beams_per_batch, K, 4}));
    xassert(out_events.on_host());
    xassert((ibatch >= 0) && (ibatch < nbatches));

    vector<BowtieEvent> ret;

    for (long b = 0; b < beams_per_batch; b++) {
        for (long i = 0; i < K; i++) {
            uint w0 = out_events.at({b,i,0});
            uint w2 = out_events.at({b,i,2});
            if (w0 == 0)
                break;   // unused slot (an event's S/N is positive)

            BowtieEvent e;
            e.ibeam = ibatch * beams_per_batch + b;
            memcpy(&e.snr, &w0, sizeof(float));
            e.argmax_token = out_events.at({b,i,1});
            e.itree = w2 >> 24;
            e.idm = w2 & 0xffffff;
            xassert(e.itree < ntrees);
            e.it = long(int(out_events.at({b,i,3}))) + ichunk * geometry->trees[e.itree].nt;
            ret.push_back(e);
        }
    }

    return ret;
}


// -------------------------------------------------------------------------------------------------
//
// GpuBowtieGrouper::test_random()


namespace {

struct BowtieTestInstance
{
    shared_ptr<DedispersionPlan> plan;   // a "minimal" plan, whose config has a bowtie grouper
    BowtieGrouperParams bp;              // its params
    long nchunks = 0;
    long nstreams = 0;

    // Input data, drawn below. Per tree: whole-stream maps of shape
    // (total_beams, ndm_out, nchunks * nt_out). For float16 configs, the values are float16
    // values converted exactly to float32.
    string mode;
    vector<Array<float>> coarse_snr;
    vector<Array<uint>> argmax_token;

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


// Places isolated pairs of candidates (A, B), where B is at an extreme offset in A's footprint:
// on the edge of the bowtie or just outside it, sometimes across a DM seam. A is often in the
// first column that some call decides, so that B is as deep in the history as any read goes.
// B's S/N is A's, or one discrete level above or below, so whether A and B suppress each other
// depends only on whether they are neighbours (and on the order). Random blobs rarely isolate a
// single footprint edge like this, so these pairs are what test the exact edges of the
// footprint and of the history ring. 'levels' must be sorted, with levels[2:] all >= tau.
static void add_random_pairs(BowtieTestInstance &ti, const BowtieGrouperGeometry &g, long total_beams,
                             const vector<float> &levels, long npairs)
{
    long R = g.R, W = g.W;
    long nlevels = levels.size();

    for (long ipair = 0; ipair < npairs; ipair++) {
        long ibeam = rand_int(0, total_beams);
        long ta = rand_int(0, g.ntrees);
        const BowtieGrouperGeometry::Tree &A = g.trees[ta];

        // Which tree B is in: 0 = the same tree, 1 = the finer tree, 2 = the coarser tree.
        int kind = rand_int(0,3);
        if (((kind == 1) && ((A.finer < 0) || (R == 0))) || ((kind == 2) && (A.coarser < 0)))
            kind = 0;

        // A's row. If B is in the finer tree, A is in its tree's bottom R rows; if B is in the
        // coarser tree, A is in the top fac_up*R rows.
        long ja = rand_int(0, A.ndm);
        if (kind == 1)
            ja = rand_bool() ? 0 : rand_int(0, std::min(R, A.ndm));
        else if (kind == 2)
            ja = A.ndm - 1 - rand_int(0, std::max(A.nseam, 1L));

        long ncols_a = ti.nchunks * A.nt;
        long ita = rand_int(0, ncols_a);
        if (rand_bool())
            ita = rand_int(1, ti.nchunks + 1) * A.nt - g.lag(ta, ja);   // first column decided by some call

        // The bowtie offset (dy,dt): from A to B (kind 0), from A to P(B) (kind 1), or from P(A)
        // to B (kind 2). It is on an edge of the bowtie, and sometimes one step outside.
        long dy = rand_element({ -R, R, rand_int(-R, R+1) });
        if ((kind == 0) && (std::abs(dy) == R) && rand_bool(0.1))
            dy += (dy < 0) ? -1 : 1;
        if (kind == 1)
            dy = rand_bool() ? -R : (-1 - ja - rand_int(0, R - ja));   // P(B) has row ja+dy in [-R,-1]
        if (kind == 2)
            dy = std::max(dy, -floor_div(ja - A.ndm, A.fac_up));       // B's row >= 0

        long lo = std::min(0L,dy) - W;
        long hi = std::max(0L,dy) + W;
        long dt = rand_bool() ? lo : hi;
        if (rand_bool(0.25))
            dt += (dt == lo) ? -1 : 1;

        long tb, jb, itb;

        if (kind == 0) {
            tb = ta;
            jb = ja + dy;
            itb = ita + dt;
        }
        else if (kind == 1) {
            long f = A.fac_dn;
            tb = A.finer;
            jb = g.trees[tb].ndm + f * (ja + dy) + rand_int(0,f);
            itb = f * (ita + dt) + (rand_bool() ? 0 : rand_int(0,f));
        }
        else {
            tb = A.coarser;
            jb = floor_div(ja - A.ndm, A.fac_up) + dy;
            itb = floor_div(ita, A.fac_up) + dt;
        }

        const BowtieGrouperGeometry::Tree &B = g.trees[tb];
        if ((ita < 0) || (ita >= ncols_a) || (jb < 0) || (jb >= B.ndm) || (itb < 0) || (itb >= ti.nchunks * B.nt))
            continue;

        long ia = rand_int(2, nlevels);
        long ib = std::clamp(ia + rand_int(-1,2), 2L, nlevels - 1);
        ti.coarse_snr[ta].at({ibeam, ja, ita}) = levels[ia];
        ti.coarse_snr[tb].at({ibeam, jb, itb}) = levels[ib];

        // Valid argmax tokens (nonzero Dcore field).
        uint &tok_a = ti.argmax_token[ta].at({ibeam, ja, ita});
        uint &tok_b = ti.argmax_token[tb].at({ibeam, jb, itb});
        tok_a = (tok_a & ~(7u << 13)) | (uint(rand_int(1,8)) << 13);
        tok_b = (tok_b & ~(7u << 13)) | (uint(rand_int(1,8)) << 13);
    }
}


// Fills the whole-stream maps. A mixture of the cases that matter for the grouper: exact ties
// (discrete S/N levels, plateaus, all-equal maps), blobs placed on seam rows and chunk edges,
// isolated pairs on the edges of each other's footprint, invalid argmax tokens, and non-finite
// or negative S/N.
static void make_random_data(BowtieTestInstance &ti, const BowtieGrouperGeometry &g, long total_beams, bool fp16)
{
    std::mt19937 &rng = default_rng();
    float tau = float(ti.bp.snr_threshold);

    double u = rand_uniform();
    ti.mode = (u < 0.7) ? "mixed" : (u < 0.8) ? "allequal" : (u < 0.9) ? "twolevel" : "storm";

    // Discrete levels, for exact ties. They are sorted: levels[0] = levels[1] is tau rounded to
    // the dtype (exactly at the threshold when tau is representable), and levels[2:] are all
    // >= tau (since 1/128 is more than float16's rounding error).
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

    ti.coarse_snr.resize(g.ntrees);
    ti.argmax_token.resize(g.ntrees);

    for (long itree = 0; itree < g.ntrees; itree++) {
        const BowtieGrouperGeometry::Tree &t = g.trees[itree];
        long ncols = ti.nchunks * t.nt;
        Array<float> &coarse_snr = ti.coarse_snr[itree];
        Array<uint> &argmax_token = ti.argmax_token[itree];
        coarse_snr = Array<float> ({total_beams, t.ndm, ncols}, af_uhost | af_zero);
        argmax_token = Array<uint> ({total_beams, t.ndm, ncols}, af_uhost | af_zero);

        for (long i = 0; i < coarse_snr.size; i++) {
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
            coarse_snr.data[i] = x;
            argmax_token.data[i] = rng();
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
                    float &s = coarse_snr.at({ibeam,r,c});
                    s = std::max(s, float(x));
                }
            }
        }

        // Invalid argmax tokens (Dcore field 0), and special S/N values.
        for (long i = 0; i < coarse_snr.size; i++) {
            uint dcore = rand_bool(p_invalid) ? 0 : rand_int(1,8);
            argmax_token.data[i] = (argmax_token.data[i] & ~(7u << 13)) | (dcore << 13);

            if (rand_bool(p_special)) {
                float specials[4] = { NAN, INFINITY, -INFINITY, -20.0f * tau };
                coarse_snr.data[i] = specials[rand_int(0,4)];
            }

            coarse_snr.data[i] = round_to_dtype(coarse_snr.data[i], fp16);
        }
    }

    if (ti.mode == "mixed")
        add_random_pairs(ti, g, total_beams, levels, total_beams * rand_int(0, 61));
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

        // Grouper params, drawn last, since their limits depend on the tree geometry.
        DedispersionPlan plan0(config, DedispersionPlan::Params::minimal());
        config.grouper = GpuBowtieGrouper::make_random_config(plan0);

        ti.plan = make_shared<DedispersionPlan> (config, DedispersionPlan::Params::minimal());
        ti.bp = GpuBowtieGrouper::validate_config(config.grouper, ti.plan.get());
        BowtieGrouperGeometry g(*ti.plan, ti.bp.dm_reach, ti.bp.waist_bins);
        BowtieGpuLayout layout(g);
        ti.nchunks = layout.Hc + rand_int(1,5);   // so that every ring band wraps around

        if (test_cost(g, config.beams_per_gpu, ti.nchunks) > cost_budget)
            continue;   // redraw the config

        ti.nstreams = rand_int(1,3);
        make_random_data(ti, g, config.beams_per_gpu, (config.dtype == Dtype::native<__half>()));
        return ti;
    }
}


void BowtieTestInstance::print(ostream &os) const
{
    BowtieGrouperGeometry g(*plan, bp.dm_reach, bp.waist_bins);

    os << "GpuBowtieGrouper::test_random(): dtype=" << plan->dtype
       << ", dm_reach=" << bp.dm_reach << ", waist_bins=" << bp.waist_bins
       << ", max_events_per_beam=" << bp.max_events_per_beam
       << ", snr_threshold=" << bp.snr_threshold
       << ", total_beams=" << plan->beams_per_gpu << ", beams_per_batch=" << plan->beams_per_batch
       << ", nchunks=" << nchunks << ", flush_nchunks=" << g.flush_nchunks << ", nstreams=" << nstreams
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


// Rearranges a whole-stream map of shape (total_beams, ndm, nchunks*nt) into a host array of
// shape (nchunks, total_beams, ndm, nt) if 'chunk_major', or (total_beams, nchunks, ndm, nt)
// otherwise. One chunk of one batch is then a slice with beam stride (ndm*nt) or
// (nchunks*ndm*nt) respectively.
template<typename T>
static Array<T> chunked_layout(const Array<T> &whole, long nchunks, long nt, bool chunk_major)
{
    long nbeams = whole.shape[0];
    long ndm = whole.shape[1];
    xassert_eq(whole.shape[2], nchunks * nt);

    Array<T> h;
    if (chunk_major)
        h = Array<T> ({nchunks, nbeams, ndm, nt}, af_uhost);
    else
        h = Array<T> ({nbeams, nchunks, ndm, nt}, af_uhost);

    for (long b = 0; b < nbeams; b++)
        for (long c = 0; c < nchunks; c++)
            for (long i = 0; i < ndm; i++)
                for (long j = 0; j < nt; j++)
                    (chunk_major ? h.at({c,b,i,j}) : h.at({b,c,i,j})) = whole.at({b, i, c*nt + j});

    return h;
}


// One chunk of one batch, from an array made by chunked_layout(): shape (bpb, ndm, nt).
template<typename T>
static Array<T> gpu_chunk(const Array<T> &arr, long ichunk, long b0, long b1, bool chunk_major)
{
    return chunk_major ? arr.slice(0, ichunk).slice(0, b0, b1) : arr.slice(0, b0, b1).slice(1, ichunk);
}


static string event_str(const BowtieEvent &e)
{
    stringstream ss;
    ss << "(ibeam=" << e.ibeam << ", snr=" << e.snr << ", argmax_token=" << e.argmax_token << ", itree=" << e.itree
       << ", idm=" << e.idm << ", it=" << e.it << ")";
    return ss.str();
}


// Wraps one chunk of one batch as an FrbSnrMap, for GpuGrouperBase::process_batch().
// 'coarse_snr' and 'argmax_token' have length ntrees, with shapes (beams_per_batch, ndm_out, nt_out).
static FrbSnrMap make_test_batch(const DedispersionPlan &plan, const vector<Array<void>> &coarse_snr,
                                 const vector<Array<uint>> &argmax_token, long ichunk, long ibatch)
{
    FrbSnrMap ret;
    ret.dtype = plan.dtype;
    ret.nbeams = plan.beams_per_batch;
    ret.ichunk_zero_based = ichunk;
    ret.ichunk_fpga_based = ichunk;
    ret.ibeam = ibatch * plan.beams_per_batch;

    for (const DedispersionTree &t: plan.trees) {
        ret.ndm_out.push_back(t.ndm_out);
        ret.nt_out.push_back(t.nt_out);
    }

    ret.coarse_snr = coarse_snr;
    ret.argmax_token = argmax_token;
    return ret;
}


// Checks one call's GPU output (after GpuBowtieGrouper::unpack_events()) against
// ReferenceBowtieGrouper's events for the same call: for each beam, the GPU's events must be the
// first K of the reference's events, and its count must be the reference's count. Throws on any
// difference.
static void compare_events(const vector<BowtieEvent> &gpu_events, const Array<uint> &gpu_nevents,
                           const vector<BowtieEvent> &ref_events, long ichunk, long ibatch, long bpb, long K)
{
    for (long b = 0; b < bpb; b++) {
        long ibeam = ibatch * bpb + b;
        vector<BowtieEvent> gv, rv;
        for (const BowtieEvent &e: gpu_events)
            if (e.ibeam == ibeam)
                gv.push_back(e);
        for (const BowtieEvent &e: ref_events)
            if (e.ibeam == ibeam)
                rv.push_back(e);

        long nref = rv.size();
        long ncmp = std::min(nref, K);
        bool ok = (long(gpu_nevents.at({b})) == nref) && (long(gv.size()) == ncmp);

        for (long i = 0; ok && (i < ncmp); i++) {
            const BowtieEvent &x = gv[i];
            const BowtieEvent &y = rv[i];
            ok = (x.snr == y.snr) && (x.argmax_token == y.argmax_token) && (x.itree == y.itree) && (x.idm == y.idm) && (x.it == y.it);
        }

        if (ok)
            continue;

        stringstream ss;
        ss << "GpuBowtieGrouper: GPU and reference disagree in call (ichunk,ibatch)=("
           << ichunk << "," << ibatch << "), beam " << ibeam << ": counts gpu=" << gpu_nevents.at({b})
           << ", ref=" << nref << "\n";
        for (long i = 0; i < std::max(long(gv.size()), ncmp); i++) {
            ss << "    [" << i << "] gpu " << ((i < long(gv.size())) ? event_str(gv[i]) : "(none)")
               << "  ref " << ((i < ncmp) ? event_str(rv[i]) : "(none)") << "\n";
        }
        throw runtime_error(ss.str());
    }
}


// Checks one call's GPU coarse_snr_max against ReferenceBowtieGrouper's, for equality. Both
// are maxima of the same float32 values (float16 inputs widen exactly). Throws on any difference.
static void compare_coarse_snr_max(const Array<float> &gpu_cg, const Array<float> &ref_cg, long ichunk, long ibatch, long bpb)
{
    xassert_shape_eq(gpu_cg, ({bpb}));
    xassert_shape_eq(ref_cg, ({bpb}));

    bool ok = true;
    for (long b = 0; b < bpb; b++)
        ok = ok && (gpu_cg.at({b}) == ref_cg.at({b}));

    if (ok)
        return;

    stringstream ss;
    ss << "GpuBowtieGrouper: GPU and reference coarse_snr_max disagree in call (ichunk,ibatch)=("
       << ichunk << "," << ibatch << ")\n";
    for (long b = 0; b < bpb; b++) {
        ss << "    beam " << (ibatch * bpb + b) << ": gpu " << gpu_cg.at({b}) << ", ref " << ref_cg.at({b})
           << ((gpu_cg.at({b}) == ref_cg.at({b})) ? "" : "  <-- differs") << "\n";
    }
    throw runtime_error(ss.str());
}

}  // anonymous namespace


void GpuBowtieGrouper::test_random()
{
    BowtieTestInstance ti = BowtieTestInstance::make_random();
    ti.print(cout);

    const DedispersionPlan &plan = *ti.plan;
    long total_beams = plan.beams_per_gpu;
    long bpb = plan.beams_per_batch;
    long nbatches = xdiv(total_beams, bpb);
    float tau = float(ti.bp.snr_threshold);

    BowtieGrouperGeometry g(plan, ti.bp.dm_reach, ti.bp.waist_bins);
    BowtieGpuLayout layout(g);
    bool ring_checked = check_ring_depths(g, layout);

    // Stream the data through the reference, chunk by chunk, then flush_nchunks chunks of zeros.
    ReferenceBowtieGrouper ref(ti.plan);
    xassert_eq(ref.flush_nchunks, g.flush_nchunks);

    vector<Array<float>> ref_zero_coarse_snr(g.ntrees);
    vector<Array<uint>> ref_zero_argmax_token(g.ntrees);
    for (long itree = 0; itree < g.ntrees; itree++) {
        ref_zero_coarse_snr[itree] = Array<float> ({bpb, g.trees[itree].ndm, g.trees[itree].nt}, af_uhost | af_zero);
        ref_zero_argmax_token[itree] = Array<uint> ({bpb, g.trees[itree].ndm, g.trees[itree].nt}, af_uhost | af_zero);
    }

    // Every event of every call, as (ibeam, itree, idm, it), and the call that decided it.
    using Cell = std::tuple<long,long,long,long>;
    std::map<Cell, long> decided_by;
    long nevents = 0;

    long ncalls = (ti.nchunks + g.flush_nchunks) * nbatches;
    vector<vector<BowtieEvent>> ref_calls(ncalls);   // indexed by (ichunk * nbatches + ibatch)
    vector<Array<float>> ref_cg(ncalls);             // coarse_snr_max, same indexing, shape (bpb,)

    for (long ichunk = 0; ichunk < ti.nchunks + g.flush_nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            long icall = ichunk * nbatches + ibatch;
            vector<BowtieEvent> &ref_events = ref_calls.at(icall);
            Array<float> &cg = ref_cg.at(icall);
            cg = Array<float> ({bpb}, af_uhost | af_zero);

            if (ichunk < ti.nchunks) {
                vector<Array<float>> in_coarse_snr(g.ntrees);
                vector<Array<uint>> in_argmax_token(g.ntrees);
                for (long itree = 0; itree < g.ntrees; itree++) {
                    long nt = g.trees[itree].nt;
                    in_coarse_snr[itree] = ti.coarse_snr[itree].slice(0, ibatch*bpb, (ibatch+1)*bpb).slice(2, ichunk*nt, (ichunk+1)*nt);
                    in_argmax_token[itree] = ti.argmax_token[itree].slice(0, ibatch*bpb, (ibatch+1)*bpb).slice(2, ichunk*nt, (ichunk+1)*nt);
                }
                ref_events = ref.process_batch(in_coarse_snr, in_argmax_token, ichunk, ibatch, cg);
            }
            else
                ref_events = ref.process_batch(ref_zero_coarse_snr, ref_zero_argmax_token, ichunk, ibatch, cg);

            // coarse_snr_max is >= 0, and >= the S/N of each of the call's events (before
            // truncation to K).
            for (long b = 0; b < bpb; b++)
                xassert(cg.at({b}) >= 0.0f);

            for (const BowtieEvent &e: ref_events) {
                // The decision rule: each event is decided by the call for chunk floor((it+lag)/nt).
                long nt = g.trees[e.itree].nt;
                xassert_eq((e.it + g.lag(e.itree, e.idm)) / nt, ichunk);
                xassert((e.ibeam >= ibatch*bpb) && (e.ibeam < (ibatch+1)*bpb));
                xassert_ge(cg.at({e.ibeam - ibatch*bpb}), e.snr);

                Cell c = { e.ibeam, e.itree, e.idm, e.it };
                xassert(decided_by.find(c) == decided_by.end());
                decided_by[c] = ichunk;
                nevents++;
            }
        }
    }

    // Offline: the events of the whole stream, by brute force, with no history, lag or flush logic.
    // Also each beam's coarse_snr_max over the whole stream: every cell is decided by exactly
    // one call (flush included), so it is the max over the beam's calls of the reference's.
    long noffline = 0;

    for (long ibeam = 0; ibeam < total_beams; ibeam++) {
        float cg_offline = 0.0f;
        float cg_streaming = 0.0f;
        for (long ichunk = 0; ichunk < ti.nchunks + g.flush_nchunks; ichunk++)
            cg_streaming = std::max(cg_streaming, ref_cg.at(ichunk * nbatches + ibeam / bpb).at({ibeam % bpb}));

        auto cell = [&](long itree, long idm, long it) -> BgCell {
            BgCell ret;
            if ((it >= 0) && (it < ti.nchunks * g.trees[itree].nt)) {
                ret.snr = ti.coarse_snr[itree].at({ibeam,idm,it});
                ret.argmax_token = ti.argmax_token[itree].at({ibeam,idm,it});
            }
            return ret;
        };

        for (long itree = 0; itree < g.ntrees; itree++) {
            for (long idm = 0; idm < g.trees[itree].ndm; idm++) {
                for (long it = 0; it < ti.nchunks * g.trees[itree].nt; it++) {
                    cg_offline = std::max(cg_offline, coarse_snr_max_term(cell(itree, idm, it)));
                    if (!is_event(g, tau, cell, itree, idm, it))
                        continue;
                    Cell c = { ibeam, itree, idm, it };
                    xassert(decided_by.find(c) != decided_by.end());
                    noffline++;
                }
            }
        }

        if (cg_offline != cg_streaming) {
            stringstream ss;
            ss << "GpuBowtieGrouper::test_random(): beam " << ibeam << ": the max over calls of the reference's"
               << " coarse_snr_max (" << cg_streaming << ") differs from the max over the whole stream ("
               << cg_offline << ")";
            throw runtime_error(ss.str());
        }
    }

    xassert_eq(noffline, nevents);

    // GPU: the same stream, with batch 'ibatch' on CUDA stream (ibatch % nstreams), each stream
    // with its own zeroed scratch, and no host synchronization between calls. The input layout is
    // drawn so that the beam stride varies (see chunked_layout()). The low-level call
    // (process_batch_raw()) writes each call's events to its own output arrays, so that all
    // calls can be checked after one synchronization. The output arrays are either on the GPU, or
    // in pinned host memory, which the kernel writes directly. The flush_nchunks chunks of zeros
    // at the end all read one zeroed GPU batch.
    long K = ti.bp.max_events_per_beam;

    // No metadata: the low-level calls don't convert events. The device is the current one
    // (which 'python -m pirate_frb test -g' selects), not device 0.
    GpuGrouperBase::Params params;
    params.plan = ti.plan;
    CUDA_CALL(cudaGetDevice(&params.cuda_device_id));
    shared_ptr<GpuBowtieGrouper> gpu_p = GpuBowtieGrouper::create(params);
    GpuBowtieGrouper &gpu = *gpu_p;
    xassert_eq(gpu.flush_nchunks, g.flush_nchunks);

    BumpAllocator gpu_allocator(af_gpu | af_zero, -1);  // dummy allocator
    BumpAllocator host_allocator(af_rhost, -1);         // dummy allocator (for the unused host event ring)
    gpu.allocate(gpu_allocator, host_allocator);

    bool host_outputs = rand_bool();
    int out_aflags = (host_outputs ? af_rhost : af_gpu) | af_zero;
    cout << "    outputs in " << (host_outputs ? "pinned host memory" : "GPU memory") << endl;

    vector<CudaStreamWrapper> streams = CudaStreamWrapper::create_vector(ti.nstreams);
    vector<Array<ulong>> stream_zeroed_scratch(ti.nstreams);
    for (long i = 0; i < ti.nstreams; i++)
        stream_zeroed_scratch[i] = Array<ulong> ({gpu.zeroed_scratch_nelts}, af_gpu | af_zero);

    bool coarse_snr_chunk_major = rand_bool();
    bool argmax_token_chunk_major = rand_bool();
    vector<Array<void>> gpu_coarse_snr(g.ntrees);
    vector<Array<uint>> gpu_argmax_token(g.ntrees);
    vector<Array<void>> gpu_zero_coarse_snr(g.ntrees);
    vector<Array<uint>> gpu_zero_argmax_token(g.ntrees);

    for (long itree = 0; itree < g.ntrees; itree++) {
        long nt = g.trees[itree].nt;
        gpu_coarse_snr[itree] = chunked_layout(ti.coarse_snr[itree], ti.nchunks, nt, coarse_snr_chunk_major).to_gpu(plan.dtype);
        gpu_argmax_token[itree] = chunked_layout(ti.argmax_token[itree], ti.nchunks, nt, argmax_token_chunk_major).to_gpu();
        gpu_zero_coarse_snr[itree] = Array<void> (plan.dtype, {bpb, g.trees[itree].ndm, nt}, af_gpu | af_zero);
        gpu_zero_argmax_token[itree] = Array<uint> ({bpb, g.trees[itree].ndm, nt}, af_gpu | af_zero);
    }

    vector<Array<uint>> out_events(ncalls);
    vector<Array<uint>> out_nevents(ncalls);
    vector<Array<float>> out_cg(ncalls);

    for (long ichunk = 0; ichunk < ti.nchunks + g.flush_nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            long icall = ichunk * nbatches + ibatch;
            cudaStream_t stream = streams.at(ibatch % ti.nstreams);
            const Array<ulong> &zeroed_scratch = stream_zeroed_scratch.at(ibatch % ti.nstreams);
            out_events[icall] = Array<uint> ({bpb, K, 4}, out_aflags);
            out_nevents[icall] = Array<uint> ({bpb}, out_aflags);
            out_cg[icall] = Array<float> ({bpb}, out_aflags);

            if (ichunk < ti.nchunks) {
                vector<Array<void>> in_coarse_snr(g.ntrees);
                vector<Array<uint>> in_argmax_token(g.ntrees);
                for (long itree = 0; itree < g.ntrees; itree++) {
                    in_coarse_snr[itree] = gpu_chunk(gpu_coarse_snr[itree], ichunk, ibatch*bpb, (ibatch+1)*bpb, coarse_snr_chunk_major);
                    in_argmax_token[itree] = gpu_chunk(gpu_argmax_token[itree], ichunk, ibatch*bpb, (ibatch+1)*bpb, argmax_token_chunk_major);
                }
                gpu.process_batch_raw(make_test_batch(plan, in_coarse_snr, in_argmax_token, ichunk, ibatch), zeroed_scratch,
                                      out_events[icall], out_nevents[icall], out_cg[icall], stream);
            }
            else {
                gpu.process_batch_raw(make_test_batch(plan, gpu_zero_coarse_snr, gpu_zero_argmax_token, ichunk, ibatch), zeroed_scratch,
                                      out_events[icall], out_nevents[icall], out_cg[icall], stream);
            }
        }
    }

    CUDA_CALL(cudaDeviceSynchronize());

    for (long ichunk = 0; ichunk < ti.nchunks + g.flush_nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            long icall = ichunk * nbatches + ibatch;
            Array<uint> ev = out_events[icall].to_host();
            Array<uint> nev = out_nevents[icall].to_host();
            vector<BowtieEvent> gpu_events = gpu.unpack_events(ev, ichunk, ibatch);
            compare_events(gpu_events, nev, ref_calls[icall], ichunk, ibatch, bpb, K);
            compare_coarse_snr_max(out_cg[icall].to_host(), ref_cg[icall], ichunk, ibatch, bpb);
        }
    }

    // Each call leaves the zeroed scratch's per-beam words at zero.
    for (long i = 0; i < ti.nstreams; i++) {
        Array<ulong> h = stream_zeroed_scratch[i].to_host();
        for (long j = 0; j < bg_nbeam_words * bpb; j++)
            xassert_eq(h.data[j], 0UL);
    }

    cout << "    " << nevents << " events, reference streaming == offline (events and coarse_snr_max),"
         << " GPU == reference" << (ring_checked ? ", ring depths == closed form" : "") << endl;
}


// -------------------------------------------------------------------------------------------------
//
// GpuBowtieGrouper::time_selected()


namespace {

// CHORD config, with the same fields as configs/dedispersion/chord_sb2_et.yml, except dtype and
// beams_per_batch (which are arguments), and the grouper's snr_threshold (8 instead of 9, which
// the timing inputs in fill_timing_input() assume).
//
// FIXME: find a way to remove this?
// (Eg 'pirate_frb time_grouper <dedispersion_config.yml> <grouper_config.yml>')

static DedispersionConfig make_chord_sb2_et(Dtype dtype, long beams_per_batch)
{
    DedispersionConfig ret;
    ret.zone_freq_edges = { 300, 350, 450, 600, 800, 1500 };
    ret.zone_nfreq = { 8192, 8192, 6144, 2048, 3584 };
    ret.time_sample_ms = 1.0;
    ret.beams_per_gpu = 60;
    ret.dtype = dtype;
    ret.time_samples_per_chunk = 2048;
    ret.frequency_subband_counts = { 5, 9, 7, 3, 1 };
    ret.beams_per_batch = beams_per_batch;
    ret.num_active_batches = 2;
    ret.toplevel_tree_rank = 16;

    // (num_early_triggers, max_width, wt_dm_downsampling, wt_time_downsampling)
    ret.primary_trees = {
        { 0, 32, 64, 64 },
        { 1, 16, 64, 64 },
        { 2,  8, 64, 64 },
        { 3,  4, 64, 64 }
    };

    ret.grouper.type = "bowtie";
    ret.grouper.snr_threshold = 8.0;
    ret.grouper.params = { { "dm_reach", "16" }, { "waist_bins", "2" }, { "max_events_per_beam", "10" } };

    ret.validate();
    return ret;
}


// A fast RNG for filling large timing inputs (splitmix64).
struct BgTimingRng
{
    ulong state = 0;

    ulong next()
    {
        state += 0x9e3779b97f4a7c15UL;
        ulong z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        return z ^ (z >> 31);
    }

    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() >> 40) * (1.0f / 16777216.0f); }

    // Approximately Gaussian, with mean 0 and variance 1 (a scaled sum of four uniforms).
    float normal() { return 1.7320508f * (uniform(0,1) + uniform(0,1) + uniform(0,1) + uniform(0,1) - 2.0f); }
};


// One chunk of timing input for all beams of one tree, shape (nbeams, ndm, nt). Every argmax
// token is valid. The inputs are (with threshold 8):
//
//   noise: no cell above threshold;
//   storm: every cell above threshold;
//   allequal: every cell has S/N 10, so the position decides every comparison;
//   adversarial: every cell above threshold, plus the densest lattice of events that the
//     (16,2) bowtie allows: every 17th row and every 3rd global column.
//
// The adversarial lattice depends on the global column, i.e. on (ichunk mod 3) when nt is not a
// multiple of 3, so the caller cycles through 3 input buffers.

static void fill_timing_input(Array<float> &coarse_snr, Array<uint> &argmax_token, const string &scenario, long ichunk_mod3, BgTimingRng &rng)
{
    long nbeams = coarse_snr.shape[0];
    long ndm = coarse_snr.shape[1];
    long nt = coarse_snr.shape[2];

    for (long b = 0; b < nbeams; b++) {
        for (long i = 0; i < ndm; i++) {
            for (long j = 0; j < nt; j++) {
                float x;
                if (scenario == "noise")
                    x = std::min(3.2f + 0.75f * rng.normal(), 7.9f);
                else if (scenario == "storm")
                    x = rng.uniform(8.0f, 20.0f);
                else if (scenario == "allequal")
                    x = 10.0f;
                else {
                    bool lattice = ((i % 17) == 0) && (((ichunk_mod3 * nt + j) % 3) == 0);
                    x = lattice ? rng.uniform(15.0f, 20.0f) : rng.uniform(8.0f, 14.0f);
                }

                long ix = (b*ndm + i) * nt + j;
                coarse_snr.data[ix] = x;
                argmax_token.data[ix] = (uint(rng.next()) & ~(7u << 13)) | (uint(1 + rng.next() % 7) << 13);
            }
        }
    }
}

}  // anonymous namespace


void GpuBowtieGrouper::time_selected()
{
    const long nbeams = 60;
    const long nwarmup = 4;    // >= Hc+1 chunks, so that the ring holds real history
    const long ntimed = 30;
    const vector<string> scenarios = { "noise", "storm", "allequal", "adversarial" };

    cout << "\nGpuBowtieGrouper::time_selected(): CHORD (chord_sb2_et.yml), dm_reach=16, waist_bins=2,"
         << " max_events_per_beam=10, snr_threshold=8, " << nbeams << " beams, one CUDA stream.\n"
         << "Times are GPU time per chunk (2.048 s of data, 60 beams), both kernels included, and the percentage"
         << " of real time." << endl;

    for (Dtype dtype: { Dtype::native<__half>(), Dtype::native<float>() }) {
        for (const string &scenario: scenarios) {
            // Three chunks of input (see fill_timing_input()), on the GPU.
            DedispersionConfig config0 = make_chord_sb2_et(dtype, 1);
            DedispersionPlan plan0(config0, DedispersionPlan::Params::minimal());
            long ntrees = plan0.ntrees;
            vector<vector<Array<void>>> gpu_coarse_snr(3, vector<Array<void>> (ntrees));
            vector<vector<Array<uint>>> gpu_argmax_token(3, vector<Array<uint>> (ntrees));
            BgTimingRng rng;

            for (long ibuf = 0; ibuf < 3; ibuf++) {
                for (long itree = 0; itree < ntrees; itree++) {
                    const DedispersionTree &t = plan0.trees[itree];
                    Array<float> coarse_snr({nbeams, t.ndm_out, t.nt_out}, af_uhost);
                    Array<uint> argmax_token({nbeams, t.ndm_out, t.nt_out}, af_uhost);
                    fill_timing_input(coarse_snr, argmax_token, scenario, ibuf, rng);
                    gpu_coarse_snr[ibuf][itree] = coarse_snr.to_gpu(dtype);
                    gpu_argmax_token[ibuf][itree] = argmax_token.to_gpu();
                }
            }

            double events_per_call = 0;
            vector<double> ms_per_chunk(2);
            double chunk_ms = 0;

            for (long bpb: { 1L, 2L }) {
                GpuGrouperBase::Params params;
                params.plan = make_shared<DedispersionPlan> (make_chord_sb2_et(dtype, bpb), DedispersionPlan::Params::minimal());
                CUDA_CALL(cudaGetDevice(&params.cuda_device_id));   // selected by 'python -m pirate_frb time -g'
                shared_ptr<GpuBowtieGrouper> gpu_p = GpuBowtieGrouper::create(params);
                GpuBowtieGrouper &gpu = *gpu_p;
                const shared_ptr<DedispersionPlan> &plan = params.plan;

                BumpAllocator gpu_allocator(af_gpu | af_zero, -1);  // dummy allocator
                BumpAllocator host_allocator(af_rhost, -1);         // dummy allocator (for the unused host event ring)
                gpu.allocate(gpu_allocator, host_allocator);
                xassert_ge(nwarmup, gpu.layout->Hc + 1);

                // All calls are on one stream, so they share one zeroed scratch array. Each batch
                // gets its own output arrays, so that the last chunk's outputs survive for every
                // batch.
                long nbatches = gpu.nbatches;
                Array<ulong> zeroed_scratch({gpu.zeroed_scratch_nelts}, af_gpu | af_zero);
                vector<Array<uint>> out_events(nbatches);
                vector<Array<uint>> out_nevents(nbatches);
                vector<Array<float>> out_cg(nbatches);
                for (long ib = 0; ib < nbatches; ib++) {
                    out_events[ib] = Array<uint> ({bpb, gpu.max_events_per_beam, 4}, af_gpu | af_zero);
                    out_nevents[ib] = Array<uint> ({bpb}, af_gpu | af_zero);
                    out_cg[ib] = Array<float> ({bpb}, af_gpu | af_zero);
                }

                CudaStreamWrapper stream = CudaStreamWrapper::create();
                CudaEventWrapper ev0 = CudaEventWrapper::create(ev_time | ev_block);
                CudaEventWrapper ev1 = CudaEventWrapper::create(ev_time | ev_block);

                for (long ichunk = 0; ichunk < nwarmup + ntimed; ichunk++) {
                    if (ichunk == nwarmup)
                        CUDA_CALL(cudaEventRecord(ev0, stream));

                    for (long ib = 0; ib < nbatches; ib++) {
                        vector<Array<void>> in_coarse_snr(ntrees);
                        vector<Array<uint>> in_argmax_token(ntrees);
                        for (long itree = 0; itree < ntrees; itree++) {
                            in_coarse_snr[itree] = gpu_coarse_snr[ichunk % 3][itree].slice(0, ib*bpb, (ib+1)*bpb);
                            in_argmax_token[itree] = gpu_argmax_token[ichunk % 3][itree].slice(0, ib*bpb, (ib+1)*bpb);
                        }
                        gpu.process_batch_raw(make_test_batch(*plan, in_coarse_snr, in_argmax_token, ichunk, ib), zeroed_scratch,
                                              out_events[ib], out_nevents[ib], out_cg[ib], stream);
                    }
                }

                CUDA_CALL(cudaEventRecord(ev1, stream));
                CUDA_CALL(cudaEventSynchronize(ev1));

                float ms = 0;
                CUDA_CALL(cudaEventElapsedTime(&ms, ev0, ev1));
                ms_per_chunk.at(bpb-1) = ms / ntimed;
                chunk_ms = plan->config.time_samples_per_chunk * plan->config.time_sample_ms;

                // Events per beam, in the last chunk's calls.
                double nev = 0;
                for (long ib = 0; ib < nbatches; ib++) {
                    Array<uint> h = out_nevents[ib].to_host();
                    for (long b = 0; b < bpb; b++)
                        nev += h.data[b];
                }
                events_per_call = nev / nbeams;
            }

            char line[256];
            snprintf(line, sizeof(line), "    %-8s %-12s  events/beam/call %8.1f  |  1 beam/batch: %6.2f ms (%.3f%%)  |  2 beams/batch: %6.2f ms (%.3f%%)",
                     dtype.str().c_str(), scenario.c_str(), events_per_call,
                     ms_per_chunk[0], 100.0 * ms_per_chunk[0] / chunk_ms,
                     ms_per_chunk[1], 100.0 * ms_per_chunk[1] / chunk_ms);
            cout << line << endl;
        }
    }
}


}  // namespace pirate

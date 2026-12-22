#include "../../include/pirate/chimefrb/JointDetrender.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"

#include <cmath>
#include <random>
#include <sstream>
#include <iostream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The kernels are in JointDetrenderKernels.cu, with a description of the algorithm and of their
// array layouts. This file checks the geometry, builds the tables the kernels read, lays out the
// per-launch workspace, and runs the launch sequence.
//
// The spline basis is ReferenceJointDetrender's (pirate_frb/chimefrb/ReferenceJointDetrender.py):
// on an interval between two nodes, at position u in [0,1] in units of the node spacing, the four
// cubic Hermite functions H0 = 2u^3 - 3u^2 + 1, H1 = u^3 - 2u^2 + u, H2 = -2u^3 + 3u^2, H3 = u^3 - u^2,
// belonging to (value, slope) at the left node and (value, slope) at the right node. In time the
// nodes are every nt_node samples of the window, sample t at t + 1/2; in frequency there are
// nfreq_intervals equal intervals, node i at nfreq*i/nfreq_intervals, channel f at f + 1/2.


// Kernel constants (see the solver's description in JointDetrenderKernels.cu).
static constexpr double eps_a = 1.0e-6;          // mode-dropping cutoff, per-channel (time) factorization in float64
static constexpr float eps_b = 3.0e-6f;          // the same, per-sample (frequency) factorization in float32
static constexpr float cg_tol = 3.0e-5f;         // relative residual at which a beam has converged
static constexpr float cg_lam_min = 1.0e-3f;     // the guard: freeze when p.q <= lam_min p.G_b p

// "Nothing to solve": the CG right-hand side, relative to what it would be without the time fit,
// below which the frequency fit is skipped (unflagged). Data with noise give 1e-3 and more; a window
// whose time fit already explains its frequency content gives float32 roundoff, about 1e-6.
static constexpr float cg_nothing_rel = 1.0e-4f;


// H_j(u0 + delta x) as cubics in x: out[j][q] (the coefficient of x^q), j, q = 0..3.
static void hermite_shifted(double u0, double delta, double out[4][4])
{
    static const double hc[4][4] = { {1, 0, -3, 2}, {0, 1, -2, 1}, {0, 0, 3, -2}, {0, 0, -1, 1} };   // H_j = sum_p hc[j][p] u^p
    static const double binom[4][4] = { {1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1} };
    for (int j = 0; j < 4; j++) {
        for (int q = 0; q < 4; q++) {
            double s = 0.0;
            for (int p = q; p < 4; p++)
                s += hc[j][p] * binom[p][q] * pow(u0, p - q) * pow(delta, q);
            out[j][q] = s;
        }
    }
}

static void hermite(double u, double h[4])
{
    const double u2 = u*u, u3 = u2*u;
    h[0] = 2*u3 - 3*u2 + 1;
    h[1] = u3 - 2*u2 + u;
    h[2] = -2*u3 + 3*u2;
    h[3] = u3 - u2;
}

// The frequency interval of channel f, and the position u of the channel within it (in units of the
// interval), exactly as ReferenceJointDetrender's basis(): 2*n*x/h as exact integers.
static long freq_interval(long f, long nfreq, long nif, double *u = nullptr)
{
    const long x2 = (2*f + 1) * nif;
    const long iv = x2 / (2*nfreq);
    if (u)
        *u = double(x2 - 2*nfreq*iv) / double(2*nfreq);
    return iv;
}


static long _checked_nt_node(long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                             long nt_node, long nfreq_intervals, long maxiter)
{
    const char *name = "GpuJointDetrender";
    const long nt_padded = GpuTransform::checked_nt_padded(name, nt_unpadded, nt_postpadding);
    stringstream ss;
    ss << name << ": ";

    if ((nfreq_rfi < 1) || (nfreq % nfreq_rfi) || ((nfreq / nfreq_rfi != 16) && (nfreq / nfreq_rfi != 1)) || (nfreq % 16))
        ss << "expected nfreq/nfreq_rfi to be 16 or 1 (the compiled mask tiles) and nfreq a multiple of 16, got nfreq="
           << nfreq << ", nfreq_rfi=" << nfreq_rfi;
    else if ((nfreq_intervals < 1) || (nfreq_intervals > jd_nif_max) || (nfreq < 16*nfreq_intervals))
        ss << "expected 1 <= nfreq_intervals <= " << jd_nif_max << " and nfreq >= 16*nfreq_intervals, got nfreq="
           << nfreq << ", nfreq_intervals=" << nfreq_intervals;
    else if (!((nt_node == 32) || (nt_node == 64) || ((nt_node >= 128) && (nt_node % 128 == 0))))
        ss << "expected nt_node to be 32, 64 or a multiple of 128, got nt_node=" << nt_node;
    else if ((nt_unpadded % nt_node) || (nt_postpadding % nt_node) || (nt_postpadding < nt_node))
        ss << "expected nt_unpadded and nt_postpadding to be multiples of nt_node=" << nt_node
           << ", with nt_postpadding >= nt_node, got nt_unpadded=" << nt_unpadded << ", nt_postpadding=" << nt_postpadding;
    else if ((nt_node + nt_padded) / nt_node > jd_nit_max)
        ss << "the window (nt_node + nt_padded = " << (nt_node + nt_padded) << " samples) has "
           << ((nt_node + nt_padded) / nt_node) << " time intervals of nt_node=" << nt_node << ", at most "
           << jd_nit_max << " are compiled";
    else if ((maxiter < 1) || (maxiter > GpuJointDetrender::max_iterations))
        ss << "expected 1 <= maxiter <= " << GpuJointDetrender::max_iterations << ", got maxiter=" << maxiter;
    else
        return nt_node;

    throw runtime_error(ss.str());
}


// Rows of the kernels' row layout (JointDetrenderKernels.cu): at most nfreq/16 groups plus one
// for each interior frequency node, plus padding (at most 31 at the start of each interval, 3 at
// the end), rounded up to a multiple of 32.
static long _nrow_stride(long nfreq, long nif)
{
    return align_up(nfreq/16 + 32*nif + 4, 32L);
}

static long _pstate_stride(long nfreq, long nfreq_rfi, long nt_node)
{
    // The lookback's intensity (nfreq, nt_node) and mask words (nfreq_rfi, nt_node/32), padded so
    // that every beam's part starts 128-byte aligned (the kernels read it as float4).
    return align_up(nfreq * nt_node + nfreq_rfi * (nt_node/32), 32L);
}


GpuJointDetrender::GpuJointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                       long nt_node_, long nfreq_intervals_, bool mask_if_unconverged_, long maxiter_) :
    GpuTransform("GpuJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, 0, 0),
    nt_node(_checked_nt_node(nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_, maxiter_)),
    nfreq_intervals(nfreq_intervals_),
    mask_if_unconverged(mask_if_unconverged_),
    maxiter(maxiter_),
    nt_window(nt_node_ + nt_unpadded_ + nt_postpadding_),
    nint_t((nt_node_ + nt_unpadded_ + nt_postpadding_) / nt_node_),
    nrow_stride(_nrow_stride(nfreq_, nfreq_intervals_)),
    _pstate_beam_stride(_pstate_stride(nfreq_, nfreq_rfi_, nt_node_))
{
    ScratchLayout lay;
    _carve(lay, nullptr);
    scratch_nelts = lay.nelts();
    pstate_nelts = nbeams * _pstate_beam_stride;

    const long HT = nt_node, TPI = nt_node / 16, NIF = nfreq_intervals, NG = nfreq / 16;

    // ---- Time tables (depend on nt_node only).
    Array<float> Ht({HT, 4}, af_uhost | af_zero);
    for (long tau = 0; tau < HT; tau++) {
        double h[4];
        hermite((tau + 0.5) / HT, h);
        for (int j = 0; j < 4; j++)
            Ht.data[4*tau + j] = float(h[j]);
    }

    // Within weight sample T of an interval, sample s (0..15) is at u = (16T + s + 1/2)/HT
    // = u0 + delta*sigma, with u0 = (16T + 8)/HT, delta = 8/HT, sigma = (2s - 15)/16.
    Array<float> Dt({TPI, 4, 4}, af_uhost | af_zero);
    for (long T = 0; T < TPI; T++) {
        double c[4][4];
        hermite_shifted((16.0*T + 8.0) / HT, 8.0 / HT, c);
        for (int j = 0; j < 4; j++)
            for (int m = 0; m < 4; m++)
                Dt.data[(T*4 + j)*4 + m] = float(c[j][m]);
    }

    // tab[T][half][byte][c] = sum over the set bits b of 'byte' of (H_i H_j)(tau = 16T + 8 half + b),
    // in the order c = 00 01 02 03 11 12 13 22 23 33, as double-float (hi, lo).
    Array<float> tab({TPI, 2, 256, 10, 2}, af_uhost | af_zero);
    for (long T = 0; T < TPI; T++) {
        for (int half = 0; half < 2; half++) {
            double hh[8][10];
            for (int b = 0; b < 8; b++) {
                double h[4];
                hermite((16.0*T + 8*half + b + 0.5) / HT, h);
                int c = 0;
                for (int i = 0; i < 4; i++)
                    for (int j = i; j < 4; j++, c++)
                        hh[b][c] = h[i] * h[j];
            }
            for (int byte = 0; byte < 256; byte++) {
                for (int c = 0; c < 10; c++) {
                    double x = 0.0;
                    for (int b = 0; b < 8; b++)
                        if (byte & (1 << b))
                            x += hh[b][c];
                    const float hi = float(x);
                    float *p = tab.data + ((((T*2 + half)*256 + byte)*10 + c)*2);
                    p[0] = hi;
                    p[1] = float(x - double(hi));
                }
            }
        }
    }

    // ---- Frequency tables (depend on nfreq and nfreq_intervals).
    Array<float> Ph({nfreq, 4}, af_uhost | af_zero);
    for (int i = 0; i < 8; i++)
        _iv0[i] = int(nfreq);
    for (long f = nfreq-1; f >= 0; f--) {
        double u, h[4];
        const long iv = freq_interval(f, nfreq, NIF, &u);
        xassert((iv >= 0) && (iv < NIF));
        _iv0[iv] = int(f);
        hermite(u, h);
        for (int k = 0; k < 4; k++)
            Ph.data[4*f + k] = float(h[k]);
    }
    for (long iv = 0; iv < NIF; iv++)
        xassert(_iv0[iv] < ((iv+1 < NIF) ? _iv0[iv+1] : nfreq));    // no empty interval (nfreq >= 16*NIF)

    // Cs[G][s][k][mu]: phi_{2iv+k}(16G + r) = sum_mu Cs[G][s][k][mu] rho^mu, rho = (2r-15)/16, where iv is
    // the group's first interval (s = 0) or, for a group straddling a node, its second (s = 1).
    Array<float> Cs({NG, 2, 4, 4}, af_uhost | af_zero);
    const double hf = double(nfreq) / double(NIF);
    for (long G = 0; G < NG; G++) {
        const long iv1 = freq_interval(16*G, nfreq, NIF);
        const long iv2 = freq_interval(16*G + 15, nfreq, NIF);
        xassert(iv2 - iv1 <= 1);
        for (long s = 0; s <= iv2 - iv1; s++) {
            double c[4][4];
            hermite_shifted(16.0*(G + 0.5)/hf - double(iv1 + s), 8.0/hf, c);
            for (int k = 0; k < 4; k++)
                for (int m = 0; m < 4; m++)
                    Cs.data[((G*2 + s)*4 + k)*4 + m] = float(c[k][m]);
        }
    }

    Array<float> W({nfreq, nt_window/16}, af_uhost);
    for (long i = 0; i < W.size; i++)
        W.data[i] = 1.0f;

    _Ht = Ht.to_gpu();
    _Dt = Dt.to_gpu();
    _tab = tab.to_gpu();
    _Ph = Ph.to_gpu();
    _Cs = Cs.to_gpu();
    _W = W.to_gpu();

    flag_counts = Array<long>({nbeams}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams}, af_gpu | af_zero);
    slow_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


GpuJointDetrender::~GpuJointDetrender() { }


// The per-launch workspace (see JdArgs in JointDetrenderKernels.hpp for the arrays). In sizing mode
// (a == nullptr) only the sizes count.
void GpuJointDetrender::_carve(ScratchLayout &lay, JdArgs *a) const
{
    const long B = nbeams, F = nfreq, FR = nfreq_rfi, nrs = nrow_stride;
    const long ntw = nt_window, ntws = nt_window/16, nww = nt_window/32, nit = nint_t, nn = nint_t + 1;
    const long nsb = (ntw + 127) / 128;

    auto carve = [&lay](long nfloat) -> float * {
        Array<float> x = lay.carve({ max(nfloat, 1L) });
        return x.data;
    };
    auto words = [](long nbytes) { return (nbytes + 3) / 4; };

    float *look = carve(B*F*nt_node);
    float *mw = carve(B*FR*nww);
    float *alive = carve(words(B*FR));
    float *rowF = carve(B*nrs);
    float *rowI = carve(B*nrs);
    float *nrow = carve(B);
    float *Cr = carve(B*nrs*16);
    float *Wr = carve(B*ntws*nrs*16);
    float *Mr = carve(B*ntws*nrs);
    float *Gd = carve(B*nit*nrs*16*10*2);
    float *La = carve(B*2*nn*nrs*16*4);
    float *Gf = carve(B*ntw*70);
    float *Lb = carve(B*16*ntw*4);
    float *Bb = carve(B*16*ntw*4);
    float *u = carve(B*F*nit*4);
    float *v = carve(B*ntw*16);
    float *b = carve(B*ntw*16);
    float *p = carve(B*ntw*16);
    float *z = carve(B*ntw*16);
    float *r = carve(B*ntw*16);
    float *q = carve(B*ntw*16);
    float *ctw = carve(B*ntw*16);
    float *gr = carve(B*nit*nrs*16*4);
    float *aa = carve(B*nn*nrs*16*2);
    float *ww = carve(B*nn*nrs*16*2);
    float *ac = carve(B*F*nn*2);
    float *st = carve(words(B * long(sizeof(JdCgState))));
    float *part = carve(B*nsb*2);
    float *cnt = carve(B);
    float *flag = carve(B);
    float *failed = carve(B);

    if (!a)
        return;

    a->look = look;
    a->mw = reinterpret_cast<uint *>(mw);
    a->alive = reinterpret_cast<unsigned char *>(alive);
    a->rowF = reinterpret_cast<int *>(rowF);
    a->rowI = reinterpret_cast<int *>(rowI);
    a->nrow = reinterpret_cast<int *>(nrow);
    a->Cr = reinterpret_cast<float4 *>(Cr);
    a->Wr = Wr;
    a->Mr = reinterpret_cast<uint *>(Mr);
    a->Gd = reinterpret_cast<float2 *>(Gd);
    a->La = reinterpret_cast<float4 *>(La);
    a->Gf = Gf;
    a->Lb = reinterpret_cast<float4 *>(Lb);
    a->Bb = reinterpret_cast<float4 *>(Bb);
    a->u = reinterpret_cast<float4 *>(u);
    a->v = v; a->b = b; a->p = p; a->z = z; a->r = r; a->q = q; a->ctw = ctw;
    a->gr = reinterpret_cast<float4 *>(gr);
    a->a = reinterpret_cast<float2 *>(aa);
    a->w = reinterpret_cast<float2 *>(ww);
    a->ac = reinterpret_cast<float2 *>(ac);
    a->st = reinterpret_cast<JdCgState *>(st);
    a->part = reinterpret_cast<float2 *>(part);
    a->cnt = reinterpret_cast<int *>(cnt);
    a->flag = reinterpret_cast<int *>(flag);
    a->failed = reinterpret_cast<int *>(failed);
}


void GpuJointDetrender::_fill_args(JdArgs &a, Array<float> &intensity, Array<uint> &rfi_mask,
                                    Array<float> &pstate, Array<float> &scratch) const
{
    a.nbeams = int(nbeams);
    a.nfreq = int(nfreq);
    a.nfreq_rfi = int(nfreq_rfi);
    a.nif = int(nfreq_intervals);
    for (int i = 0; i < 8; i++)
        a.iv0[i] = _iv0[i];
    a.ht = int(nt_node);
    a.tpi = int(nt_node / 16);
    a.nit = int(nint_t);
    a.nn = int(nint_t + 1);
    a.pt = int(2 * (nint_t + 1));
    a.ntw = int(nt_window);
    a.ntws = int(nt_window / 16);
    a.nww = int(nt_window / 32);
    a.nt_unpadded = int(nt_unpadded);
    a.nt_padded = int(nt_padded);
    a.nrs = int(nrow_stride);
    a.ngroup = int(nfreq / 16);
    a.mask_if_unconverged = mask_if_unconverged ? 1 : 0;

    a.eps_a = eps_a;
    a.eps_b = eps_b;
    a.tol = cg_tol;
    a.lam_min = cg_lam_min;
    a.nothing_rel2 = cg_nothing_rel * cg_nothing_rel;

    a.intensity = intensity.data;
    a.rfi_mask = rfi_mask.data;
    a.pstate = pstate.data;
    a.pstate_beam_stride = _pstate_beam_stride;

    a.Ht = reinterpret_cast<const float4 *>(_Ht.data);
    a.Dt = reinterpret_cast<const float4 *>(_Dt.data);
    a.tab = reinterpret_cast<const float2 *>(_tab.data);
    a.Ph = reinterpret_cast<const float4 *>(_Ph.data);
    a.Cs = reinterpret_cast<const float4 *>(_Cs.data);
    a.W = _W.data;

    static_assert(sizeof(long) == sizeof(unsigned long long));
    a.flag_counts = reinterpret_cast<unsigned long long *>(flag_counts.data);
    a.iteration_counts = reinterpret_cast<unsigned long long *>(iteration_counts.data);
    a.failed_counts = reinterpret_cast<unsigned long long *>(failed_counts.data);
    a.slow_counts = reinterpret_cast<unsigned long long *>(slow_counts.data);

    ScratchLayout lay(scratch);
    _carve(lay, &a);
    xassert_eq(lay.nelts(), scratch_nelts);
}


// The stages, in order; 'events' (if not null) has stage_names().size() + 1 entries, recorded
// before the first stage and after each.
void GpuJointDetrender::_launch(JdArgs &a, cudaStream_t stream, cudaEvent_t *events) const
{
    const int rf = int(nfreq / nfreq_rfi);
    int ie = 0;
    auto mark = [&]() { if (events) CUDA_CALL(cudaEventRecord(events[ie++], stream)); };

    mark();
    jd_launch_swap_lookback(a, stream);
    jd_launch_prologue(a, stream);
    mark();
    jd_launch_setup(a, rf, stream);
    mark();
    jd_launch_factor(a, stream);
    mark();
    jd_launch_pass1(a, rf, stream);
    mark();
    jd_launch_solve_init(a, rf, stream);
    for (int k = 1; k <= maxiter; k++)
        jd_launch_iteration(a, rf, k, stream);
    jd_launch_solve_final(a, int(maxiter), stream);
    mark();
    jd_launch_pass2(a, rf, stream);
    mark();
    jd_launch_failure_test(a, stream);
    if (mask_if_unconverged)
        jd_launch_clear_failed(a, stream);
    mark();
}


vector<string> GpuJointDetrender::stage_names()
{
    return { "prologue", "setup", "factor", "pass1", "solve", "pass2", "epilogue" };
}


void GpuJointDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &var_est,
                                        Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                        cudaStream_t stream) const
{
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, pstate, scratch);
    _launch(a, stream, nullptr);
}


vector<double> GpuJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask,
                                                Array<float> &pstate, Array<float> &scratch, cudaStream_t stream) const
{
    // launch() is the normal entry point; this one is for timing runs, and checks only what the
    // launch sequence relies on (launch()'s device and overlap checks are not repeated).
    xassert_shape_eq(intensity, ({nbeams, nfreq, nt_padded}));
    xassert_shape_eq(rfi_mask, ({nbeams, nfreq_rfi, nt_padded/32}));
    xassert(intensity.is_fully_contiguous() && intensity.on_gpu());
    xassert(rfi_mask.is_fully_contiguous() && rfi_mask.on_gpu());
    xassert((pstate.ndim == 1) && pstate.on_gpu() && (pstate.shape[0] >= pstate_nelts));
    xassert((scratch.ndim == 1) && scratch.on_gpu() && (scratch.shape[0] >= scratch_nelts));

    Array<float> p = pstate.slice(0, 0, pstate_nelts);
    Array<float> s = scratch.slice(0, 0, scratch_nelts);
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, p, s);

    const long ns = stage_names().size();
    vector<cudaEvent_t> ev(ns + 1);
    for (auto &e: ev)
        CUDA_CALL(cudaEventCreate(&e));
    _launch(a, stream, ev.data());
    CUDA_CALL(cudaEventSynchronize(ev[ns]));

    vector<double> ret(ns);
    for (long i = 0; i < ns; i++) {
        float ms = 0.0f;
        CUDA_CALL(cudaEventElapsedTime(&ms, ev[i], ev[i+1]));
        ret[i] = ms;
    }
    for (auto &e: ev)
        CUDA_CALL(cudaEventDestroy(e));
    return ret;
}


// -------------------------------------------------------------------------------------------------


void GpuJointDetrender::time_selected()
{
    // The two positions of the joint detrender in rfi_21_03_07b.yml: the top level (16384 channels,
    // 1024 mask channels) and inside the RfiMaskPipeline (1024 channels, one per mask channel). One
    // beam, CHIME's block (4096 samples + 1024 of postpadding, nt_node 512, 6 frequency intervals).
    // Two masks: all valid, and a synthetic one (90% valid at random per 16-sample run, 10% of
    // the mask channels dead), which needs more iterations. The data: random.
    struct TimingConfig { long nfreq; long nfreq_rfi; const char *what; };
    const vector<TimingConfig> configs = {
        { 16384, 1024, "top level (16 channels per mask channel)" },
        { 1024, 1024, "inside the RfiMaskPipeline (1 channel per mask channel)" },
    };
    const long B = 1, U = 4096, P = 1024, HT = 512, NIF = 6, niter = 20;
    const vector<string> names = stage_names();

    for (const TimingConfig &c: configs) {
        for (int imask = 0; imask < 2; imask++) {
            GpuJointDetrender det(B, c.nfreq, c.nfreq_rfi, U, P, HT, NIF, false);
            const long T = U + P;
            Array<float> scratch({det.scratch_nelts}, af_gpu | af_zero);
            Array<float> pstate({det.pstate_nelts}, af_gpu | af_zero);
            Array<float> intensity({B, c.nfreq, T}, af_gpu);
            Array<uint> mask({B, c.nfreq_rfi, T/32}, af_gpu);
            Array<float> d0({B, c.nfreq, T}, af_uhost);
            Array<uint> m0({B, c.nfreq_rfi, T/32}, af_uhost);
            {
                d0.randomize();
                std::mt19937 rng(137);
                std::uniform_real_distribution<double> unif(0.0, 1.0);
                for (long F = 0; F < B * c.nfreq_rfi; F++) {
                    const bool dead = (imask == 1) && (unif(rng) < 0.1);
                    for (long w = 0; w < T/32; w++) {
                        uint x = 0;
                        for (int h = 0; h < 2; h++)
                            if (!dead && ((imask == 0) || (unif(rng) < 0.9)))
                                x |= (0xffffu << (16*h));
                        m0.data[F*(T/32) + w] = x;
                    }
                }
            }

            vector<double> tot(names.size(), 0.0);
            long nt = 0;
            for (long i = 0; i < niter; i++) {
                intensity.fill(d0);
                mask.fill(m0);
                vector<double> dt = det.launch_timed(intensity, mask, pstate, scratch, nullptr);
                if (i < 2)
                    continue;    // warm-up
                for (size_t s = 0; s < dt.size(); s++)
                    tot[s] += dt[s];
                nt++;
            }
            Array<long> its = det.iteration_counts.to_host();

            double sum = 0.0;
            stringstream ss;
            for (size_t s = 0; s < names.size(); s++) {
                ss << "  " << names[s] << " " << (tot[s] / nt);
                sum += tot[s] / nt;
            }
            cout << "\nGpuJointDetrender::time_selected(): " << c.what << "\n"
                 << "    (nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals) = ("
                 << c.nfreq << ", " << c.nfreq_rfi << ", " << U << ", " << P << ", " << HT << ", " << NIF << "), "
                 << B << " beam, mask: " << ((imask == 0) ? "all valid" : "synthetic, 90% valid") << "\n"
                 << "    iterations per launch: " << (double(its.data[0]) / niter) << "\n"
                 << "    ms per launch: " << sum << ";" << ss.str() << endl;
        }
    }
}


}}  // namespace pirate::chimefrb

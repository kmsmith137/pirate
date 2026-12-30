#include "../../include/pirate/chimefrb/JointSplineFit.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"
#include "../../include/pirate/chimefrb/Transform.hpp"
#include "../../include/pirate/constants.hpp"
#include "../../include/pirate/inlines.hpp"

#include <cmath>
#include <limits>
#include <sstream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/rand_utils.hpp>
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

// The guard: a beam freezes when p.q <= lam_min p.G_b p. With few good samples (strong RFI) the fit is ill-conditioned,
// and CG in float32 starts to diverge before it has converged: this ratio falls from 0.05 to below 1e-3 in about 3
// iterations, while the residual grows tenfold. At 0.03 the beam freezes while the residual is still near its minimum.
static constexpr float cg_lam_min = 3.0e-2f;

// "Nothing to solve": the CG right-hand side, relative to what it would be without the time fit,
// below which the frequency fit is skipped (unflagged). Data with noise give 1e-3 and more; a window
// whose time fit already explains its frequency content gives float32 roundoff, about 1e-6.
static constexpr float cg_nothing_rel = 1.0e-4f;


// -------------------------------------------------------------------------------------------------
//
// StageTimer


StageTimer::StageTimer(cudaStream_t stream) : _stream(stream)
{
    _record();
}

StageTimer::~StageTimer()
{
    // No CUDA_CALL here: a destructor must not throw.
    for (cudaEvent_t e: _events)
        cudaEventDestroy(e);
}

void StageTimer::_record()
{
    cudaEvent_t e;
    CUDA_CALL(cudaEventCreate(&e));
    _events.push_back(e);
    CUDA_CALL(cudaEventRecord(e, _stream));
}

void StageTimer::mark(const string &stage)
{
    _record();
    names.push_back(prefix + stage);
}

vector<double> StageTimer::finish() const
{
    CUDA_CALL(cudaEventSynchronize(_events.back()));
    vector<double> ret;
    for (size_t i = 0; i < names.size(); i++) {
        float ms = 0.0f;
        CUDA_CALL(cudaEventElapsedTime(&ms, _events[i], _events[i+1]));
        ret.push_back(ms);
    }
    return ret;
}


// -------------------------------------------------------------------------------------------------
//
// Tables and geometry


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


// All the geometry rules in JointDetrender.hpp, and maxiter's. Returns nt_node.
static long _checked_nt_node(const string &class_name, long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                             long nt_postpadding, long nt_node, long nfreq_intervals, long maxiter, long maxiter_limit)
{
    const long nt_padded = GpuTransform::checked_nt_padded(class_name, nt_unpadded, nt_postpadding);
    stringstream ss;
    ss << class_name << ": ";

    if (nbeams < 1)
        ss << "expected nbeams >= 1, got nbeams=" << nbeams;
    else if ((nfreq_rfi < 1) || (nfreq % nfreq_rfi) || ((nfreq / nfreq_rfi != 16) && (nfreq / nfreq_rfi != 1)) || (nfreq % 16))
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
    else if ((maxiter < 1) || (maxiter > maxiter_limit))
        ss << "expected 1 <= maxiter <= " << maxiter_limit << ", got maxiter=" << maxiter;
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

JointSplineFit::JointSplineFit(const string &class_name, long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                               long nt_postpadding_, long nt_node_, long nfreq_intervals_, long maxiter_, long maxiter_limit) :
    nbeams(nbeams_),
    nfreq(nfreq_),
    nfreq_rfi(nfreq_rfi_),
    nt_unpadded(nt_unpadded_),
    nt_padded(nt_unpadded_ + nt_postpadding_),
    nt_node(_checked_nt_node(class_name, nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
                             nfreq_intervals_, maxiter_, maxiter_limit)),
    nfreq_intervals(nfreq_intervals_),
    maxiter(maxiter_),
    nt_window(nt_node_ + nt_padded),
    nint_t(nt_window / nt_node_),
    nrow_stride(_nrow_stride(nfreq_, nfreq_intervals_))
{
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

    Array<float> W1({nfreq, nt_window/32}, af_uhost);
    for (long i = 0; i < W1.size; i++)
        W1.data[i] = 1.0f;

    _Ht = Ht.to_gpu();
    _Dt = Dt.to_gpu();
    _tab = tab.to_gpu();
    _Ph = Ph.to_gpu();
    _Cs = Cs.to_gpu();
    _W1 = W1.to_gpu();
}


// -------------------------------------------------------------------------------------------------
//
// One launch


// See JdArgs in JointDetrenderKernels.hpp for the arrays.
long JointSplineFit::set_scratch(JdArgs &a, char *base) const
{
    const long B = nbeams, F = nfreq, FR = nfreq_rfi, nrs = nrow_stride;
    const long ntw = nt_window, ntws = nt_window/16, nww = nt_window/32, nit = nint_t, nn = nint_t + 1;
    const long nsb = (ntw + 127) / 128;
    long pos = 0;

    // Assigns 'ptr' to the next n elements of the block.
    auto next = [&](auto *&ptr, long n) {
        using T = remove_reference_t<decltype(*ptr)>;
        ptr = base ? reinterpret_cast<T *> (base + pos) : nullptr;
        pos += align_up(n * long(sizeof(T)), constants::bytes_per_gpu_cache_line);
    };

    next(a.look, B*F*nt_node);
    next(a.mw, B*FR*nww);
    next(a.alive, B*FR);
    next(a.rowF, B*nrs);
    next(a.rowI, B*nrs);
    next(a.nrow, B);
    next(a.Cr, B*nrs*4);
    next(a.Wr, B*ntws*nrs*16);
    next(a.Mr, B*ntws*nrs);
    next(a.Gd, B*nit*nrs*16*10);
    next(a.La, B*2*nn*nrs*16);
    next(a.Gf, B*ntw*7*10);
    next(a.Lb, B*16*ntw);
    next(a.Bb, B*16*ntw);
    next(a.u, B*F*nit);
    next(a.v, B*ntw*16);
    next(a.b, B*ntw*16);
    next(a.p, B*ntw*16);
    next(a.z, B*ntw*16);
    next(a.r, B*ntw*16);
    next(a.q, B*ntw*16);
    next(a.ctw, B*ntw*16);
    next(a.gr, B*nit*nrs*16);
    next(a.a, B*nn*nrs*16);
    next(a.w, B*nn*nrs*16);
    next(a.ac, B*F*nn);
    next(a.st, B);
    next(a.part, B*nsb);
    next(a.cnt, B);
    next(a.flag, B);
    next(a.failed, B);

    return pos;
}


void JointSplineFit::init_args(JdArgs &a, float *intensity, uint *rfi_mask, float *saved_look, uint *saved_mask) const
{
    a = JdArgs();     // zeroes everything not set below: a full solve, no noise, output mode jd_out_residual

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

    a.eps_a = eps_a;
    a.eps_b = eps_b;
    a.tol = cg_tol;
    a.lam_min = cg_lam_min;
    a.nothing_rel2 = cg_nothing_rel * cg_nothing_rel;

    a.intensity = intensity;
    a.rfi_mask = rfi_mask;
    a.saved_look = saved_look;
    a.saved_mask = saved_mask;
    a.ncount = 1;

    a.Ht = reinterpret_cast<const float4 *>(_Ht.data);
    a.Dt = reinterpret_cast<const float4 *>(_Dt.data);
    a.tab = reinterpret_cast<const float2 *>(_tab.data);
    a.Ph = reinterpret_cast<const float4 *>(_Ph.data);
    a.Cs = reinterpret_cast<const float4 *>(_Cs.data);

    a.W = _W1.data;
    a.W_beam_stride = 0;
}


void JointSplineFit::swap_lookback(const JdArgs &a, cudaStream_t stream) const
{
    jd_launch_swap_lookback(a, stream);
}


void JointSplineFit::solve(const JdArgs &a, cudaStream_t stream, StageTimer *timer) const
{
    const int rf = int(nfreq / nfreq_rfi);
    auto mark = [timer](const char *stage) { if (timer) timer->mark(stage); };

    jd_launch_prologue(a, stream);
    mark("prologue");
    jd_launch_setup(a, rf, stream);
    mark("setup");
    jd_launch_factor(a, stream);
    mark("factor");
    jd_launch_pass1(a, rf, stream);
    mark("pass1");

    // The start of the solver is the one-pass fit: the time coefficients a = G_a^- u of the time fit
    // alone, then (in a.z) the frequency coefficients G_b^- (v - C^T a), the frequency fit of what the
    // time fit leaves. An iteration would end with an update of the time coefficients.
    const int niter = a.one_pass ? 0 : int(maxiter);
    jd_launch_solve_init(a, rf, stream);
    for (int k = 1; k <= niter; k++)
        jd_launch_iteration(a, rf, k, stream);
    jd_launch_solve_final(a, niter, stream);
    mark("solve");
}


void JointSplineFit::write_output(const JdArgs &a, cudaStream_t stream) const
{
    // Pass 2 reads the frequency coefficients from 'b', which the solver's start sets to 0.
    JdArgs a2 = a;
    if (a.one_pass)
        a2.b = a.z;
    jd_launch_pass2(a2, int(nfreq / nfreq_rfi), stream);
}


// -------------------------------------------------------------------------------------------------
//
// Unit test


// Random mask words: a mask channel is dead (10%), or a mixture of words that are all good (60%), random, or 0.
static Array<uint> _random_mask(long nbeams, long nfreq_rfi, long nwords)
{
    Array<uint> ret({nbeams, nfreq_rfi, nwords}, af_uhost);
    for (long i = 0; i < nbeams * nfreq_rfi; i++) {
        const bool dead = rand_bool(0.1);
        for (long w = 0; w < nwords; w++) {
            const double u = rand_uniform();
            ret.data[i*nwords + w] = (dead || (u < 0.1)) ? 0u : ((u < 0.4) ? uint(rand_int(0, 1L << 32)) : ~0u);
        }
    }
    return ret;
}

// Random numbers with the shape of JdArgs::W: 0 with probability 'pzero', otherwise uniform on [0.5, 2].
static Array<float> _random_segments(long nbeams, long nfreq, long nseg, double pzero)
{
    Array<float> ret({nbeams, nfreq, nseg}, af_uhost);
    for (long i = 0; i < ret.size; i++)
        ret.data[i] = rand_bool(pzero) ? 0.0f : float(rand_uniform(0.5, 2.0));
    return ret;
}


void JointSplineFit::test_output_forms()
{
    // Up to 640 samples (two blocks of the kernel in time), and up to 320 channels (two blocks in frequency).
    // nt_unpadded is often not a multiple of 128, the time samples of a warp.
    const long HT = rand_element({32L, 64L, 128L});
    const long U = HT * rand_int(1, min(640/HT, jd_nit_max - 3L) + 1), T = U + HT * rand_int(1, 3);
    const long NIF = rand_int(1, 4), F = 16 * rand_int(max(NIF, 2L), 21), FR = rand_bool() ? F : (F/16);
    const long NWW = (HT + T) / 32, B = rand_int(1, 4);
    const JointSplineFit fit("JointSplineFit::test_output_forms()", B, F, FR, U, T - U, HT, NIF, max_iterations);

    // Noise, with an offset per channel. (Junk under the mask is left to the tests of the transforms.)
    Array<float> hd({B, F, T}, af_uhost), hl({B, F, HT}, af_uhost);
    for (Array<float> h: {hd, hl}) {
        h.randomize();
        for (long i = 0; i < B*F; i++) {
            const float offset = float(rand_uniform(-5.0, 5.0));
            for (long t = 0; t < h.shape[2]; t++)
                h.data[i*h.shape[2] + t] += offset;
        }
    }
    const Array<uint> hm = _random_mask(B, FR, T/32), hlm = _random_mask(B, FR, HT/32);
    const Array<float> hs = _random_segments(B, F, NWW, 0.1);
    const Array<float> hW = _random_segments(B, F, NWW, rand_bool() ? 0.1 : 0.0);
    Array<int> hforce({B}, af_uhost);
    for (long b = 0; b < B; b++)
        hforce.data[b] = rand_bool(0.3) ? 1 : 0;

    const Array<float> d = hd.to_gpu(), saved_look = hl.to_gpu();
    const Array<uint> m = hm.to_gpu(), saved_mask = hlm.to_gpu();
    const Array<float> W = hW.to_gpu();
    const Array<float> V = _random_segments(B, F, NWW, 0.1).to_gpu(), scale = hs.to_gpu();
    const Array<int> force = hforce.to_gpu();
    Array<long> counts({3, B}, af_gpu | af_zero);

    JdArgs a;
    fit.init_args(a, d.data, m.data, saved_look.data, saved_mask.data);
    const Array<char> scratch({fit.set_scratch(a, nullptr)}, af_gpu);
    fit.set_scratch(a, scratch.data);
    unsigned long long *cp = reinterpret_cast<unsigned long long *>(counts.data);
    a.flag_counts = cp;
    a.iteration_counts = cp + B;
    a.failed_counts = cp + 2*B;
    a.mask_if_unconverged = 1;
    a.force_fail = force.data;
    a.W = W.data;
    a.W_beam_stride = F * NWW;
    a.V = V.data;
    a.fill_scale = scale.data;
    a.key = make_uint2(uint(rand_int(0, 1L << 32)), uint(rand_int(0, 1L << 32)));
    a.s0 = 128 * rand_int(0, 1L << 30) - HT;
    a.out_look = 1;

    fit.swap_lookback(a, nullptr);
    fit.solve(a, nullptr);
    jd_launch_failure_test(a, 0, nullptr);

    // The same solution in five forms, each with its own copy of the window. All write over it, except for
    // jd_out_squares, which must leave it as it is.
    const Array<float> look0 = Array<float>({B, F, HT}, af_gpu);
    CUDA_CALL(cudaMemcpy(look0.data, a.look, look0.size * sizeof(float), cudaMemcpyDeviceToDevice));
    Array<float> squares({B, F, U/32}, af_gpu);
    CUDA_CALL(cudaMemset(squares.data, 0xff, squares.size * sizeof(float)));
    vector<Array<float>> look, block;
    for (int form: {jd_out_fill, jd_out_fill_scaled, jd_out_residual, jd_out_squares, jd_out_masked_weighted}) {
        const Array<float> x = d.clone(), l = look0.clone();
        JdArgs a2 = a;
        a2.intensity = x.data;
        a2.look = l.data;
        a2.out_mode = form;
        a2.squares = (form == jd_out_squares) ? squares.data : nullptr;
        fit.write_output(a2, nullptr);
        CUDA_CALL(cudaDeviceSynchronize());
        block.push_back(x.to_host());
        look.push_back(l.to_host());
    }
    const Array<float> hsq = squares.to_host();
    int hfailed[4];
    CUDA_CALL(cudaMemcpy(hfailed, a.failed, B * sizeof(int), cudaMemcpyDeviceToHost));

    // The fit is computed again for each form, with the same formula. A compiler may round it differently, so the
    // outputs can differ by some float32 roundings of the data (which are below 'dmax'). The tolerance is
    // 'nround' roundings. MEASURED (1000 draws): at most 1.
    const double eps = numeric_limits<float>::epsilon(), dmax = 10.0, nround = 10.0;
    auto fail = [&](const char *what, long b, long f, long i, double x, double y) {
        stringstream ss;
        ss << "JointSplineFit::test_output_forms(): " << what << " at (beam, channel, index) = (" << b << ", " << f << ", " << i
           << "): " << x << ", expected " << y << ". (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_padded, nt_node, nfreq_intervals) = ("
           << B << ", " << F << ", " << FR << ", " << U << ", " << T << ", " << HT << ", " << NIF << ")";
        throw runtime_error(ss.str());
    };

    for (long b = 0; b < B; b++) {
        for (long f = 0; f < F; f++) {
            const long ix = (b*F + f) * T, il = (b*F + f) * HT;
            for (long t = 0; t < HT + T; t++) {
                auto window = [&](int form) { return double((t < HT) ? look[form].data[il + t] : block[form].data[ix + t - HT]); };
                const double x = window(1), y = window(0) * hs.data[(b*F + f) * NWW + t/32];
                if (!(fabs(x - y) <= nround * eps * (fabs(y) + dmax)))
                    fail("jd_out_fill_scaled", b, f, t, x, y);

                // jd_out_residual is the residual of the fit even if the fit has failed.
                const double w = hfailed[b] ? 0.0 : hW.data[(b*F + f) * NWW + t/32];
                const double xw = window(4), yw = w * window(2);
                if (!(fabs(xw - yw) <= nround * eps * (fabs(yw) + w * dmax)))
                    fail("jd_out_masked_weighted", b, f, t, xw, yw);
            }
            for (long s = 0; s < U/32; s++) {
                double y = 0.0, tol = 0.0;
                for (long t = 32*s; t < 32*(s+1); t++) {
                    const double r = block[2].data[ix + t];
                    y += r*r;
                    tol += nround * eps * fabs(r) * (fabs(r) + dmax);
                }
                const double x = hsq.data[(b*F + f) * (U/32) + s];
                if (!(fabs(x - y) <= tol))
                    fail("jd_out_squares", b, f, s, x, y);
            }
        }
    }
    xassert(memcmp(block[3].data, hd.data, hd.size * sizeof(float)) == 0);
    xassert(memcmp(look[3].data, look0.to_host().data, look0.size * sizeof(float)) == 0);

    // The failed beams' masks: first only the lookback's (which is now the end of this block), then both.
    for (int both = 0; both < 2; both++) {
        if (both)
            jd_launch_clear_failed(a, nullptr);
        else
            jd_launch_clear_failed_lookback(a, nullptr);
        CUDA_CALL(cudaDeviceSynchronize());
        const Array<uint> hm2 = m.to_host(), hlm2 = saved_mask.to_host();
        for (long b = 0; b < B; b++) {
            xassert(hfailed[b] || !hforce.data[b]);
            for (long f = 0; f < FR; f++) {
                for (long w = 0; w < T/32; w++)
                    xassert_eq(hm2.at({b,f,w}), (both && hfailed[b]) ? 0u : hm.at({b,f,w}));
                for (long w = 0; w < HT/32; w++)
                    xassert_eq(hlm2.at({b,f,w}), hfailed[b] ? 0u : hm.at({b,f,(U - HT)/32 + w}));
            }
        }
    }
}


}}  // namespace pirate::chimefrb

#include "../../include/pirate/chimefrb/JointSplineFit.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"
#include "../../include/pirate/chimefrb/Transform.hpp"

#include <cmath>
#include <sstream>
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
                             long nt_postpadding, long nt_node, long nfreq_intervals, long maxiter)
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
    else if ((maxiter < 1) || (maxiter > JointSplineFit::max_iterations))
        ss << "expected 1 <= maxiter <= " << JointSplineFit::max_iterations << ", got maxiter=" << maxiter;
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
                               long nt_postpadding_, long nt_node_, long nfreq_intervals_, long maxiter_) :
    nbeams(nbeams_),
    nfreq(nfreq_),
    nfreq_rfi(nfreq_rfi_),
    nt_unpadded(nt_unpadded_),
    nt_padded(nt_unpadded_ + nt_postpadding_),
    nt_node(_checked_nt_node(class_name, nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
                             nfreq_intervals_, maxiter_)),
    nfreq_intervals(nfreq_intervals_),
    maxiter(maxiter_),
    nt_window(nt_node_ + nt_padded),
    nint_t(nt_window / nt_node_),
    nrow_stride(_nrow_stride(nfreq_, nfreq_intervals_)),
    // The lookback's intensity (nfreq, nt_node) and mask words (nfreq_rfi, nt_node/32), padded so
    // that what follows starts 128-byte aligned (the kernels read the intensity as float4).
    lookback_nelts(align_up(nfreq_ * nt_node_ + nfreq_rfi_ * (nt_node_/32), 32L))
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


// See JdArgs in JointDetrenderKernels.hpp for the arrays. In sizing mode (a == nullptr) only the
// sizes count.
void JointSplineFit::carve(ScratchLayout &lay, JdArgs *a) const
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


void JointSplineFit::init_args(JdArgs &a, float *intensity, uint *rfi_mask, float *pstate, long pstate_beam_stride) const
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
    a.pstate = pstate;
    a.lookback_nelts = lookback_nelts;
    a.pstate_beam_stride = pstate_beam_stride;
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


}}  // namespace pirate::chimefrb

#include "../../include/pirate/chimefrb/JointSplineFit.hpp"
#include "../../include/pirate/chimefrb/JointSplineFitKernels.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/chimefrb/PipelineContext.hpp"
#include "../../include/pirate/chimefrb/Transform.hpp"
#include "../../include/pirate/constants.hpp"
#include "../../include/pirate/inlines.hpp"

#include <cmath>
#include <limits>
#include <cstring>
#include <functional>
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


// The kernels are in JointSplineFitKernels.cu, with a description of the algorithm and of their
// array layouts. This file checks the geometry, builds the tables the kernels read, lays out the
// per-launch workspace, and runs the launch sequence.
//
// The spline basis is ReferenceJointDetrender's (pirate_frb/chimefrb/ReferenceJointDetrender.py):
// on an interval between two nodes, at position u in [0,1] in units of the node spacing, the four
// cubic Hermite functions H0 = 2u^3 - 3u^2 + 1, H1 = u^3 - 2u^2 + u, H2 = -2u^3 + 3u^2, H3 = u^3 - u^2,
// belonging to (value, slope) at the left node and (value, slope) at the right node. In time the
// nodes are every nt_node samples of the window, sample t at t + 1/2; in frequency there are
// nfreq_intervals equal intervals, node i at nfreq*i/nfreq_intervals, channel f at f + 1/2.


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
    names.push_back(stage);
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


// All the geometry rules in JointDetrender.hpp. Returns nt_node.
static long _checked_nt_node(const string &class_name, long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                             long nt_postpadding, long nt_node, long nfreq_intervals)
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
    else
        return nt_node;

    throw runtime_error(ss.str());
}


// Checks the settings, and replaces max_iterations = 0 by the default.
static JointSplineFitSettings _checked_settings(const string &class_name, JointSplineFitSettings s, long default_max_iterations)
{
    if (s.max_iterations < 0) {
        stringstream ss;
        ss << class_name << ": expected JointSplineFitSettings::max_iterations >= 0, got " << s.max_iterations;
        throw runtime_error(ss.str());
    }

    auto check = [&](const char *name, double x) {
        if (!((x >= 0.0) && (x < 1.0))) {
            stringstream ss;
            ss << class_name << ": expected 0 <= JointSplineFitSettings::" << name << " < 1, got " << x;
            throw runtime_error(ss.str());
        }
    };
    check("tolerance", s.tolerance);
    check("guard", s.guard);
    check("failed_residual", s.failed_residual);
    check("drop_time", s.drop_time);
    check("drop_freq", s.drop_freq);
    check("nothing_to_solve", s.nothing_to_solve);

    if (s.max_iterations == 0)
        s.max_iterations = default_max_iterations;
    xassert_ge(s.max_iterations, 1);
    return s;
}


static JointSplineFitSettings _maxiter_settings(const string &class_name, long maxiter, long maxiter_limit)
{
    if ((maxiter < 1) || (maxiter > maxiter_limit)) {
        stringstream ss;
        ss << class_name << ": expected 1 <= maxiter <= " << maxiter_limit << ", got maxiter=" << maxiter;
        throw runtime_error(ss.str());
    }
    JointSplineFitSettings ret;
    ret.max_iterations = maxiter;
    return ret;
}


// Rows of the kernels' row layout (JointSplineFitKernels.cu): at most nfreq/16 groups plus one
// for each interior frequency node, plus padding (at most 31 at the start of each interval, 3 at
// the end), rounded up to a multiple of 32.
static long _nrow_stride(long nfreq, long nif)
{
    return align_up(nfreq/16 + 32*nif + 4, 32L);
}

JointSplineFit::JointSplineFit(const string &class_name_, long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                               long nt_postpadding_, long nt_node_, long nfreq_intervals_, long maxiter, long maxiter_limit) :
    JointSplineFit(class_name_, nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_,
                   _maxiter_settings(class_name_, maxiter, maxiter_limit), maxiter_limit)
{ }


JointSplineFit::JointSplineFit(const string &class_name_, long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                               long nt_postpadding_, long nt_node_, long nfreq_intervals_,
                               const JointSplineFitSettings &settings_, long default_max_iterations) :
    class_name(class_name_),
    nbeams(nbeams_),
    nfreq(nfreq_),
    nfreq_rfi(nfreq_rfi_),
    nt_unpadded(nt_unpadded_),
    nt_padded(nt_unpadded_ + nt_postpadding_),
    nt_node(_checked_nt_node(class_name_, nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
                             nfreq_intervals_)),
    nfreq_intervals(nfreq_intervals_),
    settings(_checked_settings(class_name_, settings_, default_max_iterations)),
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
// What a launch needs


long JointSplineFit::scratch_nbytes() const
{
    JdArgs unused;
    return set_scratch(unused, nullptr);
}


// See JdArgs in JointSplineFitKernels.hpp for the arrays.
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
    a = JdArgs();     // zeroes everything not set below: no noise, no counters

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

    a.eps_a = settings.drop_time;             // the time splines are factored in float64
    a.eps_b = float(settings.drop_freq);
    a.tol = float(settings.tolerance);
    a.lam_min = float(settings.guard);
    a.nothing_rel2 = float(settings.nothing_to_solve) * float(settings.nothing_to_solve);
    a.failed_relres2 = float(settings.failed_residual * settings.failed_residual);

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


void JointSplineFit::solve(JdArgs &a, bool sequential, cudaStream_t stream, StageTimer *timer, const string &prefix) const
{
    const int rf = int(nfreq / nfreq_rfi);
    auto mark = [&](const char *stage) { if (timer) timer->mark(prefix + stage); };

    jd_launch_prologue(a, stream);
    mark("prologue");
    jd_launch_setup(a, rf, stream);
    mark("setup");
    jd_launch_factor(a, stream);
    mark("factor");
    jd_launch_pass1(a, rf, stream);
    mark("pass1");

    // The start of the solver is the sequential fit: the time coefficients a = G_a^- u of the time fit
    // alone, then (in a.z) the frequency coefficients G_b^- (v - C^T a), the frequency fit of what the
    // time fit leaves. An iteration would end with an update of the time coefficients.
    const int niter = sequential ? 0 : int(settings.max_iterations);
    jd_launch_solve_init(a, rf, stream);
    for (int k = 1; k <= niter; k++)
        jd_launch_iteration(a, rf, k, stream);
    jd_launch_solve_final(a, niter, stream);

    // The output takes the frequency coefficients from a.b. (Every fit overwrites both arrays at its start.)
    if (sequential)
        std::swap(a.b, a.z);
}


// -------------------------------------------------------------------------------------------------
//
// FitWindow


FitNoise FitNoise::from_context(const string &class_name, uint64_t seed, long nbeams, const PipelineContext &ctx)
{
    BonsaiMaskFiller::check_beam_ids_and_t0(class_name, ctx.beam_ids, ctx.t0);
    xassert_eq(long(ctx.beam_ids.size()), nbeams);
    for (long b = 1; b < nbeams; b++)
        if (ctx.beam_ids[b] != ctx.beam_ids[0] + b)
            throw runtime_error(class_name + ".launch(): expected PipelineContext.beam_ids to be consecutive");

    return { seed, ctx.beam_ids[0], ctx.t0 };
}


static FitGeometry _geometry(const JointSplineFit &fit)
{
    FitGeometry g;
    g.nbeams = int(fit.nbeams);
    g.nfreq = int(fit.nfreq);
    g.nfreq_rfi = int(fit.nfreq_rfi);
    g.nt_node = int(fit.nt_node);
    g.nt_unpadded = int(fit.nt_unpadded);
    g.nt_padded = int(fit.nt_padded);
    g.nseg_look = g.nt_node / 32;
    g.nseg_unpadded = g.nt_unpadded / 32;
    g.nseg_padded = g.nt_padded / 32;
    g.nseg_window = g.nseg_look + g.nseg_padded;
    return g;
}


// Copies n columns of an array of nrows rows. Strides are in elements.
template<typename T>
static void _copy_columns(T *dst, long dst_stride, const T *src, long src_stride, long n, long nrows, cudaStream_t stream)
{
    CUDA_CALL(cudaMemcpy2DAsync(dst, dst_stride * sizeof(T), src, src_stride * sizeof(T), n * sizeof(T), nrows,
                                cudaMemcpyDeviceToDevice, stream));
}


FitWindow::FitWindow(const JointSplineFit &fit, const FitWindowArgs &args) :
    geometry(_geometry(fit)),
    stream(args.stream),
    _fit(fit),
    _args(args),
    _a(new JdArgs)
{
    const FitGeometry &g = geometry;
    const long B = g.nbeams, F = g.nfreq, FR = g.nfreq_rfi;
    auto on_gpu = [](const auto &x) { return x.is_fully_contiguous() && x.on_gpu(); };

    xassert_shape_eq(args.intensity, ({B, F, g.nt_padded}));
    xassert_shape_eq(args.rfi_mask, ({B, FR, g.nseg_padded}));
    xassert_shape_eq(args.saved_look, ({B, F, g.nt_node}));
    xassert_shape_eq(args.saved_mask, ({B, FR, g.nseg_look}));
    xassert_shape_eq(args.scratch, ({fit.scratch_nbytes()}));
    xassert(on_gpu(args.intensity) && on_gpu(args.rfi_mask) && on_gpu(args.saved_look) && on_gpu(args.saved_mask) && on_gpu(args.scratch));

    const long ncounts = args.flag_counts.size;
    xassert((ncounts > 0) && (ncounts % B == 0));
    xassert_eq(args.iteration_counts.size, ncounts);
    xassert_eq(args.failed_counts.size, ncounts);
    xassert((args.slow_counts.size == 0) || (args.slow_counts.size == ncounts));
    xassert(on_gpu(args.flag_counts) && on_gpu(args.iteration_counts) && on_gpu(args.failed_counts) && on_gpu(args.slow_counts));
    if (args.force_fail.size > 0) {
        xassert(args.force_fail.shape_equals(args.flag_counts.ndim, args.flag_counts.shape));
        xassert(on_gpu(args.force_fail));
    }

    JdArgs &a = *_a;
    fit.init_args(a, args.intensity.data, args.rfi_mask.data, args.saved_look.data, args.saved_mask.data);
    fit.set_scratch(a, args.scratch.data);
    a.ncount = int(ncounts / B);
    a.flag_counts = args.flag_counts.data;
    a.iteration_counts = args.iteration_counts.data;
    a.failed_counts = args.failed_counts.data;
    a.slow_counts = args.slow_counts.data;
    a.force_fail = args.force_fail.data;

    if (args.noise) {
        // The lookback can start before the time origin. The values there don't matter, since a stream starts with a masked lookback.
        a.key = make_uint2(uint(args.noise->seed), uint(args.noise->seed >> 32));
        a.beam_id = uint(args.noise->beam_id);
        a.s0 = args.noise->t0 - g.nt_node;
    }

    jd_launch_swap_lookback(a, stream);
}


FitWindow::~FitWindow() { }


void FitWindow::_check(bool ok, const char *what) const
{
    if (_finished)
        throw runtime_error(_fit.class_name + ": FitWindow: the launch is already finished");
    if (!ok)
        throw runtime_error(_fit.class_name + ": FitWindow: " + what);
}


const float *FitWindow::_segment_array(const Array<float> &x, const char *name) const
{
    const FitGeometry &g = geometry;
    if (!x.shape_equals({g.nbeams, g.nfreq, g.nseg_window}) || !x.is_fully_contiguous() || !x.on_gpu()) {
        stringstream ss;
        ss << _fit.class_name << ": FitWindow: expected '" << name << "' to be a contiguous GPU array of shape (" << g.nbeams << ", " << g.nfreq
           << ", " << g.nseg_window << "), got shape " << x.shape_str();
        throw runtime_error(ss.str());
    }
    return x.data;
}


string FitWindow::_prefix() const
{
    return "fit" + to_string(_nfits) + ".";
}


void FitWindow::_start_fit(const Array<float> &weights)
{
    _check(_have_lookback, "a fit after write() needs the output on the lookback, too (FitOutput::lookback)");

    // Without weights: those of the constructor of JointSplineFit, which all beams share.
    const bool weighted = (weights.size > 0);
    _a->W = weighted ? _segment_array(weights, "weights") : _fit.unit_weights();
    _a->W_beam_stride = weighted ? ((long)geometry.nfreq * geometry.nseg_window) : 0;
    _nfits++;
    _have_fit = true;
}


void FitWindow::fit(const Array<float> &weights, const Array<float> &noise_amplitude)
{
    const bool noisy = (noise_amplitude.size > 0);
    _check(_njoint < _a->ncount, "more joint fits than the counters have columns");
    _check(!noisy || _args.noise, "a fit with noise needs FitWindowArgs::noise");
    _start_fit(weights);

    _a->amp = noisy ? _segment_array(noise_amplitude, "noise_amplitude") : nullptr;
    _fit.solve(*_a, false, stream, _args.timer, _prefix());
    _a->amp = nullptr;

    jd_launch_failure_test(*_a, _njoint, stream);
    _njoint++;
    mark(_prefix() + "solve");
}


void FitWindow::fit_sequential(const Array<float> &weights)
{
    _start_fit(weights);
    _fit.solve(*_a, true, stream, _args.timer, _prefix());
    mark(_prefix() + "solve");
}


void FitWindow::write(const FitOutput &out)
{
    const bool fill = (out.fill_variance.size > 0);
    _check(_have_fit, "write() without a fit of the present data");
    _check(!fill || _args.noise, "write() with a fill_variance needs FitWindowArgs::noise");
    const float *scale = (out.scale.size > 0) ? _segment_array(out.scale, "scale") : nullptr;
    const float *fill_variance = fill ? _segment_array(out.fill_variance, "fill_variance") : nullptr;

    jd_launch_write(*_a, geometry.nfreq / geometry.nfreq_rfi, scale, fill_variance, out.lookback, stream);
    _have_fit = false;
    _have_lookback = out.lookback;
    _written = true;
    mark(_prefix() + "write");
}


void FitWindow::sum_squares(Array<float> &squares)
{
    const FitGeometry &g = geometry;
    _check(_have_fit, "sum_squares() without a fit of the present data");
    xassert_shape_eq(squares, ({g.nbeams, g.nfreq, g.nseg_unpadded}));
    xassert(squares.is_fully_contiguous() && squares.on_gpu());
    jd_launch_sum_squares(*_a, g.nfreq / g.nfreq_rfi, squares.data, stream);
    mark(_prefix() + "sum_squares");
}


void FitWindow::use_all_samples()
{
    const FitGeometry &g = geometry;
    _check(!_have_fit, "use_all_samples() between a fit and its output");
    CUDA_CALL(cudaMemsetAsync(_a->mw, 0xff, (long)g.nbeams * g.nfreq_rfi * g.nseg_window * sizeof(uint), stream));
}


const uint *FitWindow::mask() const
{
    return _a->mw;
}

const float *FitWindow::data() const
{
    return _a->intensity;
}


void FitWindow::mark(const string &stage)
{
    if (_args.timer)
        _args.timer->mark(stage);
}


void FitWindow::keep(const string &name, const Array<float> &x)
{
    if (!_args.kept)
        return;
    xassert(x.is_fully_contiguous());
    Array<float> y(x.ndim, x.shape, af_gpu);
    CUDA_CALL(cudaMemcpyAsync(y.data, x.data, x.size * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    (*_args.kept)[name] = y;
}


void FitWindow::keep_data(const string &name)
{
    if (!_args.kept)
        return;
    _check(_have_lookback, "keep_data() after write() needs the output on the lookback, too (FitOutput::lookback)");
    const long B = geometry.nbeams, F = geometry.nfreq, HT = geometry.nt_node, T = geometry.nt_padded;
    Array<float> y({B, F, HT + T}, af_gpu);
    _copy_columns(y.data, HT + T, _a->look, HT, HT, B*F, stream);
    _copy_columns(y.data + HT, HT + T, _a->intensity, T, T, B*F, stream);
    (*_args.kept)[name] = y;
}


void FitWindow::finish()
{
    _check(true, "");
    jd_launch_clear_failed(*_a, _written, stream);
    mark("finish");
    _finished = true;
}


vector<string> FitWindow::stage_names(int ifit, const string &last)
{
    const string prefix = "fit" + to_string(ifit) + ".";
    return { prefix + "prologue", prefix + "setup", prefix + "factor", prefix + "pass1", prefix + "solve", prefix + last };
}


// -------------------------------------------------------------------------------------------------
//
// One fit without a transform


static string _stop_reason(const JdCgState &s, int flag)
{
    if (flag & jd_flag_nan)
        return "nan";
    if (flag & jd_flag_guard)
        return "guard";
    if (flag & jd_flag_tol)
        return "limit";
    return (s.it > 0) ? "converged" : "nothing_to_solve";
}


JointSplineFitInfo joint_spline_fit(Array<float> &residual, const Array<float> &d, const Array<uint> &rfi_mask, long nt_node,
                                    long nfreq_intervals, const Array<float> &weights, bool sequential,
                                    const JointSplineFitSettings &settings, cudaStream_t stream)
{
    // With few good channels, a fit can need more iterations than the 16 of most transforms.
    static constexpr long default_max_iterations = 64;

    xassert_eq(d.ndim, 3);
    xassert_eq(rfi_mask.ndim, 3);
    const long B = d.shape[0], F = d.shape[1], NT = d.shape[2], FR = rfi_mask.shape[1], HT = nt_node, T = NT - HT;

    if ((HT < 1) || (HT % 32) || (NT % HT) || (NT < 3*HT) || (NT > jd_nit_max*HT)) {
        stringstream ss;
        ss << "joint_spline_fit(): expected nt_node to be 32, 64 or a multiple of 128, and the number of time samples to be nt_node times"
           << " an integer from 3 to " << jd_nit_max << ", got nt_node=" << HT << " and " << NT << " samples";
        throw runtime_error(ss.str());
    }

    // For the kernels, a window is a "lookback" of nt_node samples, and a block with at least nt_node samples of postpadding.
    // The fit treats all samples alike. So the data can be split in this way, and the result is put together again.
    const JointSplineFit fit("joint_spline_fit()", B, F, FR, NT - 2*HT, HT, HT, nfreq_intervals, settings, default_max_iterations);

    xassert_shape_eq(rfi_mask, ({B, FR, NT/32}));
    xassert_shape_eq(residual, ({B, F, NT}));
    xassert(d.is_fully_contiguous() && d.on_gpu());
    xassert(rfi_mask.is_fully_contiguous() && rfi_mask.on_gpu());
    xassert(residual.is_fully_contiguous() && residual.on_gpu());
    if (weights.size > 0) {
        xassert_shape_eq(weights, ({B, F, NT/32}));
        xassert(weights.is_fully_contiguous() && weights.on_gpu());
    }

    const Array<float> look({B, F, HT}, af_gpu), block({B, F, T}, af_gpu);
    const Array<uint> look_mask({B, FR, HT/32}, af_gpu), block_mask({B, FR, T/32}, af_gpu);
    _copy_columns(look.data, HT, d.data, NT, HT, B*F, stream);
    _copy_columns(block.data, T, d.data + HT, NT, T, B*F, stream);
    _copy_columns(look_mask.data, HT/32, rfi_mask.data, NT/32, HT/32, B*FR, stream);
    _copy_columns(block_mask.data, T/32, rfi_mask.data + HT/32, NT/32, T/32, B*FR, stream);

    JdArgs a;
    fit.init_args(a, block.data, block_mask.data, look.data, look_mask.data);
    const Array<char> scratch({fit.scratch_nbytes()}, af_gpu);
    fit.set_scratch(a, scratch.data);
    if (weights.size > 0) {
        a.W = weights.data;
        a.W_beam_stride = F * (NT/32);
    }

    // Not with a FitWindow, whose output is 0 if the fit has failed.
    jd_launch_swap_lookback(a, stream);     // copies 'look' to a.look
    fit.solve(a, sequential, stream);
    jd_launch_write(a, int(F/FR), nullptr, nullptr, /*lookback=*/true, stream);
    _copy_columns(residual.data, NT, a.look, HT, HT, B*F, stream);
    _copy_columns(residual.data + HT, NT, block.data, T, T, B*F, stream);

    vector<JdCgState> state(B);
    vector<int> flag(B);
    CUDA_CALL(cudaMemcpyAsync(state.data(), a.st, B * sizeof(JdCgState), cudaMemcpyDeviceToHost, stream));
    CUDA_CALL(cudaMemcpyAsync(flag.data(), a.flag, B * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CALL(cudaStreamSynchronize(stream));

    JointSplineFitInfo info;
    for (long b = 0; b < B; b++) {
        const JdCgState &s = state[b];
        const string reason = sequential ? "sequential" : _stop_reason(s, flag[b]);
        const bool skipped = sequential || (reason == "nothing_to_solve");
        info.iterations.push_back(sequential ? 0 : s.it);
        info.reason.push_back(reason);
        info.relative_residual.push_back(skipped ? numeric_limits<double>::quiet_NaN() : sqrt(double(s.rz) / double(s.rz0)));
        info.failed.push_back(!sequential && jd_fit_has_failed(s, flag[b], a.failed_relres2));
    }
    return info;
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

// A random segment array on the GPU: 0 with probability 'pzero', otherwise uniform on [0.5, 2].
static Array<float> _random_segments(const FitGeometry &g, double pzero)
{
    Array<float> ret({g.nbeams, g.nfreq, g.nseg_window}, af_uhost);
    for (long i = 0; i < ret.size; i++)
        ret.data[i] = rand_bool(pzero) ? 0.0f : float(rand_uniform(0.5, 2.0));
    return ret.to_gpu();
}

// The same, with weights 0 in all channels of a random 10% of the mask channels.
static Array<float> _random_weights(const FitGeometry &g, double pzero)
{
    Array<float> ret = _random_segments(g, pzero).to_host();
    const long n = (long)(g.nfreq / g.nfreq_rfi) * g.nseg_window;      // elements per mask channel
    for (long i = 0; i < (long)g.nbeams * g.nfreq_rfi; i++)
        if (rand_bool(0.1))
            memset(ret.data + i*n, 0, n * sizeof(float));
    return ret.to_gpu();
}

// Noise, with a random offset for every channel, on the GPU.
static Array<float> _random_data(long nbeams, long nfreq, long nt)
{
    Array<float> ret({nbeams, nfreq, nt}, af_uhost);
    ret.randomize();
    for (long i = 0; i < nbeams * nfreq; i++) {
        const float offset = float(rand_uniform(-5.0, 5.0));
        for (long t = 0; t < nt; t++)
            ret.data[i*nt + t] += offset;
    }
    return ret.to_gpu();
}


template<typename T>
static Array<T> _to_host(const T *x, initializer_list<long> shape)
{
    Array<T> ret(shape, af_uhost);
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(ret.data, x, ret.size * sizeof(T), cudaMemcpyDeviceToHost));
    return ret;
}

template<typename T>
static bool _same_bits(const Array<T> &x, const Array<T> &y)
{
    xassert(x.shape_equals(y));
    return memcmp(x.data, y.data, x.size * sizeof(T)) == 0;
}


// Calls f(), which must throw an exception whose message contains 'match'.
static void _expect_error(const function<void()> &f, const string &match)
{
    try {
        f();
    } catch (const runtime_error &e) {
        if (string(e.what()).find(match) != string::npos)
            return;
        throw runtime_error("FitWindow::test(): expected an error with '" + match + "', got: " + e.what());
    }
    throw runtime_error("FitWindow::test(): expected an error with '" + match + "', got none");
}


void FitWindow::test()
{
    // Up to 640 samples (two blocks of the kernels in time), and up to 320 channels (two blocks in frequency).
    // nt_unpadded is often not a multiple of 128, the time samples of a warp.
    const long HT = rand_element({32L, 64L, 128L});
    const long U = HT * rand_int(1, min(640/HT, jd_nit_max - 3L) + 1), T = U + HT * rand_int(1, 3);
    const long NIF = rand_int(1, 4), F = 16 * rand_int(max(NIF, 2L), 21), FR = rand_bool() ? F : (F/16);
    const long B = rand_int(1, 5), rf = F/FR, nl = HT/32, nu = U/32, nw = (HT + T)/32;
    const JointSplineFit fit("FitWindow::test()", B, F, FR, U, T - U, HT, NIF, JointSplineFit::max_iterations);

    // One or two joint fits. In most launches, some of them are made to fail.
    const long nfits = rand_bool(0.7) ? 2 : 1;
    const double pfail = rand_bool(0.7) ? 0.4 : 0.0;
    Array<int> force({B, nfits}, af_uhost);
    for (long i = 0; i < force.size; i++)
        force.data[i] = rand_bool(pfail) ? 1 : 0;

    FitWindowArgs args;
    args.intensity = _random_data(B, F, T);
    args.rfi_mask = _random_mask(B, FR, T/32).to_gpu();
    args.saved_look = _random_data(B, F, HT);
    args.saved_mask = _random_mask(B, FR, nl).to_gpu();
    args.scratch = Array<char> ({fit.scratch_nbytes()}, af_gpu);
    CUDA_CALL(cudaMemset(args.scratch.data, 0xff, args.scratch.size));
    args.flag_counts = Array<long> ({B, nfits}, af_gpu | af_zero);
    args.iteration_counts = Array<long> ({B, nfits}, af_gpu | af_zero);
    args.failed_counts = Array<long> ({B, nfits}, af_gpu | af_zero);
    args.force_fail = force.to_gpu();
    args.noise = FitNoise { uint64_t(rand_int(0, 1L << 62)), rand_int(0, 1000), 128 * rand_int(0, 1L << 30) };
    map<string, Array<float>> kept;
    args.kept = &kept;
    const Array<float> raw = args.intensity.to_host(), raw_look = args.saved_look.to_host();
    const Array<uint> mask0 = args.rfi_mask.to_host(), look_mask0 = args.saved_mask.to_host();

    auto fail = [&](const string &what, long b, long f, long i, double x, double y) {
        stringstream ss;
        ss << "FitWindow::test(): " << what << " at (beam, channel, index) = (" << b << ", " << f << ", " << i << "): " << x << ", expected "
           << y << ". (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_padded, nt_node, nfreq_intervals) = (" << B << ", " << F << ", " << FR << ", "
           << U << ", " << T << ", " << HT << ", " << NIF << "), " << nfits << " joint fits";
        throw runtime_error(ss.str());
    };

    // Two outputs with the same formula can differ by some float32 roundings of the data (which are below 'dmax'), since the
    // compiler may round differently in the versions of the kernel. MEASURED (1000 draws): at most 1 rounding.
    const double eps = numeric_limits<float>::epsilon(), dmax = 10.0, nround = 10.0;

    FitWindow w(fit, args);
    JdArgs &a = *w._a;
    xassert(_same_bits(_to_host(a.look, {B, F, HT}), raw_look));

    // The data on the host, as one array (B, F, HT+T).
    auto get_data = [&]() { w.keep_data("x"); CUDA_CALL(cudaDeviceSynchronize()); return kept.at("x").to_host(); };

    vector<bool> failed(B, false);                   // the beams in which a fit has failed so far
    Array<float> V, scale, W;
    for (long ifit = 0; ifit < nfits; ifit++) {
        W = rand_bool(0.8) ? _random_weights(w.geometry, rand_bool() ? 0.1 : 0.0) : Array<float>();
        V = _random_segments(w.geometry, 0.1);
        scale = _random_segments(w.geometry, 0.1);
        w.fit(W, rand_bool() ? _random_segments(w.geometry, 0.0) : Array<float>());

        // The kernels leave out the mask channels without a good sample, which are those that are masked, or have weight 0, at every time.
        CUDA_CALL(cudaDeviceSynchronize());
        const Array<float> hW = (W.size > 0) ? W.to_host() : W;
        const Array<unsigned char> alive = _to_host(a.alive, {B, FR});
        for (long b = 0; b < B; b++) {
            for (long f = 0; f < FR; f++) {
                bool any = false;
                for (long s = 0; s < nw; s++) {
                    const uint m = failed[b] ? 0u : ((s < nl) ? look_mask0.at({b,f,s}) : mask0.at({b,f,s-nl}));
                    for (long i = 0; i < rf; i++)
                        any = any || (m && ((W.size == 0) || (hW.at({b,f*rf+i,s}) > 0.0f)));
                }
                xassert_eq(int(alive.at({b,f})), int(any));
            }
        }

        // The failure rule: the window's mask of a failed beam is 0, and that of the others is unchanged.
        const Array<long> nfailed = args.failed_counts.to_host(), nflagged = args.flag_counts.to_host(), niter = args.iteration_counts.to_host();
        const Array<uint> mw = _to_host(w.mask(), {B, FR, nw});
        for (long b = 0; b < B; b++) {
            const bool had_failed = failed[b];
            xassert_le(nfailed.at({b,ifit}), nflagged.at({b,ifit}));                             // (made-up failures are not counted)
            xassert(!had_failed || (!nflagged.at({b,ifit}) && !niter.at({b,ifit})));             // then there is nothing to fit
            failed[b] = had_failed || nfailed.at({b,ifit}) || force.at({b,ifit});
            for (long f = 0; f < FR; f++)
                for (long s = 0; s < nw; s++)
                    xassert_eq(mw.at({b,f,s}), failed[b] ? 0u : ((s < nl) ? look_mask0.at({b,f,s}) : mask0.at({b,f,s-nl})));
        }

        // The same fit in all forms of the output. write() replaces the data, so they are restored each time.
        const Array<float> block0 = args.intensity.clone(), look0({B, F, HT}, af_gpu);
        CUDA_CALL(cudaMemcpy(look0.data, a.look, look0.size * sizeof(float), cudaMemcpyDeviceToDevice));
        const Array<float> x0 = get_data();
        auto output = [&](const FitOutput &out) {
            w.write(out);
            w._have_lookback = true;
            const Array<float> ret = get_data();
            CUDA_CALL(cudaMemcpy(args.intensity.data, block0.data, block0.size * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CALL(cudaMemcpy(a.look, look0.data, look0.size * sizeof(float), cudaMemcpyDeviceToDevice));
            w._have_fit = true;
            return ret;
        };
        const Array<float> residual = output({.lookback = true});
        const Array<float> scaled = output({.scale = scale, .lookback = true});
        const Array<float> filled = output({.fill_variance = V, .lookback = true});
        const Array<float> filled_scaled = output({.scale = scale, .fill_variance = V, .lookback = true});
        const Array<float> only_block = output({});
        w._written = false;                          // (this was not part of the launch)

        Array<float> squares({B, F, nu}, af_gpu);
        CUDA_CALL(cudaMemset(squares.data, 0xff, squares.size * sizeof(float)));
        w.sum_squares(squares);
        xassert(_same_bits(get_data(), x0));         // sum_squares() doesn't change the data
        const Array<float> hsq = squares.to_host(), hs = scale.to_host(), hV = V.to_host();

        for (long b = 0; b < B; b++) {
            for (long f = 0; f < F; f++) {
                for (long t = 0; t < HT + T; t++) {
                    const long s = t/32;
                    const double r = residual.at({b,f,t}), z = filled.at({b,f,t}), c = hs.at({b,f,s});
                    const bool good = ((mw.at({b,f/rf,s}) >> (t%32)) & 1u) && ((W.size == 0) || (hW.at({b,f,s}) > 0.0f));
                    auto check = [&](const char *what, double x, double y, double size) {
                        if (!(fabs(x - y) <= nround * eps * size))
                            fail(what, b, f, t, x, y);
                    };

                    if (good)
                        check("write() with a fill_variance, at a good sample", z, r, fabs(r) + dmax);
                    else {
                        // The values of the noise are tested with the transforms.
                        const double amp = sqrt(3.0 * hV.at({b,f,s}));
                        if (!(fabs(z) <= (1.0 + nround*eps) * amp) || ((z == 0.0) != (amp == 0.0)))
                            fail("the noise at a bad sample", b, f, t, z, amp);
                        if (r != 0.0)
                            fail("write() at a bad sample", b, f, t, r, 0.0);
                    }
                    check("write() with a scale", scaled.at({b,f,t}), c*r, fabs(c*r));
                    check("write() with a scale and a fill_variance", filled_scaled.at({b,f,t}), c*z, c * (fabs(z) + dmax));
                    if (only_block.at({b,f,t}) != ((t < HT) ? x0.at({b,f,t}) : residual.at({b,f,t})))
                        fail("write() without the lookback", b, f, t, only_block.at({b,f,t}), r);
                }
                for (long s = 0; s < nu; s++) {
                    double y = 0.0, tol = 0.0;
                    for (long t = HT + 32*s; t < HT + 32*(s+1); t++) {
                        const double r = residual.at({b,f,t});
                        y += r*r;
                        tol += nround * eps * fabs(r) * (fabs(r) + dmax);
                    }
                    if (!(fabs(hsq.at({b,f,s}) - y) <= tol))
                        fail("sum_squares()", b, f, s, hsq.at({b,f,s}), y);
                }
            }
        }

        // A second fit works on the output of the first one.
        if (ifit < nfits-1)
            w.write({.fill_variance = V, .lookback = true});
    }

    // Errors. They come before any kernel, so the launch can go on.
    const Array<float> wrong({B, F, nw+1}, af_gpu);
    Array<float> wrong_squares({B, F, nu+1}, af_gpu);
    _expect_error([&]() { w.fit(); }, "more joint fits");
    _expect_error([&]() { w.fit_sequential(wrong); }, "'weights'");
    _expect_error([&]() { w.write({.scale = wrong}); }, "'scale'");
    _expect_error([&]() { w.write({.fill_variance = wrong}); }, "'fill_variance'");
    _expect_error([&]() { w.sum_squares(wrong_squares); }, "shape");
    _expect_error([&]() { w.use_all_samples(); }, "between a fit and its output");

    // Often, the launch goes on with a sequential fit to all samples, which includes the beams in which a fit has failed. Otherwise
    // it ends without having changed the data.
    const bool written = rand_bool(0.7);
    if (written) {
        w._have_fit = true;
        w.write({.fill_variance = V, .lookback = true});
        _expect_error([&]() { w.write(); }, "write() without a fit");
        w.use_all_samples();

        // The same with joint_spline_fit(), which doesn't use this class. MEASURED (1000 draws): identical. (They could differ by
        // rounding, since the kernels use float atomics.)
        const Array<float> x = get_data(), hW = _random_weights(w.geometry, 0.1);
        const Array<uint> ones({B, FR, nw}, af_gpu);
        CUDA_CALL(cudaMemset(ones.data, 0xff, ones.size * sizeof(uint)));
        Array<float> expected({B, F, HT + T}, af_gpu);
        joint_spline_fit(expected, x.to_gpu(), ones, HT, NIF, hW, true, JointSplineFitSettings(), nullptr);
        w.fit_sequential(hW);
        w.write();
        _expect_error([&]() { w.fit_sequential(); }, "needs the output on the lookback");

        const Array<float> y = args.intensity.to_host(), y2 = expected.to_host();
        for (long b = 0; b < B; b++)
            for (long f = 0; f < F; f++)
                for (long t = 0; t < T; t++)
                    if (!(fabs(y.at({b,f,t}) - y2.at({b,f,t+HT})) <= 1.0e-4))
                        fail("fit_sequential() after use_all_samples()", b, f, t, y.at({b,f,t}), y2.at({b,f,t+HT}));
    }
    else
        xassert(nfits > 1 || _same_bits(args.intensity.to_host(), raw));

    // The end of the launch: the raw lookback for the next one, and which masks a failed fit clears.
    w._written = written;
    w.finish();
    _expect_error([&]() { w.finish(); }, "already finished");
    CUDA_CALL(cudaDeviceSynchronize());
    const Array<float> look1 = args.saved_look.to_host();
    const Array<uint> mask1 = args.rfi_mask.to_host(), look_mask1 = args.saved_mask.to_host();
    for (long b = 0; b < B; b++) {
        for (long f = 0; f < FR; f++) {
            for (long s = 0; s < T/32; s++)
                xassert_eq(mask1.at({b,f,s}), (written && failed[b]) ? 0u : mask0.at({b,f,s}));
            for (long s = 0; s < nl; s++)
                xassert_eq(look_mask1.at({b,f,s}), failed[b] ? 0u : mask0.at({b,f,nu-nl+s}));
        }
        for (long f = 0; f < F; f++)
            for (long t = 0; t < HT; t++)
                xassert_eq(look1.at({b,f,t}), raw.at({b,f,U-HT+t}));
    }
}


}}  // namespace pirate::chimefrb

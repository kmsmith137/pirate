#include "../../include/pirate/chimefrb/SplineDetrender.hpp"
#include "../../include/pirate/detrender_kernels.hpp"

#include <cmath>
#include <sstream>
#include <iostream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/KernelTimer.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The kernels are GpuDetrenderLps2d's, from detrender_kernels.hpp, and that header
// carries the description of what they do. This file is what makes them compute the
// old code's spline detrender instead: it builds the tables and descriptors they read.
//
//   - BASIS TABLES. The kernels want, per channel, the n_phi+1 = 4 basis functions that
//     are nonzero there and their 10 pairwise products. For a channel in bin b these are
//     the four cubic Hermite functions of x, the position within the bin,
//
//         h00 = (1-x)^2 (1+2x)    h10 = (1-x)^2 x    h01 = x^2 (3-2x)    h11 = x^2 (x-1),
//
//     multiplying the coefficients (value at edge b, slope at edge b, value at edge b+1,
//     slope at edge b+1). Coefficient-major indexing puts those at 2b .. 2b+3, so the
//     freq-range descriptor's "span index" is j0 = 2b + 3 (the kernels take the four
//     coefficients to be j0-3 .. j0). Consecutive bins share their edge coefficients,
//     which is what makes the spline C^1 and the assembled matrix banded with
//     half-bandwidth 3. The formulas, the bin edges and the fractional bin coordinate
//     are copied from rf_kernels' _spline_detrender_init(), so the bin geometry is the
//     old code's exactly.
//
//   - REGULATOR TABLE. The slope penalty sum_bins int_0^1 (db/dx)^2 dx is, per bin, the
//     fixed 4x4 matrix Q_ac = int_0^1 h_a' h_c' dx on those same four coefficients. The
//     table holds it banded, rows accumulating the two bins that share an edge, and the
//     kernel adds strength * Q with strength = (epsilon / nbins) * W_tot, W_tot being the
//     sample's total weight. Recovering W_tot from the Gram matrix needs the coefficient
//     vector of the constant function 1, which for the Hermite basis is
//     (1, 0, 1, 0, ...) -- values one, slopes zero -- since h00 + h01 = 1.
//
//   - ONE ZONE, since the C^1 joins couple every bin to the next, and (n, W) = (0, 0):
//     no time window, one fit per time sample.


// Q_ac = int_0^1 h_a'(x) h_c'(x) dx for the Hermite basis (h00, h10, h01, h11), by
// Gauss-Legendre quadrature: the integrand is a quartic, and 4 points are exact through
// degree 7. Checked against the fractions the old code hard-codes (rf_kernels'
// spline_detrender_internals.hpp: 6/5, 1/10, 2/15, -1/30, and their signed copies),
// so a slip in either the basis or the derivatives below is caught at construction.
static void hermite_slope_penalty(double Q[4][4])
{
    const double xg[4] = { 0.5 - 0.5*sqrt((3.0 + 2.0*sqrt(1.2))/7.0), 0.5 - 0.5*sqrt((3.0 - 2.0*sqrt(1.2))/7.0),
                           0.5 + 0.5*sqrt((3.0 - 2.0*sqrt(1.2))/7.0), 0.5 + 0.5*sqrt((3.0 + 2.0*sqrt(1.2))/7.0) };
    const double wg[4] = { (18.0 - sqrt(30.0))/72.0, (18.0 + sqrt(30.0))/72.0,
                           (18.0 + sqrt(30.0))/72.0, (18.0 - sqrt(30.0))/72.0 };

    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++)
            Q[a][c] = 0.0;

    for (int g = 0; g < 4; g++) {
        const double x = xg[g];
        const double d[4] = { 6*x*x - 6*x,        // h00'
                              3*x*x - 4*x + 1,    // h10'
                              -6*x*x + 6*x,       // h01'
                              3*x*x - 2*x };      // h11'
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 4; c++)
                Q[a][c] += wg[g] * d[a] * d[c];
    }

    const double expected[4][4] = { {  6./5.,  1./10., -6./5.,  1./10. },
                                    {  1./10., 2./15., -1./10., -1./30. },
                                    { -6./5., -1./10.,  6./5., -1./10. },
                                    {  1./10., -1./30., -1./10.,  2./15. } };
    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++)
            xassert_lt(fabs(Q[a][c] - expected[a][c]), 1.0e-12);
}


// The Hermite basis: n_phi+1 = 4 functions per channel, 10 pairwise products, and the
// padded table widths the kernels read (4*((n_phi+1 + 3)/4) and 4*((npair + 3)/4), as the
// pirate detrender's constructor pads them).
static constexpr int SPLINE_N_PHI = 3;
static constexpr long SPLINE_NPAIR = 10;
static constexpr long SPLINE_PHI_STRIDE = 4;
static constexpr long SPLINE_PROD_STRIDE = 12;


static double _checked_epsilon(double epsilon)
{
    if (!(epsilon > 0.0)) {
        stringstream ss;
        ss << "GpuSplineDetrender: epsilon=" << epsilon << " must be > 0";
        throw runtime_error(ss.str());
    }
    return epsilon;
}


GpuSplineDetrender::Geometry GpuSplineDetrender::_geometry(long nfreq, long nt_unpadded, long nt_postpadding,
                                                           long nbins)
{
    // The time geometry first: everything below that depends on time uses nt_padded.
    const long nt_padded = GpuTransform::checked_nt_padded("GpuSplineDetrender", nt_unpadded, nt_postpadding);

    if (nbins < 1)
        throw runtime_error("GpuSplineDetrender: expected nbins >= 1");
    if (nfreq < nbins) {
        stringstream ss;
        ss << "GpuSplineDetrender: nfreq=" << nfreq << " is smaller than nbins=" << nbins
           << "; every bin must hold at least one channel";
        throw runtime_error(ss.str());
    }
    Geometry g;
    g.N_phi = 2*(nbins+1);

    // ---- Bin edges, as in rf_kernels' _spline_detrender_init(): b*nfreq/nbins rounded
    // to the nearest channel. The expression is written in the same order as the old
    // code's, so the rounding agrees even at exact half-integers.
    g.bin_edges.resize(nbins+1);
    for (long b = 0; b <= nbins; b++)
        g.bin_edges[b] = long(double(b) / double(nbins) * double(nfreq) + 0.5);

    xassert_eq(g.bin_edges[0], 0);
    xassert_eq(g.bin_edges[nbins], nfreq);
    for (long b = 0; b < nbins; b++)
        xassert_lt(g.bin_edges[b], g.bin_edges[b+1]);   // guaranteed by nfreq >= nbins

    // ---- Freq-ranges: each bin cut into pieces of about channels_per_range channels.
    // The floor is 32 rather than the pirate detrender's 128: at the production shape
    // nfreq = 1024, nbins = 6, the bins are 171 channels, and one range per bin would give
    // the accumulate and subtract kernels only 6 * ceil(T/256) blocks per beam. Smaller
    // ranges cost a few more shared-memory adds in the solve kernel's staging, which is
    // nothing. The beam axis is the other occupancy knob: batch beams.
    g.channels_per_range = derive_channels_per_range(nfreq, nt_padded, /*cpr_min=*/32);

    for (long b = 0; b < nbins; b++) {
        const long lo0 = g.bin_edges[b];
        const long len = g.bin_edges[b+1] - lo0;
        long k = (len + g.channels_per_range/2) / g.channels_per_range;
        if (k < 1)
            k = 1;
        for (long i = 0; i < k; i++) {
            const long lo = lo0 + (len*i)/k;
            const long hi = lo0 + (len*(i+1))/k;
            if (hi <= lo)
                continue;
            g.fr_lo.push_back(lo);
            g.fr_hi.push_back(hi);
            g.fr_j0.push_back(2*b + 3);
        }
    }
    xassert_gt(g.nfrange(), 0);

    g.ncomp = SPLINE_NPAIR + SPLINE_N_PHI + 1;      // 14
    return g;
}


// The per-launch workspace: three sub-arrays of the caller's scratch, each starting on a
// 128-byte boundary (ScratchLayout::carve()). This is the ONLY place the layout is written --
// the constructor runs it in sizing mode for scratch_nelts, launch_checked() in carving mode
// for the arrays -- so the size and the carving cannot drift apart.
GpuSplineDetrender::Scratch GpuSplineDetrender::_carve(ScratchLayout &lay) const
{
    Scratch s;
    s.gu    = lay.carve({nbeams, nfrange, ncomp, nt_padded});
    s.acoef = lay.carve({nbeams, N_phi, nt_padded});
    s.rmin  = lay.carve({nbeams, 1, nt_padded});
    return s;
}


GpuSplineDetrender::GpuSplineDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                                       long nt_postpadding_, long nbins_, double epsilon_) :
    GpuSplineDetrender(nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nbins_, epsilon_,
                       _geometry(nfreq_, nt_unpadded_, nt_postpadding_, nbins_))
{ }


GpuSplineDetrender::GpuSplineDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                                       long nt_postpadding_, long nbins_, double epsilon_,
                                       const Geometry &g) :
    GpuTransform("GpuSplineDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_,
                 /*scratch_nelts=*/0, /*pstate_nelts=*/0),
    nbins(nbins_), epsilon(_checked_epsilon(epsilon_)),
    N_phi(g.N_phi), nfrange(g.nfrange()), channels_per_range(g.channels_per_range),
    ncomp(g.ncomp), _bin_edges(g.bin_edges)
{
    // scratch_nelts, from the layout itself (see _carve()). Has to be here rather than in
    // the initializer list: the members _carve() reads do not exist until now.
    ScratchLayout lay;
    _carve(lay);
    scratch_nelts = lay.nelts();

    // ---- Basis tables, built in float64 and cast. Channel f in bin b has fractional
    // bin coordinate x = nbins*(f+1/2)/nfreq - b, in [0,1]; again the old code's
    // expression, in its order.
    const long phi_stride = SPLINE_PHI_STRIDE;
    const long prod_stride = SPLINE_PROD_STRIDE;

    Array<float> phi_host({nfreq, phi_stride}, af_uhost | af_zero);
    Array<float> prod_host({nfreq, prod_stride}, af_uhost | af_zero);

    for (long b = 0; b < nbins; b++) {
        for (long f = _bin_edges[b]; f < _bin_edges[b+1]; f++) {
            const double x = double(nbins) * (double(f) + 0.5) / double(nfreq) - double(b);
            xassert(x > -1.0e-10);
            xassert(x < 1.0 + 1.0e-10);

            const double h[4] = { (1-x)*(1-x)*(1+2*x), (1-x)*(1-x)*x, x*x*(3-2*x), x*x*(x-1) };
            for (long a = 0; a < 4; a++)
                phi_host.data[f*phi_stride + a] = float(h[a]);

            long p = 0;
            for (long a = 0; a < 4; a++)
                for (long c = a; c < 4; c++, p++)
                    prod_host.data[f*prod_stride + p] = float(h[a] * h[c]);
            xassert_eq(p, SPLINE_NPAIR);
        }
    }

    phi_tab = phi_host.to_gpu();
    prod_tab = prod_host.to_gpu();

    // ---- Freq-range descriptors, from the decomposition _geometry() chose.
    Array<int> fr_host({nfrange, 4}, af_uhost | af_zero);
    for (long i = 0; i < nfrange; i++) {
        fr_host.data[4*i + 0] = int(g.fr_lo[i]);
        fr_host.data[4*i + 1] = int(g.fr_hi[i]);
        fr_host.data[4*i + 2] = int(g.fr_j0[i]);
        fr_host.data[4*i + 3] = 0;                  // zone
    }
    fr_desc = fr_host.to_gpu();

    // ---- One zone: all freq-ranges, all coefficients.
    Array<int> zone_host({1, 4}, af_uhost | af_zero);
    zone_host.data[0] = 0;
    zone_host.data[1] = int(nfrange);
    zone_host.data[2] = 0;
    zone_host.data[3] = int(N_phi);
    zone_desc = zone_host.to_gpu();

    // ---- Regulator table and the constant function's coefficients (see the top of the
    // file). Q's row a, column c >= a lands in table row 2b+a, band c-a; the rows of an
    // interior edge accumulate from both adjacent bins.
    {
        double Q[4][4];
        hermite_slope_penalty(Q);

        const long nreg = reg_table_width(SPLINE_N_PHI);   // 4
        Array<float> reg_host({N_phi, nreg}, af_uhost | af_zero);
        for (long b = 0; b < nbins; b++)
            for (long a = 0; a < 4; a++)
                for (long c = a; c < 4; c++)
                    reg_host.data[(2*b + a)*nreg + (c - a)] += float(Q[a][c]);
        reg_tab = reg_host.to_gpu();

        Array<float> unit_host({N_phi}, af_uhost | af_zero);
        for (long j = 0; j < N_phi; j += 2)
            unit_host.data[j] = 1.0f;
        unit_coef = unit_host.to_gpu();
    }

    // ---- The time basis: (n, W) = (0, 0), a single unit stencil.
    tb_blob = new TimeStencils(make_time_stencils(0, 0));

    // ---- Solve-kernel block size, from the shared-memory budget. At nbins = 6 a
    // 128-thread block fits and a 256-thread one does not; the chooser sorts it out.
    const long NB = bandwidth(SPLINE_N_PHI, 0);            // 3
    const long nblk_max = N_phi;                           // (n+1) = 1 coefficient per basis function
    const long ncompz_max = N_phi * (SPLINE_N_PHI + 2);    // banded G plus U, per coefficient

    solve_threads = choose_solve_threads<3, WeightScaledStrength>(nt_padded, nblk_max, NB, ncompz_max, /*W=*/0);
    if (solve_threads == 0) {
        stringstream ss;
        ss << "GpuSplineDetrender: nbins=" << nbins << " gives " << N_phi << " coefficients,"
           << " which need more shared memory than this GPU offers even at 8 threads per block";
        throw runtime_error(ss.str());
    }
}


GpuSplineDetrender::~GpuSplineDetrender()
{
    delete reinterpret_cast<TimeStencils *>(tb_blob);
    tb_blob = nullptr;
}


vector<long> GpuSplineDetrender::bin_edges() const
{
    return _bin_edges;
}


void GpuSplineDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                        Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                        cudaStream_t stream) const
{
    using In = CoarseBitMaskInput;
    const In::arg_t mask = { rfi_mask.data, int(nfreq / nfreq_rfi) };

    // The per-launch workspace. _carve() is the same function the constructor sized from,
    // so the assert can only fail if _carve() ever reads something that is not a const
    // member -- which is exactly what it is here to catch.
    ScratchLayout lay(scratch);
    Scratch s = _carve(lay);
    xassert_eq(lay.nelts(), scratch_nelts);

    Array<float> gu = s.gu, acoef = s.acoef, rmin = s.rmin;

    const TimeStencils &tb = *reinterpret_cast<const TimeStencils *>(tb_blob);

    constexpr int NPHI = 3;
    const int NB = bandwidth(NPHI, 0);
    const int nbuf = int(nt_padded);                // no time window, so no padding
    const int S = int(solve_threads);
    const int phi_stride = 4, prod_stride = 12;

    // Kernel 1: (intensity, mask) -> per-freq-range Gram matrices and data moments.
    {
        dim3 nblocks((nbuf + PASS_THREADS - 1)/PASS_THREADS, int(nfrange), int(nbeams));
        detrend_2d_accum_kernel<NPHI, In> <<< nblocks, PASS_THREADS, 0, stream >>>
            (intensity.data, mask, gu.data, phi_tab.data, prod_tab.data, fr_desc.data,
             int(nfreq), int(nfrange), nbuf, phi_stride, prod_stride);
        CUDA_PEEK("detrend_2d_accum_kernel");
    }

    // Kernel 2: assemble, regularize, solve. The kernel multiplies reg_strength by the
    // sample's total weight, so reg_strength carries the 1/nbins of the old code's
    // epsilon * wsum / nbins. eps = 0 disables the mask expansion the kernel can do:
    // no zone is ever flagged, and 'rmin' is written but not read.
    {
        const long nblk_max = N_phi;
        const long ncompz_max = N_phi * (NPHI + 2);
        const long shmem = solve_shmem_bytes(nblk_max, NB, ncompz_max, S, /*W=*/0, /*scaled=*/true);

        dim3 nblocks(int(nt_padded/S), 1, int(nbeams));
        detrend_2d_solve_kernel<NPHI, WeightScaledStrength> <<< nblocks, S, size_t(shmem), stream >>>
            (gu.data, acoef.data, rmin.data, zone_desc.data, fr_desc.data,
             reg_tab.data, unit_coef.data, /*nreg_bands=*/4,
             int(nfrange), /*nzone=*/1, int(N_phi), nbuf, int(nblk_max),
             /*n_deg=*/0, /*W=*/0, int(nt_padded), /*reg_strength=*/float(epsilon / double(nbins)), /*eps=*/0.0f, tb);
        CUDA_PEEK("detrend_2d_solve_kernel");
    }

    // Kernel 3: evaluate the spline and subtract it at every channel.
    {
        dim3 nblocks((nbuf + PASS_THREADS - 1)/PASS_THREADS, int(nfrange), int(nbeams));
        detrend_2d_subtract_kernel<NPHI, In> <<< nblocks, PASS_THREADS, 0, stream >>>
            (intensity.data, mask, acoef.data, rmin.data, phi_tab.data, fr_desc.data,
             int(nfreq), int(N_phi), /*nzone=*/1, nbuf, /*W=*/0, int(nt_padded), phi_stride, /*eps=*/0.0f);
        CUDA_PEEK("detrend_2d_subtract_kernel");
    }
}


// -------------------------------------------------------------------------------------------------


void GpuSplineDetrender::time_selected()
{
    // The two shapes the production RFI chain runs this detrender at (nbins = 6,
    // epsilon = 3e-4 in both): the 16x-downsampled sub-pipelines, and the full band. The mask
    // has 1024 channels in both.
    // 8 beams and 1024-sample chunks, as the other chimefrb timing functions use.
    struct TimingConfig { long nfreq; long nbins; const char *what; };
    const vector<TimingConfig> configs = {
        { 1024,  6, "sub-pipeline instances (16x downsampled)" },
        { 16384, 6, "top-level instance (full resolution)" },
    };
    const long M = 8, T = 1024, nfreq_rfi = 1024;
    const double epsilon = 3.0e-4;
    const int niter = 20;

    for (const TimingConfig &c: configs) {
        GpuSplineDetrender det(M, c.nfreq, nfreq_rfi, T, /*nt_postpadding=*/0, c.nbins, epsilon);
        Array<float> scratch({det.scratch_nelts}, af_gpu | af_zero);
        Array<float> bonsai_varest;    // empty: uses_variance_estimates is false
        Array<float> pstate;     // empty: pstate_nelts == 0

        // Random intensity, and a mask with every sample good. The work does not depend on the
        // data or on the mask.
        Array<float> intensity({M, c.nfreq, T}, af_gpu);
        Array<uint> rfi_mask({M, nfreq_rfi, T/32}, af_gpu);
        {
            Array<float> hi({M, c.nfreq, T}, af_uhost);
            hi.randomize();
            intensity.fill(hi);
            CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, 4 * rfi_mask.size));
        }

        // Global memory traffic of an ideal implementation: kernel 1 reads the intensity, and
        // kernel 3 reads and writes it (12 bytes per sample). Everything else, the mask
        // included, is much smaller.
        const double nbytes = double(M) * double(c.nfreq) * double(T) * 12.0;

        cout << "\nGpuSplineDetrender::time_selected()\n"
             << "    (nfreq, nfreq_rfi, nbins, epsilon) = (" << c.nfreq << ", " << nfreq_rfi << ", " << c.nbins << ", " << epsilon
             << "):  " << c.what << "\n"
             << "    M = " << M << ", T = " << T << ", N_phi = " << det.N_phi
             << ", nfrange = " << det.nfrange << ", channels_per_range = " << det.channels_per_range
             << ", solve_threads = " << det.solve_threads << "\n"
             << "    global memory traffic per launch = " << (nbytes / 1.0e9) << " GB"
             << endl;

        KernelTimer kt(niter, 1);
        double dt = 0.0;
        while (kt.next()) {
            det.launch(intensity, rfi_mask, bonsai_varest, pstate, scratch, /*beam_id=*/-1, /*t0=*/-1, kt.stream);
            if (kt.warmed_up)
                dt = kt.dt;
        }

        cout << "    dt = " << (dt * 1.0e3) << " ms"
             << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
    }
}


}}  // namespace pirate::chimefrb

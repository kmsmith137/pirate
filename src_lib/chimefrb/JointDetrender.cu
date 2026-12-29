#include "../../include/pirate/chimefrb/JointDetrender.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"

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


// The fit itself -- the geometry rules, the tables, the workspace and the launch sequence of the
// kernels -- is in JointSplineFit.{hpp,cu}. What is left here is what makes it a transform.


GpuJointDetrender::GpuJointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                       long nt_node_, long nfreq_intervals_, bool mask_if_unconverged_, long maxiter_) :
    GpuTransform("GpuJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, 0, 0),
    _fit("GpuJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
         nfreq_intervals_, maxiter_),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    mask_if_unconverged(mask_if_unconverged_),
    maxiter(maxiter_),
    nt_window(_fit.nt_window),
    nint_t(_fit.nint_t),
    nrow_stride(_fit.nrow_stride)
{
    ScratchLayout lay;
    _fit.carve(lay, nullptr);
    scratch_nelts = lay.nelts();
    pstate_nelts = nbeams * _fit.lookback_nelts;

    flag_counts = Array<long>({nbeams}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams}, af_gpu | af_zero);
    slow_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


GpuJointDetrender::~GpuJointDetrender() { }


void GpuJointDetrender::_fill_args(JdArgs &a, Array<float> &intensity, Array<uint> &rfi_mask,
                                    Array<float> &pstate, Array<float> &scratch) const
{
    _fit.init_args(a, intensity.data, rfi_mask.data, pstate.data, _fit.lookback_nelts);
    a.mask_if_unconverged = mask_if_unconverged ? 1 : 0;

    static_assert(sizeof(long) == sizeof(unsigned long long));
    a.flag_counts = reinterpret_cast<unsigned long long *>(flag_counts.data);
    a.iteration_counts = reinterpret_cast<unsigned long long *>(iteration_counts.data);
    a.failed_counts = reinterpret_cast<unsigned long long *>(failed_counts.data);
    a.slow_counts = reinterpret_cast<unsigned long long *>(slow_counts.data);

    ScratchLayout lay(scratch);
    _fit.carve(lay, &a);
    xassert_eq(lay.nelts(), scratch_nelts);
}


void GpuJointDetrender::_launch(const JdArgs &a, cudaStream_t stream, StageTimer *timer) const
{
    _fit.swap_lookback(a, stream);
    _fit.solve(a, stream, timer);
    _fit.write_output(a, stream);
    if (timer)
        timer->mark("pass2");
    if (!a.one_pass) {        // a one-pass fit has no residual to test
        jd_launch_failure_test(a, 0, stream);
        if (mask_if_unconverged)
            jd_launch_clear_failed(a, stream);
    }
    if (timer)
        timer->mark("epilogue");
}


vector<string> GpuJointDetrender::stage_names()
{
    return { "prologue", "setup", "factor", "pass1", "solve", "pass2", "epilogue" };
}


void GpuJointDetrender::legacy_launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                        Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                        cudaStream_t stream) const
{
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, pstate, scratch);
    _launch(a, stream, nullptr);
}


void GpuJointDetrender::_check_direct_launch(const Array<float> &intensity, const Array<uint> &rfi_mask,
                                             const Array<float> &pstate, const Array<float> &scratch) const
{
    xassert_shape_eq(intensity, ({nbeams, nfreq, nt_padded}));
    xassert_shape_eq(rfi_mask, ({nbeams, nfreq_rfi, nt_padded/32}));
    xassert(intensity.is_fully_contiguous() && intensity.on_gpu());
    xassert(rfi_mask.is_fully_contiguous() && rfi_mask.on_gpu());
    xassert((pstate.ndim == 1) && pstate.is_fully_contiguous() && pstate.on_gpu() && (pstate.shape[0] >= pstate_nelts));
    xassert((scratch.ndim == 1) && scratch.is_fully_contiguous() && scratch.on_gpu() && (scratch.shape[0] >= scratch_nelts));
}


vector<double> GpuJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask,
                                                Array<float> &pstate, Array<float> &scratch, cudaStream_t stream) const
{
    _check_direct_launch(intensity, rfi_mask, pstate, scratch);
    Array<float> p = pstate.slice(0, 0, pstate_nelts);
    Array<float> s = scratch.slice(0, 0, scratch_nelts);
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, p, s);

    StageTimer timer(stream);
    _launch(a, stream, &timer);
    xassert(timer.names == stage_names());
    return timer.finish();
}


void GpuJointDetrender::launch_weighted_for_test(Array<float> &intensity, Array<uint> &rfi_mask, const Array<float> &weights,
                                                 Array<float> &pstate, Array<float> &scratch, cudaStream_t stream,
                                                 bool one_pass) const
{
    _check_direct_launch(intensity, rfi_mask, pstate, scratch);
    xassert_shape_eq(weights, ({nbeams, nfreq, nt_window/32}));
    xassert(weights.is_fully_contiguous() && weights.on_gpu());

    Array<float> p = pstate.slice(0, 0, pstate_nelts);
    Array<float> s = scratch.slice(0, 0, scratch_nelts);
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, p, s);
    a.W = weights.data;
    a.W_beam_stride = nfreq * (nt_window/32);
    a.one_pass = one_pass ? 1 : 0;
    _launch(a, stream, nullptr);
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

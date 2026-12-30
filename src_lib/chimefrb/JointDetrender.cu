#include "../../include/pirate/chimefrb/JointDetrender.hpp"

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


// The fit itself is in JointSplineFit.{hpp,cu}. What is left here is what makes it a transform.


GpuJointDetrender::GpuJointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                       long nt_node_, long nfreq_intervals_, long maxiter_) :
    GpuTransform("GpuJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    _fit("GpuJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
         nfreq_intervals_, maxiter_),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    maxiter(maxiter_),
    nt_window(_fit.nt_window),
    nint_t(_fit.nint_t),
    nrow_stride(_fit.nrow_stride)
{
    flag_counts = Array<long>({nbeams}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams}, af_gpu | af_zero);
    slow_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


GpuJointDetrender::~GpuJointDetrender() { }


void GpuJointDetrender::declare_arrays(PipelineContext &ctx)
{
    pa_saved_look = add_pstate<float> (ctx, "saved_look", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nt_node/32});
    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.scratch_nbytes()});
}


void GpuJointDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    w.fit();
    w.write();
}


FitWindowArgs GpuJointDetrender::_window_args(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindowArgs ret;
    ret.intensity = intensity;
    ret.rfi_mask = rfi_mask;
    ret.stream = stream;
    ret.saved_look = ctx[pa_saved_look];
    ret.saved_mask = ctx[pa_saved_mask];
    ret.scratch = ctx[pa_fit_scratch];
    ret.flag_counts = flag_counts;
    ret.iteration_counts = iteration_counts;
    ret.failed_counts = failed_counts;
    ret.slow_counts = slow_counts;
    return ret;
}


void GpuJointDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindow w(_fit, _window_args(intensity, rfi_mask, ctx, stream));
    launch_fits(w, ctx);
    w.finish();
}


vector<double> GpuJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    StageTimer timer(stream);
    FitWindowArgs args = _window_args(intensity, rfi_mask, ctx, stream);
    args.timer = &timer;

    FitWindow w(_fit, args);
    launch_fits(w, ctx);
    w.finish();
    xassert(timer.names == stage_names());
    return timer.finish();
}


vector<string> GpuJointDetrender::stage_names()
{
    vector<string> ret = FitWindow::stage_names(1);
    ret.push_back("finish");
    return ret;
}


// -------------------------------------------------------------------------------------------------


void GpuJointDetrender::time_selected()
{
    // Two positions of the joint detrender in CHIME's pipelines: the top level (16384 channels,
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
            GpuJointDetrender det(B, c.nfreq, c.nfreq_rfi, U, P, HT, NIF);
            const long T = U + P;
            PipelineContext ctx(det);
            ctx.allocate();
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
                vector<double> dt = det.launch_timed(intensity, mask, ctx, nullptr);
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

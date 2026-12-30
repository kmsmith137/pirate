#include "../../include/pirate/chimefrb/JointDetrender.hpp"

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


JointDetrender::JointDetrender(const Params &params_, const optional<string> &weights_, const JointSplineFitSettings &settings_) :
    JointFitTransform("JointDetrender", params_, settings_, /*num_joint_fits=*/1, /*uses_noise=*/false,
                      /*default_max_iterations=*/(weights_ ? 64 : 16)),
    weights(weights_)
{ }


void JointDetrender::initialize_checked(PipelineContext &ctx)
{
    JointFitTransform::initialize_checked(ctx);
    if (weights)
        pa_W = attach_global<float> (ctx, *weights, vector<long> {nbeams, nfreq, nt_window/32});
}


void JointDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const Array<float> W = weights ? ctx[pa_W] : Array<float>();     // an empty array means weights 1
    w.fit(W);
    w.write({.scale = W});
}


}}  // namespace pirate::chimefrb

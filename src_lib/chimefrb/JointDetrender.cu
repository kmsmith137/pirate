#include "../../include/pirate/chimefrb/JointDetrender.hpp"

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


JointDetrender::JointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_, long nt_node_,
                               long nfreq_intervals_, const optional<string> &weights_, const JointSplineFitSettings &settings_) :
    JointFitTransform("JointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_,
                      settings_, /*num_joint_fits=*/1, /*seed=*/nullopt, /*default_max_iterations=*/(weights_ ? 64 : 16)),
    weights(weights_)
{ }


void JointDetrender::declare_arrays(PipelineContext &ctx)
{
    JointFitTransform::declare_arrays(ctx);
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

#include "../../include/pirate/chimefrb/WeightedJointDetrender.hpp"

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


WeightedJointDetrender::WeightedJointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                               long nt_node_, long nfreq_intervals_, const JointSplineFitSettings &settings_) :
    JointFitTransform("WeightedJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_,
                      settings_, /*num_joint_fits=*/1, /*seed=*/nullopt, /*default_max_iterations=*/64)
{ }


void WeightedJointDetrender::declare_arrays(PipelineContext &ctx)
{
    JointFitTransform::declare_arrays(ctx);
    pa_W = attach_global<float> (ctx, "W", vector<long> {nbeams, nfreq, nt_window/32});
}


void WeightedJointDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const Array<float> W = ctx[pa_W];
    w.fit(W);
    w.write({.scale = W});
}


}}  // namespace pirate::chimefrb

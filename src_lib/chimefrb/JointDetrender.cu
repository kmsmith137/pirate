#include "../../include/pirate/chimefrb/JointDetrender.hpp"

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


GpuJointDetrender::GpuJointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                     long nt_node_, long nfreq_intervals_, const JointSplineFitSettings &settings_) :
    JointFitTransform("GpuJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_,
                      settings_, /*num_joint_fits=*/1)
{ }


void GpuJointDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    w.fit();
    w.write();
}


}}  // namespace pirate::chimefrb

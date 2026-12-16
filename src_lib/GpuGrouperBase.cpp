#include "../include/pirate/GpuGrouperBase.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/inlines.hpp"   // xdiv()

#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


GpuGrouperBase::GpuGrouperBase(const shared_ptr<DedispersionPlan> &plan_) :
    plan(plan_)
{
    xassert(plan);

    this->total_beams = plan->beams_per_gpu;
    this->beams_per_batch = plan->beams_per_batch;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->ntrees = plan->ntrees;
}


long GpuGrouperBase::_check_batch(const GpuDedisperser::Outputs &batch) const
{
    xassert(batch.dtype == plan->dtype);
    xassert_eq(batch.nbeams, beams_per_batch);
    xassert_ge(batch.ichunk_zero_based, 0L);
    xassert((batch.ibeam >= 0) && (batch.ibeam < total_beams));
    xassert_divisible(batch.ibeam, beams_per_batch);

    xassert_eq(long(batch.ndm_out.size()), ntrees);
    xassert_eq(long(batch.nt_out.size()), ntrees);
    xassert_eq(long(batch.out_max.size()), ntrees);
    xassert_eq(long(batch.out_argmax.size()), ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        const Array<void> &m = batch.out_max[itree];
        const Array<uint> &a = batch.out_argmax[itree];

        xassert_eq(batch.ndm_out[itree], t.ndm_out);
        xassert_eq(batch.nt_out[itree], t.nt_out);
        xassert(m.dtype == plan->dtype);
        xassert_shape_eq(m, ({beams_per_batch, t.ndm_out, t.nt_out}));
        xassert_shape_eq(a, ({beams_per_batch, t.ndm_out, t.nt_out}));
        xassert(m.on_gpu() && a.on_gpu());
    }

    return batch.ichunk_zero_based * nbatches + (batch.ibeam / beams_per_batch);
}


}  // namespace pirate

#include "../include/pirate/FrbSnrMap.hpp"
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/inlines.hpp"   // align_up(), xdiv()
#include "../include/pirate/DedispersionPlan.hpp"

#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


FrbSnrMap FrbSnrMap::make_unallocated(const DedispersionPlan &plan, long nbeams)
{
    xassert_gt(nbeams, 0L);

    FrbSnrMap ret;
    ret.dtype = plan.dtype;
    ret.nbeams = nbeams;

    for (const DedispersionTree &tree: plan.trees) {
        ret.ndm_out.push_back(tree.ndm_out);
        ret.nt_out.push_back(tree.nt_out);
    }

    return ret;
}


void FrbSnrMap::allocate(BumpAllocator &gpu_allocator)
{
    long nt = ndm_out.size();
    xassert(nbeams > 0);
    xassert_eq(ndm_out.size(), nt_out.size());
    xassert_msg(coarse_snr.empty() && argmax_token.empty(), "FrbSnrMap::allocate(): the arrays are already allocated");

    coarse_snr.resize(nt);
    argmax_token.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        std::initializer_list<long> shape = { nbeams, ndm_out[itree], nt_out[itree] };
        coarse_snr[itree]   = gpu_allocator.allocate_array<void>(dtype, shape);
        argmax_token[itree] = gpu_allocator.allocate_array<uint>(shape);
    }
}


long FrbSnrMap::nbytes() const
{
    const long nalign = BumpAllocator::nalign;
    long ret = 0;

    for (size_t itree = 0; itree < ndm_out.size(); itree++) {
        long nelts = nbeams * ndm_out.at(itree) * nt_out.at(itree);
        ret += align_up(nelts * xdiv(dtype.nbits,8), nalign);    // coarse_snr
        ret += align_up(nelts * sizeof(uint), nalign);           // argmax_token
    }

    return ret;
}


FrbSnrMap FrbSnrMap::slice(long start_beam_index, long end_beam_index) const
{
    xassert(start_beam_index >= 0);
    xassert(start_beam_index <= end_beam_index);
    xassert(end_beam_index <= nbeams);

    long nt = coarse_snr.size();

    FrbSnrMap ret;
    ret.dtype = dtype;
    ret.nbeams = end_beam_index - start_beam_index;

    // A beam-axis slice leaves the chunk indices unchanged and shifts the
    // first-beam index by start_beam_index. (get_batch() slices by ring slot,
    // not by true beam index, so it overwrites these fields afterwards.)
    ret.ichunk_zero_based = ichunk_zero_based;
    ret.ichunk_fpga_based = ichunk_fpga_based;
    ret.ibeam = ibeam + start_beam_index;

    ret.ndm_out = ndm_out;
    ret.nt_out = nt_out;
    ret.coarse_snr.resize(nt);
    ret.argmax_token.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        ret.coarse_snr[itree]   = coarse_snr.at(itree).slice(0, start_beam_index, end_beam_index);
        ret.argmax_token[itree] = argmax_token.at(itree).slice(0, start_beam_index, end_beam_index);
    }

    return ret;
}


FrbSnrMap FrbSnrMap::get_batch(long n, long nbatches, long beams_per_batch, long initial_chunk) const
{
    xassert_ge(n, 0L);
    xassert_gt(nbatches, 0L);
    xassert_gt(beams_per_batch, 0L);
    xassert_ge(initial_chunk, 0L);
    xassert_gt(nbeams, 0L);
    xassert_divisible(nbeams, beams_per_batch);
    xassert_msg(!coarse_snr.empty(), "FrbSnrMap::get_batch(): the arrays haven't been allocated");

    long nslots = nbeams / beams_per_batch;
    long islot = n % nslots;
    FrbSnrMap ret = slice(islot * beams_per_batch, (islot+1) * beams_per_batch);

    // slice() derived these from the ring slot, which isn't the batch's position in the time chunk.
    ret.ichunk_zero_based = n / nbatches;
    ret.ichunk_fpga_based = ret.ichunk_zero_based + initial_chunk;
    ret.ibeam = (n % nbatches) * beams_per_batch;
    return ret;
}


FrbSnrMap FrbSnrMap::from_arrays(const vector<Array<void>> &coarse_snr, const vector<Array<uint>> &argmax_token,
                                 long ichunk_zero_based, long ichunk_fpga_based, long ibeam)
{
    long ntrees = coarse_snr.size();
    xassert_gt(ntrees, 0L);
    xassert_eq(long(argmax_token.size()), ntrees);

    xassert_ge(ichunk_zero_based, 0L);
    xassert_ge(ichunk_fpga_based, ichunk_zero_based);
    xassert_ge(ibeam, 0L);

    FrbSnrMap ret;
    ret.dtype = coarse_snr[0].dtype;
    ret.nbeams = (coarse_snr[0].ndim == 3) ? coarse_snr[0].shape[0] : 0;
    ret.ichunk_zero_based = ichunk_zero_based;
    ret.ichunk_fpga_based = ichunk_fpga_based;
    ret.ibeam = ibeam;

    xassert((ret.dtype == Dtype(df_float, 16)) || (ret.dtype == Dtype(df_float, 32)));
    xassert_gt(ret.nbeams, 0L);

    for (long itree = 0; itree < ntrees; itree++) {
        const Array<void> &m = coarse_snr[itree];
        const Array<uint> &a = argmax_token[itree];

        xassert(m.dtype == ret.dtype);
        xassert_eq(m.ndim, 3);
        xassert_eq(m.shape[0], ret.nbeams);
        xassert_gt(m.shape[1], 0L);
        xassert_gt(m.shape[2], 0L);
        xassert_shape_eq(a, ({ m.shape[0], m.shape[1], m.shape[2] }));
        xassert(m.on_gpu() && a.on_gpu());

        ret.ndm_out.push_back(m.shape[1]);
        ret.nt_out.push_back(m.shape[2]);
    }

    ret.coarse_snr = coarse_snr;
    ret.argmax_token = argmax_token;
    return ret;
}


}  // namespace pirate

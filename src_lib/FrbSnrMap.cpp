#include "../include/pirate/FrbSnrMap.hpp"
#include "../include/pirate/BumpAllocator.hpp"

#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


void FrbSnrMap::allocate(BumpAllocator &gpu_allocator)
{
    long nt = ndm_out.size();
    xassert(nbeams > 0);
    xassert_eq(ndm_out.size(), nt_out.size());
    xassert(coarse_snr.empty() && argmax_token.empty());   // not already allocated

    coarse_snr.resize(nt);
    argmax_token.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        std::initializer_list<long> shape = { nbeams, ndm_out[itree], nt_out[itree] };
        coarse_snr[itree]   = gpu_allocator.allocate_array<void>(dtype, shape);
        argmax_token[itree] = gpu_allocator.allocate_array<uint>(shape);
    }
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
    // first-beam index by start_beam_index. (Callers that slice by ring slot
    // rather than by true beam index -- GpuDedisperser::_output_batch() and
    // FrbGrouperServer::acquire_output() -- overwrite these fields afterwards.)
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

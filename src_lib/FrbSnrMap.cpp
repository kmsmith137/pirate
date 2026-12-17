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
    xassert(out_max.empty() && out_argmax.empty());   // not already allocated

    out_max.resize(nt);
    out_argmax.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        std::initializer_list<long> shape = { nbeams, ndm_out[itree], nt_out[itree] };
        out_max[itree]    = gpu_allocator.allocate_array<void>(dtype, shape);
        out_argmax[itree] = gpu_allocator.allocate_array<uint>(shape);
    }
}


FrbSnrMap FrbSnrMap::slice(long start_beam_index, long end_beam_index) const
{
    xassert(start_beam_index >= 0);
    xassert(start_beam_index <= end_beam_index);
    xassert(end_beam_index <= nbeams);

    long nt = out_max.size();

    FrbSnrMap ret;
    ret.dtype = dtype;
    ret.nbeams = end_beam_index - start_beam_index;

    // A beam-axis slice leaves the chunk indices unchanged and shifts the
    // first-beam index by start_beam_index. (Callers that slice by ring slot
    // rather than by true beam index -- GpuDedisperser::_output_batch() and
    // FrbGrouper::acquire_output() -- overwrite these fields afterwards.)
    ret.ichunk_zero_based = ichunk_zero_based;
    ret.ichunk_fpga_based = ichunk_fpga_based;
    ret.ibeam = ibeam + start_beam_index;

    ret.ndm_out = ndm_out;
    ret.nt_out = nt_out;
    ret.out_max.resize(nt);
    ret.out_argmax.resize(nt);

    for (long itree = 0; itree < nt; itree++) {
        ret.out_max[itree]    = out_max.at(itree).slice(0, start_beam_index, end_beam_index);
        ret.out_argmax[itree] = out_argmax.at(itree).slice(0, start_beam_index, end_beam_index);
    }

    return ret;
}


}  // namespace pirate

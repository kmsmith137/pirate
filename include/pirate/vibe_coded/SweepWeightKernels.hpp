#ifndef _PIRATE_VIBE_CODED_SWEEP_WEIGHT_KERNELS_HPP
#define _PIRATE_VIBE_CODED_SWEEP_WEIGHT_KERNELS_HPP

// The two kernels of the python transform AspirationalSnrmapWeights, which computes peak-finding weights from the
// noise variance of the dedisperser's input. The formulas are at the top of AspirationalSnrmapWeights.py, and the
// numpy version is ReferenceAspirationalSnrmapWeights.py.
//
// One launch is for one tree. The first kernel follows the dispersion sweeps through the last minutes, and adds up the
// noise that each output has collected. The second one turns these sums into weights.

#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// The number of terms in the sum over 'a' (see AspirationalSnrmapWeights.py): the length of the second axis of
// 'ring' and 'sums' below.
static constexpr long sweep_weights_nterms = 3;


// Sums along dispersion sweeps.
//
//   sums      shape (2, 3, ndelays, ntout, N), output
//   ring      shape (2, 3, ngroups_ring, nring): a ring buffer in time
//
// The band is divided into groups of channels, with equal steps of dispersion delay. ring[m,a,j,:] is the noise of group j
// (j=0 is the highest frequency) in consecutive time steps of 'nt_step' samples. A tree uses the first 'ngroups' groups. For
// the i-th delay, D = delay0 + i*ddelay samples from the top to the bottom of the tree's band, and the k-th output
// time, tout = tout0 + k*dtout (relative to the start of the present chunk):
//
//   sums[m,a,i,k,n]  =  sum_j  ring[m, a, j, time step that contains  tout - D * (1 - (j+0.5)/ngroups)]
//
// where j runs over the groups in subband n. Within a time step, the noise is constant. After the present chunk, its last time step
// is used. The time steps before the start of the stream must be zero in the ring buffer.
//
//   ring_pos    position in the ring buffer of the first time step of the present chunk
//   nring_new   number of time steps per chunk. 'nring' and 'ring_pos' are multiples of it
//   n_to_flo, n_to_fhi   shape (N,), on the host: if the tree's band is divided into 'nsegments' equal segments, then subband n has
//                        the segments n_to_flo[n], ..., n_to_fhi[n]-1
//
// 'ngroups', 'nt_step' and 'nsegments' are powers of two. The ring buffer must be long enough for the longest sweep (checked).
void launch_sweep_sums(ksgpu::Array<float> &sums, const ksgpu::Array<float> &ring, long nt_step, long ring_pos, long nring_new,
                       long tout0, long dtout, long delay0, long ddelay, long ngroups, long nsegments,
                       const ksgpu::Array<int> &n_to_flo, const ksgpu::Array<int> &n_to_fhi, cudaStream_t stream);


// Weights from the sums.
//
//   weights         shape (ndm_wt, nt_wt, N, P), output
//   sums            shape (2, 3, ncells+1, ntout, N), from launch_sweep_sums()
//   factors         shape (ncells, N, P, 3)
//   flat_variance   shape (ncells, N, P)
//   loss            shape (ncells, N, P): a factor for the variance (c*q in AspirationalSnrmapWeights.py)
//   first_cell      shape (ncells, N)
//
// 'ncells' is a divisor of ndm_wt: a cell can cover several DM cells of the weights array, which then have equal weights.
//
// The variance of an output is  Y[m] = sum_a factors[...,a] * max(sums[m,a,...]),  where the maximum is over the two
// delays at the edges of the cell, and over the output times of the time cell. Time cell t has the output times t*ntout_step, ...,
// t*ntout_step + ntout - 1 - (nt_wt-1)*ntout_step, i.e. neighboring time cells can overlap. The weight is
//
//   1 / sqrt(Y[0] * loss)     if  Y[0]^2 / (Y[1] * flat_variance) > min_neff  and  icell + t >= first_cell
//   0                         otherwise
void launch_sweep_weights(ksgpu::Array<float> &weights, const ksgpu::Array<float> &sums, const ksgpu::Array<float> &factors,
                          const ksgpu::Array<float> &flat_variance, const ksgpu::Array<float> &loss,
                          const ksgpu::Array<int> &first_cell, long icell, long ntout_step, double min_neff, cudaStream_t stream);


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_SWEEP_WEIGHT_KERNELS_HPP

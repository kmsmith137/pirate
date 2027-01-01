#ifndef _PIRATE_PEAK_FINDING_KERNEL_HPP
#define _PIRATE_PEAK_FINDING_KERNEL_HPP

#include <vector>
#include <unordered_map>
#include <ksgpu/Dtype.hpp>
#include <ksgpu/Array.hpp>

#include "BumpAllocator.hpp"
#include "FrequencySubbands.hpp"
#include "KernelRegistry.hpp"
#include "ResourceTracker.hpp"


namespace pirate {
#if 0
}  // editor auto-indent
#endif

// The peak-finding kernel is the last step in the dedispersion transform.
// Its output is a pair of 2-d arrays (coarse_snr, argmax_token), and it has an auxiliary
// input 'weights' array. These inputs and outputs are nontrivial to explain, hence
// this long comment.
//
// The 'coarse_snr' array is a 2-d "coarse SNR array", indexed by (coarse-grained dm,
// coarse-grained time).
// The array shape is (ndm_out, nt_out), where ndm_out and nt_out are members of 
// struct PeakFindingKernelParams.
//
// The PeakFindingKernelParams also carry the two downsampling factors of the output arrays,
// relative to the dedispersion output that feeds the peak-finder:
//
//   dm_downsampling = 2^(R+K)     where R = frequency_subbands.pf_rank, and K >= 0 is the
//                                 number of "extra DM" bits (see the note on K below)
//   time_downsampling = Tds
//
// Dedispersion and peak-finding have the following input/output shapes:
//
//   (nbeams, ndm_out * 2^(R+K), nt_out * Tds)               tree dedispersion output (all DMs)
//      -> (nbeams, ndm_out * 2^K, fs.M, nt_out * Tds)       subband array = peak-finding input
//      -> (nbeams, ndm_out, nt_out)                         peak-finding output
//
// Each element of the 'coarse_snr' array is a detection significance in "sigmas". Conceptually,
// it is obtained by taking a maximum over a 4-D "trial array" indexed by (frequency subband, 
// fine-grained DM, fine-grained arrival time, peak-finding profile). The purpose of
// searching over trial frequency subbands is to increase SNR for FRBs that do not span
// the full frequency range.
// 
// The 'argmax_token' array has the same shape (ndm_out, nt_out). Each element of the
// argmax_token array is an uint32 "argmax token" which indicates which element of the
// 4-d trial array (from the previous paragraph) is responsible for the maximum SNR. The
// tokens are defined as follows:
//
//   token = (t) | (p << 8) | (c << 13) | (m << 16) | (mu << 24);
//
//     bits 0-7     0 <= t < time_downsampling  indexes a fine-grained arrival time
//     bits 8-12    0 <= p < P                  indexes a peak-finding profile (see below)
//     bits 13-15   1 <= c <= 7                 records the kernel's Dcore: c = log2(Dcore) + 1
//     bits 16-23   0 <= m < M                  indexes a "multiplet" (see below)
//     bits 24-31   0 <= mu < 2^K               indexes an "extra DM" (see the note on K below)
//
// Note that 't' is quantized: for a profile at peak-finding level l (i.e. boxcar length
// 2^l), 't' is a multiple of min(Dcore, 2^l), where Dcore is the internal time-downsampling
// factor of the kernel that wrote the token (see validate_dcore() below). Each token records
// its own Dcore in the field 'c', so a token can be decoded from the DedispersionPlan alone
// (DedispersionPlan::decode_argmax()). The field is never zero: c = 0 marks a malformed token,
// for example an array element that no kernel wrote. The field's 3 bits are why
// validate_dcore() requires Dcore <= 64.
//
// parse_argmax_token() (below) unpacks the five fields.
//
// Note on K: K = log2(dm_downsampling) - pf_rank is the number of DM bits below the
// multiplet's resolution that the peak-finder max-reduces over. Its input array has
// (ndm_out << K) DM rows, and the low K bits of that index -- 0 <= mu < 2^K, the token's
// fourth byte -- are reduced along with the multiplet index. All three peak-finders accept
// any K >= 0: the reference kernel and the standalone GpuPeakFindingKernel read the extra
// DMs from the (ndm_out << K, M) input array, and CoalescedDdKernel2 folds them in as it
// dedisperses.
//
// It's convenient to combine the (frequency_subband, fine-grained DM) axes into
// a single axis, indexed by a "multiplet" 0 <= m < M. The FrequencySubband helper
// class contains information about the frequency subband scheme. In particular:
//
//   FrequencySubband::N = number of distinct frequency subbands
//   FrequencySubband::M = number of distinct multiplets (freq_subband, fine_dm)
//
// The peak-finding profile 0 <= p < P indexes a trial profile (in time) which is
// used to implement a (roughly) matched filter for a range of pulse widths.
// See notes/tex_sections/dedispersion_theory.tex for details. The total number of profiles P is given by:
//
//   P = 1 + 3 * log2(max_kernel_width)
//
// where max_kernel_width is specified in DedispersionConfig, and is also a member
// of 'struct PeakFindingKernelParams'.
//
// Now we have fully described the 'coarse_snr' and 'argmax_token' arrays.
// Next, we describe the weights array 'wt', which is an argument to the peak-finder.
//
// For each set of trial parameters, we compute an "unnormalized" peak-finding output
// in whatever normalization is convenient for the GPU kernel. The 'wt' array contains
// the multiplier which converts to detection significants in "sigmas". We make the
// approximation that the normalization only depends on the multiplet 0 <= m < M
// (see above) through its frequency subband 0 <= n < N. Then, the 'wt' array is
// a logical 4-d array (for each beam) with shape:
//
//   (ndm_wt, nt_wt, N, P)    (*)
//
// where (ndm_wt, nt_wt) divide evenly into (ndm_out, nt_out).
//
// On the CPU, the weights array is represented as a 4-d array with shape (*), but
// on the GPU we use a complicated, non-contiguous representation which is convenient
// for the GPU kernel. The helper class 'GpuPfWeightLayout' is intended to hide the
// details of the GPU memory layout, by providing helper functions to convert from (*).


// Unpacks the five fields of an argmax token (see the token format above). Dcore is
// 1 << (c-1), or 0 if the token's field c is 0.
//
// Does no range checks and never throws: each caller checks the fields against its own
// kernel or tree (ReferencePeakFindingKernel::eval_tokens(), DedispersionPlan::decode_argmax()),
// and must reject Dcore == 0.
struct ArgmaxTokenFields { long t, p, Dcore, m, mu; };
extern ArgmaxTokenFields parse_argmax_token(uint argmax_token);


struct PeakFindingKernelParams
{
    std::vector<long> subband_counts;   // same meaning as FrequencySubbands.subband_counts
    ksgpu::Dtype dtype;

    long max_kernel_width = 0;
    long beams_per_batch = 0;
    long total_beams = 0;

    // Downsampling factors of the output arrays, see the comment at the top of this file.
    // Both are powers of two, and dm_downsampling is a multiple of 2^pf_rank (the quotient
    // is 2^K).
    long dm_downsampling = 0;
    long time_downsampling = 0;

    // Peak-finding input array has shape (beams_per_batch, ndm_out << K, fs.M, nt_in),
    // where nt_in = nt_out * time_downsampling.
    // Output arrays (coarse_snr, argmax_token) have shape (beams_per_batch, ndm_out, nt_out).
    // Weight array has shape (beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles).

    long ndm_out = 0;
    long ndm_wt = 0;
    long nt_out = 0;
    long nt_wt = 0;

    void validate() const;  // throws an exception if anything is wrong

    // Fill 'out' with peak-finding weights.
    //
    //   'out'          shape (beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles)
    //   'variances'    shape (ndm_wt, fs.N, nprofiles), or empty (see below)
    //
    // If 'variances' is non-empty, sets weights[d,n,p] = 1/sqrt(variances[d,n,p]).
    //
    // If 'variances' is EMPTY, uses the "bare-kernel" unit-variance-input prescription instead
    // (per-profile = 1/sqrt(zero-lag kernel autocorrelation), broadcast over subband/dm) --
    // appropriate for testing a bare peak-finding or cdd2 kernel.
    // randomize=true scales each weight by a sparse random factor (see the .cu); randomize=false
    // uses the base_weights directly (no random multiplier).
    //
    // Note: member of PeakFindingKernelParams, rather than ReferencePeakFindingKernel,
    // since constructing a ReferencePeakFindingKernel just to generate weights would
    // eagerly allocate large buffers.
    void fill_host_weights(ksgpu::Array<float> &out, const ksgpu::Array<double> &variances, bool randomize) const;
};


// Throws unless 'Dcore' is a legal peak-finder core factor for output downsampling
// 'Dout' = nt_in / nt_out: a power of two dividing Dout, and at most 64 (the largest value
// the argmax token's 3-bit Dcore field can record, see the token format above).
//
// Dcore sets the time granularity of the argmax tokens -- at peak-finding level l the
// token's fine-time field is a multiple of min(Dcore, 2^l) -- and it is a property of the
// peak-finding KERNEL, not of the params. A GPU kernel's Dcore is compiled in and read back
// from GpuPeakFindingKernel::RegistryValue::Dcore; a ReferencePeakFindingKernel takes it as
// a constructor argument. Either way, every token the kernel writes records it.
//
// Defined in PeakFindingKernel.cu, next to PeakFindingKernelParams::validate().
extern void validate_dcore(long Dcore, long Dout);


// NOTE: this class and ReferencePfSquare (bottom of this file) independently encode the same
// kernel bank h_{lambda,q}. That duplication is deliberate -- it is what makes
// GpuPfSquare::test_random() an independent test rather than a restatement of the GPU kernel
// -- and ReferencePfSquare::test_vs_peak_finder() is what stops the two encodings from
// drifting apart. Do not reimplement either class in terms of the other.

struct ReferencePeakFindingKernel
{
    // Parameters specified at construction.
    PeakFindingKernelParams params;  // beams_per_batch, total_beams, {dm,time}_downsampling, {ndm,nt}_{out,wt}
    FrequencySubbands fs;            // pf_rank, N, M
    long Dcore = 0;                  // constructor argument (see validate_dcore())

    // Derived parameters, computed in constructor.
    long nbatches = 0;         // = (total_beams / beams_per_batch)
    long nprofiles = 0;        // = (3 * log2(max_kernel_width) + 1)
    long nt_in = 0;            // = (nt_out * time_downsampling)
    long K = 0;                // = log2(dm_downsampling) - fs.pf_rank, see the note on K above
    long pow2_K = 0;           // = pow2(K), the number of input DMs per output DM

    // Note that the reference kernel uses float32, regardless of what dtype is specified.
    // All arrays must be fully contiguous (this could be changed if needed).

    ReferencePeakFindingKernel(const PeakFindingKernelParams &params, long Dcore);

    // The reference kernel uses float32, regardless of what dtype is specified.
    //
    // Note: to get a VARIANCE out of a peak-finding input array, use ReferencePfSquare (at the
    // bottom of this file) rather than the peak-finder. It computes sum_t (h_p * y)[t]^2 at
    // every time sample, which is the quantity a variance map is defined in terms of, and its
    // row order is the caller's rather than the peak-finder's multiplet convention.
    void apply(ksgpu::Array<float> &coarse_snr,    // shape (beams_per_batch, ndm_out, nt_out)
               ksgpu::Array<uint> &argmax_token,   // shape (beams_per_batch, ndm_out, nt_out)
               const ksgpu::Array<float> &in,      // shape (beams_per_batch, ndm_out << K, fs.M, nt_in)
               const ksgpu::Array<float> &wt,      // shape (beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles)
               long ibatch,                        // 0 <= ibatch < nbatches
               bool debug = false);                // enables verbose debugging output

    // eval_tokens() is used in testing, and takes some time to explain!
    // 
    // Inputs:
    //   - 'wt' array (same meaning as apply())
    //   - 'argmax_token' array (argmax tokens, same format as 'argmax_token' in apply())
    //
    // Output:
    //   - 'out' array (same shape as 'coarse_snr' in apply())
    //
    // The output array is computed by rerunning the peak-finding computation, but
    // instead of taking the "max" over the 4-d trials array, we take a single
    // trial (per output array element) specified by the 'argmax_token' array.
    //
    // This is useful in a testing context as follows.
    // Suppose that we want to compute the reference/gpu peak-finding kernels.
    // We run both kernels, obtaining four arrays:
    //  (cpu_coarse_snr, cpu_argmax_token, gpu_coarse_snr, gpu_argmax_token)
    //
    // The 'cpu_coarse_snr' and 'gpu_coarse_snr' arrays should agree, and can be compared
    // directly. However, because of near-ties and roundoff error, the argmax token arrays
    // won't necessarily be equal, and can't be compared exactly. However, the following
    // procedure is a complete test of 'gpu_argmax_token'.
    //
    //    eval_tokens(gpu_argmax_token) -> tmp
    //    assert_arrays_equal(tmp, cpu_coarse_snr)
    //
    // For an example, see GpuPeakFindingKernel::test() in PeakFindingKernel.cu.
    //
    // Note: eval_tokens() reads temp arrays, which are computed in apply() and stored
    // in the ReferencePeakFinder. You'll notice that eval_tokens() doesn't take an 'in'
    // array -- the input data comes from the most recent call to apply().
    //
    // Every element of 'argmax_token' must be a valid token whose Dcore field matches this
    // kernel's Dcore (otherwise eval_tokens() throws). In particular, a zero-filled array
    // is rejected: fill unused elements with a valid token.

    void eval_tokens(ksgpu::Array<float> &out,  // output array, shape (beams_per_batch, ndm_out, nt_out)
        const ksgpu::Array<uint> &argmax_token, // input array, shape (beams_per_batch, ndm_out, nt_out)
        const ksgpu::Array<float> &wt);         // input array, shape (beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles)

    // Make a mean-zero input array for testing.
    // Returns shape (nbeams_per_batch, ndm_out << K, fs.M, nt_in)
    ksgpu::Array<float> make_random_input_array();

    // Note: peak-finding weights are generated by PeakFindingKernelParams::fill_host_weights()
    // (it needs only the params, not the kernel). Call params.fill_host_weights(...).

    // At "level" l (where 0 <= l < log2(Wmax)), we have an array 'tmp_arr' containing input
    // array elements downsampled by 2^l (prepadded with data from the previous chunk).
    //
    //  - tmp_dt[l]: step size (in time) of temp array
    //  - tmp_nt[l]: number of time samples in temp array
    //  - tmp_arr[l]: array of shape (B, D, pow2_K, M, tmp_nt[l])
    //
    // The (pow2_K, M) axes are the input array's own structure: tmp_arr[l][b,d,mu,m,:] is the
    // downsampled input row ((d << K) | mu), multiplet m, so the fill from 'in' is a straight
    // copy per (d, mu, m) triple.
    //
    // Array element tmp_arr[l][b,d,mu,m,j] is obtained by summing:
    //
    //    in[b, (d << K) | mu, m, ilo:(ilo+2^l)]    where ilo = -tpad + j*tmp_dt[l]
    //
    // We also compute the following members, for convenience in computing
    // "triggers":
    //
    //   - tmp_iout[l]: "base" time index in tmp_arr
    //   - tmp_nout[l]: number of tmp time indices per output time index
    //   - tmp_sout[l]: spacing between tmp time indices that are logically contiguous
    //
    // To be totally precise about what these mean, when we compute triggers
    // for p=3*l+q and 0 <= tout < nt_out, we use a loop like this:
    //
    //   I = tmp_iout[l];   // base
    //   nsamp = tmp_nout[l];   // count
    //   S = tmp_sout[l];   // spacing
    //
    //   for (isamp = 0; isamp < nsamp; isamp++) {
    //       float x_0 = tmp_arr[l][b,d,mu,m, I + tout*nsamp + isamp - (q-1)*S];
    //       float x_1 = tmp_arr[l][b,d,mu,m, I + tout*nsamp + isamp - (q-2)*S];
    //           ...
    //       float x_end = tmp_arr[l][b,d,mu,m, I + tout*nsamp + isamp];

    long tpad = 0;  // prepadding (in "input time samples"), same for all levels
    long num_levels = 0;
    long expected_ibatch = 0;  // checked in apply()

    std::vector<long> tmp_dt;
    std::vector<long> tmp_nt;
    std::vector<long> tmp_iout;
    std::vector<long> tmp_nout;
    std::vector<long> tmp_sout;
    std::vector<ksgpu::Array<float>> tmp_arr;   // shape (B, D, pow2_K, M, tmp_nt[l])

    // The reference rl allocates persistent state in the constructor (not a separate
    // allocate() method). We just save the last (tpad) samples from the previous chunk.

    ksgpu::Array<float> pstate;  // shape (total_beams, ndm_out, pow2_K, M, tpad)

    // Helper for eval_tokens()
    static std::runtime_error _bad_token(uint argmax_token, const char *why);
};


// -------------------------------------------------------------------------------------------------


// GpuPfWeightLayout: describes the layout of peak-finding weights on the GPU.
//
// Peak-finding weights are logically a 5-d array with shape:
//
//   (beams_per_batch, ndm_wt, nt_wt, N, P)        (*)
//
// where:
//
//  - ndm_wt = number of DMs in weights array (downsampled relative to tree)
//  - nt_wt = number of time samples in weights array (downsampled relative to tree)
//  - P = number of peak-finding profiles
//  - N = number of frequency subbands N
//
// The on-GPU memory layout is more complicated than (*)! Details of this layout
// are important in the autogenerated cuda kernels, but can be mostly opaque to
// the non-autogenerated C++ code. The only aspect that may be important is that
// the shape is 7-d, and the leading axis is 'nbeams'. For full documentation of 
// the layout, see 'class cuda_generator.PfWeightLayout' in the python code.
//
// When an (autogenerated) GPU kernel is retrieved from the registry, it comes
// with a GpuPfWeightLayout instance describing its expected memory layout. This
// instance has member functions to_gpu()) which are intended to hide details
// of the layout.
//
// ** NOTE ** GpuPfWeightLayout is too slow for "hot loops" (~100 ms/beam for
// CHORD, and also synchronizes the GPU) but is fast enough for one-time server
// initialization, or for testing.


struct GpuPfWeightLayout
{
    ksgpu::Dtype dtype;
    
    long N = 0;     // number of distinct frequency subbands
    long P = 0;     // number of peak-finding kernels

    // Used internally to define layout.
    long Pouter = 0;
    long Pinner = 0;
    long Tinner = 0;
    long touter_byte_stride = 0;

    // The returned shape is 7-d, and the leading axis is 'nbeams'.
    std::vector<long> get_shape(long nbeams, long ndm_wt, long nt_wt) const;
    std::vector<long> get_strides(long nbeams, long ndm_wt, long nt_wt) const;

    // Copies weights array from host to GPU (also converts fp32 -> fp16 if needed).
    // The source array has the straightforward layout (nbeams, ndm_wt, nt_wt, N, P).
    // The destination array has the complicated layout assumed by the GPU kernel.
    // This function is intended to help hide details of the GPU layout.
    // Note: poorly optimized! (Intended for unit tests.)

    // First version: copies into an existing GPU array, asserting that 'dst' is
    // on the GPU with the expected shape and strides. The copy is a cudaMemcpy on the
    // legacy default stream: ordered with blocking streams (e.g. CudaStreamPool's), but
    // NOT with non-blocking ones, so if a kernel on a non-blocking stream may still be
    // reading 'dst', synchronize that stream first.
    void to_gpu(ksgpu::Array<void> &dst, const ksgpu::Array<float> &src) const;
    
    // Second version: creates a new GPU array and calls the first version.
    ksgpu::Array<void> to_gpu(const ksgpu::Array<float> &src) const;

    // Throws an exception if anything is wrong.
    void validate() const;
};


// Note that the GpuPeakFindingKernel is not actually used in the GpuDedisperser!
//
// Instead, the GpuDedisperser uses a coalesced kernel (CoalescedDdKernel2) which
// combines the second half of the dedispersion transform and peak-finding, without
// a global memory read-write cycle in between.
//
// The GpuPeakFindingKernel is useful because it implements a subset of 
// CoalescedDdKernel2, which can be unit-tested in isolation. (When I was first
// writing all this code, passing unit tests for GpuPeakFindingKernel took a
// while, and CoalescedDdKernel2 was smooth sailing afterwards.)

struct GpuPeakFindingKernel
{
    // Takes the same params as ReferencePeakFindingKernel, K > 0 included. The registry key
    // is (dtype, subband_counts, K, Tinner, Dout, Wmax); a combination that was not compiled
    // fails in the registry lookup.
    GpuPeakFindingKernel(const PeakFindingKernelParams &params);

    void allocate(BumpAllocator &allocator);

    // The 'weights' array has logical shape (beams_per_batch, ndm_wt, nt_wt, N, P),
    // but is passed to the gpu kernel in a complicated, non-contiguous layout. To put
    // an array into the proper layout, call GpuPfWeightLayout::to_gpu().

    void launch(ksgpu::Array<void> &coarse_snr,     // shape (beams_per_batch, ndm_out, nt_out)
                ksgpu::Array<uint> &argmax_token,   // shape (beams_per_batch, ndm_out, nt_out)
                const ksgpu::Array<void> &in,       // shape (beams_per_batch, ndm_out << K, M, nt_in)
                const ksgpu::Array<void> &wt,       // see comment above
                long ibatch,                        // 0 <= ibatch < nbatches
                cudaStream_t stream);               // NULL stream is allowed, but is not the default);

    // If short_circuit=true, then we run some ReferencePeakFindingKernel tests, 
    // but don't test the GPU peak-finder.
    static void test_random(bool short_circuit=false);

    // ------------------------  Members  ------------------------

    PeakFindingKernelParams params;  // beams_per_batch, total_beams, {dm,time}_downsampling, {ndm,nt}_{out,wt}
    FrequencySubbands fs;            // pf_rank, N, M

    // Derived parameters chosen by the kernel.
    GpuPfWeightLayout pf_weight_layout;     // layout of peak-finding weights in GPU memory
    std::vector<long> expected_wt_shape;    // from pf_weight_layout.get_shape()
    std::vector<long> expected_wt_strides;  // from pf_weight_layout.get_strides()
    long Dcore = 0;                         // internal downsampling factor

    // Derived parameters, computed in constructor.
    ksgpu::Dtype dtype;        // = params.dtype
    long Dout = 0;             // = params.time_downsampling
    long K = 0;                // = log2(params.dm_downsampling) - fs.pf_rank, see the note on K above
    long nbatches = 0;         // = (total_beams / beams_per_batch)
    long nprofiles = 0;        // = (3 * log2(max_kernel_width) + 1)

    // It's easiest to represent the persistent_state as dtype=uint, since we parameterize
    // its size using registry_value.PW32 = "number of 32-bit registers per warp".
    ksgpu::Array<uint> persistent_state;  // shape (total_beams, ndm_out, registry_value.PW32)
    bool is_allocated = false;
    long expected_ibatch = 0;

    // All rates are "per call to launch()".
    ResourceTracker resource_tracker;

    // -------------------- Internals start here --------------------

    struct RegistryKey
    {
        ksgpu::Dtype dtype;   // either float16 or float32
        std::vector<long> subband_counts;  // length (rank+1)
        long K = 0;           // extra-DM bits, see the note on K above
        long Tinner = 0;      // for weights
        long Dout = 0;
        long Wmax = 0;
    };

    struct RegistryValue
    {
        // cuda_kernel(const void *in, void *coarse_snr, uint *argmax_token, const void *wt, void *pstate, uint nt_in, uint ndm_out_per_wt, uint nt_in_per_wt)
        //
        // in: shape (B*W, 2^K, M, nt_in), i.e. one (mu, m) block of (2^K * M) rows per warp
        // coarse_snr: shape (B*W, nt_in/Dout)
        // argmax_token: shape (B*W, nt_in/Dout)
        // wt: complicated format (from class PfWeightLayout, see below)
        // pstate: (B*W, PW32) where PW32 = pstate 32-bit registers per warp
        // nt_in: number of input time samples
        // ndm_out_per_wt: dm downsampling factor for weight array (relative to *output*)
        // nt_in_per_wt: time downsampling factor for weight array (relative to *input*)
        //
        // Caller is responsible for checking:
        //   - ndm_out_per_wt and nt_in_per_wt are powers of two
        //   - If Tinner == 1, then nt_in_per_wt >= (32 * simd_width)
        //   - If Tinner > 1, then nt_in_per_wt == (32 * simd_width) / Tinner
        //   - nt_in is a mutliple of nt_in_per_wt
        //   - nt_in is a multiple of (32 * simd_width)
        //   - total warps (B*W) is a multiple of ndm_out_per_wt
        //
        // Launch with {32,W,1} threads/block and {B,1,1} threadblocks.

        void (*cuda_kernel)(const void *, void *, uint *, const void *, void *, uint, uint, uint) = nullptr;

        // Layout of peak-finding weights in GPU memory, expected by the kernel.
        GpuPfWeightLayout pf_weight_layout;

        long Dcore = 0;   // internal downsampling factor (see discussion above)
        long PW32 = -1;   // number of 32-bit registers per warp (= "one pf_rank")
    };

    // Non-static members for interacting with the kernel registry.
    RegistryKey registry_key;
    RegistryValue registry_value;

    using Registry = KernelRegistry<RegistryKey, RegistryValue>;

    // Static member function to access registry.
    static Registry &registry();

    // Static member functions to query registry.
    static long registry_size() { return registry().size(); }
    static void show_registry() { registry().show(); }
};

// Defined in PeakFindingKernel.cu
extern bool operator==(const GpuPeakFindingKernel::RegistryKey &k1, const GpuPeakFindingKernel::RegistryKey &k2);
extern std::ostream &operator<<(std::ostream &os, const GpuPeakFindingKernel::RegistryKey &k);
extern std::ostream &operator<<(std::ostream &os, const GpuPeakFindingKernel::RegistryValue &v);


// -------------------------------------------------------------------------------------------------
//
// Unit tests of peak-finding "microkernels".
//
// The code generator has a modular structure, where larger kernels are built up from "microkernels".
// Since debugging autogenerated kernels can be painful, it's useful to take it one step at a time,
// by individually testing the microkernels, before attempting to pass unit tests on a large kernel.


// Everything after this point is KernelRegistry boilerplate.
// First, a registry for test_pf_weight_reader kernels.
struct PfWeightReaderMicrokernel
{
    struct RegistryKey
    {
        ksgpu::Dtype dtype;     // either float16 or float32
        std::vector<long> subband_counts;  // length (rank+1)
        long K = 0;             // extra-DM bits: the kernel reads for the peak-finder's pair index, 2^K per multiplet
        long Dcore = 0;
        long Tinner = 0;
        long P = 0;
    };

    struct RegistryValue
    {
        // cuda_kernel(void *out, const void *in, uint nt_in, uint nt_in_per_wt)
        //
        // out: shape (nt_in/Dcore, Mouter*Minner, Pouter*Pinner)
        // in: shape (nt_in/(nt_in_per_wt*Tinner), Pouter, N, Tinner, Pinner)
        // nt_in: number of input time samples
        // nt_in_per_wt: time downsampling factor for weight array
        //
        // Caller is responsible for checking:
        //   - nt_in_per_wt is a power of two
        //   - If Tinner == 1, then nt_in_per_wt >= (32 * simd_width)
        //   - If Tinner > 1, then nt_in_per_wt == (32 * simd_width) / Tinner
        //   - nt_in is a mutliple of nt_in_per_wt
        //   - nt_in is a multiple of (32 * simd_width)
        //
        // Launch with 32 threads, 1 block.
        
        void (*cuda_kernel)(void *, const void *, uint, uint) = nullptr;

        // Layout of peak-finding weights in GPU memory, expected by the kernel.
        GpuPfWeightLayout pf_weight_layout;

        long Mouter = 0;
        long Minner = 0;
    };

    using Registry = KernelRegistry<RegistryKey, RegistryValue>;

    // Static member function to access registry.
    static Registry &registry();

    // Static member functions to query registry.
    static long registry_size() { return registry().size(); }
    static void show_registry() { registry().show(); }

    // Static member function: runs one randomized test iteration.
    static void test_random();
};

// Defined in PeakFindingKernel.cu
extern bool operator==(const PfWeightReaderMicrokernel::RegistryKey &k1, const PfWeightReaderMicrokernel::RegistryKey &k2);
extern std::ostream &operator<<(std::ostream &os, const PfWeightReaderMicrokernel::RegistryKey &k);
extern std::ostream &operator<<(std::ostream &os, const PfWeightReaderMicrokernel::RegistryValue &v);


// Registry for test_pf_output kernels.
struct PfOutputMicrokernel
{
    
    struct RegistryKey
    {
        ksgpu::Dtype dtype;   // either float16 or float32
        int Dout = 0;
    };

    struct RegistryValue
    {
        // cuda_kernel(void *zout, uint *aout, void *zin, uint *ain, uint nt_in)
        //
        // zout: shape (nt_in//Dout)
        // aout: shape (nt_in//Dout)
        // zin: shape (4, nt_in)
        // ain: shape (4, nt_in)
        // nt_in: number of input time samples
        //
        // Caller is responsible for checking:
        //   - nt_in is a multiple of (32 * simd_width)

        void (*cuda_kernel) (void *, uint *, void *, uint *, uint) = nullptr;
    };
    
    using Registry = KernelRegistry<RegistryKey, RegistryValue>;

    // Static member function to access registry.
    static Registry &registry();

    // Static member functions to query registry.
    static long registry_size() { return registry().size(); }
    static void show_registry() { registry().show(); }

    // Static member function: runs one randomized test iteration.
    static void test_random();
};

// Defined in PeakFindingKernel.cu
extern bool operator==(const PfOutputMicrokernel::RegistryKey &k1, const PfOutputMicrokernel::RegistryKey &k2);
extern std::ostream &operator<<(std::ostream &os, const PfOutputMicrokernel::RegistryKey &k);
extern std::ostream &operator<<(std::ostream &os, const PfOutputMicrokernel::RegistryValue &v);


// -------------------------------------------------------------------------------------------------
//
// The "PfSquare" kernels (ReferencePfSquare, GpuPfSquare): convolve with the peak-finding
// kernels h_p and accumulate sum_t (h_p * y)^2.
//
// The sum can be split in time: a chunk of 'nt_in' samples is divided into 'nt_out' equal parts,
// and there is one output for each part. With nt_out=1, it is the sum over the whole chunk.
//
// These are for variance calculations
// (see notes/tex_sections/variance_map_brute_force.tex), not for the real-time search. Two differences from the
// peak-finders above are essential rather than incidental:
//
//   - No weights, no max, no argmax, no coarse-graining. The output is the raw sum of
//     squares, which is what a variance map needs.
//
//   - The convolution is evaluated at EVERY time sample. The peak-finders evaluate h_p only
//     on a grid of spacing min(Dcore, 2^lambda), which is harmless when you want the
//     variance of one output element (all elements have the same variance), but wrong when
//     you want a sum over the whole time axis. So there is no Dcore here.
//
// The (dm, multiplet, beam) structure of the caller's data is irrelevant to these kernels:
// every axis except time is a spectator. So the input is a 2-d array of 'nrows'
// independent time series, and the caller flattens whatever it has into that. In
// particular a subband array, shape (beams_per_batch, Dpf, M, ntime) -- a
// GpuSbDedispersionKernel 'sb_out', or a ReferenceDedisperser 'out_sb' -- is fully
// contiguous and reshapes to (beams_per_batch * Dpf * M, ntime) for free. This is what
// makes the variance-map tools independent of the peak-finder's multiplet convention.
//
// Both run incrementally: call launch()/apply() once per (time chunk, beam batch). The
// (2 * max_kernel_width) input samples preceding each chunk are carried in
// 'persistent_state', so that profiles overlapping a chunk boundary are exact. (They may
// span several chunks, if the chunks are short.)
//
// The 'acc' array is float64. With accumulate=true (the default) each call ADDS this chunk's
// sums of squares to it (+=), and the caller zeroes it to start a new accumulation; with
// accumulate=false each call OVERWRITES it with this chunk's sums. Float64 matters: a sweep
// accumulates ~10^5 terms per element, which float32 could not hold. The GPU kernel does not
// pay for it, since the float64 add happens once per output element, not once per sample (see
// the accumulation comment in the .cu).


// The CPU reference implementation, with the same conventions as GpuPfSquare below: same
// 'nprofiles', same 'tpad' history, the same 'accumulate' flag, and the same ibatch ordering
// requirement. Two deliberate differences:
//
//   - Persistent state is allocated in the constructor, so there is no allocate().
//
//   - There is NO "nt_in/nt_out is a multiple of 32" requirement. That is a GPU blocking
//     constraint, not a property of the quantity being computed, and leaving it out keeps
//     test_vs_peak_finder() free to choose its shapes. The two classes remain comparable
//     wherever the GPU kernel will run at all, which is the only place they are compared.
//
// NOTE: this class and ReferencePeakFindingKernel independently encode the same kernel bank
// h_{lambda,q}. That duplication is the price of GpuPfSquare::test_random() being a real
// test of the GPU cascade rather than a restatement of it (see the comment on test_random()
// in the .cu); test_vs_peak_finder() is what stops the two encodings from drifting apart,
// and neither class may be reimplemented in terms of the other.

struct ReferencePfSquare
{
    // 'ndm' is the number of independent time series per beam: any positive value, and not a
    // DM axis -- it need not be a power of two. 'nt_out' is the number of equal parts that each
    // chunk is divided into (any divisor of nt_in).
    ReferencePfSquare(long max_kernel_width, long total_beams, long beams_per_batch,
                      long ndm, long nt_in, long nt_out);

    // acc += sum_t (h_p * in)[t]^2, with one sum for each of the 'nt_out' parts of the chunk. With
    // accumulate=false, acc = (the same sums) instead.
    //
    // Reminder: a "chunk" is a range of time indices, and a "batch" is a range of beam
    // indices. Since 'persistent_state' carries the inter-chunk history, calls must be
    // ordered ibatch = 0, 1, ..., nbatches-1, 0, 1, ... (checked, and the same convention as
    // GpuPfSquare::launch() and ReferencePeakFindingKernel::apply()).

    void apply(ksgpu::Array<double> &acc,       // shape (beams_per_batch, ndm, nt_out, nprofiles)
               const ksgpu::Array<float> &in,   // shape (beams_per_batch, ndm, nt_in)
               long ibatch,                     // 0 <= ibatch < nbatches
               bool accumulate = true);         // false: overwrite 'acc' instead of adding

    // Static member function: the cross-family test against ReferencePeakFindingKernel.
    // Runs one randomized iteration; see the comment on the definition in the .cu.
    // Called by 'python -m pirate_frb test --pfsq'.
    static void test_vs_peak_finder();


    // ------------------------  Members  ------------------------

    long max_kernel_width = 0;   // power of two, <= constants::max_pf_width
    long total_beams = 0;
    long beams_per_batch = 0;
    long ndm = 0;
    long nt_in = 0;
    long nt_out = 0;

    long nprofiles = 0;   // = (3 * log2(max_kernel_width) + 1)
    long nbatches = 0;    // = (total_beams / beams_per_batch)
    long nrows = 0;       // = (beams_per_batch * ndm), the number of time series per apply()
    long num_levels = 0;  // = max(log2(max_kernel_width), 1)

    // Number of input samples carried between chunks. Same value as GpuPfSquare::tpad,
    // whose comment explains the rounding up to 32.
    long tpad = 0;        // = max(2 * max_kernel_width, 32)

    // Shape (total_beams, ndm, tpad): the 'tpad' input samples preceding the next chunk.
    // Allocated and zeroed by the constructor; sliced along the beam axis in apply().
    ksgpu::Array<float> persistent_state;
    long expected_ibatch = 0;   // checked in apply()

    // Scratch for apply(), shape (num_levels+1, tpad+nt_in): the boxcar cascade b_0..b_L of
    // one row, materialized over the chunk and its preceding history.
    ksgpu::Array<float> boxcars;
};


struct GpuPfSquare
{
    // 'ndm' is the number of independent time series per beam (any positive value; it need
    // not be a power of two). 'nt_out' is the number of equal parts that each chunk is divided
    // into. The length (nt_in/nt_out) of a part must be a multiple of 32. 'nt_in' may be less
    // than 'tpad'.
    GpuPfSquare(long max_kernel_width, long total_beams, long beams_per_batch,
                long ndm, long nt_in, long nt_out);

    // Note: allocate() initializes or zeroes all arrays (i.e. no array is left uninitialized).
    void allocate(BumpAllocator &allocator);

    // launch(): asynchronously launch kernel, and return without synchronizing stream.
    //
    // Reminder: a "chunk" is a range of time indices, and a "batch" is a range of beam
    // indices. Since 'persistent_state' carries the inter-chunk history, calls must be
    // ordered ibatch = 0, 1, ..., nbatches-1, 0, 1, ... (checked, and the same convention
    // as ReferencePeakFindingKernel::apply()).

    void launch(ksgpu::Array<double> &acc,   // shape (beams_per_batch, ndm, nt_out, nprofiles), fully contiguous
                const ksgpu::Array<float> &in,  // shape (beams_per_batch, ndm, nt_in)
                long ibatch,                 // 0 <= ibatch < nbatches
                cudaStream_t stream,         // NULL stream is allowed, but is not the default
                bool accumulate = true);     // false: overwrite 'acc' instead of adding

    // Static member function: runs one randomized test iteration.
    // Called by 'python -m pirate_frb test --pfsq'.
    static void test_random();


    // ------------------------  Members  ------------------------

    long max_kernel_width = 0;   // power of two, <= constants::max_pf_width
    long total_beams = 0;
    long beams_per_batch = 0;
    long ndm = 0;
    long nt_in = 0;
    long nt_out = 0;

    long nprofiles = 0;   // = (3 * log2(max_kernel_width) + 1)
    long nbatches = 0;    // = (total_beams / beams_per_batch)
    long nrows = 0;       // = (beams_per_batch * ndm), the number of time series per launch

    // Number of input samples carried between chunks. The longest peak-finding kernel
    // h_{Lambda-1,3} spans (2 * max_kernel_width) samples, which is the real requirement;
    // we round up to 32 so that the kernel's warm-up loop is a whole number of warp-wide
    // iterations. (Extra history is harmless -- it just lengthens the warm-up.) A chunk may
    // be shorter than this, in which case the history spans several chunks.
    long tpad = 0;        // = max(2 * max_kernel_width, 32)

    // Shape (total_beams, ndm, tpad): the 'tpad' input samples preceding the next chunk.
    // Allocated and zeroed by allocate(); sliced along the beam axis in launch().
    ksgpu::Array<float> persistent_state;
    bool is_allocated = false;
    long expected_ibatch = 0;   // checked in launch()

    // All rates are "per call to launch()".
    ResourceTracker resource_tracker;
};


// -------------------------------------------------------------------------------------------------
//
// GpuPfSquareAverager: averages the output of GpuPfSquare over the rows that share a peak-finding
// weight, and divides by the number of time samples.
//
// This gives the variance of the peak-finder's trials before weights are applied, for each weight
// (GpuDedisperser's optional output 'unweighted_dd_variance'). In detail: the input of a
// peak-finding kernel is an array 'sb_out' of shape (beams_per_batch, Dpf, M, nt), where M counts
// the pairs (subband, fine DM). The peak-finding weights have shape (beams_per_batch, ndm_wt, nt_wt,
// N, nprofiles). So one weight is used for all fine DMs of one subband, in (Dpf / ndm_wt)
// consecutive coarse DMs, and in (nt / nt_wt) consecutive time samples.
//
// Usage, where 'sums' and 'variance' have the shapes given at launch() below:
//
//   GpuPfSquare sq(max_width, total_beams, beams_per_batch, Dpf*M, nt, nt_wt);
//   GpuPfSquareAverager avg(fs, sq.nprofiles, beams_per_batch, Dpf, ndm_wt, nt_wt, nt / nt_wt);
//
//   sq.launch(sums, sb_out.reshape({beams_per_batch, Dpf*M, nt}), ibatch, stream, false);
//   avg.launch(variance, sums, stream);
//
// The kernel has no state, and needs no GPU memory. The output is deterministic: for the same
// input, it is the same in every bit.

struct GpuPfSquareAverager
{
    // 'nt_per_wt' is the number of time samples in each element of 'sums'.
    GpuPfSquareAverager(const FrequencySubbands &fs, long nprofiles, long beams_per_batch,
                        long Dpf, long ndm_wt, long nt_wt, long nt_per_wt);

    // launch(): asynchronously launch kernel, and return without synchronizing stream.
    // Both arrays must be fully contiguous, and on the GPU.

    void launch(ksgpu::Array<float> &out,          // shape (beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles)
                const ksgpu::Array<double> &sums,  // shape (beams_per_batch, Dpf * fs.M, nt_wt, nprofiles)
                cudaStream_t stream);              // NULL stream is allowed, but is not the default

    // Static member function: runs one randomized test iteration.
    // Called by 'python -m pirate_frb test --pfsq'.
    static void test_random();

    FrequencySubbands fs;
    long nprofiles = 0;
    long beams_per_batch = 0;
    long Dpf = 0;
    long ndm_wt = 0;
    long nt_wt = 0;
    long nt_per_wt = 0;

    // All rates are "per call to launch()".
    ResourceTracker resource_tracker;
};


// The CPU reference implementation of GpuPfSquareAverager::launch(). The other parameters are
// determined by the array shapes.
void reference_pf_square_average(ksgpu::Array<float> &out,          // shape (beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles)
                                 const ksgpu::Array<double> &sums,  // shape (beams_per_batch, Dpf * fs.M, nt_wt, nprofiles)
                                 const FrequencySubbands &fs, long nt_per_wt);


}  // namespace pirate

#endif // _PIRATE_PEAK_FINDING_KERNEL_HPP

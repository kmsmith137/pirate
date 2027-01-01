#include "../include/pirate/PeakFindingKernel.hpp"
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/inlines.hpp"
#include "../include/pirate/utils.hpp"
#include "../include/pirate/varmap.hpp"   // PfVarianceConvolver

#include <mutex>
#include <sstream>
#include <iomanip>
#include <unordered_map>
#include <ksgpu/Array.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/test_utils.hpp>  // make_random_strides(), assert_arrays_equal()

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif



// -------------------------------------------------------------------------------------------------
//
// PeakFindingKernelParams


void PeakFindingKernelParams::validate() const
{
    FrequencySubbands::validate_subband_counts(subband_counts);
    long pf_rank = subband_counts.size() - 1;

    // Check that everything is initialized.
    xassert(max_kernel_width > 0);
    xassert(beams_per_batch > 0);
    xassert(total_beams > 0);
    xassert(dm_downsampling > 0);
    xassert(time_downsampling > 0);
    xassert(ndm_out > 0);
    xassert(ndm_wt > 0);
    xassert(nt_out > 0);
    xassert(nt_wt > 0);

    xassert(is_power_of_two(dm_downsampling));
    xassert(is_power_of_two(time_downsampling));
    xassert(is_power_of_two(max_kernel_width));
    xassert(is_power_of_two(ndm_out));
    xassert(is_power_of_two(ndm_wt));

    xassert_divisible(dm_downsampling, 1 << pf_rank);
    xassert_divisible(total_beams, beams_per_batch);
    xassert_divisible(ndm_out, ndm_wt);
    xassert_divisible(nt_out, nt_wt);

    // The nt_* members don't need to be powers of two, but the downsampling
    // factors which relate them do need to be power of two.

    xassert(is_power_of_two(xdiv(ndm_out, ndm_wt)));
    xassert(is_power_of_two(xdiv(nt_out, nt_wt)));

    // Kernels currently assume that the input spans an integer number
    // of GPU cache lines.

    long simd_width = xdiv(32, dtype.nbits);
    long nt_in = nt_out * time_downsampling;
    xassert_divisible(nt_in, 32 * simd_width);

    // The argmax token's bit budget (see the top of PeakFindingKernel.hpp): t < time_downsampling
    // gets 8 bits, p < 3*log2(max_kernel_width) + 1 gets 5 bits, m < M gets 8 bits, and
    // mu < 2^K <= dm_downsampling gets 8 bits. (The remaining 3 bits record Dcore; its limit is
    // checked in validate_dcore().) This is the only place the token's bit budget is stated in
    // code.
    xassert_le(dm_downsampling, 256L);
    xassert_le(time_downsampling, 256L);
    xassert_le(max_kernel_width, constants::max_pf_width);
    xassert_le(3 * integer_log2(max_kernel_width) + 1, 32);
    xassert_le(FrequencySubbands(subband_counts).M, 256L);
}


// See the declaration in PeakFindingKernel.hpp for what Dcore means and who owns it.
void validate_dcore(long Dcore, long Dout)
{
    xassert(Dcore > 0);
    xassert(is_power_of_two(Dcore));
    xassert_divisible(Dout, Dcore);

    // The argmax token's 3-bit field records c = log2(Dcore) + 1 <= 7 (see PeakFindingKernel.hpp).
    xassert_le(Dcore, 64L);
}


ArgmaxTokenFields parse_argmax_token(uint argmax_token)
{
    // Argmax token format: (t) | (p << 8) | (c << 13) | (m << 16) | (mu << 24), see
    // PeakFindingKernel.hpp.
    long c = (argmax_token >> 13) & 0x7u;

    ArgmaxTokenFields ret;
    ret.t = argmax_token & 0xffu;
    ret.p = (argmax_token >> 8) & 0x1fu;
    ret.Dcore = c ? (1L << (c-1)) : 0;
    ret.m = (argmax_token >> 16) & 0xffu;
    ret.mu = (argmax_token >> 24) & 0xffu;
    return ret;
}


// -------------------------------------------------------------------------------------------------
//
// GpuPfWeightLayout


void GpuPfWeightLayout::validate() const
{
    Dtype fp32 = Dtype::native<float> ();
    Dtype fp16 = Dtype::native<__half> ();

    xassert((dtype == fp32) || (dtype == fp16));
    xassert(N > 0);
    xassert(P > 0);

    xassert(is_power_of_two(Pinner));
    xassert(is_power_of_two(Tinner));
    xassert(Pouter == (P+Pinner-1)/Pinner);   // round up
    xassert(touter_byte_stride >= Pouter * N * Tinner * xdiv(dtype.nbits,8));
    xassert_divisible(touter_byte_stride, constants::bytes_per_gpu_cache_line);
}


vector<long> GpuPfWeightLayout::get_shape(long nbeams, long ndm_wt, long nt_wt) const
{
    long Touter = xdiv(nt_wt, Tinner);   // must divide evenly
    return { nbeams, ndm_wt, Touter, Pouter, N, Tinner, Pinner };
}

vector<long> GpuPfWeightLayout::get_strides(long nbeams, long ndm_wt, long nt_wt) const
{
    long Touter = xdiv(nt_wt, Tinner);   // must divide evenly
    long S = xdiv(touter_byte_stride * 8, dtype.nbits);
    return { ndm_wt*Touter*S, Touter*S, S, N*Tinner*Pinner, Tinner*Pinner, Pinner, 1 };
}

void GpuPfWeightLayout::to_gpu(Array<void> &dst, const Array<float> &src) const
{
    this->validate();

    if (src.ndim != 5) {
        stringstream ss;
        ss << "GpuPfWeightLayout::to_gpu(): expected shape (nbeams, ndm_wt, nt_wt, N, P), got " << src.shape_str();
        throw runtime_error(ss.str());
    }

    xassert_eq(src.shape[3], N);
    xassert_eq(src.shape[4], P);
    xassert(src.on_host());   // read element by element below

    long nbeams = src.shape[0];
    long ndm_wt = src.shape[1];
    long nt_wt = src.shape[2];
    long Touter = xdiv(nt_wt, Tinner);   // must divide evenly

    vector<long> shape = this->get_shape(nbeams, ndm_wt, nt_wt);
    vector<long> strides = this->get_strides(nbeams, ndm_wt, nt_wt);

    // Assert that 'dst' is on the GPU with the expected shape and strides.
    xassert(dst.on_gpu());
    xassert(dst.dtype == dtype);
    xassert(dst.shape_equals(shape));
    xassert(dst.strides_equal(strides));

    // Note: code below is poorly optimized! (Intended for unit tests.)

    // On host, dtype=float32, GPU shape, contiguous strides.
    Array<float> tmp(shape, af_rhost | af_zero);

    for (long b = 0; b < nbeams; b++) {
        for (long dm_wt = 0; dm_wt < ndm_wt; dm_wt++) {
            for (long touter = 0; touter < Touter; touter++) {
                for (long pouter = 0; pouter < Pouter; pouter++) {
                    for (long n = 0; n < N; n++) {
                        for (long tinner = 0; tinner < Tinner; tinner++) {
                            for (long pinner = 0; pinner < Pinner; pinner++) {
                                long tw = touter*Tinner + tinner;
                                long p = min(pouter*Pinner + pinner, P-1);

                                float w = src.at({b,dm_wt,tw,n,p});
                                tmp.at({b,dm_wt,touter,pouter,n,tinner,pinner}) = w;
                            }
                        }
                    }
                }
            }
        }
    }

    Array<void> tmp2 = tmp.convert(dtype);
    dst.fill(tmp2);  // copy CPU->GPU
}


Array<void> GpuPfWeightLayout::to_gpu(const Array<float> &src) const
{
    this->validate();

    if (src.ndim != 5) {
        stringstream ss;
        ss << "GpuPfWeightLayout::to_gpu(): expected shape (nbeams, ndm_wt, nt_wt, N, P), got " << src.shape_str();
        throw runtime_error(ss.str());
    }

    xassert_eq(src.shape[3], N);
    xassert_eq(src.shape[4], P);

    long nbeams = src.shape[0];
    long ndm_wt = src.shape[1];
    long nt_wt = src.shape[2];

    vector<long> shape = this->get_shape(nbeams, ndm_wt, nt_wt);
    vector<long> strides = this->get_strides(nbeams, ndm_wt, nt_wt);

    // Allocate GPU array with non-contiguous touter-stride.
    Array<void> dst(dtype, shape, strides, af_gpu | af_zero);

    this->to_gpu(dst, src);
    return dst;
}


// -------------------------------------------------------------------------------------------------
//
// ReferencePeakFindingKernel


ReferencePeakFindingKernel::ReferencePeakFindingKernel(const PeakFindingKernelParams &params_,
                                                       long Dcore_) :
    params(params_), fs(params_.subband_counts), Dcore(Dcore_)
{
    params.validate();
    validate_dcore(Dcore, params.time_downsampling);

    const PeakFindingKernelParams &p = params;
    long B = p.beams_per_batch;
    long D = p.ndm_out;
    long Wmax = p.max_kernel_width;
    long M = fs.M;

    this->pow2_K = params.dm_downsampling >> fs.pf_rank;  // 2^K
    this->K = integer_log2(pow2_K);

    this->nbatches = xdiv(p.total_beams, p.beams_per_batch);
    this->nprofiles = 3 * integer_log2(p.max_kernel_width) + 1;
    this->nt_in = p.nt_out * p.time_downsampling;
    this->tpad = max(2*Wmax, 4L);
    this->pstate = Array<float> ({p.total_beams, p.ndm_out, pow2_K, M, tpad}, af_uhost | af_zero);
    this->num_levels = max(integer_log2(Wmax), 1);

    this->tmp_dt.resize(num_levels);
    this->tmp_nt.resize(num_levels);
    this->tmp_iout.resize(num_levels);
    this->tmp_nout.resize(num_levels);
    this->tmp_sout.resize(num_levels);
    this->tmp_arr.resize(num_levels);

    for (long l = 0; l < num_levels; l++) {
        long dt = min(Dcore, pow2(l));
        long nt = xdiv(nt_in + tpad - pow2(l), dt) + 1;

        tmp_dt[l] = dt;
        tmp_nt[l] = nt;
        tmp_nout[l] = xdiv(p.time_downsampling, dt);
        tmp_sout[l] = xdiv(pow2(l), dt);
        tmp_arr[l] = Array<float> ({B,D,pow2_K,M,nt}, af_uhost | af_zero);

        // To see that this is correct, note that the "base" time sample ends at
        // time dt, and has length 2^l.
        tmp_iout[l] = xdiv(tpad + dt - pow2(l), dt);
    }
}


// helper for ReferencePeakFindingKernel::apply(): the (maxval, argmax) max-reduce.
static inline void _update_pf(float &maxval, uint &argmax, float val, uint token)
{
    argmax = (val > maxval) ? token : argmax;
    maxval = std::max(maxval, val);
}


void ReferencePeakFindingKernel::apply(
    ksgpu::Array<float> &coarse_snr,     // shape (beams_per_batch, ndm_out, nt_out)
    ksgpu::Array<uint> &argmax_token,    // shape (beams_per_batch, ndm_out, nt_out)
    const ksgpu::Array<float> &in,       // shape (beams_per_batch, ndm_out << K, M, nt_in)
    const ksgpu::Array<float> &wt,       // shape (beams_per_batch, ndm_wt, nt_wt, N, nprofiles)
    long ibatch, bool debug)
{
    const PeakFindingKernelParams &p = params;
    xassert_shape_eq(coarse_snr, ({p.beams_per_batch, p.ndm_out, p.nt_out}));
    xassert_shape_eq(argmax_token, ({p.beams_per_batch, p.ndm_out, p.nt_out}));
    xassert_shape_eq(in, ({p.beams_per_batch, p.ndm_out << K, fs.M, nt_in}));
    xassert_shape_eq(wt, ({p.beams_per_batch, p.ndm_wt, p.nt_wt, fs.N, nprofiles}));

    xassert(coarse_snr.on_host());
    xassert(argmax_token.on_host());
    xassert(in.on_host());
    xassert(wt.on_host());
    xassert(in.get_ncontig() >= 1);

    // Advanced only after every check, so that a call that throws leaves the counter alone
    // (otherwise the NEXT call would fail too, with a misleading "wrong ibatch" error).
    xassert_eq(ibatch, expected_ibatch);
    expected_ibatch = (ibatch + 1) % nbatches;

    // ---- _init_tmp_arrays() logic starts here ----

    long B = params.beams_per_batch;
    long D = params.ndm_out;
    long b0 = ibatch * B;
    long M = fs.M;

    long t1 = min(tpad, nt_in);  // this part of 'pstate' is filled from 'in'
    long t0 = tpad - t1;         // this part of 'pstate' is filled from pstate

    // Fill l=0 (with 'in' + 'pstate' wraparound). Input DM row ((d << K) | mu), multiplet m
    // is tmp_arr[0][b,d,mu,m,:] -- see the tmp_arr comment in PeakFindingKernel.hpp.

    for (long b = 0; b < B; b++) {
        for (long d = 0; d < D; d++) {
            for (long mu = 0; mu < pow2_K; mu++) {
                for (long m = 0; m < M; m++) {
                    float *dst = &tmp_arr[0].at({b,d,mu,m,0});        // length (nt_in+tpad)
                    float *ps = &pstate.at({b0+b,d,mu,m,0});          // length (tpad)
                    const float *src = &in.at({b,(d << K)|mu,m,0});   // length (nt_in)

                    for (long t = 0; t < tpad; t++)
                        dst[t] = ps[t];
                    for (long t = 0; t < nt_in; t++)
                        dst[t + tpad] = src[t];

                    for (long t = 0; t < t0; t++)
                        ps[t] = ps[t + nt_in];
                    for (long t = 0; t < t1; t++)
                        ps[t + t0] = src[t + nt_in - t1];
                }
            }
        }
    }

    // Downsample l -> (l+1)

    for (long l = 0; l < num_levels-1; l++) {
        long nsrc = tmp_nt.at(l);
        long ndst = tmp_nt.at(l+1);
        long r = xdiv(tmp_dt[l+1], tmp_dt[l]);  // ratio of step sizes
        long s = xdiv(pow2(l), tmp_dt[l]);      // spacing between logically contiguous samples in source

        xassert_eq(r*(ndst-1) + s, nsrc-1);

        // The (mu, m) axes are pure spectators here.
        for (long b = 0; b < B; b++) {
            for (long d = 0; d < D; d++) {
                for (long mu = 0; mu < pow2_K; mu++) {
                    for (long m = 0; m < M; m++) {
                        float *dst = &tmp_arr.at(l+1).at({b,d,mu,m,0});
                        float *src = &tmp_arr.at(l).at({b,d,mu,m,0});

                        for (long t = 0; t < ndst; t++)
                            dst[t] = src[r*t] + src[r*t + s];
                    }
                }
            }
        }
    }

    // ---- _peak_find() logic starts here ----

    long P = nprofiles;

    long Wds = xdiv(params.ndm_out, params.ndm_wt);  // downsampling factor ndm_out -> ndm_wt
    long Tds = xdiv(params.nt_out, params.nt_wt);    // downsampling factor nt_out -> nt_wt
    long nt_out = params.nt_out;

    // Every argmax token records this kernel's Dcore, in the field c = log2(Dcore) + 1 at bit 13.
    uint cfield = uint(integer_log2(Dcore) + 1) << 13;

    xassert_shape_eq(coarse_snr, ({B,D,nt_out}));
    xassert_shape_eq(argmax_token, ({B,D,nt_out}));
    xassert_shape_eq(wt, ({B, params.ndm_wt, params.nt_wt, fs.N, nprofiles}));
    xassert(wt.get_ncontig() >= 2);  // (n,p) must be contiguous

    for (long b = 0; b < B; b++) {
        for (long d = 0; d < D; d++) {
            for (long tout = 0; tout < nt_out; tout++) {
                const float *wp = &wt.at({b,d/Wds,tout/Tds,0,0});  // shape (N,P) contiguous

                // Inner loops compute one output array element, by looping over
                // peak-finding kernels, with loop ordering (p,m,isamp).

                float maxval = -1.0e30f;
                uint argmax = ~0u;  // argmax token

                for (long l = 0; l < num_levels; l++) {
                    int dt = tmp_dt[l];     // used below when computing tokens
                    int nsamp = tmp_nout[l];    // count
                    int S = tmp_sout[l];    // spacing
                    int I = tmp_iout[l];    // base

                    for (int mu = 0; mu < pow2_K; mu++) {
                      for (int m = 0; m < M; m++) {
                        const float *row = &tmp_arr.at(l).at({b,d,mu,m,0});   // length tmp_nt[l]
                        int n = fs.m_to_n[m];
                        float w0 = l ? 0.0f : wp[n*P];    // p = 0 (only for l=0)
                        float w1 = wp[n*P + 3*l+1];       // p = (3*l+1)
                        float w2 = wp[n*P + 3*l+2];       // p = (3*l+2)
                        float w3 = wp[n*P + 3*l+3];       // p = (3*l+3)

                        // Each iteration of the isamp-loop corresponds to one time sample in the
                        // tmp[l] array, or (dt) time samples in the original input array.

                        for (int isamp = 0; isamp < nsamp; isamp++) {
                            float x0 = row[I + tout*nsamp + isamp - 3*S];
                            float x1 = row[I + tout*nsamp + isamp - 2*S];
                            float x2 = row[I + tout*nsamp + isamp - S];
                            float x3 = row[I + tout*nsamp + isamp];

                            // Argmax token format is
                            //   (t) | (p << 8) | (c << 13) | (m << 16) | (mu << 24)
                            uint token0 = (isamp*dt) | cfield | (m << 16) | (mu << 24);  // p=0
                            uint token1 = token0 | ((3*l+1) << 8);              // include p=3*l+1
                            uint token2 = token0 | ((3*l+2) << 8);              // include p=3*l+2
                            uint token3 = token0 | ((3*l+3) << 8);              // include p=3*l+3

                            float y0 = x3;
                            float y1 = (x2 + x3);
                            float y2 = (constants::pf_xi3*x1 + x2 + constants::pf_xi3*x3);
                            float y3 = (constants::pf_xi4*x0 + x1 + x2 + constants::pf_xi4*x3);

                            if (l == 0)
                                _update_pf(maxval, argmax, w0*y0, token0);

                            if (P > 1) {
                                _update_pf(maxval, argmax, w1*y1, token1);
                                _update_pf(maxval, argmax, w2*y2, token2);
                                _update_pf(maxval, argmax, w3*y3, token3);
                            }

                            if (debug && (b == 0) && (d==0) && (tout==2)) {
                                cout << "cpu peak-finder: b=" << b << ", d=" << d << ", tout=" << tout
                                     << ", level=" << l << ", m=" << m << ", mu=" << mu << ", isamp=" << isamp << "\n";

                                if (l == 0)
                                    cout << "   p=0" << " -> (w=" << w0 << ", y=" << y0 << ", w*y=" << (w0*y0) << endl;

                                if (P > 1) {
                                    cout << "   p=" << (3*l+1) << " -> (w=" << w1 << ", y=" << y1 << ", w*y=" << (w1*y1) << endl;
                                    cout << "   p=" << (3*l+2) << " -> (w=" << w2 << ", y=" << y2 << ", w*y=" << (w2*y2) << endl;
                                    cout << "   p=" << (3*l+3) << " -> (w=" << w3 << ", y=" << y3 << ", w*y=" << (w3*y3) << endl;
                                }
                            }
                        }
                      }
                    }
                }

                coarse_snr.at({b,d,tout}) = maxval;
                argmax_token.at({b,d,tout}) = argmax;
            }
        }
    }
}


// Note that an 'in' array is not an argument -- this function uses the contents of 'tmp_arr'.
void ReferencePeakFindingKernel::eval_tokens(Array<float> &out, const Array<uint> &argmax_token, const Array<float> &wt)
{
    long B = params.beams_per_batch;
    long D = params.ndm_out;
    long M = fs.M;
    long N = fs.N;
    long P = nprofiles;
    long Wds = xdiv(params.ndm_out, params.ndm_wt);  // downsampling factor ndm_out -> ndm_wt
    long Tds = xdiv(params.nt_out, params.nt_wt);    // downsampling factor nt_out -> nt_wt
    long nt_out = params.nt_out;

    xassert_shape_eq(out, ({B,D,nt_out}));
    xassert_shape_eq(argmax_token, ({B,D,nt_out}));
    xassert_shape_eq(wt, ({B, params.ndm_wt, params.nt_wt, N, P}));
    xassert(wt.get_ncontig() >= 2);  // (n,p) must be contiguous

    xassert(out.on_host());
    xassert(argmax_token.on_host());
    xassert(wt.on_host());

    // Loop are over elements of (b,d,tout) of the 'out' and 'argmax_token' arrays.
    for (long b = 0; b < B; b++) {
        for (long d = 0; d < D; d++) {
            for (long tout = 0; tout < nt_out; tout++) {
                uint token = argmax_token.at({b,d,tout});

                // Argmax token parsing starts here (token format: see PeakFindingKernel.hpp).
                ArgmaxTokenFields f = parse_argmax_token(token);
                long m = f.m;
                long mu = f.mu;
                long p = f.p;
                long t = f.t;

                // A token must record the Dcore of the kernel that wrote it, and that must be
                // this kernel's Dcore: otherwise its fine time 't' is quantized differently.
                if (f.Dcore == 0)
                    throw _bad_token(token, "no Dcore field");
                if (f.Dcore != Dcore)
                    throw _bad_token(token, "Dcore field disagrees with this kernel's Dcore");

                // m and mu occupy separate bytes, so they are bounded independently:
                // neither range check implies the other.
                if (m >= M)
                    throw _bad_token(token, "m out of range");
                if (mu >= pow2_K)
                    throw _bad_token(token, "mu out of range");
                if ((p < 0) || (p >= P))
                    throw _bad_token(token, "p out of range");
                if ((t < 0) || (t >= params.time_downsampling))
                    throw _bad_token(token, "t out of range");

                // p = 3*l+q, where l is the "level".
                long l = p ? ((p-1)/3) : 0;
                long q = p - 3*l;

                // t = isamp*dt
                long dt = tmp_dt.at(l);
                long isamp = t / dt;

                if (t != isamp*dt)
                    throw _bad_token(token, "t is not divisible by dt");

                // Argmax token parsing (token -> (m,mu,isamp,p)) ends here!

                long n = fs.m_to_n.at(m);
                float w = wt.at({b, d/Wds, tout/Tds, n, p});

                int nsamp = tmp_nout[l];       // count
                int S = tmp_sout[l];       // spacing
                int I = tmp_iout[l];       // base

                float x0 = tmp_arr.at(l).at({b, d, mu, m, I + tout*nsamp + isamp - 3*S});
                float x1 = tmp_arr.at(l).at({b, d, mu, m, I + tout*nsamp + isamp - 2*S});
                float x2 = tmp_arr.at(l).at({b, d, mu, m, I + tout*nsamp + isamp - S});
                float x3 = tmp_arr.at(l).at({b, d, mu, m, I + tout*nsamp + isamp});

                if (q == 0)
                    out.at({b,d,tout}) = w * x3;
                else if (q == 1)
                    out.at({b,d,tout}) = w * (x2 + x3);
                else if (q == 2)
                    out.at({b,d,tout}) = w * (constants::pf_xi3*x1 + x2 + constants::pf_xi3*x3);
                else if (q == 3)
                    out.at({b,d,tout}) = w * (constants::pf_xi4*x0 + x1 + x2 + constants::pf_xi4*x3);
                else
                    throw _bad_token(token, "bad value of q, this should never happen");

#if 0
                if ((b==0) && (d==0) && (tout==1)) {
                    cout << "\neval_tokens(): (b=" << b << ", d=" << d << ", tout=" << tout << ")"
                         << " -> " << hex_str(token)
                         << " -> (m=" << m << ", mu=" << mu << ", p=" << p << ", t=" << t << ", l=" << l << ", q=" << q << ")"
                         << " -> (w=" << w << ", x0=" << x0 << ", x1=" << x1 << ", x2=" << x2 << ", x3=" << x3 << ")"
                         << " -> " << out.at({b,d,tout}) << endl;

                    cout << "  wt.at(" << b << "," << (d/Wds) << "," << (tout/Tds) << "," << n << "," << p << ")"
                         << " = " << wt.at({b,d/Wds,tout/Tds,n,p}) << endl;

                    for (int i = 0; i < 4; i++)
                        cout << "  tmp_arr.at(" << l << ").at(" << b << "," << d << "," << mu << "," << m << "," << (I + tout*nsamp + isamp + (i-3)*S) << ")"
                             << " = " << tmp_arr.at(l).at({b, d, mu, m, I + tout*nsamp + isamp + (i-3)*S}) << endl;

                    cout << "    at level l: tpad=" << tpad << ", dt=" << tmp_dt.at(l) << ", nsamp=" << nsamp << ", S=" << S << ", I=" << I << endl;
                }
#endif
            }
        }
    }
}


std::runtime_error ReferencePeakFindingKernel::_bad_token(uint argmax_token, const char *why)
{
    stringstream ss;
    ss << "ReferencePeakFindingKernel::eval_tokens(): bad argmax token " << hex_str(argmax_token) << " (" << why << ")";
    return runtime_error(ss.str());
}


// Make a mean-zero input array for testing.
// Returns shape (nbeams_per_batch, ndm_out << K, fs.M, nt_in)
Array<float> ReferencePeakFindingKernel::make_random_input_array()
{
    long B = params.beams_per_batch;
    long D = params.ndm_out << K;
    long T = nt_in;
    long M = fs.M;

    Array<float> ret({B,D,M,T}, af_rhost);
    {
        std::mt19937 &rng = ksgpu::default_rng();
        for (long i = 0; i < ret.size; i++)
            ret.data[i] = rand_uniform(-1.0f, 1.0f, rng);
    }

    return ret;
}


// fill_host_weights(): build peak-finding weights. The per-(subband, dm, profile) base_weights
// are set one of two ways:
//   - 'variances' non-empty, shape (ndm_wt, N, nprofiles) (double):
//         base_weights[d,n,p] = 1/sqrt(variances[d,n,p])
//   - 'variances' empty: "bare-kernel" weights for unit-variance input. Feed a single unit
//         sample through the peak-finding convolver to get the per-profile output variance
//         pf_var[p] (the zero-lag autocorrelation of kernel p), and broadcast over (n,d):
//         base_weights[d,n,p] = 1/sqrt(pf_var[p]). Appropriate for testing a bare peak-finding
//         or cdd2 kernel (whose input is unit-variance).
//
//   out shape = (beams_per_batch, ndm_wt, nt_wt, N, nprofiles)   (float)
//
// Then fill 'out':
//   randomize=true:  out[b,d,t,n,p] = x * base_weights[d,n,p], where 'x' is a sparse random
//                    value -- per (b,d,t) we draw an "occupancy" p0, then for each (n,p) the
//                    weight is zero with probability ~(1-p0), else uniform in [0,1).
//   randomize=false: out[b,d,t,n,p] = base_weights[d,n,p] (no random multiplier).

void PeakFindingKernelParams::fill_host_weights(Array<float> &out, const Array<double> &variances, bool randomize) const
{
    const long B = beams_per_batch;
    const long D = ndm_wt;
    const long T = nt_wt;
    const long P = 3 * integer_log2(max_kernel_width) + 1;   // nprofiles
    const FrequencySubbands fs(subband_counts);
    const long N = fs.N;

    const bool bare = (variances.size == 0);

    xassert_shape_eq(out, ({B,D,T,N,P}));
    xassert(out.on_host());
    xassert(out.is_fully_contiguous());

    if (!bare) {
        xassert_shape_eq(variances, ({D,N,P}));
        xassert(variances.on_host());
        xassert(variances.is_fully_contiguous());
    }

    // Phase 1: base_weights[d,n,p] (float, (D,N,P)).
    Array<float> base_weights({D,N,P}, af_uhost);
    if (bare) {
        // "Bare-kernel" weights for unit-variance input: per-profile output variance for a
        // single unit sample (pf_var[p] = zero-lag autocorrelation of kernel p), broadcast
        // over (subband n, dm d).
        PfVarianceConvolver conv;
        double x = 1.0;
        std::vector<double> pf_var(P);
        conv.variance(&x, /*S=*/1, /*nt=*/1, P, pf_var.data());
        float *bp = base_weights.data;        // (D,N,P)
        for (long d = 0; d < D; d++)
            for (long n = 0; n < N; n++)
                for (long p = 0; p < P; p++)
                    bp[(d*N + n)*P + p] = rsqrtf(pf_var[p]);
    }
    else {
        // base_weights[d,n,p] = rsqrtf(variances[d,n,p]).
        const double *vp = variances.data;    // (D,N,P) contiguous, double
        float *bp = base_weights.data;        // (D,N,P) contiguous, float
        for (long i = 0; i < D*N*P; i++) {
            xassert(vp[i] > 0.0);
            bp[i] = rsqrtf(vp[i]);
        }
    }

    // Phase 2: fill 'out'. The (n,p) block out[b,d,t] has the layout of base_weights[d], so
    // each block is a (scaled) copy of the contiguous N*P block bw_d, written sequentially
    // through 'op'.
    std::mt19937 &rng = ksgpu::default_rng();
    const float *bw = base_weights.data;      // (D,N,P)
    float *op = out.data;                      // (B,D,T,N,P), fully contiguous

    for (long b = 0; b < B; b++) {
        for (long d = 0; d < D; d++) {
            const float *bw_d = bw + d*N*P;            // base_weights[d], layout [n][p]
            for (long t = 0; t < T; t++) {
                // 'randomize' is loop-invariant; branch here rather than per element.
                if (randomize) {
                    float p0 = rand_uniform(0.01f, 1.1f, rng);
                    for (long i = 0; i < N*P; i++) {
                        float r = rand_uniform(0.0f, 1.0f, rng);
                        float x = (r < p0) ? rand_uniform(0.0f, 1.0f, rng) : 0.0f;
                        *op++ = x * bw_d[i];
                    }
                }
                else {
                    for (long i = 0; i < N*P; i++)
                        *op++ = bw_d[i];
                }
            }
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// GpuPeakFindingKernel


// File-local.
static GpuPeakFindingKernel::RegistryKey _make_registry_key(const PeakFindingKernelParams &pf_params)
{
    long pf_rank = pf_params.subband_counts.size() - 1;

    GpuPeakFindingKernel::RegistryKey key;
    key.dtype = pf_params.dtype;
    key.subband_counts = pf_params.subband_counts;
    key.K = integer_log2(pf_params.dm_downsampling) - pf_rank;   // validate() makes this >= 0
    key.Dout = pf_params.time_downsampling;
    key.Wmax = pf_params.max_kernel_width;

    // Recall the definition of Tinner (used for weight layout, see comments in
    // cuda_generator.PeakFinder.py):
    //
    //   Tinner = max(32*SW/nt_in_per_wt, 1)

    long SW = xdiv(32, pf_params.dtype.nbits);      // simd width
    long nt_out_per_wt = xdiv(pf_params.nt_out, pf_params.nt_wt);
    long nt_in_per_wt = nt_out_per_wt * pf_params.time_downsampling;
    key.Tinner = (nt_in_per_wt < 32*SW) ? xdiv(32*SW, nt_in_per_wt) : 1;

    return key;
}


GpuPeakFindingKernel::GpuPeakFindingKernel(const PeakFindingKernelParams &params_) :
    params(params_), fs(params_.subband_counts)
{
    params.validate();

    registry_key = _make_registry_key(params);
    registry_value = registry().get(registry_key);
    K = registry_key.K;

    pf_weight_layout = registry_value.pf_weight_layout;
    expected_wt_shape = pf_weight_layout.get_shape(params.beams_per_batch, params.ndm_wt, params.nt_wt);
    expected_wt_strides = pf_weight_layout.get_strides(params.beams_per_batch, params.ndm_wt, params.nt_wt);
    Dcore = registry_value.Dcore;
    validate_dcore(Dcore, params.time_downsampling);   // compiled-in; every argmax token records it
    dtype = params.dtype;
    Dout = params.time_downsampling;
    nbatches = xdiv(params.total_beams, params.beams_per_batch);
    nprofiles = pf_weight_layout.P;

    // FIXME add bandwidth tracking later.
    // this->bw_per_launch.nbytes_gmem = params.beams_per_batch * isamp * xdiv(params.dtype.nbits,8);
    // this->bw_per_launch.kernel_launches = 1;

    // Compute GPU memory footprint, reflecting logic in allocate().
    long pstate_nbytes = params.total_beams * params.ndm_out * registry_value.PW32 * 4;
    resource_tracker.add_gmem_footprint("persistent_state", pstate_nbytes, true);
}


void GpuPeakFindingKernel::allocate(BumpAllocator &allocator)
{
    if (is_allocated)
        throw runtime_error("GpuPeakFindingKernel: double call to allocate()");

    if (!(allocator.aflags & af_gpu))
        throw runtime_error("GpuPeakFindingKernel::allocate(): allocator.aflags must contain af_gpu");
    if (!(allocator.aflags & af_zero))
        throw runtime_error("GpuPeakFindingKernel::allocate(): allocator.aflags must contain af_zero");

    long nbytes_before = allocator.get_nbytes_allocated();

    // Allocate persistent_state.
    std::initializer_list<long> shape = { params.total_beams, params.ndm_out, registry_value.PW32 };
    this->persistent_state = allocator.allocate_array<uint>(shape);

    long nbytes_allocated = allocator.get_nbytes_allocated() - nbytes_before;
    // cout << "GpuPeakFindingKernel: " << nbytes_allocated << " bytes allocated" << endl;
    xassert_eq(nbytes_allocated, resource_tracker.get_gmem_footprint());

    this->is_allocated = true;
}


void GpuPeakFindingKernel::launch(
    ksgpu::Array<void> &coarse_snr,     // shape (beams_per_batch, ndm_out, nt_out)
    ksgpu::Array<uint> &argmax_token,   // shape (beams_per_batch, ndm_out, nt_out)
    const ksgpu::Array<void> &in,       // shape (beams_per_batch, ndm_out << K, M, nt_in)
    const ksgpu::Array<void> &wt,       // from GpuPfWeightLayout::to_gpu()
    long ibatch,                        // 0 <= ibatch < nbatches
    cudaStream_t stream)                // NULL stream is allowed, but is not the default);
{
    const PeakFindingKernelParams &p = params;

    xassert(this->is_allocated);
    xassert(coarse_snr.dtype == dtype);
    xassert(in.dtype == dtype);
    xassert(wt.dtype == dtype);

    long nt_in = p.nt_out * p.time_downsampling;
    xassert_shape_eq(coarse_snr, ({p.beams_per_batch, p.ndm_out, p.nt_out}));
    xassert_shape_eq(argmax_token, ({p.beams_per_batch, p.ndm_out, p.nt_out}));
    xassert_shape_eq(in, ({p.beams_per_batch, p.ndm_out << K, fs.M, nt_in}));

    // Validate 'wt' array. These checks will pass if 'wt' is the output of GpuPfWeightLayout::to_gpu().

    if (!wt.shape_equals(expected_wt_shape)) {
        stringstream ss;
        ss << "GpuPeakFindingKernel::launch(): wt.shape=" << wt.shape_str()
           << ", expected_wt_shape=" << ksgpu::tuple_str(expected_wt_shape);
        throw runtime_error(ss.str());
    }

    if (!wt.strides_equal(expected_wt_strides)) {
        stringstream ss;
        ss << "GpuPeakFindingKernel::launch(): wt.strides=" << wt.stride_str()
           << ", expected_wt_strides=" << ksgpu::tuple_str(expected_wt_strides);
        throw runtime_error(ss.str());
    }

    xassert(coarse_snr.is_fully_contiguous());
    xassert(argmax_token.is_fully_contiguous());
    xassert(in.is_fully_contiguous());
    // Weights array is not fully contiguous -- see above.

    xassert(coarse_snr.on_gpu());
    xassert(argmax_token.on_gpu());
    xassert(in.on_gpu());
    xassert(wt.on_gpu());

    xassert(ibatch == expected_ibatch);
    expected_ibatch = (ibatch + 1) % nbatches;

    long s = (nprofiles > 0) ? (ibatch * p.beams_per_batch * persistent_state.strides[0]) : 0;
    uint *pstate = persistent_state.data + s;

    // FIXME using 1 warp/threadblock for now! Not totally trivial to fix.
    uint nwarps = p.beams_per_batch * p.ndm_out;
    dim3 nblocks = { nwarps, 1, 1 };
    dim3 nthreads = { 32, 1, 1 };

    long ndm_out_per_wt = xdiv(p.ndm_out, p.ndm_wt);
    long nt_in_per_wt = xdiv(nt_in, p.nt_wt);

    // cuda_kernel(const void *in, void *coarse_snr, uint *argmax_token, const void *wt, void *pstate, uint nt_in, uint ndm_out_per_wt, uint nt_in_per_wt)
    registry_value.cuda_kernel <<< nblocks, nthreads, 0, stream >>>
       (in.data, coarse_snr.data, argmax_token.data, wt.data, pstate, nt_in, ndm_out_per_wt, nt_in_per_wt);

    CUDA_PEEK("pf kernel launch");
}


// Static member function.
// If short_circuit=true, then we run some ReferencePeakFindingKernel tests,
// but don't test the GPU peak-finder.
void GpuPeakFindingKernel::test_random(bool short_circuit)
{
    RegistryKey key = registry().get_random_key();
    long pf_rank = key.subband_counts.size() - 1;
    long K = key.K;
    long simd_width = xdiv(32, key.dtype.nbits);
    long Tinner = key.Tinner;

    auto [nt_in_per_wt, nt_in_divisor] = random_nt_in_granularity(simd_width, Tinner);

    // THE BUDGET IS ON THE INPUT ARRAY IN ELEMENTS, not on the shape product. The reference
    // kernel's arrays are (shape product) x pow2_K x M elements -- cpu_in_large below is
    // {beams, ndm_out*pow2_K, M, nt_in}, and ReferencePeakFindingKernel::tmp_arr is a comparable
    // stack -- and both pow2_K and M are fixed by the registry key, so they belong in the budget
    // rather than being discovered afterwards. Over the 88 keys pow2_K*M runs from 4 to 91, so a
    // budget on the shape product alone lets the footprint vary by more than an order of
    // magnitude from key to key.
    constexpr long input_element_budget = 4*1000*1000;   // ~16 MB of float32 input, ~4x that in all
    FrequencySubbands fs_key(key.subband_counts);
    long budget = input_element_budget / (nt_in_divisor * pow2(K) * fs_key.M);

    // Two extra factors of the same product: the weight-array DM count and the ratio by
    // which the output DM count exceeds it. Both index arrays the budget has to cover.
    RandomKernelShape shape = random_kernel_shape(budget, nt_in_divisor, /*nextra=*/ 2);
    long nchunks = shape.nchunks;
    long nt_in_per_chunk = shape.nt_in_per_chunk;
    long beams_per_batch = shape.beams_per_batch;
    long total_beams = shape.total_beams;
    long ndm_wt = round_down_to_power_of_two(shape.extra[0]);
    long ndm_out = ndm_wt * round_down_to_power_of_two(shape.extra[1]);

    long nt_out_per_chunk = xdiv(nt_in_per_chunk, key.Dout);
    long nt_wt_per_chunk = xdiv(nt_in_per_chunk, nt_in_per_wt);

    PeakFindingKernelParams params_small;
    params_small.subband_counts = key.subband_counts;
    params_small.dtype = key.dtype;
    params_small.max_kernel_width = key.Wmax;
    params_small.beams_per_batch = beams_per_batch;
    params_small.total_beams = total_beams;
    params_small.dm_downsampling = pow2(pf_rank + K);   // the kernel's K
    params_small.time_downsampling = key.Dout;
    params_small.ndm_out = ndm_out;
    params_small.ndm_wt = ndm_wt;
    params_small.nt_out = nt_out_per_chunk;
    params_small.nt_wt = nt_wt_per_chunk;

    params_small.validate();

    PeakFindingKernelParams params_large;
    params_large.subband_counts = key.subband_counts;
    params_large.dtype = key.dtype;
    params_large.max_kernel_width = key.Wmax;
    params_large.beams_per_batch = total_beams;
    params_large.total_beams = total_beams;
    params_large.dm_downsampling = pow2(pf_rank + K);   // the kernel's K
    params_large.time_downsampling = key.Dout;
    params_large.ndm_out = ndm_out;
    params_large.ndm_wt = ndm_wt;
    params_large.nt_out = nchunks * nt_out_per_chunk;
    params_large.nt_wt = nchunks * nt_wt_per_chunk;
    params_large.validate();

    GpuPeakFindingKernel gpu_kernel(params_small);
    xassert_eq(gpu_kernel.K, K);

    // The reference kernels must emit the same argmax tokens as the GPU kernel, so they take
    // its compiled-in Dcore. (params_large has the same registry key: nchunks scales nt_*
    // together.)
    ReferencePeakFindingKernel ref_kernel_small(params_small, gpu_kernel.Dcore);
    ReferencePeakFindingKernel ref_kernel_large(params_large, gpu_kernel.Dcore);

    cout << "GpuPeakFindingKernel::test():"
         << " dtype=" << key.dtype.str()
         << ", subbands=" << ksgpu::tuple_str(key.subband_counts)
         << ", Wmax=" << key.Wmax
         << ", Dcore=" << gpu_kernel.Dcore
         << ", Dout=" << key.Dout
         << ", Tinner=" << key.Tinner
         << ", K=" << K
         << ", M=" << gpu_kernel.fs.M
         << ", beams_per_batch=" << beams_per_batch
         << ", total_beams=" << total_beams
         << ", ndm_out=" << ndm_out
         << ", ndm_wt=" << ndm_wt
         << ", nt_in_per_chunk=" << nt_in_per_chunk
         << ", nt_out_per_chunk=" << nt_out_per_chunk
         << ", nt_wt_per_chunk=" << nt_wt_per_chunk
         << ", nchunks=" << nchunks
         << endl;

    long P = gpu_kernel.nprofiles;
    long N = gpu_kernel.fs.N;
    long M = gpu_kernel.fs.M;

    Array<float> cpu_in_large = ref_kernel_large.make_random_input_array();
    xassert_shape_eq(cpu_in_large, ({total_beams, ndm_out << K, M, nchunks * nt_in_per_chunk}));

    Array<float> cpu_wt_large({total_beams, ndm_wt, nchunks * nt_wt_per_chunk, N, P}, af_uhost | af_zero);
    params_large.fill_host_weights(cpu_wt_large, Array<double>(), /*randomize=*/true);

    Array<float> cpu_out_large({total_beams, ndm_out, nchunks * nt_out_per_chunk}, af_uhost | af_zero);
    Array<uint> cpu_argmax_token_large({total_beams, ndm_out, nchunks * nt_out_per_chunk}, af_uhost | af_zero);
    ref_kernel_large.apply(cpu_out_large, cpu_argmax_token_large, cpu_in_large, cpu_wt_large, 0);

    // Use eval_tokens() to get a nontrivial test of the reference peak-finder.
    // (We haven't compared the reference and GPU peak-finders yet.)
    Array<float> cpu_out2_large({total_beams, ndm_out, nchunks * nt_out_per_chunk}, af_uhost | af_zero);
    ref_kernel_large.eval_tokens(cpu_out2_large, cpu_argmax_token_large, cpu_wt_large);
    assert_arrays_equal(cpu_out_large, cpu_out2_large, "cpu_out_large", "cpu_out2_large", {"b","d","tout"});

    BumpAllocator allocator(af_gpu | af_zero, -1);  // dummy allocator
    gpu_kernel.allocate(allocator);

    for (long ichunk = 0; ichunk < nchunks; ichunk++) {
        long tin0 = (ichunk) * nt_in_per_chunk;
        long tin1 = (ichunk+1) * nt_in_per_chunk;
        long tout0 = (ichunk) * nt_out_per_chunk;
        long tout1 = (ichunk+1) * nt_out_per_chunk;
        long tw0 = (ichunk) * nt_wt_per_chunk;
        long tw1 = (ichunk+1) * nt_wt_per_chunk;

        for (long ibatch = 0; ibatch < xdiv(total_beams,beams_per_batch); ibatch++) {
            long b0 = ibatch * beams_per_batch;
            long b1 = (ibatch+1) * beams_per_batch;

            Array<float> cpu_in_small = cpu_in_large.slice(0, b0, b1);
            cpu_in_small = cpu_in_small.slice(3, tin0, tin1);
            cpu_in_small = cpu_in_small.clone();  // contiguous deep copy

            Array<float> cpu_wt_small = cpu_wt_large.slice(0, b0, b1);
            cpu_wt_small = cpu_wt_small.slice(2, tw0, tw1);
            cpu_wt_small = cpu_wt_small.clone();  // contiguous deep copy

            Array<float> cpu_out_small({beams_per_batch, ndm_out, nt_out_per_chunk}, af_uhost | af_zero);
            Array<uint> cpu_argmax_token_small({beams_per_batch, ndm_out, nt_out_per_chunk}, af_uhost | af_zero);
            ref_kernel_small.apply(cpu_out_small, cpu_argmax_token_small, cpu_in_small, cpu_wt_small, ibatch);

            // Use eval_tokens() to get a nontrivial test of the reference peak-finder.
            // (We haven't compared the reference and GPU peak-finders yet.)
            Array<float> cpu_out2_small({beams_per_batch, ndm_out, nt_out_per_chunk}, af_uhost | af_zero);
            ref_kernel_small.eval_tokens(cpu_out2_small, cpu_argmax_token_small, cpu_wt_small);
            assert_arrays_equal(cpu_out_small, cpu_out2_small, "cpu_out_small", "cpu_out2_small", {"b","d","tout"});

            Array<float> cpu_out3_small = cpu_out_large.slice(0, b0, b1);
            cpu_out3_small = cpu_out3_small.slice(2, tout0, tout1);
            assert_arrays_equal(cpu_out_small, cpu_out3_small, "cpu_out_small", "cpu_out3_small", {"b","d","tout"});

            if (short_circuit) {
                cout << "!!! short-circuiting !!!" << endl;
                continue;
            }

            Array<void> gpu_in = cpu_in_small.convert(key.dtype);
            gpu_in = gpu_in.to_gpu();

            Array<void> gpu_wt = gpu_kernel.pf_weight_layout.to_gpu(cpu_wt_small);

            Array<void> gpu_out(key.dtype, {beams_per_batch, ndm_out, nt_out_per_chunk}, af_gpu | af_zero);
            Array<uint> gpu_argmax_token({beams_per_batch, ndm_out, nt_out_per_chunk}, af_gpu | af_zero);
            gpu_kernel.launch(gpu_out, gpu_argmax_token, gpu_in, gpu_wt, ibatch, NULL);

            // Now we can test the GPU peak-finder, by comparing to the reference peak-finder.
            // The coarse SNR arrays can be compared directly.
            assert_arrays_equal(cpu_out_small, gpu_out, "cpu_out_small", "gpu_out", {"b","d","tout"});

            // We can't compare argmax token arrays directly -- they can disagree due to near-ties
            // and roundoff error. Instead, we use the following two-step procedure (see more
            // discussion in PeakFindingKernel.hpp):
            //
            //    eval_tokens(gpu_argmax_token) -> gpu_out2  (temp array)
            //    assert_arrays_equal(cpu_out, gpu_out2)

            gpu_argmax_token = gpu_argmax_token.to_host();
            Array<float> gpu_out2({beams_per_batch, ndm_out, nt_out_per_chunk}, af_uhost | af_zero);
            ref_kernel_small.eval_tokens(gpu_out2, gpu_argmax_token, cpu_wt_small);

            double eps = 5.0 * key.dtype.precision();
            assert_arrays_equal(cpu_out_small, gpu_out2, "cpu_out_small", "gpu_out2", {"b","d","tout"}, eps, eps);
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// Kernel registry.


struct GpuPfRegistry : public GpuPeakFindingKernel::Registry
{
    using Key = GpuPeakFindingKernel::RegistryKey;
    using Val = GpuPeakFindingKernel::RegistryValue;

    virtual void add(const Key &key, const Val &val, bool debug) override
    {
        // Just check that all members have been initialized.
        // (In the future, I may add more argument checking here.)

        xassert((key.dtype == Dtype::native<float>()) || (key.dtype == Dtype::native<__half>()));
        xassert_ge(key.subband_counts.size(), 1);
        xassert_ge(key.K, 0);
        xassert(key.Tinner > 0);
        xassert(key.Dout > 0);
        xassert(key.Wmax > 0);

        xassert(val.cuda_kernel != nullptr);
        xassert(val.Dcore > 0);
        xassert(val.PW32 >= 0);

        val.pf_weight_layout.validate();

        // Call add() in base class.
        GpuPeakFindingKernel::Registry::add(key, val, debug);
    }
};


// Static member function
GpuPeakFindingKernel::Registry &GpuPeakFindingKernel::registry()
{
    // Instead of declaring the registry as a static global variable, we declare it as a
    // static local variable in the static member function GpuPeakFindingKernel::registry().
    // The registry will be initialized the first time that GpuPeakFindingKernel::registry()
    // is called.
    //
    // This kludge is necessary because the registry is accessed at library initialization
    // time, by callers in other source files, and source files are executed in an
    // arbitrary order.

    static GpuPfRegistry reg;
    return reg;  // note: thread-safe (as of c++11)
}

bool operator==(const GpuPeakFindingKernel::RegistryKey &k1, const GpuPeakFindingKernel::RegistryKey &k2)
{
    return (k1.dtype == k2.dtype)
        && (k1.subband_counts == k2.subband_counts)
        && (k1.K == k2.K)
        && (k1.Tinner == k2.Tinner)
        && (k1.Dout == k2.Dout)
        && (k1.Wmax == k2.Wmax);
}

ostream &operator<<(ostream &os, const GpuPeakFindingKernel::RegistryKey &k)
{
    FrequencySubbands fs(k.subband_counts);

    os << "GpuPeakFindingKernel(dtype=" << k.dtype
       << ", rank=" << fs.pf_rank
       << ", subband_counts=" << ksgpu::tuple_str(k.subband_counts)
       << ", K=" << k.K
       << ", Tinner=" << k.Tinner
       << ", Dout=" << k.Dout
       << ", Wmax=" << k.Wmax
       << ", N=" << fs.N
       << ", M=" << fs.M
       << ", M_ext=" << (fs.M << k.K)
       << ")";

    return os;
}

ostream &operator<<(ostream &os, const GpuPeakFindingKernel::RegistryValue &v)
{
    os << "Dcore=" << v.Dcore << ", pstate_32_bit_registers_per_warp=" << v.PW32;
    return os;
}


// -------------------------------------------------------------------------------------------------
//
// PfWeightReaderMicrokernel


struct PfWeightReaderMicrokernelRegistry : public PfWeightReaderMicrokernel::Registry
{
    using Key = PfWeightReaderMicrokernel::RegistryKey;
    using Val = PfWeightReaderMicrokernel::RegistryValue;

    virtual void add(const Key &key, const Val &val, bool debug) override
    {
        // Just check that all members have been initialized.
        // (In the future, I may add more argument checking here.)

        xassert((key.dtype == Dtype::native<float>()) || (key.dtype == Dtype::native<__half>()));
        xassert_ge(key.subband_counts.size(), 1);
        xassert_ge(key.K, 0);
        xassert_ge(key.Dcore, 0);
        xassert_ge(key.Tinner, 0);
        xassert_ge(key.P, 0);

        xassert(val.cuda_kernel != nullptr);
        xassert(val.Mouter > 0);
        xassert(val.Minner > 0);

        val.pf_weight_layout.validate();

        // Call add() in base class.
        PfWeightReaderMicrokernel::Registry::add(key, val, debug);
    }
};


// Static member function
PfWeightReaderMicrokernel::Registry &PfWeightReaderMicrokernel::registry()
{
    // Instead of declaring the registry as a static global variable, we declare it as a
    // static local variable in the static member function PfWeightReaderMicrokernel::registry().
    // The registry will be initialized the first time that PfWeightReaderMicrokernel::registry()
    // is called.
    //
    // This kludge is necessary because the registry is accessed at library initialization
    // time, by callers in other source files, and source files are executed in an
    // arbitrary order.

    static PfWeightReaderMicrokernelRegistry reg;
    return reg;  // note: thread-safe (as of c++11)
}

bool operator==(const PfWeightReaderMicrokernel::RegistryKey &k1, const PfWeightReaderMicrokernel::RegistryKey &k2)
{
    return (k1.dtype == k2.dtype)
        && (k1.subband_counts == k2.subband_counts)
        && (k1.K == k2.K)
        && (k1.Dcore == k2.Dcore)
        && (k1.Tinner == k2.Tinner)
        && (k1.P == k2.P);
}

ostream &operator<<(ostream &os, const PfWeightReaderMicrokernel::RegistryKey &k)
{
    FrequencySubbands fs(k.subband_counts);

    os << "PfWeightReaderMicrokernel(dtype=" << k.dtype
       << ", rank=" << fs.pf_rank
       << ", subband_counts=" << ksgpu::tuple_str(k.subband_counts)
       << ", K=" << k.K
       << ", Dcore=" << k.Dcore
       << ", Tinner=" << k.Tinner
       << ", P=" << k.P
       << ", N=" << fs.N
       << ", M=" << fs.M
       << ", M_ext=" << (fs.M << k.K)
       << ")";

    return os;
}

ostream &operator<<(ostream &os, const PfWeightReaderMicrokernel::RegistryValue &v)
{
    return os;
}


void PfWeightReaderMicrokernel::test_random()
{
    PfWeightReaderMicrokernel::RegistryKey key = PfWeightReaderMicrokernel::registry().get_random_key();
    PfWeightReaderMicrokernel::RegistryValue val = PfWeightReaderMicrokernel::registry().get(key);

    FrequencySubbands fs(key.subband_counts);
    GpuPfWeightLayout &wl = val.pf_weight_layout;

    Dtype dtype = key.dtype;
    int SW = xdiv(32, dtype.nbits);   // simd width

    int N = fs.N;
    int K = key.K;
    int M_ext = fs.M << K;   // pair count: the index the kernel reads weights for is m_ext = (m << K) | mu
    int P = wl.P;
    int Dcore = key.Dcore;
    int Tinner = key.Tinner;

    // Choose nt_in_per_wt, nt_in.
    // If Tinner > 1, then nt_in_per_wt must equal (32*SW)/Tinner, and Tin must be a multiple of (32*SW).
    // If Tinner == 1, then nt_in_per_wt must be a multiple of (32*SW), and Tin must be a multiple of nt_in_per_wt.

    auto v = ksgpu::random_integers_with_bounded_product(2, 20);
    int nt_in_per_wt = (Tinner > 1) ? xdiv(32*SW,Tinner) : (32*SW*v[0]);
    int nt_in = (Tinner > 1) ? (32*SW*v[0]*v[1]) : (nt_in_per_wt*v[1]);  // number of tree samples (not used for anything)

    cout << "test_pf_weight_reader_microkernel: dtype=" << dtype
         << ", subband_counts=" << ksgpu::tuple_str(key.subband_counts)
         << ", K=" << K
         << ", Dcore=" << key.Dcore
         << ", P=" << key.P
         << ", Tinner=" << Tinner
         << ", nt_in_per_wt=" << nt_in_per_wt
         << ", nt_in=" << nt_in << endl;

    int nt_wt = xdiv(nt_in, nt_in_per_wt);     // number of time samples in weights array (input array to test kernel)
    int nt_out = xdiv(nt_in, Dcore);   // number of time samples in output array of test kernel
    int Tspec = xdiv(nt_out, nt_wt);  // number of "spectator" time samples in test kernel
    int Mpad = val.Mouter * val.Minner;
    int Ppad = wl.Pouter * wl.Pinner;

    // Input array: (1,1,nt_wt,N,P), where the length-1 axes are beams and DMs.
    Array<float> in_cpu({1,1,nt_wt,N,P}, af_rhost | af_random);

    // Output array: (nt_out, Mouter*Minner, Pouter*Pinner)
    Array<float> out_cpu({nt_out,Mpad,Ppad}, af_rhost | af_zero);

    // Emulate PfWeightReader kernel on the CPU.
    for (int tw = 0; tw < nt_wt; tw++) {
        for (int tout = tw*Tspec; tout < (tw+1)*Tspec; tout++) {
            for (int mpad = 0; mpad < Mpad; mpad++) {
                int m_ext = min(mpad, M_ext-1);      // pair index
                int n = fs.m_to_n.at(m_ext >> K);    // 2^K consecutive pair indices share a subband

                for (int ppad = 0; ppad < Ppad; ppad++) {
                    int p = min(ppad, P-1);
                    out_cpu.at({tout,mpad,ppad}) = in_cpu.at({0,0,tw,n,p});
                }
            }
        }
    }

    // Send input array to GPU, using GpuPfWeightLayout::to_gpu().
    Array<void> in_gpu = val.pf_weight_layout.to_gpu(in_cpu);

    // Run kernel on GPU.
    // cuda_kernel(void *out, const void *in, uint nt_in, uint nt_in_per_wt)
    Array<void> out_gpu(dtype, {nt_out,Mpad,Ppad}, af_gpu | af_zero | af_guard);
    val.cuda_kernel <<<1,32>>> (out_gpu.data, in_gpu.data, nt_in, nt_in_per_wt);
    CUDA_PEEK("pf_weight_reader");

    // Compare.
    assert_arrays_equal(out_cpu, out_gpu, "out_cpu", "out_gpu", {"tout","mpad","ppad"});
}


// -------------------------------------------------------------------------------------------------
//
// PfOutputMicrokernel


struct PfOutputMicrokernelRegistry : public PfOutputMicrokernel::Registry
{
    using Key = PfOutputMicrokernel::RegistryKey;
    using Val = PfOutputMicrokernel::RegistryValue;

    virtual void add(const Key &key, const Val &val, bool debug) override
    {
        // Just check that all members have been initialized.
        // (In the future, I may add more argument checking here.)

        xassert((key.dtype == Dtype::native<float>()) || (key.dtype == Dtype::native<__half>()));
        xassert(key.Dout > 0);
        xassert(val.cuda_kernel != nullptr);

        // Call add() in base class.
        PfOutputMicrokernel::Registry::add(key, val, debug);
    }
};

// Static member function
PfOutputMicrokernel::Registry &PfOutputMicrokernel::registry()
{
    // Instead of declaring the registry as a static global variable, we declare it as a
    // static local variable in the static member function PfOutputMicrokernel::registry().
    // The registry will be initialized the first time that PfOutputMicrokernel::registry()
    // is called.
    //
    // This kludge is necessary because the registry is accessed at library initialization
    // time, by callers in other source files, and source files are executed in an
    // arbitrary order.

    static PfOutputMicrokernelRegistry reg;
    return reg;  // note: thread-safe (as of c++11)
}

bool operator==(const PfOutputMicrokernel::RegistryKey &k1, const PfOutputMicrokernel::RegistryKey &k2)
{
    return (k1.dtype == k2.dtype) && (k1.Dout == k2.Dout);
}

ostream &operator<<(ostream &os, const PfOutputMicrokernel::RegistryKey &k)
{
    os << "PfOutputMicrokernel(dtype=" << k.dtype << ", Dout=" << k.Dout << ")";
    return os;
}

ostream &operator<<(ostream &os, const PfOutputMicrokernel::RegistryValue &v)
{
    return os;
}


void PfOutputMicrokernel::test_random()
{
    PfOutputMicrokernel::RegistryKey key = PfOutputMicrokernel::registry().get_random_key();

    Dtype dtype = key.dtype;
    uint Dout = key.Dout;
    uint nt_in = xdiv(1024, dtype.nbits) * rand_int(1, 100);
    uint nt_out = xdiv(nt_in, Dout);

    cout << "test_pf_output_microkernel: dtype=" << dtype << ", Dout=" << Dout << ", nt_in=" << nt_in << endl;

    Array<float> zin_cpu({4,nt_in}, af_uhost | af_random);
    Array<float> zout_cpu({nt_out}, af_uhost);
    Array<uint> ain_cpu({4,nt_in}, af_uhost);

    // Each (s,tin) pair gets a random uint token.
    //   - token_mapping: (token) -> (s,tin)
    //   - ain_cpu: inverse (s,tin) -> (token)

    std::unordered_map<uint, std::pair<uint,uint>> token_mapping;
    std::mt19937 &rng = ksgpu::default_rng();

    for (uint s = 0; s < 4; s++) {
        for (uint tin = 0; tin < nt_in; tin++) {
            for (;;) {
                uint token = rng();
                if (token_mapping.find(token) == token_mapping.end()) {
                    token_mapping[token] = std::pair<int,int> (s,tin);
                    ain_cpu.at({s,tin}) = token;
                    break;
                }
            }
        }
    }

    // Compute 'zout_cpu' (reference CPU implementation).

    for (uint tout = 0; tout < nt_out; tout++) {
        float zmax = -1.0e10f;
        for (uint s = 0; s < 4; s++)
            for (uint tin = tout*Dout; tin < (tout+1)*Dout; tin++)
                zmax = fmaxf(zmax, zin_cpu.at({s,tin}));
        zout_cpu.at({tout}) = zmax;
    }

    // Run GPU kernel.
    Array<void> zin_gpu = zin_cpu.convert(dtype).to_gpu();
    Array<uint> ain_gpu = ain_cpu.to_gpu();
    Array<void> zout_gpu(dtype, {nt_out}, af_gpu | af_guard);
    Array<uint> aout_gpu({nt_out}, af_gpu | af_guard);

    // cuda_kernel(void *zout, uint *aout, void *zin, uint *ain, uint nt_in)
    auto kernel = PfOutputMicrokernel::registry().get(key).cuda_kernel;

    kernel<<<1,32>>> (zout_gpu.data, aout_gpu.data, zin_gpu.data, ain_gpu.data, nt_in);
    CUDA_PEEK("pf_output_test_kernel");

    zout_gpu = zout_gpu.to_host();
    aout_gpu = aout_gpu.to_host();

    // The 'zout_gpu' array can be directly compared to the 'zout_cpu' array.
    // However, 'aout_gpu' cannot be directly compared to a CPU reference implementation,
    // because of (near-)ties. Therefore, we compute 'za_gpu', by evaluating the
    // 'zin_cpu' array at the array locations given by the 'aout_gpu' tokens. If 'za_gpu'
    // agrees with 'zout_cpu' (within roundoff error), then the 'aout_gpu' array is
    // correct.

    Array<float> za_gpu({nt_out}, af_uhost);

    for (uint tout = 0; tout < nt_out; tout++) {
        uint token = aout_gpu.at({tout});

        auto it = token_mapping.find(token);
        if (token_mapping.find(token) == token_mapping.end())
            throw runtime_error("aout_gpu contains invalid token?!");

        auto [s,tin] = it->second;
        if ((tin < tout*Dout) || (tin >= (tout+1)*Dout))
            throw runtime_error("tin is out-of-range?!");

        za_gpu.at({tout}) = zin_cpu.at({s,tin});
    }

    // Now we can compare everything.

    double eps = 10 * dtype.precision();
    assert_arrays_equal(zout_cpu, zout_gpu, "zout_cpu", "zout_gpu", {"tout"}, eps);
    assert_arrays_equal(zout_cpu, za_gpu, "zout_cpu", "za_gpu", {"tout"}, eps);
}


// -------------------------------------------------------------------------------------------------
//
// ReferencePfSquare


ReferencePfSquare::ReferencePfSquare(long max_kernel_width_, long total_beams_, long beams_per_batch_,
                                     long ndm_, long nt_in_, long nt_out_) :
    max_kernel_width(max_kernel_width_),
    total_beams(total_beams_),
    beams_per_batch(beams_per_batch_),
    ndm(ndm_),
    nt_in(nt_in_),
    nt_out(nt_out_)
{
    xassert(max_kernel_width > 0);
    xassert(is_power_of_two(max_kernel_width));
    xassert_le(max_kernel_width, long(constants::max_pf_width));
    xassert(total_beams > 0);
    xassert(beams_per_batch > 0);
    xassert_divisible(total_beams, beams_per_batch);
    xassert(ndm > 0);
    xassert(nt_in > 0);
    xassert(nt_out > 0);
    xassert_divisible(nt_in, nt_out);

    // Note: unlike GpuPfSquare, there is no constraint relating nt_in or nt_out to 32.
    // See the class comment in PeakFindingKernel.hpp.

    this->nprofiles = 3 * integer_log2(max_kernel_width) + 1;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->nrows = beams_per_batch * ndm;
    this->num_levels = max(integer_log2(max_kernel_width), 1);
    this->tpad = max(2 * max_kernel_width, 32L);

    // Zero-initialized, which is the correct state for ichunk=0: it says that all samples
    // preceding the stream are zero, matching the convention in notes/tex_sections/dedispersion_theory.tex.
    this->persistent_state = Array<float> ({total_beams, ndm, tpad}, af_uhost | af_zero);
    this->boxcars = Array<float> ({num_levels+1, tpad + nt_in}, af_uhost | af_zero);
}


void ReferencePfSquare::apply(Array<double> &acc, const Array<float> &in, long ibatch, bool accumulate)
{
    xassert((ibatch >= 0) && (ibatch < nbatches));
    xassert_eq(ibatch, expected_ibatch);

    xassert_shape_eq(acc, ({ beams_per_batch, ndm, nt_out, nprofiles }));
    xassert_shape_eq(in, ({ beams_per_batch, ndm, nt_in }));
    xassert(acc.on_host());
    xassert(in.on_host());
    xassert(acc.get_ncontig() >= 1);   // profile axis must be contiguous
    xassert(in.get_ncontig() >= 1);    // time axis must be contiguous

    // Advanced only after every check, so that a call that throws leaves the counter alone
    // (otherwise the NEXT call would fail too, with a misleading "wrong ibatch" error).
    expected_ibatch = (ibatch + 1) % nbatches;

    constexpr float xi3 = constants::pf_xi3;
    constexpr float xi4 = constants::pf_xi4;

    const long L = num_levels;
    const long nt = tpad + nt_in;
    const long nt_per_out = xdiv(nt_in, nt_out);
    const long b0 = ibatch * beams_per_batch;
    float *bcar0 = &boxcars.at({0,0});   // level 0 of the cascade, length nt

    for (long b = 0; b < beams_per_batch; b++) {
        for (long d = 0; d < ndm; d++) {
            const float *src = &in.at({b,d,0});             // length nt_in
            float *ps = &persistent_state.at({b0+b,d,0});   // length tpad

            // Level 0: the samples preceding the chunk, followed by the chunk itself.

            for (long t = 0; t < tpad; t++)
                bcar0[t] = ps[t];
            for (long t = 0; t < nt_in; t++)
                bcar0[tpad+t] = src[t];

            // Boxcar cascade b_{j+1}[u] = b_j[u] + b_j[u - 2^j], so that b_j[u] is the sum of
            // the 2^j input samples ending at u. (A running sliding-window update would be
            // cheaper, but its float32 error accumulates along the stream, whereas this
            // recursion is a fresh balanced sum at every step -- and it is what the GPU
            // kernel does, which is the comparison that matters.)
            //
            // Samples before the start of the buffer are taken to be zero. That cannot affect
            // the output: the longest profile reaches (2*max_kernel_width - 1) <= (tpad-1)
            // samples back, and the accumulation below starts at u = tpad.

            for (long j = 0; j < L; j++) {
                const float *bj = &boxcars.at({j,0});
                float *bj1 = &boxcars.at({j+1,0});
                long lag = pow2(j);

                for (long t = 0; t < nt; t++)
                    bj1[t] = bj[t] + ((t >= lag) ? bj[t-lag] : 0.0f);
            }

            // Profiles at level 'lam' (S = 2^lam), from the "Peak-finding kernels" section of
            // notes/tex_sections/dedispersion_theory.tex, written against the boxcar cascade exactly as the GPU
            // kernel writes them (see gpu_pf_square_kernel()):
            //
            //   h_{lam,0} = [1]^S                   -> y = b_lam[u]      (lam == 0 only)
            //   h_{lam,1} = [1]^2S                  -> y = b_{lam+1}[u]
            //   h_{lam,2} = [xi3]^S [1]^S [xi3]^S   -> y = xi3 b_lam[u] + (1-xi3) b_lam[u-S]
            //                                                + xi3 b_{lam+1}[u-S]
            //   h_{lam,3} = [xi4]^S [1]^2S [xi4]^S  -> y = xi4 b_{lam+1}[u] + (1-xi4) b_{lam+1}[u-S]
            //                                                + xi4 b_{lam+1}[u-2S]
            //
            // Profile index is p = 3*lam + q. Level 0 contributes q=0..3 and higher levels
            // q=1..3, which the two conditionals below encode: q=0 exists only at lam==0, and
            // (3*lam+3 < nprofiles) is false only in the degenerate case max_kernel_width==1,
            // where nprofiles==1 and p=0 is the only profile.

            for (long tout = 0; tout < nt_out; tout++) {
                double *a = &acc.at({b,d,tout,0});   // length nprofiles
                long t0 = tpad + tout * nt_per_out;
                long t1 = t0 + nt_per_out;

                if (!accumulate) {
                    for (long p = 0; p < nprofiles; p++)
                        a[p] = 0.0;
                }

                for (long lam = 0; lam < L; lam++) {
                    const float *bs = &boxcars.at({lam,0});
                    const float *bl = &boxcars.at({lam+1,0});
                    long S = pow2(lam);

                    for (long t = t0; t < t1; t++) {
                        if (lam == 0) {
                            float y0 = bcar0[t];
                            a[0] += double(y0) * y0;
                        }

                        if (3*lam + 3 < nprofiles) {
                            float y1 = bl[t];
                            float y2 = xi3*bs[t] + (1.0f-xi3)*bs[t-S] + xi3*bl[t-S];
                            float y3 = xi4*bl[t] + (1.0f-xi4)*bl[t-S] + xi4*bl[t-2*S];

                            a[3*lam+1] += double(y1) * y1;
                            a[3*lam+2] += double(y2) * y2;
                            a[3*lam+3] += double(y3) * y3;
                        }
                    }
                }
            }

            // Save the last 'tpad' samples of the stream, for the next chunk's history. These
            // are read out of the level-0 buffer rather than out of 'src', which is what makes
            // nt_in < tpad work: the tail of the new history is then part of the old one.

            for (long t = 0; t < tpad; t++)
                ps[t] = bcar0[nt_in + t];
        }
    }
}


// Helper for the unit tests: a random divisor of n, all divisors with equal probability.
static long random_divisor(long n)
{
    xassert(n > 0);

    vector<long> divisors;
    for (long d = 1; d <= n; d++)
        if (n % d == 0)
            divisors.push_back(d);

    return divisors.at(rand_int(0, divisors.size()));
}


// Static member function: the cross-family test.
//
// With weights = 1, Dcore = 1 and Dout = 1, the peak-finder's eval_tokens() at the argmax
// token (m, p, t=0) returns the LINEAR response y_{m,p}(tout) = (h_p * x_m)(tout), while a
// PfSquare returns sum_t y_{m,p}(t)^2 over the same time grid. So the two agree iff
//
//   sum_{tout in part i} eval_tokens(m,p)[b,d,tout]^2  ==  acc[b, d*M+m, i, p]
//
// for every (b,d,m,p), and every part i of the chunk (the PfSquare divides the chunk into
// 'nt_out' equal parts). The identity is exact; the tolerance below is for float summation
// order only.
//
// This is the ONLY test linking the peak-finding kernels to the squaring kernels. Together
// with --gpfk and --pfsq it means every path from one family to the other crosses a tested
// edge: if h_{lambda,q} diverged between the families this test fails, and if it diverged
// between a reference and its GPU twin one of those two fails.
//
// Pushing random data through both full pipelines, rather than comparing extracted h_p
// coefficients, is what makes this catch profile mis-ordering, an off-by-one in the boxcar
// cascade, a wrong history length, and a multiplet-axis divergence.

void ReferencePfSquare::test_vs_peak_finder()
{
    // pf_rank >= 1 gives M >= 2. M == 1 would make the multiplet axis a spectator on both
    // sides, so a divergence along it would be invisible.
    long pf_rank = rand_int(1, 4);
    vector<long> subband_counts = FrequencySubbands::make_random_subband_counts(pf_rank);
    FrequencySubbands fs(subband_counts);
    long M = fs.M;

    // nt_in < tpad -- a chunk SHORTER than the history the peak-finder carries between
    // chunks -- needs the history to span several chunks, on both sides of this comparison.
    // (GpuPfSquare::test_random() draws it too, for the GPU kernel.)
    //
    // It arises at EXACTLY ONE grid point. tpad = max(2*Wmax, 32) and nt_in must be a
    // multiple of 32, so nt_in < tpad needs tpad > 32, i.e. Wmax = max_pf_width, and then
    // nt_in = 32. Drawing Wmax and nt_in independently gives 1/6 * 1/4 = 4.2% (measured 4.11%
    // over 200k draws), which is thin for the only coverage a case has. Ask for it outright
    // on one draw in nine and the rate lands near 15%.
    bool want_short_chunk = (rand_uniform() < 0.115);

    long Wmax = want_short_chunk ? long(constants::max_pf_width)
                                 : pow2(rand_int(0, integer_log2(constants::max_pf_width) + 1));
    long D = pow2(rand_int(0, 3));

    // K > 0 is where the peak-finder folds extra DM bits into its multiplet index. This test
    // is the cheapest check of that bookkeeping: the PfSquare knows nothing about 'mu', so a
    // (mu, m) mix-up shows up here with no dedispersion machinery in the way.
    long K = rand_int(0, 3);
    long pow2_K = pow2(K);
    long Dpf = D << K;

    long nchunks = rand_int(1, 5);
    long beams_per_batch = rand_int(1, 3);
    long nbatches = rand_int(1, 3);
    long total_beams = beams_per_batch * nbatches;

    // PeakFindingKernelParams::validate() requires nt_in to be a multiple of 32 (for float32).
    long nt_in = want_short_chunk ? 32L : (32 * rand_int(1, 5));

    // Number of parts that the PfSquare divides the chunk into (its 'nt_out' argument): any
    // divisor of nt_in.
    long nparts = random_divisor(nt_in);

    // We take nt_wt = nt_in rather than 1, which lets nt_in be any multiple of 32 (the
    // reference requires the ratio nt_out/nt_wt to be a power of two).

    PeakFindingKernelParams pf_params;
    pf_params.subband_counts = subband_counts;
    pf_params.dtype = Dtype::native<float> ();
    pf_params.max_kernel_width = Wmax;
    pf_params.beams_per_batch = beams_per_batch;
    pf_params.total_beams = total_beams;
    pf_params.dm_downsampling = pow2(pf_rank + K);
    pf_params.time_downsampling = 1;   // no time coarse-graining
    pf_params.ndm_out = D;
    pf_params.ndm_wt = 1;
    pf_params.nt_out = nt_in;   // Dout = 1, i.e. no time coarse-graining
    pf_params.nt_wt = nt_in;
    pf_params.validate();

    ReferencePeakFindingKernel pf(pf_params, /*Dcore=*/ 1);   // evaluate h_p at every time sample

    // One PfSquare row per (coarse dm, multiplet) pair of the peak-finder's input array, in
    // the input's own (dpf, m) order.
    ReferencePfSquare sq(Wmax, total_beams, beams_per_batch, Dpf*M, nt_in, nparts);

    long P = pf.nprofiles;
    long N = fs.N;
    xassert_eq(sq.nprofiles, P);
    xassert_eq(D << pf.K, Dpf);

    // The identity is exact only if both objects carry at least the longest kernel's history,
    // i.e. (2*Wmax) input samples. Both do by construction, but the two 'tpad' definitions are
    // independent of each other, so check rather than assume.
    xassert_ge(pf.tpad, 2*Wmax);
    xassert_ge(sq.tpad, 2*Wmax);

    cout << "\nReferencePfSquare::test_vs_peak_finder()\n"
         << "    subband_counts = " << ksgpu::tuple_str(subband_counts) << "\n"
         << "    max_kernel_width = " << Wmax << "\n"
         << "    nprofiles = " << P << "\n"
         << "    M = " << M << "\n"
         << "    K = " << K << "\n"
         << "    ndm_out = " << D << "\n"
         << "    beams_per_batch = " << beams_per_batch << "\n"
         << "    total_beams = " << total_beams << "\n"
         << "    nt_in = " << nt_in << "\n"
         << "    nparts = " << nparts << "\n"
         << "    nchunks = " << nchunks << endl;

    // Weights = 1, so the peak-finder's (w*y) is the raw linear response y.
    Array<float> wt({beams_per_batch, 1L, nt_in, N, P}, af_uhost | af_zero);
    for (long i = 0; i < wt.size; i++)
        wt.data[i] = 1.0f;

    // One accumulator per beam, so that batches don't overwrite each other.
    Array<double> acc_sq({total_beams, Dpf*M, nparts, P}, af_uhost | af_zero);
    Array<double> acc_pf({total_beams, Dpf*M, nparts, P}, af_uhost | af_zero);
    long nt_per_part = xdiv(nt_in, nparts);

    Array<float> coarse_snr({beams_per_batch, D, nt_in}, af_uhost | af_zero);
    Array<uint> argmax_token({beams_per_batch, D, nt_in}, af_uhost | af_zero);
    Array<uint> in_argmax_token({beams_per_batch, D, nt_in}, af_uhost | af_zero);
    Array<float> out_tok({beams_per_batch, D, nt_in}, af_uhost | af_zero);

    for (long ichunk = 0; ichunk < nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            long b0 = ibatch * beams_per_batch;
            Array<float> in({beams_per_batch, Dpf, M, nt_in}, af_uhost | af_random);

            // apply() both advances the peak-finder's persistent state and populates the
            // 'tmp_arr' that eval_tokens() reads.
            pf.apply(coarse_snr, argmax_token, in, wt, ibatch);

            for (long mu = 0; mu < pow2_K; mu++) {
                for (long m = 0; m < M; m++) {
                    for (long p = 0; p < P; p++) {
                        // Argmax token format is
                        //   (t) | (p << 8) | (c << 13) | (m << 16) | (mu << 24),
                        // and with Dcore == 1 the Dcore field is c = 1 and the only legal fine
                        // time is t = 0. This test draws K > 0 most of the time, so it is the one
                        // place a (m, mu) field mix-up shows up with no dedispersion machinery in
                        // the way.
                        uint token = (uint(p) << 8) | (1u << 13) | (m << 16) | (mu << 24);
                        for (long i = 0; i < in_argmax_token.size; i++)
                            in_argmax_token.data[i] = token;

                        pf.eval_tokens(out_tok, in_argmax_token, wt);

                        for (long b = 0; b < beams_per_batch; b++) {
                            for (long d = 0; d < D; d++) {
                                // Peak-finder output DM 'd' and argmax token fields (m, mu) read
                                // input DM row ((d << K) | mu), multiplet m.
                                long row = ((d << K) | mu)*M + m;
                                for (long tout = 0; tout < nt_in; tout++) {
                                    float y = out_tok.at({b,d,tout});
                                    acc_pf.at({b0+b, row, tout / nt_per_part, p}) += double(y) * y;
                                }
                            }
                        }
                    }
                }
            }

            Array<float> in_sq = in.reshape({beams_per_batch, Dpf*M, nt_in});
            Array<double> acc_slice = acc_sq.slice(0, b0, b0 + beams_per_batch);
            sq.apply(acc_slice, in_sq, ibatch);
        }
    }

    // Tolerance: the two sides sum the same non-negative terms, but in different orders and
    // through different (algebraically equivalent) float32 expressions for y.
    double eps = 1.0e-5;
    assert_arrays_equal(acc_pf, acc_sq, "acc_pf", "acc_sq", {"b","dm","part","p"}, eps, eps);
}


// -------------------------------------------------------------------------------------------------
//
// GpuPfSquare


// Returns b at time (u0 + lane - k), given that 'cur' holds b at (u0 + lane), and 'prev'
// holds b at (u0 - 32 + lane), on every lane of the warp. Requires 0 < k <= 32.
//
// Note that __shfl_sync() reduces its srcLane argument mod 32, so the two shuffles read the
// same lane; all we do is select which of the two 32-sample blocks the value came from.

__device__ __forceinline__ float _pfsq_shift(float cur, float prev, int k, int lane)
{
    float a = __shfl_sync(0xffffffffU, cur, lane - k);
    float b = __shfl_sync(0xffffffffU, prev, lane - k);
    return (lane >= k) ? a : b;
}


// One warp per row; the 32 lanes of a warp hold 32 consecutive time samples, so every
// boxcar value maintained in the inner loop has register assignment
//
//   thread:  t4 t3 t2 t1 t0  <->  u4 u3 u2 u1 u0    (u = time index within a 32-sample block)
//   warp:    (blockIdx.x, threadIdx.y)  <->  row
//
// Why a warp per row, rather than a thread per row: the profiles need boxcar values at time
// offsets up to 2^Lambda = max_kernel_width, and with one thread per row those would have to
// live in a shift register indexed by the loop counter -- which spills. Spreading time
// across the warp turns every such offset into a shuffle of the current or previous block,
// so the only carried state is one register per boxcar level. The maximum offset is exactly
// max_kernel_width <= 32, i.e. at most one 32-sample block back, which is why the single
// 'prev' register per level suffices.
//
// Template parameter W = log2(max_kernel_width), so 0 <= W <= log2(constants::max_pf_width).

// Warps per threadblock. Small enough that the register budget (~55/thread at
// max_kernel_width=32, dominated by the P accumulators) is never the occupancy limit.
static constexpr int pfsq_warps_per_block = 4;

template<int W>
__global__ void __launch_bounds__(32 * pfsq_warps_per_block, 1)
gpu_pf_square_kernel(
    double *acc,        // shape (nrows, nt_out, P), accumulated into (or overwritten, if !accumulate)
    const float *in,    // shape (nrows/ndm, ndm, nt_in), strides (in_bstride, in_dstride, 1)
    float *pstate,      // shape (nrows, tpad), already sliced to this batch
    long nrows,
    long ndm,
    long in_bstride,
    long in_dstride,
    int nt_in,
    int nt_out,         // nt_in/nt_out is a multiple of 32
    int tpad,
    bool accumulate)
{
    constexpr int P = 3*W + 1;             // number of peak-finding profiles
    constexpr int L = (W > 0) ? W : 1;     // number of peak-finding levels
    constexpr int NB = L + 1;              // number of boxcars maintained (b_0 .. b_L)
    constexpr float xi3 = constants::pf_xi3;
    constexpr float xi4 = constants::pf_xi4;

    const int lane = threadIdx.x;
    long row = (long(blockIdx.x) * long(blockDim.y)) + threadIdx.y;

    // Note that 'row' is warp-uniform, so the whole warp returns together, and the
    // __shfl_sync() calls below always have their full mask converged.

    if (row >= nrows)
        return;

    // Apply per-warp offsets.
    //   acc:     before shape (nrows, nt_out, P) contiguous;   after: shape (nt_out, P), contiguous
    //   in:      before shape (nrows/ndm, ndm, nt_in), strides (in_bstride, in_dstride, 1);
    //            after: length nt_in, contiguous
    //   pstate:  before shape (nrows,tpad) contiguous;   after: length tpad, contiguous

    acc += row * nt_out * P;
    in += (row / ndm) * in_bstride + (row % ndm) * in_dstride;
    pstate += row * long(tpad);

    // prev[j] = b_j at time (u0 - 32 + lane), i.e. the previous loop iteration's value.
    // Zeroing it is harmless: the first 'tpad' samples are warm-up (see below).

    float prev[NB];

    #pragma unroll
    for (int j = 0; j < NB; j++)
        prev[j] = 0.0f;

    // Loop over the 'nt_out' parts of the chunk, preceded by a warm-up (part = -1), which replays
    // the 'tpad' samples preceding the chunk. The boxcar cascade is wrong until it has seen
    // 2*max_kernel_width samples, so the warm-up accumulates nothing; it exists only to bring
    // the cascade into a correct state at the start of the chunk. The cascade then runs through
    // the whole chunk, whatever nt_out is: only the sums start again in each part.

    const int nt_per_out = nt_in / nt_out;

    for (int part = -1; part < nt_out; part++) {
        const float *src = (part >= 0) ? (in + part * nt_per_out) : pstate;
        int nsamp = (part >= 0) ? nt_per_out : tpad;

        // The sums of squares over this part. Each lane sums over its own samples.
        float accum[P];

        #pragma unroll
        for (int p = 0; p < P; p++)
            accum[p] = 0.0f;

        for (int u0 = 0; u0 < nsamp; u0 += 32) {
            float cur[NB];
            float sh[NB];

            cur[0] = src[u0 + lane];

            // Boxcar cascade b_{j+1}[u] = b_j[u] + b_j[u - 2^j], where b_j is the sum of the
            // 2^j input samples ending at u. (A running sliding-window update would be
            // cheaper, but its float32 error accumulates along the stream, whereas this
            // recursion is a fresh balanced sum at every step.)

            #pragma unroll
            for (int j = 0; j < L; j++) {
                sh[j] = _pfsq_shift(cur[j], prev[j], 1 << j, lane);
                cur[j+1] = cur[j] + sh[j];
            }

            sh[L] = _pfsq_shift(cur[L], prev[L], 1 << L, lane);

            if (part >= 0) {
                // Profiles at level 'lam' (S = 2^lam), from the "Peak-finding kernels"
                // section of notes/tex_sections/dedispersion_theory.tex:
                //
                //   h_{lam,0} = [1]^S                   -> y = b_lam[u]
                //   h_{lam,1} = [1]^2S                  -> y = b_{lam+1}[u]
                //   h_{lam,2} = [xi3]^S [1]^S [xi3]^S   -> y = xi3 b_lam[u] + (1-xi3) b_lam[u-S]
                //                                                + xi3 b_{lam+1}[u-S]
                //   h_{lam,3} = [xi4]^S [1]^2S [xi4]^S  -> y = xi4 b_{lam+1}[u] + (1-xi4) b_{lam+1}[u-S]
                //                                                + xi4 b_{lam+1}[u-2S]
                //
                // The last two identities are what make this cheap. Written against b_lam
                // alone they need four taps at spacing S; written this way they need three,
                // and all but one are already in registers -- b_lam[u] is cur[lam], b_lam[u-S]
                // is the cascade shift sh[lam], and b_{lam+1}[u-2S] is sh[lam+1]. So the two
                // profiles together cost the single shuffle s1.
                //
                // Profile index is p = 3*lam + q. Level 0 contributes q=0..3 and higher
                // levels contribute q=1..3, which the two conditionals below encode: q=0
                // exists only at lam==0, and (3*lam+3 < P) is false only in the degenerate
                // case max_kernel_width==1, where P==1 and p=0 is the only profile.

                #pragma unroll
                for (int lam = 0; lam < L; lam++) {
                    if (lam == 0) {
                        float y = cur[0];
                        accum[0] = fmaf(y, y, accum[0]);
                    }

                    if (3*lam + 3 < P) {
                        float s1 = _pfsq_shift(cur[lam+1], prev[lam+1], 1 << lam, lane);
                        float y1 = cur[lam+1];
                        float y2 = xi3*cur[lam] + (1.0f-xi3)*sh[lam] + xi3*s1;
                        float y3 = xi4*y1 + (1.0f-xi4)*s1 + xi4*sh[lam+1];

                        accum[3*lam+1] = fmaf(y1, y1, accum[3*lam+1]);
                        accum[3*lam+2] = fmaf(y2, y2, accum[3*lam+2]);
                        accum[3*lam+3] = fmaf(y3, y3, accum[3*lam+3]);
                    }
                }
            }

            #pragma unroll
            for (int j = 0; j < NB; j++)
                prev[j] = cur[j];
        }

        if (part < 0)
            continue;

        // Warp-reduce each accumulator, and fold the result into the float64 output.
        //
        // This is the kernel's only float64 arithmetic, and it runs once per row and part
        // rather than once per sample. That is deliberate: float64 runs at 1/64 of float32 on
        // the consumer GPUs we target, so P float64 adds in the inner loop would cost ~1000
        // float32-equivalent flops per sample and make the kernel compute bound by a factor of
        // a few, where it is otherwise comfortably memory-bandwidth bound.
        //
        // No float32 compensation is needed below the float64 level: each lane's partial holds
        // only (nt_per_out/32) terms, all non-negative (they are squares, so there is no
        // cancellation), and the tree reduction adds only log2(32) further levels.
        //
        // The store below is single-lane and therefore not cache-friendly, unlike every other
        // global access in this kernel. That is deliberate: it moves P*8 bytes per row and part,
        // against nt_per_out*4 bytes of input read. At P=16, this is under 2% of the input for
        // nt_per_out=2048, and 25% for nt_per_out=128 -- not worth a transpose to coalesce.
        //
        // 'accumulate' is the same on every thread of the launch, so the branch costs nothing.
        // With accumulate=false, 'acc' is never read.

        #pragma unroll
        for (int p = 0; p < P; p++) {
            float s = accum[p];

            #pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                s += __shfl_down_sync(0xffffffffU, s, d);

            if (lane == 0)
                acc[p] = accumulate ? (acc[p] + double(s)) : double(s);
        }

        acc += P;
    }

    // Save the 'tpad' samples preceding the next chunk, for its warm-up pass: the last 'tpad'
    // samples of (old history, then this chunk). Element i is at time (nt_in - tpad + i)
    // relative to the start of this chunk. If that is negative (only when nt_in < tpad), it
    // comes from the old history, at index (i + nt_in).
    //
    // Since pstate is both read and written here, all reads are done before any write.
    // The row belongs to this warp alone, so __syncwarp() is enough. Both bounds are
    // multiples of 32, so each 32-sample block comes entirely from 'in' or from 'pstate'.

    constexpr int max_tpad = 2 * constants::max_pf_width;   // tpad <= max_tpad (host-checked)
    float hist[max_tpad / 32];

    #pragma unroll
    for (int r = 0; r < max_tpad/32; r++) {
        int i = 32*r + lane;
        int t = nt_in - tpad + i;
        if (i < tpad)
            hist[r] = (t >= 0) ? in[t] : pstate[i + nt_in];
    }

    __syncwarp();

    #pragma unroll
    for (int r = 0; r < max_tpad/32; r++) {
        int i = 32*r + lane;
        if (i < tpad)
            pstate[i] = hist[r];
    }
}


GpuPfSquare::GpuPfSquare(long max_kernel_width_, long total_beams_, long beams_per_batch_,
                         long ndm_, long nt_in_, long nt_out_) :
    max_kernel_width(max_kernel_width_),
    total_beams(total_beams_),
    beams_per_batch(beams_per_batch_),
    ndm(ndm_),
    nt_in(nt_in_),
    nt_out(nt_out_)
{
    xassert(max_kernel_width > 0);
    xassert(is_power_of_two(max_kernel_width));
    xassert_le(max_kernel_width, long(constants::max_pf_width));
    xassert(total_beams > 0);
    xassert(beams_per_batch > 0);
    xassert_divisible(total_beams, beams_per_batch);
    xassert(ndm > 0);
    xassert(nt_in > 0);
    xassert(nt_out > 0);
    xassert_divisible(nt_in, nt_out);

    // The kernel processes 32 time samples per warp-wide iteration, and writes its output between
    // iterations. Note that nt_in may be smaller than tpad: the history carried to the next chunk
    // then spans several chunks.
    xassert_divisible(nt_in / nt_out, 32);

    this->nprofiles = 3 * integer_log2(max_kernel_width) + 1;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->nrows = beams_per_batch * ndm;
    this->tpad = std::max(2 * max_kernel_width, 32L);

    // The kernel's history update holds tpad samples in registers, sized for this bound.
    xassert_le(tpad, 2L * constants::max_pf_width);

    // Global memory traffic per launch: the input, plus the warm-up re-read of 'tpad'
    // samples and the read+write of the persistent state, plus the float64 accumulator's
    // read-modify-write (only a write with accumulate=false; counted as both).

    long nbytes = nrows * ((nt_in + 3*tpad) * 4L + nt_out * nprofiles * 16L);
    resource_tracker.add_kernel("pf_square", nbytes);
    resource_tracker.add_gmem_footprint("pf_square_pstate", total_beams * ndm * tpad * 4L, true);
}


void GpuPfSquare::allocate(BumpAllocator &allocator)
{
    if (is_allocated)
        throw runtime_error("double call to GpuPfSquare::allocate()");
    if (!(allocator.aflags & af_gpu))
        throw runtime_error("GpuPfSquare::allocate(): allocator.aflags must contain af_gpu");
    if (!(allocator.aflags & af_zero))
        throw runtime_error("GpuPfSquare::allocate(): allocator.aflags must contain af_zero");

    long nbytes_before = allocator.get_nbytes_allocated();

    // Zero-initialized, which is the correct state for ichunk=0: it says that all samples
    // preceding the stream are zero, matching the convention in notes/tex_sections/dedispersion_theory.tex.
    this->persistent_state = allocator.allocate_array<float> ({total_beams, ndm, tpad});

    long nbytes_allocated = allocator.get_nbytes_allocated() - nbytes_before;
    xassert_eq(nbytes_allocated, resource_tracker.get_gmem_footprint());

    this->is_allocated = true;
}


void GpuPfSquare::launch(Array<double> &acc, const Array<float> &in, long ibatch, cudaStream_t stream,
                         bool accumulate)
{
    xassert(this->is_allocated);
    xassert((ibatch >= 0) && (ibatch < nbatches));
    xassert_eq(ibatch, expected_ibatch);

    xassert_shape_eq(acc, ({ beams_per_batch, ndm, nt_out, nprofiles }));
    xassert_shape_eq(in, ({ beams_per_batch, ndm, nt_in }));

    // The kernel derives the strides of 'acc' and 'pstate' from (nt_out, nprofiles, tpad).
    xassert(acc.is_fully_contiguous());
    xassert(in.get_ncontig() >= 1);    // time axis must be contiguous
    xassert(acc.on_gpu());
    xassert(in.on_gpu());

    // Slice the persistent state along its beam axis. Note that the beam axis is outermost,
    // so the slice is still fully contiguous, and reshapes to (nrows, tpad).
    long b0 = ibatch * beams_per_batch;
    long b1 = b0 + beams_per_batch;
    Array<float> pstate = this->persistent_state.slice(0, b0, b1);

    dim3 grid_dims = { uint((nrows + pfsq_warps_per_block - 1) / pfsq_warps_per_block), 1, 1 };
    dim3 block_dims = { 32, pfsq_warps_per_block, 1 };

    // 'W' is a compile-time parameter, so we dispatch on log2(max_kernel_width). There are
    // only (1 + log2(constants::max_pf_width)) possible values, so a switch is enough -- no
    // KernelRegistry is needed, unlike the peak-finding kernels above.

    void (*kernel)(double *, const float *, float *, long, long, long, long, int, int, int, bool) = nullptr;

    switch (integer_log2(max_kernel_width)) {
        case 0: kernel = gpu_pf_square_kernel<0>; break;
        case 1: kernel = gpu_pf_square_kernel<1>; break;
        case 2: kernel = gpu_pf_square_kernel<2>; break;
        case 3: kernel = gpu_pf_square_kernel<3>; break;
        case 4: kernel = gpu_pf_square_kernel<4>; break;
        case 5: kernel = gpu_pf_square_kernel<5>; break;
        default: throw runtime_error("GpuPfSquare::launch(): unsupported max_kernel_width");
    }

    static_assert(constants::max_pf_width == 32, "GpuPfSquare: switch above needs updating");

    // Advanced only after every check, so that a call that throws leaves the counter alone
    // (otherwise the NEXT call would fail too, with a misleading "wrong ibatch" error).
    expected_ibatch = (ibatch + 1) % nbatches;

    kernel <<< grid_dims, block_dims, 0, stream >>>
        (acc.data, in.data, pstate.data, nrows, ndm, in.strides[0], in.strides[1],
         int(nt_in), int(nt_out), int(tpad), accumulate);

    CUDA_PEEK("GpuPfSquare::launch");
}


// Helper for test_random(). Sums a PfSquare accumulator over the parts of the chunk:
// (beams, ndm, nt_out, nprofiles) -> (beams, ndm, 1, nprofiles). The array must be on the host.
static Array<double> sum_over_time(const Array<double> &acc)
{
    xassert_eq(acc.ndim, 4);
    Array<double> ret({acc.shape[0], acc.shape[1], 1, acc.shape[3]}, af_uhost | af_zero);

    for (long b = 0; b < acc.shape[0]; b++)
        for (long d = 0; d < acc.shape[1]; d++)
            for (long tout = 0; tout < acc.shape[2]; tout++)
                for (long p = 0; p < acc.shape[3]; p++)
                    ret.at({b,d,0,p}) += acc.at({b,d,tout,p});

    return ret;
}


// Static member function: runs one randomized test iteration.
//
// The reference is ReferencePfSquare, which has the same interface and computes the same
// quantity, so nothing needs to be neutralized to make the comparison meaningful.
//
// The two computations share no code -- the GPU side is a warp-shuffle cascade, the CPU side
// a plain loop over explicitly materialized boxcar arrays -- so this is a real test of the
// shuffle cascade rather than a restatement of it. What it does NOT test is whether the
// PfSquare kernel bank h_{lambda,q} agrees with the one the peak-finders use; that is
// ReferencePfSquare::test_vs_peak_finder().
//
// It also tests the 'accumulate' flag, both values, in both classes, and that the outputs for the
// 'nt_out' parts of the chunk add up to the output of a kernel with nt_out=1.

void GpuPfSquare::test_random()
{
    // A "short chunk" (nt_in < tpad) is where the history carried to the next chunk spans
    // several chunks. Since tpad = max(2*Wmax, 32) <= 64 and nt_in is a multiple of 32, it
    // arises only at Wmax = max_pf_width, nt_in = 32. Drawing Wmax and nt_in independently
    // would reach it a few percent of the time, so it is asked for outright on a quarter of
    // the draws, with enough chunks for the history to come from two chunks back.
    bool short_chunk = (rand_uniform() < 0.25);

    long Wmax = short_chunk ? long(constants::max_pf_width)
                            : pow2(rand_int(0, integer_log2(constants::max_pf_width) + 1));
    long ndm = rand_int(1, 65);   // a row count, so deliberately not always a power of two
    long nchunks = short_chunk ? rand_int(3, 9) : rand_int(1, 5);

    auto v = ksgpu::random_integers_with_bounded_product(3, std::max(2000/ndm, 8L));
    long beams_per_batch = v[0];
    long nbatches = v[1];
    long total_beams = beams_per_batch * nbatches;

    // The GPU kernel requires nt_in to be a multiple of 32. Outside the short-chunk case,
    // nt_in >= tpad (often equal), which is a multiple of 32 too.
    long nt_in = short_chunk ? 32L : std::max(32 * v[2], std::max(2*Wmax, 32L));

    // Each part of the chunk must be a multiple of 32 samples.
    long nt_out = random_divisor(nt_in / 32);

    GpuPfSquare gpu_kernel(Wmax, total_beams, beams_per_batch, ndm, nt_in, nt_out);
    ReferencePfSquare ref_kernel(Wmax, total_beams, beams_per_batch, ndm, nt_in, nt_out);

    long P = gpu_kernel.nprofiles;
    xassert_eq(ref_kernel.nprofiles, P);
    xassert_eq(ref_kernel.tpad, gpu_kernel.tpad);

    cout << "\nGpuPfSquare::test_random()\n"
         << "    max_kernel_width = " << Wmax << "\n"
         << "    nprofiles = " << P << "\n"
         << "    tpad = " << gpu_kernel.tpad << "\n"
         << "    ndm = " << ndm << "\n"
         << "    beams_per_batch = " << beams_per_batch << "\n"
         << "    total_beams = " << total_beams << "\n"
         << "    nt_in = " << nt_in << "\n"
         << "    nt_out = " << nt_out << "\n"
         << "    nchunks = " << nchunks << endl;

    BumpAllocator allocator(af_gpu | af_zero, -1);  // dummy allocator
    gpu_kernel.allocate(allocator);

    // The 'accumulate' flag is drawn per call, the same for both kernels, and each kernel is
    // checked against an expected accumulator that the test builds itself. A second
    // reference kernel 'ref_sum', fed the same input, is applied with accumulate=true to a
    // zeroed array, which gives this call's own sum S; the expected accumulator is then
    // (acc + S) or S. Comparing the two kernels only with each other would miss a flag that
    // both ignore.
    //
    // The accumulators start out random, on the scale of one call's sum, so that an
    // overwrite has something to overwrite and an add has something to add to.

    ReferencePfSquare ref_sum(Wmax, total_beams, beams_per_batch, ndm, nt_in, nt_out);

    // One accumulator per beam, so that batches don't overwrite each other.
    Array<double> acc_expected({total_beams, ndm, nt_out, P}, af_uhost | af_random);
    for (long i = 0; i < acc_expected.size; i++)
        acc_expected.data[i] *= xdiv(nt_in, nt_out);

    Array<double> acc_ref = acc_expected.clone();
    Array<double> acc_gpu = acc_expected.to_gpu();
    long naccumulate = 0;

    // A second GPU kernel, with nt_out=1, gets the same calls. Its accumulator starts as the sum of
    // the first kernel's over the time axis, and must stay equal to it.
    GpuPfSquare gpu_kernel1(Wmax, total_beams, beams_per_batch, ndm, nt_in, /*nt_out=*/ 1);
    gpu_kernel1.allocate(allocator);
    Array<double> acc_gpu1 = sum_over_time(acc_expected).to_gpu();

    for (long ichunk = 0; ichunk < nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            long b0 = ibatch * beams_per_batch;
            bool accumulate = (rand_uniform() < 0.5);
            naccumulate += accumulate ? 1 : 0;

            // The GPU kernel's input is contiguous in half of the calls, and has random strides
            // (except along the time axis) in the others.
            vector<long> in_shape = { beams_per_batch, ndm, nt_in };
            vector<long> in_strides = ksgpu::make_random_strides(in_shape, 1);
            Array<float> in_cpu(in_shape, af_uhost | af_random);
            Array<float> in_gpu = (rand_uniform() < 0.5) ? Array<float> (in_shape, af_gpu) : Array<float> (in_shape, in_strides, af_gpu);
            in_gpu.fill(in_cpu);

            Array<double> gpu_slice = acc_gpu.slice(0, b0, b0 + beams_per_batch);
            gpu_kernel.launch(gpu_slice, in_gpu, ibatch, nullptr, accumulate);   // null stream

            Array<double> gpu_slice1 = acc_gpu1.slice(0, b0, b0 + beams_per_batch);
            gpu_kernel1.launch(gpu_slice1, in_gpu, ibatch, nullptr, accumulate);

            Array<double> ref_slice = acc_ref.slice(0, b0, b0 + beams_per_batch);
            ref_kernel.apply(ref_slice, in_cpu, ibatch, accumulate);

            Array<double> s({beams_per_batch, ndm, nt_out, P}, af_uhost | af_zero);
            ref_sum.apply(s, in_cpu, ibatch, /*accumulate=*/ true);

            // The slice of a fully contiguous array along its outermost axis is contiguous,
            // and has the same shape as 's'.
            Array<double> exp_slice = acc_expected.slice(0, b0, b0 + beams_per_batch);
            for (long i = 0; i < s.size; i++)
                exp_slice.data[i] = accumulate ? (exp_slice.data[i] + s.data[i]) : s.data[i];
        }

        // Tolerances. GPU: both sides sum the same non-negative terms, but in different
        // orders and in float32 arithmetic, so the error is set by float32 roundoff over the
        // number of accumulated terms -- not by the float64 accumulators. Reference: the same
        // float32 terms, summed into float64 starting from 'acc' rather than from zero, so
        // only float64 roundoff separates it from the expected value. The two GPU kernels compute
        // the same float32 terms, and add them in different orders.
        assert_arrays_equal(acc_expected, acc_gpu, "acc_expected", "acc_gpu", {"b","d","tout","p"}, 1.0e-4, 1.0e-4);
        assert_arrays_equal(acc_expected, acc_ref, "acc_expected", "acc_ref", {"b","d","tout","p"}, 1.0e-10, 1.0e-10);
        assert_arrays_equal(sum_over_time(acc_gpu.to_host()), acc_gpu1, "acc_gpu (summed over tout)", "acc_gpu1", {"b","d","tout","p"}, 1.0e-4, 1.0e-4);
    }

    cout << "    calls with accumulate=true: " << naccumulate << " of " << (nchunks * nbatches) << endl;
}


// -------------------------------------------------------------------------------------------------
//
// GpuPfSquareAverager


// Kernel argument: FrequencySubbands::subband_counts, padded with zeros.
struct PfsqaSubbandCounts
{
    int counts[constants::max_peak_finding_rank + 1];
};


// Warps per threadblock. (Different warps are independent.)
static constexpr int pfsqa_warps_per_block = 4;


// Each thread computes one output element, by looping over the rows of 'sums' which share a weight.
//
// The output elements are assigned to threads as follows. Let i = (tout*P + p), where tout and p
// are the time and profile indices. Then a warp has one DM cell and subband (d,n), and 32
// consecutive values of i. These are consecutive in 'sums', so the warp reads 256 contiguous bytes
// at a time.
//
// This kernel uses float64 on purpose. Float64 adds are slow (1/64 of the float32 rate on an L40S),
// but there is only one add for every 8 bytes read from global memory, so the kernel is still limited
// by the memory bandwidth.

__global__ void __launch_bounds__(32 * pfsqa_warps_per_block, 1)
gpu_pf_square_averager_kernel(
    float *out,          // shape (D, nt_wt, N, P), where D = beams_per_batch * ndm_wt
    const double *sums,  // shape (D, ndm_per_wt, M, nt_wt, P)
    PfsqaSubbandCounts subbands,
    long D,
    int ndm_per_wt,      // = (Dpf / ndm_wt)
    int M,
    int nt_wt,
    int N,
    int P,
    int nt_per_wt)
{
    const int ni = nt_wt * P;            // number of values of i = (tout*P + p)
    const int nwarps = (ni + 31) >> 5;   // number of warps for each (d,n)

    long iwarp = (long(blockIdx.x) * long(blockDim.y)) + threadIdx.y;   // 0 <= iwarp < (D * N * nwarps)
    const int i = 32 * int(iwarp % nwarps) + threadIdx.x;
    iwarp /= nwarps;
    const int n = int(iwarp % N);
    const long d = iwarp / N;

    if ((d >= D) || (i >= ni))
        return;

    // The rows of subband n are (mbase <= m < mbase + 2^level), where subbands with the same level
    // are consecutive (see FrequencySubbands).

    int level = 0;
    int mbase = 0;
    int j = n;    // index of subband n, among the subbands with level >= 'level'

    while (j >= subbands.counts[level]) {
        j -= subbands.counts[level];
        mbase += subbands.counts[level] << level;
        level++;
    }

    mbase += j << level;
    const int nm = 1 << level;

    // Apply per-warp and per-thread offsets.
    //   before:  shape (D, ndm_per_wt, M, nt_wt, P), contiguous
    //   after:   shape (ndm_per_wt, nm), strides (M*ni, ni)

    sums += (d * ndm_per_wt * M + mbase) * ni + i;

    double sum = 0.0;
    for (int c = 0; c < ndm_per_wt; c++)
        for (int m = 0; m < nm; m++)
            sum += sums[(long(c) * M + m) * ni];

    // These stores aren't cache-friendly (a warp has gaps between its output elements), but they
    // are few: one for at least (ndm_per_wt * nm) loads.

    const int tout = i / P;
    const int p = i % P;
    out[((d * nt_wt + tout) * N + n) * P + p] = float(sum / (double(ndm_per_wt) * nm * nt_per_wt));
}


GpuPfSquareAverager::GpuPfSquareAverager(const FrequencySubbands &fs_, long nprofiles_, long beams_per_batch_,
                                         long Dpf_, long ndm_wt_, long nt_wt_, long nt_per_wt_) :
    fs(fs_),
    nprofiles(nprofiles_),
    beams_per_batch(beams_per_batch_),
    Dpf(Dpf_),
    ndm_wt(ndm_wt_),
    nt_wt(nt_wt_),
    nt_per_wt(nt_per_wt_)
{
    xassert(nprofiles > 0);
    xassert(beams_per_batch > 0);
    xassert(Dpf > 0);
    xassert(ndm_wt > 0);
    xassert_divisible(Dpf, ndm_wt);
    xassert(nt_wt > 0);
    xassert(nt_per_wt > 0);

    // The kernel computes these products in 32-bit arithmetic.
    xassert_lt(nt_wt * nprofiles, 1L << 30);
    xassert_lt(nt_per_wt, 1L << 30);

    long nbytes_in = beams_per_batch * Dpf * fs.M * nt_wt * nprofiles * sizeof(double);
    long nbytes_out = beams_per_batch * ndm_wt * nt_wt * fs.N * nprofiles * sizeof(float);
    resource_tracker.add_kernel("pf_square_averager", nbytes_in + nbytes_out);
}


void GpuPfSquareAverager::launch(Array<float> &out, const Array<double> &sums, cudaStream_t stream)
{
    xassert_shape_eq(out, ({ beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles }));
    xassert_shape_eq(sums, ({ beams_per_batch, Dpf * fs.M, nt_wt, nprofiles }));
    xassert(out.is_fully_contiguous());
    xassert(sums.is_fully_contiguous());
    xassert(out.on_gpu());
    xassert(sums.on_gpu());

    PfsqaSubbandCounts subbands;
    for (long level = 0; level <= constants::max_peak_finding_rank; level++)
        subbands.counts[level] = (level <= fs.pf_rank) ? fs.subband_counts.at(level) : 0;

    long D = beams_per_batch * ndm_wt;
    long nwarps = D * fs.N * ((nt_wt * nprofiles + 31) / 32);

    dim3 grid_dims = { uint((nwarps + pfsqa_warps_per_block - 1) / pfsqa_warps_per_block), 1, 1 };
    dim3 block_dims = { 32, pfsqa_warps_per_block, 1 };

    gpu_pf_square_averager_kernel <<< grid_dims, block_dims, 0, stream >>>
        (out.data, sums.data, subbands, D, int(Dpf / ndm_wt), int(fs.M), int(nt_wt), int(fs.N), int(nprofiles), int(nt_per_wt));

    CUDA_PEEK("GpuPfSquareAverager::launch");
}


void reference_pf_square_average(Array<float> &out, const Array<double> &sums, const FrequencySubbands &fs, long nt_per_wt)
{
    xassert_eq(out.ndim, 5);
    xassert_eq(sums.ndim, 4);

    const long B = out.shape[0];
    const long ndm_wt = out.shape[1];
    const long nt_wt = out.shape[2];
    const long P = out.shape[4];
    const long nrows = sums.shape[1];   // = Dpf * fs.M

    xassert_shape_eq(out, ({ B, ndm_wt, nt_wt, fs.N, P }));
    xassert_shape_eq(sums, ({ B, nrows, nt_wt, P }));
    xassert(out.on_host() && sums.on_host());
    xassert(nt_per_wt > 0);
    xassert_divisible(nrows, ndm_wt * fs.M);

    const long ndm_per_wt = nrows / (ndm_wt * fs.M);

    for (long b = 0; b < B; b++) {
        for (long tout = 0; tout < nt_wt; tout++) {
            for (long p = 0; p < P; p++) {
                Array<double> acc({ndm_wt, fs.N}, af_uhost | af_zero);
                Array<long> nsamples({ndm_wt, fs.N}, af_uhost | af_zero);

                for (long row = 0; row < nrows; row++) {
                    long d = (row / fs.M) / ndm_per_wt;
                    long n = fs.m_to_n.at(row % fs.M);
                    acc.at({d,n}) += sums.at({b,row,tout,p});
                    nsamples.at({d,n}) += nt_per_wt;
                }

                for (long d = 0; d < ndm_wt; d++)
                    for (long n = 0; n < fs.N; n++)
                        out.at({b,d,tout,n,p}) = acc.at({d,n}) / nsamples.at({d,n});
            }
        }
    }
}


// Static member function: runs one randomized test iteration.
void GpuPfSquareAverager::test_random()
{
    FrequencySubbands fs = FrequencySubbands::make_random();

    // None of these need to be powers of two, although some of them always are in practice.
    long nprofiles = rand_int(1, 20);
    auto v = ksgpu::random_integers_with_bounded_product(4, std::max(200000 / (fs.M * nprofiles), 20L));
    long beams_per_batch = v[0];
    long ndm_wt = v[1];
    long Dpf = ndm_wt * v[2];
    long nt_wt = v[3];
    long nt_per_wt = rand_int(1, 1000);

    cout << "\nGpuPfSquareAverager::test_random()\n"
         << "    subband_counts = " << ksgpu::tuple_str(fs.subband_counts) << "\n"
         << "    nprofiles = " << nprofiles << "\n"
         << "    beams_per_batch = " << beams_per_batch << "\n"
         << "    Dpf = " << Dpf << "\n"
         << "    ndm_wt = " << ndm_wt << "\n"
         << "    nt_wt = " << nt_wt << "\n"
         << "    nt_per_wt = " << nt_per_wt << endl;

    // Like the output of GpuPfSquare, the input is nonnegative.
    Array<double> sums({beams_per_batch, Dpf * fs.M, nt_wt, nprofiles}, af_rhost);
    for (long i = 0; i < sums.size; i++)
        sums.data[i] = ksgpu::rand_uniform(0.0, 2.0 * nt_per_wt);

    vector<long> out_shape = { beams_per_batch, ndm_wt, nt_wt, fs.N, nprofiles };
    Array<float> out_ref(out_shape, af_rhost | af_random);
    Array<float> out_gpu(out_shape, af_gpu | af_random);

    GpuPfSquareAverager kernel(fs, nprofiles, beams_per_batch, Dpf, ndm_wt, nt_wt, nt_per_wt);
    kernel.launch(out_gpu, sums.to_gpu(), nullptr);   // null stream
    reference_pf_square_average(out_ref, sums, fs, nt_per_wt);

    // The two sides add the same float64 numbers, in different orders, and round to float32 at the
    // end. So they can differ by one float32 rounding.
    double eps = Dtype::native<float>().epsilon();
    assert_arrays_equal(out_ref, out_gpu, "out_ref", "out_gpu", {"b","d","tout","n","p"}, 0.0, eps);
}


}  // namespace pirate

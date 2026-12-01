// Old-side driver for the 'rfi_mask_fill' spot test.
//
//    driver <input.npy> <filled.npy> <state.npy> var_weight=<float> w_clamp=<float> w_cutoff=<float>
//
// Runs the AVX2 kernel rf_kernels::online_mask_filler::mask_fill_in_place() on one
// (intensity, weights) pair stacked along a leading length-2 axis, starting from a zero state.
//
//    input:    (2, F, T)     float32    arr[0] = intensity, arr[1] = weights
//    filled:   (2, F, T)     float32    the filled intensity, and the weights it is to be
//                                       multiplied by
//    state:    (3, F, T/32)  float32    running variance, its denominator, and running weight,
//                                       after each block of 32 samples
//
// The kernel is called once per block of 32 samples, since the state can only be read between
// calls. T must be a multiple of 32.
//
// bonsai uses the other entry point, mask_fill_and_multiply(). The two are one template, and
// differ only in whether the output is (intensity, weights) or the product.
//
// LIBS: -lrf_kernels

#include <rf_kernels/online_mask_filler.hpp>

#include "../npy.hpp"

#include <cstdio>
#include <vector>
#include <exception>

int main(int argc, char **argv)
{
    try {
        npy::cmdline cl(argc, argv, 1, 2);
        npy::array<float> in = npy::read<float> (cl.inputs[0]);

        if ((in.shape.size() != 3) || (in.shape[0] != 2) || (in.shape[2] % 32 != 0)) {
            fprintf(stderr, "driver: expected a (2,F,T) input array, with T a multiple of 32\n");
            return 2;
        }

        const long F = long(in.shape[1]);
        const long T = long(in.shape[2]);
        const long nblocks = T / 32;

        rf_kernels::online_mask_filler f{int(F)};   // braces: not a declaration
        f.v1_chunk = 32;
        f.var_weight = cl.kv.get_double("var_weight", -1.0);
        f.w_clamp = cl.kv.get_double("w_clamp", -1.0);
        f.w_cutoff = cl.kv.get_double("w_cutoff", -1.0);

        // The constructor seeds the generator from std::random_device. Any fixed values
        // make the run reproducible; these are hex digits of pi.
        const uint64_t rng_state[8] = {
            0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL, 0x082efa98ec4e6c89ULL,
            0x452821e638d01377ULL, 0xbe5466cf34e90c6cULL, 0xc0ac29b7c97c50ddULL, 0x3f84d5b5b5470917ULL
        };
        for (int i = 0; i < 8; i++)
            f.rng_state[i] = rng_state[i];

        // The kernel works in place on both planes, so run it on a copy of the input.
        std::vector<float> out(in.data.begin(), in.data.end());
        std::vector<float> state(3 * F * nblocks);

        for (long b = 0; b < nblocks; b++) {
            f.mask_fill_in_place(32, &out[32*b], int(T), &out[F*T + 32*b], int(T));

            for (long i = 0; i < F; i++) {
                state[i*nblocks + b] = f.running_var[i];
                state[(F+i)*nblocks + b] = f.running_var_denom[i];
                state[(2*F+i)*nblocks + b] = f.running_weights[i];
            }
        }

        npy::write<float> (cl.outputs[0], { 2, size_t(F), size_t(T) }, &out[0]);
        npy::write<float> (cl.outputs[1], { 3, size_t(F), size_t(nblocks) }, &state[0]);
    }
    catch (std::exception &e) {
        fprintf(stderr, "driver: %s\n", e.what());
        return 1;
    }

    return 0;
}

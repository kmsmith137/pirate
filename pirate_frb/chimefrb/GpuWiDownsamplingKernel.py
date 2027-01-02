"""The python side of GpuWiDownsamplingKernel: a default for the CUDA stream, and None for an output that is not wanted.

The class is C++ (include/pirate/chimefrb/WiDownsamplingKernel.hpp), bound in src_pybind11/pirate_pybind11_chimefrb.cpp, where its
docstring is. It is a piece of the clippers, exposed to python because the unit tests rebuild a clipper out of such pieces, and compare.
Its numpy reference is in ReferenceWiDownsamplingKernel.py."""

import ksgpu

from ..pirate_pybind11 import GpuWiDownsamplingKernel


@ksgpu.inject_methods(GpuWiDownsamplingKernel)
class GpuWiDownsamplingKernelInjections:
    # No class docstring here: GpuWiDownsamplingKernel's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md); this injector adds a stream
    # argument for launch() and launch_masked().

    # Save references to C++ methods
    _cpp_launch = GpuWiDownsamplingKernel.launch
    _cpp_launch_masked = GpuWiDownsamplingKernel.launch_masked

    def launch(self, out_i, out_w, in_i, in_w, stream=None):
        """GPU kernel launch (async, does not sync stream).

        Parameters
        ----------
        out_i, out_w : cupy.ndarray
            Shape (B, F//Df, T//Dt), or (B, T//Dt, F//Df) if ``transpose``.
            Float32, fully contiguous, on GPU. Fully overwritten.
        in_i, in_w : cupy.ndarray
            Shape (B, F, T), float32, fully contiguous, on GPU. Read only, and
            must not alias the output arrays. ``in_w`` must be >= 0.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_launch(out_i, out_w, in_i, in_w, stream.ptr)

    def launch_masked(self, out_i, out_w, in_i, rfi_mask, stream=None):
        """:meth:`launch`, with a bit-packed RFI mask in place of the weights.

        Async, does not sync stream. Equal to :meth:`launch` with weight 1 at good samples and 0 at
        masked ones, bit for bit, except that the intensity at a masked sample can be anything,
        including NaN. Not implemented for ``transpose=True``.

        Parameters
        ----------
        out_i : cupy.ndarray
            Shape (B, F//Df, T//Dt), float32, fully contiguous, on GPU. Fully overwritten.
        out_w : cupy.ndarray or None
            Same shape and type as ``out_i``: the number of good samples in each cell. Pass
            None (or an empty array) if it is not wanted.
        in_i : cupy.ndarray
            Shape (B, F, T), float32, fully contiguous, on GPU. Read only.
        rfi_mask : cupy.ndarray
            Shape (B, nfreq_coarse, T//32), uint32, fully contiguous, on GPU, where ``nfreq_coarse``
            divides F (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask` has the format). Read
            only.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if out_w is None:
            # Must BE an array: the ksgpu type caster has no conversion for None.
            out_w = cp.empty((0, 0, 0), dtype=cp.float32)

        self._cpp_launch_masked(out_i, out_w, in_i, rfi_mask, stream.ptr)

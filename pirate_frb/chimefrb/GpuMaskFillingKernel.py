"""Python method injections for GpuMaskFillingKernel (a C++ class, see
src_lib/chimefrb/MaskFillingKernel.cu).

In a file of its own, rather than in cpp_transforms.py with the other kernels, because this
is a step AFTER the transforms -- it turns the (intensity, weights) pair that a chain leaves
behind into the one array that is dedispersed -- rather than part of the transform interface.
"""

import ksgpu

from ..pirate_pybind11 import GpuMaskFillingKernel


@ksgpu.inject_methods(GpuMaskFillingKernel)
class GpuMaskFillingKernelInjections:
    # No class docstring here: GpuMaskFillingKernel's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md).

    # Save reference to C++ method
    _cpp_launch = GpuMaskFillingKernel.launch

    def launch(self, out, state, intensity, weights, beam_id, t0, stream=None):
        """GPU kernel launch (async, does not sync stream).

        One launch is one beam. Launches that share a ``state`` array must run in time order,
        e.g. by using one stream. The arrays ``out``, ``intensity`` and ``weights`` have shape
        ``(nfreq, nt)``, float32, on GPU. Their time stride must be 1, but their frequency
        strides are free (``>= nt``), so each can be a column slice of a wider block.

        Parameters
        ----------
        out : cupy.ndarray
            Fully overwritten. Can be the same array as ``intensity``, but otherwise must not
            overlap an input.
        state : cupy.ndarray
            Shape ``(3, nfreq)``, float32, fully contiguous, on GPU, with rows V, D, W. Read
            and updated. See :meth:`make_state`.
        intensity : cupy.ndarray
            Read only.
        weights : cupy.ndarray
            Read only.
        beam_id : int
            CHIME beam id, ``0 <= beam_id < 2^32``. Selects random numbers only.
        t0 : int
            Absolute index of the first time sample, a multiple of 128. Selects random numbers
            only. In a chimefrb data file, it is ``fpga_begin / fpga_counts_per_sample``.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_launch(out, state, intensity, weights, beam_id, t0, stream.ptr)

    # INTERIM: launch_masked()
    _cpp_launch_masked = GpuMaskFillingKernel.launch_masked

    def launch_masked(self, out, state, intensity, rfi_mask, beam_id, t0, stream=None):
        """:meth:`launch`, with a bit-packed RFI mask in place of the weights (async, does not
        sync stream). The same as weight 1 for good samples and 0 for masked samples. The value of
        ``w_cutoff`` is not used.

        Parameters
        ----------
        out, state : cupy.ndarray
            As in :meth:`launch`.
        intensity : cupy.ndarray
            As in :meth:`launch`. Can be anything, including NaN, where masked.
        rfi_mask : cupy.ndarray
            Shape ``(nfreq_rfi, nt//32)``, uint32, on GPU
            (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). Read only. Here,
            ``nfreq_rfi`` is any divisor of ``nfreq``: each mask channel covers
            ``nfreq/nfreq_rfi`` consecutive channels. The time stride must be 1, but the
            frequency stride is free (``>= nt//32``), so this can be a window of a longer mask.
        beam_id, t0 : int
            As in :meth:`launch`.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_launch_masked(out, state, intensity, rfi_mask, beam_id, t0, stream.ptr)

    def make_state(self):
        """The ``state`` array at the start of a stream: a new cupy array of zeros, with shape
        ``(3, nfreq)``, float32. To restart after a gap, zero the array."""
        import cupy as cp
        return cp.zeros((3, self.nfreq), dtype=cp.float32)

    @classmethod
    def from_timescales(cls, nfreq, nt, dt_sample, variance_timescale, reweighting_timescale,
                        seed, w_cutoff=0.5):
        """Constructs a GpuMaskFillingKernel from the parameters in a bonsai config file. All
        times are in seconds.

        The production CHIME config has ``dt_sample=0.00098304``, ``variance_timescale=200``,
        ``reweighting_timescale=400``, and bonsai hardcodes ``w_cutoff=0.5``.

        Parameters
        ----------
        nfreq, nt : int
            As in the constructor.
        dt_sample : float
            Length of one time sample.
        variance_timescale : float
            The timescale on which the true variance is assumed to vary. The running variance is
            an average over a shorter time, ``variance_timescale^(2/3) * dt_sample^(1/3)``.
        reweighting_timescale : float
            The time that the running weight takes to change by 1.
        seed : int
            64 bits. Selects random numbers.
        w_cutoff : float, optional
            As in the constructor.
        """
        dt_block = 32 * dt_sample
        variance_estimation_timescale = variance_timescale**(2/3) * dt_sample**(1/3)
        var_weight = dt_block / variance_estimation_timescale
        w_clamp = dt_block / reweighting_timescale
        return cls(nfreq, nt, var_weight, w_clamp, w_cutoff, seed)

"""Python method injections for BonsaiMaskFillingKernel.

The class is C++ (see src_lib/chimefrb/BonsaiMaskFillingKernel.cu).

In a file of its own, rather than in cpp_transforms.py with the transforms, because it is a
kernel, not a transform: the transform is BonsaiMaskFiller (in cpp_transforms.py),
which runs this kernel in place on each beam's chunk, with the chain's
variance estimates as the kernel's state.
"""

import ksgpu

from ..pirate_pybind11 import BonsaiMaskFillingKernel


@ksgpu.inject_methods(BonsaiMaskFillingKernel)
class BonsaiMaskFillingKernelInjections:
    # No class docstring here: BonsaiMaskFillingKernel's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md).

    # Save reference to C++ method
    _cpp_launch = BonsaiMaskFillingKernel.launch

    def launch(self, out, state, intensity, rfi_mask, beam_id, t0, stream=None, V=None, W=None):
        """GPU kernel launch (async, does not sync stream).

        One launch is one beam. Launches that share a ``state`` array must run in time order,
        e.g. by using one stream. The arrays ``out``, ``intensity`` and ``rfi_mask`` are on the
        GPU. Their time stride must be 1, but their frequency strides are free (at least the
        row length), so each can be a column window of a wider array.

        Parameters
        ----------
        out : cupy.ndarray
            Shape ``(nfreq, nt)``, float32. Fully overwritten. Can be the same array as
            ``intensity``, but otherwise must not overlap an input.
        state : cupy.ndarray
            Shape ``(3, nfreq)``, float32, fully contiguous, on GPU, with rows V, D, W. Read
            and updated. See :meth:`make_state`.
        intensity : cupy.ndarray
            Shape ``(nfreq, nt)``, float32. Read only. Can be anything, including NaN, where
            masked.
        rfi_mask : cupy.ndarray
            Shape ``(nfreq_coarse, nt//32)``, uint32
            (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask` has the format). Read only. Each
            mask channel covers ``nfreq/nfreq_coarse`` consecutive channels of the intensity.
        beam_id : int
            CHIME beam id, ``0 <= beam_id < 2^32``. Selects random numbers only.
        t0 : int
            Absolute index of the first time sample, a multiple of 128. Selects random numbers
            only. In a chimefrb data file, it is ``fpga_begin / fpga_counts_per_sample``.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
        V, W : cupy.ndarray or None, optional
            Outputs (both, or neither): the history of the state's V and W. Shape ``(nfreq, nout)``,
            float32, fully contiguous, with ``nout >= nt//32``. Element ``[f,s]`` is the value after
            vbin ``s`` (32 samples), i.e. the one that this vbin's output was computed with. For ``s >=
            nt//32`` it is the final value.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        # Must BE arrays: the ksgpu type caster has no conversion for None.
        (V, W) = (cp.empty((0, 0), dtype=cp.float32) if (a is None) else a for a in (V, W))

        self._cpp_launch(out, state, intensity, rfi_mask, beam_id, t0, stream.ptr, V, W)

    def make_state(self):
        """The ``state`` array at the start of a stream: a new cupy array of zeros.

        It has shape ``(3, nfreq)``, float32. To restart after a gap, zero the array."""
        import cupy as cp
        return cp.zeros((3, self.nfreq), dtype=cp.float32)

    @classmethod
    def from_timescales(cls, nfreq, nfreq_coarse, nt, dt_sample, variance_timescale, reweighting_timescale, seed):
        """Constructs a BonsaiMaskFillingKernel from the parameters in a bonsai config file.

        All times are in seconds. The production CHIME config has ``dt_sample=0.00098304``,
        ``variance_timescale=200`` and ``reweighting_timescale=400``.

        Parameters
        ----------
        nfreq, nfreq_coarse, nt : int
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
        """
        dt_vbin = 32 * dt_sample
        variance_estimation_timescale = variance_timescale**(2/3) * dt_sample**(1/3)
        var_weight = dt_vbin / variance_estimation_timescale
        w_clamp = dt_vbin / reweighting_timescale
        return cls(nfreq, nfreq_coarse, nt, var_weight, w_clamp, seed)

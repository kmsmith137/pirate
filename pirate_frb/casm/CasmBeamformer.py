"""CasmBeamformer method injections (+ re-export of the pybind11 class)."""

# NOTE TO FUTURE PIRATE WORK: do NOT convert print() calls in this file to
# pirate's atomic_print() (see notes/cpp.md), even though that is the rule
# everywhere else in pirate_frb. This module is vendorized outside pirate
# (the casm_bf repo), which cannot import pirate_frb. Plain print() only.
# (The audit greps in notes/cpp.md skip the casm files.)

import ksgpu
from ..pirate_pybind11 import CasmBeamformer


@ksgpu.inject_methods(CasmBeamformer)
class CasmBeamformerInjections:
    # No class docstring here: CasmBeamformer's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md); this injector only adds a stream
    # argument to launch_beamformer().

    # Save reference to C++ method
    _cpp_launch_beamformer = CasmBeamformer.launch_beamformer

    def launch_beamformer(self, e_in, feed_weights, i_out, stream=None):
        """Launch beamformer kernel on specified CUDA stream.

        Parameters
        ----------
        e_in : cupy.ndarray
            Input electric field array, shape (T, F, 2, 256)
            where T = time samples, F = frequency channels,
            2 = polarizations, 256 = antennas
        feed_weights : cupy.ndarray
            Per-feed beamforming weights, shape (F, 2, 256, 2)
            where last axis is (real, imag)
        i_out : cupy.ndarray
            Output beamformed intensities, shape (Tout, F, B)
            where Tout = T / downsampling_factor, B = number of beams
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
            The arrays must be ready on this stream: the launch doesn't wait for other streams.

        Examples
        --------
        >>> import cupy as cp
        >>> # Use default stream
        >>> bf.launch_beamformer(e_in, feed_weights, i_out)
        >>>
        >>> # Use explicit stream
        >>> with cp.cuda.Stream() as s:
        ...     bf.launch_beamformer(e_in, feed_weights, i_out, stream=s)
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        # Get raw cudaStream_t pointer from cupy stream
        stream_ptr = stream.ptr

        # Call C++ method with stream pointer
        return self._cpp_launch_beamformer(e_in, feed_weights, i_out, stream_ptr)

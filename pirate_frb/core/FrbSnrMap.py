"""FrbSnrMap method injections (+ re-export of the pybind11 class)."""

import functools

import ksgpu
from ..pirate_pybind11 import FrbSnrMap


@ksgpu.inject_methods(FrbSnrMap)
class FrbSnrMapInjections:
    """The SNR map of one time chunk, for one batch of beams.

    For each dedispersion tree, it holds a coarse SNR array and an argmax token array.

    Obtained from GpuDedisperser.get_output() or OfflineDedisperser.dedisperse(), passed to a
    PythonGrouper's hook (``_process_batch(batch)``), or built from your own GPU arrays with
    :meth:`from_arrays`. To allocate new arrays, call :meth:`make_unallocated` and then
    :meth:`allocate`. Such an FrbSnrMap can also hold several batches, see :meth:`get_batch`.

    Example usage::

        def _process_batch(self, batch):       # in a PythonGrouper subclass
            # 'batch' has type FrbSnrMap
            # Loop over dedispersion trees.
            for itree, tree_coarse_snr in enumerate(batch.coarse_snr):
                # 'tree_coarse_snr' has shape (beams_per_batch, ndm_out, nt_out)

    Attributes (all read-only):

    - ``ichunk_zero_based`` (int) -- chunk index of this output, relative to the first dedisperser output.
    - ``ichunk_fpga_based`` (int) -- chunk index relative to FPGA seq 0 (= ichunk_zero_based + the producer's initial_chunk).
    - ``ibeam`` (int) -- beam index (NOT beam_id) of the first beam in this output.
    - ``coarse_snr`` (list) -- length-ntrees list of coarse SNR arrays.
    - ``argmax_token`` (list) -- length-ntrees list of argmax token arrays.
    """
    # This class docstring (above) is the FrbSnrMap docstring: the pybind11
    # binding deliberately sets none, and inject_methods copies this one onto the
    # class (option 2 in notes/docstrings.md).
    #
    # Implementation note (deliberately NOT in the docstring -- it's a low-level
    # detail): this injector wraps the C++ coarse_snr/argmax_token members (exposed
    # by the binding under the underscore names _coarse_snr/_argmax_token) in
    # cached_property accessors, so the vector<Array> -> list-of-arrays conversion
    # runs ONCE per object instead of on every attribute read. Repeated
    # access -- e.g. 'snrmap.coarse_snr[itree]' in a for-loop -- was previously
    # O(ntrees) full conversions per access (O(ntrees^2) over the loop); it is now
    # a cheap list index after the first access.
    #
    # WHY THIS CACHE IS SAFE -- and the invariant it depends on:
    #
    # GpuDedisperser.acquire_output() and the methods of FrbSnrMap (get_batch(),
    # from_arrays(), make_unallocated()) return a fresh FrbSnrMap BY VALUE, and the
    # PythonGrouper trampoline passes its hook a copy
    # (src_pybind11/pirate_pybind11_kernels.cpp), so pybind creates a NEW Python
    # object (with a fresh, empty __dict__) for every call. The cache
    # therefore lives and dies with a single batch and can never serve a later
    # batch's arrays. (Within one object, only allocate() changes the members, and
    # it clears the cache.)
    #
    # DANGER: this correctness rests ENTIRELY on the by-value return. If
    # acquire_output or get_batch ever returns a reference/pointer into a persistent FrbSnrMap
    # (e.g. GpuDedisperser::snrmap_ringbuf), pybind would hand back the SAME
    # Python object across batches, and this cache would then return stale views
    # into recycled GPU ring-buffer memory -- a silent wrong-answer bug. The C++
    # declaration (Dedisperser.hpp) and the trampoline carry a matching warning; do
    # not switch them to a reference without removing this cache.

    # Save original C++ method
    _cpp_allocate = FrbSnrMap.allocate

    def allocate(self, gpu_allocator):
        """Allocate the arrays of an FrbSnrMap from :meth:`make_unallocated`.

        Raises if the arrays are already allocated.

        Parameters
        ----------
        gpu_allocator : BumpAllocator
            Allocator for GPU memory.
        """
        self._cpp_allocate(gpu_allocator)

        # Clear the cache of the accessors below, in case they were read before this call.
        self.__dict__.pop('coarse_snr', None)
        self.__dict__.pop('argmax_token', None)

    @functools.cached_property
    def coarse_snr(self):
        """Length-ntrees list of coarse SNR arrays.

        For an FrbSnrMap from GpuDedisperser.get_output(), valid only inside the context
        manager; in a PythonGrouper's hook, only during the call."""
        return self._coarse_snr

    @functools.cached_property
    def argmax_token(self):
        """Length-ntrees list of argmax token arrays.

        For an FrbSnrMap from GpuDedisperser.get_output(), valid only inside the context
        manager; in a PythonGrouper's hook, only during the call."""
        return self._argmax_token

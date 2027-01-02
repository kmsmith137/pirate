"""GpuDedisperser method injections (+ re-export of the pybind11 class)."""

import ksgpu
from .pirate_pybind11 import GpuDedisperser


def _raw_stream(name, stream):
    """The C++ object in a ksgpu.CudaStreamWrapper.

    The dedisperser keeps a copy of this object, which keeps the stream alive. A plain cupy
    stream has no such object, so it is refused."""

    if not isinstance(stream, ksgpu.CudaStreamWrapper):
        raise TypeError(f'GpuDedisperser: {name} must be a ksgpu.CudaStreamWrapper (e.g. from a CudaStreamPool'
                        f' or CudaStreamWrapper.create()) or None, got {type(stream).__name__}')
    if stream.is_default:
        # In C++, this is an empty CudaStreamWrapper, which means "create a stream".
        raise ValueError(f"GpuDedisperser: {name} can't be the default stream")
    return stream._cpp_wrapper


@ksgpu.inject_methods(GpuDedisperser)
class GpuDedisperserInjections:
    """Dedisperses on the GPU. Each launch processes one batch of beams and one time chunk, and makes its SNR map.

    This is a low-level class. If you have one beam of AssembledFrames, use :class:`OfflineDedisperser`.

    :meth:`launch` looks like a kernel launch: the caller passes the arrays and the stream. The caller owns the
    input, the peak-finding weights and the outputs. The dedisperser owns its state from earlier chunks, and its
    ring buffers on the GPU and on the host.

    Example, with everything on one stream::

        from pirate_frb.fast_varmap import compute_detrender_free_weights

        dd = GpuDedisperser(plan, cuda_device_id=0)

        # The caller's arrays. With one stream, one copy of each is enough.
        x = gpu_allocator.allocate_array(dd.dtype, (dd.beams_per_batch, dd.nfreq, dd.nt_in))
        weights = compute_detrender_free_weights(plan, freq_variances)     # so coarse_snr comes out as an SNR
        weights = [cp.asarray(w) for w in weights]
        snrmap = FrbSnrMap.make_unallocated(plan, dd.beams_per_batch)
        snrmap.allocate(gpu_allocator)

        # After the arrays above, since it waits until the GPU has zeroed or copied them too.
        dd.allocate(gpu_allocator, host_allocator)

        nlaunches = nchunks * dd.nbatches
        snr_max = cp.zeros(nlaunches)
        stream = cp.cuda.Stream()

        with stream:
            for n in range(nlaunches):
                (ichunk, ibatch) = divmod(n, dd.nbatches)
                x[...] = data[n]                             # or any other GPU work on the current stream
                dd.launch(x, weights, snrmap.coarse_snr, snrmap.argmax_token, None, ichunk, ibatch)
                snr_max[n] = snrmap.coarse_snr[0].max()      # the next launch overwrites snrmap
            print(snr_max.get())                             # waits for the GPU

    **Rules.** S is ``plan.num_active_batches``, and ``n = ichunk * nbatches + ibatch`` counts the launches.

    - The launches are in order, n = 0, 1, 2, ...
    - Launch n is on the same stream as launch n-S. So use one stream for everything, or S streams in rotation.
      If the stream is wrong, :meth:`launch` raises an exception.
    - The input and the weights must be ready on the stream before the launch. The outputs are ready on the stream
      after it.
    - The dedisperser synchronizes all accesses to its own memory. The caller synchronizes all accesses to the
      arrays that it passes.

    On one stream, the last rule needs no code. Nor is one stream slow, since the large copies between the GPU and
    the host have streams of their own. The next two sections are only for callers with more streams.

    **How many copies of each array?** With S streams, one batch can start before the previous one has finished. So
    everything that changes from batch to batch needs S copies, or a multiple of S. (Also the weights, if they
    change.) Then a copy is always reused on the same stream, and no synchronization is needed::

        for n in range(nlaunches):
            i = n % S
            with streams[i]:
                fill(x[i])
                dd.launch(x[i], weights, snrmaps[i].coarse_snr, snrmaps[i].argmax_token, None, *divmod(n, dd.nbatches))
                use(snrmaps[i])

    With e.g. 3 SNR maps and 2 streams, a launch can overwrite an SNR map that is still being read on the other
    stream.

    **Work on another stream.** If ``use()`` runs on a stream ``other``, this takes two waits. The second one is
    easy to forget::

            if done[i] is not None:
                streams[i].wait_event(done[i])       # wait 2: before overwriting snrmaps[i], for its last reader
            with streams[i]:
                fill(x[i])
                dd.launch(...)
            other.wait_event(streams[i].record())    # wait 1: before reading, for the launch
            with other:
                use(snrmaps[i])
            done[i] = other.record()

    It's the same if ``fill()`` runs on another stream.

    **Freeing arrays.** :meth:`launch` returns before the GPU has used the arrays, and doesn't keep them alive. So
    before you drop an array, wait for the GPU (``stream.synchronize()``), also if there was an exception. Only a
    cupy array that was created on the launch stream can be dropped right after the launch, since cupy reuses its
    memory only on that stream.

    **Speed.** Two things keep the GPU from overlapping its copies and kernels. The first one made our test loops
    30% to 60% slower.

    - Launches on cupy's default stream, which is the current stream unless you choose another one, as in the
      example. All other streams wait for it, and it waits for them.
    - Waiting for the GPU after every launch, e.g. with ``float()`` or ``.get()``. It's better to leave the results
      on the GPU, and to read them later.

    **Streams for the dedisperser's own copies.** The constructor's optional arguments ``g2h_stream``,
    ``dd_h2g_stream`` and ``et_h2g_stream`` (type ``ksgpu.CudaStreamWrapper``) are for its copies between the GPU and
    the host. By default, it creates these streams. If other code also copies data on the same GPU, it's best to
    share the streams of a :class:`~pirate_frb.core.CudaStreamPool`, whose docstring shows how.

    Attributes (read-only):

    - ``plan`` (DedispersionPlan), ``config`` (DedispersionConfig) -- what the dedisperser was made from.
    - ``dtype``, ``nfreq``, ``nt_in``, ``beams_per_batch``, ``ntrees``, ``trees`` -- as in the plan.
    - ``total_beams`` (int) -- number of beams, the plan's ``beams_per_gpu``.
    - ``nbatches`` (int) -- number of launches per time chunk, ``total_beams / beams_per_batch``.
    - ``nstreams`` (int) -- the number S above, the plan's ``num_active_batches``.
    """
    # This class docstring (above) is the GpuDedisperser docstring: the pybind11
    # binding deliberately sets none, and inject_methods copies this one onto the
    # class (option 2 in notes/docstrings.md).

    # Save original C++ constructor
    _cpp_init = GpuDedisperser.__init__

    def __init__(self, plan, cuda_device_id, g2h_stream=None, dd_h2g_stream=None, et_h2g_stream=None, shared_host_allocator=False,
                 unweighted_dd_variance=False):
        """Create a GpuDedisperser. To allocate its memory, call :meth:`allocate`.

        Parameters
        ----------
        plan : DedispersionPlan
            A complete plan, i.e. not made with ``mega_ringbuf=False`` or ``gpu_kernels=False``.
        cuda_device_id : int
            CUDA device. The streams must be on this device, and it must be the current device whenever you pass GPU
            arrays to a method (e.g. :meth:`launch`).
        g2h_stream : ksgpu.CudaStreamWrapper or None, optional
            For all copies from the GPU to the host. If None, the dedisperser creates a stream. (The same for the
            other two.)
        dd_h2g_stream : ksgpu.CudaStreamWrapper or None, optional
            For the large copies from the host to the GPU. They wait for kernels, and so does everything that is
            queued behind them. So nobody else should use this stream.
        et_h2g_stream : ksgpu.CudaStreamWrapper or None, optional
            For the early triggers' copies from the host to the GPU. Can be shared, e.g. with the caller's uploads.
        shared_host_allocator : bool, optional
            Must be True if other threads may use the ``host_allocator`` of :meth:`allocate` at the same time. (Then its check of
            the memory that it has allocated is weaker.)
        unweighted_dd_variance : bool, optional
            If True, :meth:`launch` computes an extra output, the variance of the peak finder's trials. This is slow, and
            needs up to a few GB of GPU memory per beam in a batch, times ``nstreams``. Only for float32 plans in which
            each peak-finding weight covers a multiple of 32 time samples of its tree. (So all ``wt_time_downsampling`` in
            the dedispersion config must be at least 32.) Otherwise, the constructor raises an exception.
        """
        streams = dict(g2h_stream=g2h_stream, dd_h2g_stream=dd_h2g_stream, et_h2g_stream=et_h2g_stream)
        streams = {name: _raw_stream(name, s) for (name, s) in streams.items() if (s is not None)}
        self._cpp_init(plan, cuda_device_id, shared_host_allocator=shared_host_allocator, unweighted_dd_variance=unweighted_dd_variance,
                       **streams)

    def launch(self, input, weights, coarse_snr, argmax_token, unweighted_dd_variance, ichunk, ibatch, stream=None):
        """Dedisperse one batch of beams, for one time chunk. Asynchronous on ``stream``.

        Call :meth:`allocate` first. The class docstring has the rules for the order of the launches, for the
        streams, and for accesses to the arrays. Can block the calling thread, but only until the GPU has made
        progress with earlier batches.

        After an exception, the dedisperser is stopped, and can't be used any more.

        Parameters
        ----------
        input : cupy.ndarray
            Shape ``(beams_per_batch, nfreq, nt_in)``, dtype ``dtype``. Frequency channel 0 is the lowest frequency,
            or the highest if the plan was made with ``input_freq_descending=True``. The frequency axis can have a
            stride (even, for float16), so the first ``nt_in`` samples of a longer array are fine.
        weights : list of cupy.ndarray
            Peak-finding weights, one array per tree, shape ``trees[i].wt_shape(beams_per_batch)``, dtype float32 (also if
            ``dtype`` is float16). For example, see ``pirate_frb.fast_varmap.compute_detrender_free_weights()``. If you copy
            weights from the host on another stream, then wait for the copy before the launch.
        coarse_snr : list of cupy.ndarray
            Output, one array per tree, shape ``(beams_per_batch, ndm_out, nt_out)``, dtype ``dtype``.
            Overwritten. See :class:`~pirate_frb.core.FrbSnrMap`, which can allocate the outputs.
        argmax_token : list of cupy.ndarray
            Output, one array per tree, the same shapes, dtype uint32. Overwritten.
        unweighted_dd_variance : list of cupy.ndarray, or None
            Output, or None if the constructor argument ``unweighted_dd_variance`` was False. One array per tree, the same shapes and
            dtype as ``weights``. Overwritten. There is one element for each peak-finding weight: the mean of x^2 over all
            trials that are multiplied by this weight, where x is the trial's value before the weight is applied.
        ichunk : int
            Time chunk, 0 in the first launch.
        ibatch : int
            Batch of beams, ``0 <= ibatch < nbatches``.
        stream : cupy.cuda.Stream or None, optional
            If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        unweighted_dd_variance = [] if (unweighted_dd_variance is None) else unweighted_dd_variance
        self._launch(input, weights, coarse_snr, argmax_token, unweighted_dd_variance, ichunk, ibatch, stream.ptr)

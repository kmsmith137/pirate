"""The python side of the pybind11-bound classes in pirate_frb.chimefrb, in one file.

The classes themselves are C++ (include/pirate/chimefrb/*.hpp), bound with pybind11 in
src_pybind11/pirate_pybind11_chimefrb.cpp. This module adds the python-side methods each one
needs, with ksgpu.inject_methods, and re-exports them. Nine kinds of injection appear below,
one section each: the python side shared by EVERY transform (GpuTransform), a stream=None
default for PipelineContext.poison_for_test(), the same for the two compute kernels' launch()
and launch_masked(), the yaml / legacy-json
methods of the five ported RFI transforms, the yaml methods of GpuNestedBoxClipper, the
constructor checks and yaml methods of GpuJointDetrender and WeightedJointDetrender (these three are
not ports, and have no legacy json form), and the constructor and yaml methods of the two mask fillers,
BonsaiMaskFiller and MaskFillingJointDetrender, and of CautiousVarianceEstimator, CautiousDetrender and
AspirationalVarianceEstimator. Some yaml factories take values from the chain reader: dt_sample (these
five and GpuNestedBoxClipper), the seed (the mask fillers and CautiousDetrender) and the dedispersion
config (CautiousDetrender and AspirationalVarianceEstimator).

The injections are small and all follow one pattern, so they live together here rather than
one per class. The numpy reference for each class -- which is the interesting code, and much
longer -- stays in its own Reference<ClassName>.py.

pirate_frb/chimefrb/__init__.py imports this module before anything else in the subpackage, so
the injections are in place whichever submodule a caller imports first (importing any submodule
runs __init__.py first). Import these classes from pirate_frb.chimefrb, or from here -- never
from pirate_frb.pirate_pybind11, which hands back the same class objects but does not guarantee
that the injections have run.

Not every bound class in the subpackage is here. AssembledChunk and GpuClipperBase have no
injections at all, and __init__.py imports them straight from pirate_frb.pirate_pybind11;
AssembledChunkReader, ChimeDequantizationKernel and BonsaiMaskFillingKernel have files of their
own, since they are not transforms: the reader and the decode kernel are the steps before a
chain, and the mask-filling kernel is what the transform BonsaiMaskFiller (here) runs.
"""

import ksgpu

from ..pirate_pybind11 import (AspirationalVarianceEstimator, BonsaiMaskFiller, CautiousDetrender, CautiousVarianceEstimator, GpuBadChannelMask, GpuIntensityClipper,
                               GpuJointDetrender, GpuNestedBoxClipper, GpuPolynomialDetrender, GpuSplineDetrender, GpuStdDevClipper,
                               GpuTransform, GpuWiDownsamplingKernel, GpuWrmsKernel, MaskFillingJointDetrender,
                               PipelineArray, PipelineContext, WeightedJointDetrender)

# Note the two different 'utils': '..utils' is pirate_frb/utils.py (the package-level one),
# and '.utils' is pirate_frb/chimefrb/utils.py (this subpackage's).
from ..utils import atomic_print
from .utils import CHIME_FREQ_RANGE, _checked_seed, axis_from_json, check_json_keys


# -------------------------------------------------------------------------------------------------
#
# GpuTransform: the base class of every chimefrb transform, C++ or python. Everything it
# gains here is inherited by every class further down.


@ksgpu.inject_methods(GpuTransform)
class GpuTransformInjections:
    """Base class of every chimefrb transform, which is anything that a pipeline can run.

    The pipelines are :class:`Pipeline` and :class:`RfiMaskPipeline`.

    A transform processes one (nbeams, nfreq, nt_padded) block of intensity and its RFI mask,
    in place, on the GPU, through :meth:`launch`, which checks its arguments and then runs the
    transform's computation. Which of the two arrays a transform modifies is stated in its
    class docstring.

    The time axis of a block has two parts: ``nt_unpadded`` samples, the block proper, then
    ``nt_postpadding`` samples of the data that follow it, which the chain sees as context, so
    ``nt_padded = nt_unpadded + nt_postpadding``. A driver that runs a chain on a stream of
    blocks keeps the chain's output on the unpadded part only. Most transforms treat all
    ``nt_padded`` samples alike. With ``nt_postpadding = 0`` the two lengths are the same.

    All other arrays belong to a :class:`PipelineContext`, ``ctx``: workspace (scratch), state that is
    kept from one block to the next (pstate), and named arrays that one transform passes to later ones
    (globals). A transform declares the arrays that it needs in :meth:`declare_arrays`, with the methods
    :meth:`add_scratch`, :meth:`add_pstate`, :meth:`create_global` and :meth:`attach_global`. So a
    transform belongs to the one context that is constructed from its chain.

    The context also says which block it is: ``ctx.beam_ids``, and ``ctx.t0``, the absolute index
    (counted from FPGA count 0) of the time sample ``intensity[..., 0]``, the first of the unpadded
    part. (Postpadding sample j is then ``t0 + nt_unpadded + j``, the index the next block gives it.)
    Either may be unknown; a transform that needs them raises an exception then.

    The RFI mask has one bit per (beam, mask channel, time sample), and a set bit means good
    data (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). It has ``nfreq_rfi``
    channels, a divisor of ``nfreq``, and each mask channel covers ``nfreq/nfreq_rfi``
    consecutive channels of the intensity. The intensity at a masked sample can be anything,
    NaN included.

    The class is C++ (``include/pirate/chimefrb/Transform.hpp``), and its direct subclasses
    are the five ported RFI transforms (GpuBadChannelMask, GpuIntensityClipper,
    GpuStdDevClipper, GpuPolynomialDetrender, GpuSplineDetrender), :class:`GpuNestedBoxClipper`,
    :class:`GpuJointDetrender`, :class:`BonsaiMaskFiller`, :class:`MaskFillingJointDetrender`,
    :class:`CautiousVarianceEstimator`, :class:`CautiousDetrender`, :class:`AspirationalVarianceEstimator`,
    :class:`WeightedJointDetrender`, and :class:`GpuPythonTransform`. To write a transform in python, subclass GpuPythonTransform, not this class; its docstring is the how-to.

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding`` -- the geometry,
      from the constructor: ``nfreq`` is a multiple of ``nfreq_rfi``, ``nt_unpadded`` a positive
      multiple of 32, and ``nt_postpadding`` a multiple of 32 (0 allowed).
    - ``nt_padded`` -- ``nt_unpadded + nt_postpadding``, the arrays' time length.
    - ``cuda_device_id`` -- the CUDA device that was current at construction. The transform's
      GPU memory is there, so ``launch()`` must run with that device current (the current
      device is per thread, and a new thread starts on device 0).

    Three python-side declarations, with defaults here that a transform overrides if it needs to:

    - ``yaml_context_keys`` (tuple of str, a class attribute) -- the values that the chain
      reader passes to the class's ``from_yaml_dict()`` as keyword arguments, beyond the yaml
      dict and the geometry: a subset of ``('dt_sample', 'seed', 'dedispersion_config')`` (the "reader
      context", ``chimefrb.utils``). ``()`` by default; :class:`BonsaiMaskFiller` and
      :class:`MaskFillingJointDetrender` take the first two, :class:`GpuNestedBoxClipper` and
      :class:`CautiousVarianceEstimator` ``dt_sample``, :class:`AspirationalVarianceEstimator` ``dt_sample``
      and ``dedispersion_config``, and :class:`CautiousDetrender` all three. :class:`ChimeDedisperser` and the
      transforms that compute its weights (:class:`BonsaiSnrmapWeights`, :class:`CautiousSnrmapWeights`,
      :class:`AspirationalSnrmapWeights`) take ``dedispersion_config``.
    - ``seed`` (int or None) -- the seed of the transform's random numbers, None for a
      transform that draws none (the default). A container's is the common value of its
      elements'. A pipeline file stores it once, as the root key ``seed``.
    - ``prelude_timescale`` (float, seconds) -- how long a driver that starts the chain from a
      cold state (all pstate arrays zero) should run it before using its output.
      0.0 by default; a container's is the largest of its elements'. Only an offline driver
      uses it: a real-time driver ignores it.

    """

    # Save reference to C++ method
    _cpp_launch = GpuTransform.launch

    # The defaults of the three declarations in the class docstring.
    yaml_context_keys = ()
    seed = None
    prelude_timescale = 0.0

    def launch(self, intensity, rfi_mask, ctx, stream=None):
        """Run the transform on one block (async; does not sync the stream).

        Checks the arguments, then runs the transform's ``launch_checked()`` on ``stream``. Which
        of the two arrays a transform modifies is stated in its class docstring.

        Parameters
        ----------
        intensity : cupy.ndarray
            Shape (nbeams, nfreq, nt_padded), float32, C-contiguous. Can be anything, including
            NaN, where masked.
        rfi_mask : cupy.ndarray
            Shape (nbeams, nfreq_rfi, nt_padded//32), uint32, C-contiguous
            (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format).
        ctx : PipelineContext
            The context that was constructed from this transform, or from the chain that contains it,
            and allocated. Its ``beam_ids``, ``t0``, ``is_prelude`` and ``iblock`` describe the block, and
            are set by the caller.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.

        Raises
        ------
        RuntimeError
            If the current CUDA device is not ``cuda_device_id``; if an array has the wrong shape, is
            not C-contiguous, is not on the GPU, or overlaps the other one; if ``ctx`` is not
            allocated, or if its ``beam_ids``, ``t0`` or ``iblock`` are invalid; or if this transform's arrays were
            declared in another context.
        TypeError
            If an argument is not a cupy array, or has the wrong dtype.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        self._cpp_launch(intensity, rfi_mask, ctx, stream.ptr)

    @classmethod
    def check_yaml_keys(cls, d, keys):
        """Check the class name and the keys of a yaml dict, as every ``from_yaml_dict`` does first.

        The check: ``d`` is a dict whose ``class_name`` is this class's name, and whose other keys
        are exactly ``keys`` -- a missing key and an unexpected key are both errors, with a message
        naming them."""
        name = cls.__name__

        if not isinstance(d, dict):
            raise ValueError(f"{name}.from_yaml_dict: expected a dict, got {type(d).__name__}")
        if d.get('class_name') != name:
            raise ValueError(f"{name}.from_yaml_dict: expected class_name {name!r},"
                             f" got {d.get('class_name')!r}")

        got = set(d) - {'class_name'}
        want = set(keys)
        if got != want:
            parts = []
            if want - got:
                parts.append(f"missing key(s) {sorted(want - got)}")
            if got - want:
                parts.append(f"unexpected key(s) {sorted(got - want)}")
            # The root keys of a pipeline file, met where they do not belong: say where they do.
            if (got - want) & {'nt_unpadded', 'nt_postpadding', 'seed'}:
                parts.append("('nt_unpadded', 'nt_postpadding' and 'seed' belong at the root of a pipeline"
                             " file, see ChimePipelineConfig)")
            raise ValueError(f"{name}.from_yaml_dict: " + ", ".join(parts))

    def __repr__(self):
        return (f'{type(self).__name__}(nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_rfi={self.nfreq_rfi},'
                f' nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding})')


# -------------------------------------------------------------------------------------------------
#
# PipelineContext: owns the arrays that a chain of transforms declares. (PipelineArray has no injections.)


@ksgpu.inject_methods(PipelineContext)
class PipelineContextInjections:
    # No class docstring here: PipelineContext's docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md).

    # Save reference to C++ method
    _cpp_poison_for_test = PipelineContext.poison_for_test

    def poison_for_test(self, stream=None):
        """For tests: fills scratch and globals with bytes 0xff, i.e. NaN for floating-point arrays.

        This is to detect a transform that reads what it hasn't written. The pstate arrays are not touched.
        Asynchronous on ``stream`` (default: the current cupy stream)."""
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        self._cpp_poison_for_test(stream.ptr)


# -------------------------------------------------------------------------------------------------
#
# The two compute kernels. Unlike everything else in this file these are NOT transforms:
# they do not subclass GpuTransform and a Pipeline cannot run them. They are the pieces the
# clippers are built from, exposed to python because the unit tests rebuild a clipper out of
# them and compare. Each injection gives launch() and launch_masked() a stream=None default
# meaning "the current cupy stream", since the C++ signature takes a raw stream pointer, and
# lets the caller pass None for an array that it does not need (out_w, scratch).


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
            Shape (B, nfreq_rfi, T//32), uint32, fully contiguous, on GPU, where ``nfreq_rfi``
            divides F (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). Read
            only.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if out_w is None:
            # Must BE an array: the ksgpu type caster has no conversion for None.
            out_w = cp.empty((0, 0, 0), dtype=cp.float32)

        self._cpp_launch_masked(out_i, out_w, in_i, rfi_mask, stream.ptr)


@ksgpu.inject_methods(GpuWrmsKernel)
class GpuWrmsKernelInjections:
    # No class docstring here: GpuWrmsKernel's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md); this injector adds a stream argument for
    # launch() and launch_masked(), and lets the caller omit the scratch array.

    # Save references to C++ methods
    _cpp_launch = GpuWrmsKernel.launch
    _cpp_launch_masked = GpuWrmsKernel.launch_masked

    def launch(self, mean, var, in_i, in_w, scratch=None, stream=None):
        """GPU kernel launch (async, does not sync stream).

        Parameters
        ----------
        mean, var : cupy.ndarray
            Shape (R,), float32, contiguous, on GPU. Fully overwritten.
        in_i, in_w : cupy.ndarray
            Shape (R, L), float32, fully contiguous, on GPU. Read only, and must not
            alias the outputs. ``in_w`` must be >= 0.
        scratch : cupy.ndarray or None, optional
            Shape ``(self.scratch_nelts(R),)``, float32, on GPU. If None, one is
            allocated here -- convenient for tests, wasteful in a loop, since the
            whole point of the argument is to reuse one allocation across chunks.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if scratch is None:
            scratch = cp.empty(self.scratch_nelts(in_i.shape[0]), dtype=cp.float32)

        self._cpp_launch(mean, var, in_i, in_w, scratch, stream.ptr)

    def launch_masked(self, mean, var, in_i, rfi_mask, scratch=None, stream=None):
        """:meth:`launch`, with a bit-packed RFI mask in place of the weights.

        Async, does not sync stream. Equal to :meth:`launch` with weight 1 at good samples and 0 at
        masked ones, bit for bit, except that the intensity at a masked sample can be anything,
        including NaN. L must be a multiple of 32.

        Parameters
        ----------
        mean, var : cupy.ndarray
            Shape (R,), float32, contiguous, on GPU. Fully overwritten.
        in_i : cupy.ndarray
            Shape (R, L), float32, fully contiguous, on GPU. Read only.
        rfi_mask : cupy.ndarray
            Shape (R, L//32), uint32, fully contiguous, on GPU
            (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). Read only.
        scratch : cupy.ndarray or None, optional
            As in :meth:`launch`.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if scratch is None:
            scratch = cp.empty(self.scratch_nelts(in_i.shape[0]), dtype=cp.float32)

        self._cpp_launch_masked(mean, var, in_i, rfi_mask, scratch, stream.ptr)


# -------------------------------------------------------------------------------------------------
#
# The five ported RFI transforms. launch() is inherited from GpuTransform; what each injection
# adds is the yaml pair every transform has (to_yaml_dict / from_yaml_dict) plus, since all
# five have a legacy rf_pipelines form, from_json_dict(). utils.py states the interface those
# methods follow. GpuBadChannelMask also wraps its constructor, to normalize the MHz ranges.


def _refuse_clipper_nt_chunk(cls, d):
    """Raise ValueError if a clipper's yaml dict has the key 'nt_chunk'.

    A clipper's yaml form has no 'nt_chunk': its chunk is the whole block it is given. A
    file that carries the key gets a message saying what to do, where check_yaml_keys() would
    only say "unexpected key"."""
    if isinstance(d, dict) and ('nt_chunk' in d):
        raise ValueError(f"{cls.__name__}.from_yaml_dict: got the key 'nt_chunk', which a clipper does"
                         f" not take: its statistics cover the whole block it is given (nt_padded"
                         f" samples), and the block length is the file's root key 'nt_unpadded'. Delete"
                         f" the key from every clipper, and put 'nt_unpadded: <the clippers' nt_chunk>'"
                         f" at the root of the file if it is not there")


def _clipper_nt_chunk_from_json(cls, d, nt_unpadded):
    """Check that the legacy json 'nt_chunk' of a clipper is the block.

    It must be 0 (the whole block) or the block length, nt_unpadded: a clipper's statistics
    cover one block (with its postpadding, if any)."""
    if d['nt_chunk'] not in (0, nt_unpadded):
        raise ValueError(f"{cls.__name__}.from_json_dict: the legacy clipper has nt_chunk={d['nt_chunk']},"
                         f" but the chain is being built at nt_unpadded={nt_unpadded}; a clipper's"
                         f" chunk is the block (nt_chunk 0, or equal to nt_unpadded)")


def _check_clipper_geometry(cls, method, nfreq, nfreq_rfi):
    """Check that a clipper's factory was given nfreq == nfreq_rfi.

    A clipper's mask has one channel per channel of the intensity, so its constructor takes
    no nfreq_rfi. The yaml and json factories take one, like every other transform's, and
    refuse a geometry that the clipper cannot run at."""
    if nfreq != nfreq_rfi:
        raise ValueError(f'{cls.__name__}.{method}: a clipper needs an RFI mask with one channel per'
                         f' channel of the intensity, got nfreq={nfreq} and nfreq_rfi={nfreq_rfi}. Put it'
                         f' inside an RfiMaskPipeline, which runs its transforms at nfreq_rfi channels')


# The yaml keys of GpuBadChannelMask, which are also its constructor's argument names after
# the geometry.
BADCHANNEL_MASK_YAML_KEYS = ('mask_ranges', 'freq_range')


def _as_range_list(mask_ranges):
    """A list of (float, float) pairs, from any sequence of pairs.

    A numpy (n, 2) array is fine too. Anything else gets a clear error."""
    ranges = []
    for r in mask_ranges:
        r = tuple(r)
        if len(r) != 2:
            raise ValueError(f'GpuBadChannelMask: expected each mask range to be a (lo, hi) pair, got {r!r}')
        ranges.append((float(r[0]), float(r[1])))
    return ranges


@ksgpu.inject_methods(GpuBadChannelMask)
class GpuBadChannelMaskInjections:
    # No class docstring here: GpuBadChannelMask's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this
    # injector normalizes the constructor's range arguments, and adds the yaml and
    # legacy-json methods (utils.py).

    # Save references to C++ methods
    _cpp_init = GpuBadChannelMask.__init__

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, mask_ranges, freq_range,
                 warps_per_block=4):
        """Create a GpuBadChannelMask.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry launch() will be given (see :class:`GpuTransform`). The channels that
            are masked are those of the RFI mask, over all ``nt_padded`` samples.
        mask_ranges : sequence of (lo, hi) pairs
            Frequency ranges to mask, in MHz, each with lo < hi, in any order. A numpy array
            of shape (n, 2) is fine.
        freq_range : (lo, hi)
            The band in MHz, channel 0 at the top; (400, 800) for CHIME.
        warps_per_block : int, optional
            Performance knob, 4, 8, 16 or 32, which must not change the result. See
            :meth:`time_selected`.
        """
        band = _as_range_list([freq_range])[0]
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding),
                       _as_range_list(mask_ranges), band, int(warps_per_block))

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``freq_range`` and ``mask_ranges``, in MHz as given to the
        constructor."""
        return {'class_name': 'GpuBadChannelMask',
                'freq_range': [float(self.freq_range[0]), float(self.freq_range[1])],
                'mask_ranges': [[float(lo), float(hi)] for (lo, hi) in self.mask_ranges]}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry."""
        cls.check_yaml_keys(d, BADCHANNEL_MASK_YAML_KEYS)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['mask_ranges'], d['freq_range'])

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From the legacy rf_pipelines json element (``class_name: badchannel_mask``).

        The legacy json carries the MHz ranges but NOT the band, which rf_pipelines read
        from the stream at bind time; the CHIME band (400, 800) is assumed, and a line saying
        so is printed to stderr. A nonempty ``mask_path`` (a file of extra ranges) is not
        supported.
        """
        check_json_keys(d, 'badchannel_mask', ['mask_ranges', 'mask_path'])
        if d['mask_path']:
            raise NotImplementedError(f"GpuBadChannelMask.from_json_dict: mask_path={d['mask_path']!r}"
                                      f" (a file of extra ranges) is not supported; only 'mask_ranges' is")
        atomic_print(f'GpuBadChannelMask.from_json_dict: assuming freq_range = {CHIME_FREQ_RANGE} MHz'
                     f' (the legacy json does not record the band; rf_pipelines took it from the stream)',
                     fd=2)   # stderr, so that a converter writing yaml to stdout stays clean
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['mask_ranges'], CHIME_FREQ_RANGE)


# The yaml keys of GpuIntensityClipper, which are also its constructor's argument names after
# the geometry.
INTENSITY_CLIPPER_YAML_KEYS = ('axis', 'sigma', 'niter', 'iter_sigma', 'Df', 'Dt', 'two_pass')


@ksgpu.inject_methods(GpuIntensityClipper)
class GpuIntensityClipperInjections:
    # No class docstring here: GpuIntensityClipper's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform;
    # this injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the semantic parameters.

        The parameters are ``axis`` as 'freq'/'time'/'none', ``sigma``, ``niter``,
        ``iter_sigma``, ``Df``, ``Dt`` and ``two_pass``."""
        return {'class_name': 'GpuIntensityClipper',
                'axis': self.axis, 'sigma': float(self.sigma),
                'niter': int(self.niter), 'iter_sigma': float(self.iter_sigma),
                'Df': int(self.Df), 'Dt': int(self.Dt), 'two_pass': bool(self.two_pass)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        Raises unless ``nfreq == nfreq_rfi``, and on an ``nt_chunk`` key, with a message."""
        _refuse_clipper_nt_chunk(cls, d)
        cls.check_yaml_keys(d, INTENSITY_CLIPPER_YAML_KEYS)
        _check_clipper_geometry(cls, 'from_yaml_dict', nfreq, nfreq_rfi)
        return cls(nbeams, nfreq, nt_unpadded, nt_postpadding, d['axis'], d['sigma'],
                   d['Df'], d['Dt'], d['niter'], d['iter_sigma'], d['two_pass'])

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From the legacy rf_pipelines json element (``class_name: intensity_clipper``).

        Applies the legacy convention that ``iter_sigma == 0`` means ``sigma``. The element's
        ``nt_chunk`` must be 0 (the whole block) or ``nt_unpadded``, and is then dropped: the
        clipper's chunk is the block. Raises unless ``nfreq == nfreq_rfi``."""
        check_json_keys(d, 'intensity_clipper',
                        ['axis', 'sigma', 'niter', 'iter_sigma', 'Df', 'Dt', 'two_pass', 'nt_chunk'])
        _check_clipper_geometry(cls, 'from_json_dict', nfreq, nfreq_rfi)
        _clipper_nt_chunk_from_json(cls, d, nt_unpadded)
        iter_sigma = d['iter_sigma'] if d['iter_sigma'] else d['sigma']
        return cls(nbeams, nfreq, nt_unpadded, nt_postpadding, axis_from_json(d['axis']), d['sigma'],
                   d['Df'], d['Dt'], d['niter'], iter_sigma, d['two_pass'])


# The yaml keys of GpuStdDevClipper, which are also its constructor's argument names after
# the geometry.
STD_DEV_CLIPPER_YAML_KEYS = ('axis', 'sigma', 'Df', 'Dt', 'two_pass')


@ksgpu.inject_methods(GpuStdDevClipper)
class GpuStdDevClipperInjections:
    # No class docstring here: GpuStdDevClipper's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this
    # injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the semantic parameters.

        The parameters are ``axis`` as 'freq'/'time', ``sigma``, ``Df``, ``Dt`` and
        ``two_pass``."""
        return {'class_name': 'GpuStdDevClipper',
                'axis': self.axis, 'sigma': float(self.sigma),
                'Df': int(self.Df), 'Dt': int(self.Dt), 'two_pass': bool(self.two_pass)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        Raises unless ``nfreq == nfreq_rfi``, and on an ``nt_chunk`` key, with a message."""
        _refuse_clipper_nt_chunk(cls, d)
        cls.check_yaml_keys(d, STD_DEV_CLIPPER_YAML_KEYS)
        _check_clipper_geometry(cls, 'from_yaml_dict', nfreq, nfreq_rfi)
        return cls(nbeams, nfreq, nt_unpadded, nt_postpadding, d['axis'], d['sigma'],
                   d['Df'], d['Dt'], d['two_pass'])

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From the legacy rf_pipelines json element (``class_name: std_dev_clipper``).

        The element's ``nt_chunk`` must be 0 (the whole block) or ``nt_unpadded``, and is then
        dropped: the clipper's chunk is the block. Raises unless ``nfreq == nfreq_rfi``."""
        check_json_keys(d, 'std_dev_clipper', ['axis', 'sigma', 'Df', 'Dt', 'two_pass', 'nt_chunk'])
        _check_clipper_geometry(cls, 'from_json_dict', nfreq, nfreq_rfi)
        _clipper_nt_chunk_from_json(cls, d, nt_unpadded)
        return cls(nbeams, nfreq, nt_unpadded, nt_postpadding, axis_from_json(d['axis']), d['sigma'],
                   d['Df'], d['Dt'], d['two_pass'])


# The yaml keys of GpuPolynomialDetrender: its constructor's argument names after the
# geometry, plus 'axis', which the old json carries and which must be 'time' (the only axis
# this class implements; ReferencePolynomialDetrender also does 'freq').
POLYNOMIAL_DETRENDER_YAML_KEYS = ('polydeg', 'epsilon', 'nt_chunk', 'axis')


@ksgpu.inject_methods(GpuPolynomialDetrender)
class GpuPolynomialDetrenderInjections:
    # No class docstring here: GpuPolynomialDetrender's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform;
    # this injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``polydeg``, ``epsilon``, ``nt_chunk``, and ``axis: time``."""
        return {'class_name': 'GpuPolynomialDetrender', 'polydeg': int(self.polydeg),
                'epsilon': float(self.epsilon), 'nt_chunk': int(self.nt_chunk), 'axis': 'time'}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry."""
        cls.check_yaml_keys(d, POLYNOMIAL_DETRENDER_YAML_KEYS)
        if d['axis'] != 'time':
            raise ValueError(f"GpuPolynomialDetrender.from_yaml_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'time' only (ReferencePolynomialDetrender also does 'freq')")
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['polydeg'], d['epsilon'], d['nt_chunk'])

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From the legacy rf_pipelines json element (``class_name: polynomial_detrender``).

        In the element, ``polydeg`` is written as a double, and ``nt_chunk == 0`` means the whole
        block (here ``nt_padded``, the block the detrender sees)."""
        check_json_keys(d, 'polynomial_detrender', ['axis', 'polydeg', 'epsilon', 'nt_chunk'])
        if axis_from_json(d['axis']) != 'time':
            raise ValueError(f"GpuPolynomialDetrender.from_json_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'time' only (ReferencePolynomialDetrender also does 'freq')")
        polydeg = d['polydeg']
        if int(polydeg) != polydeg:
            raise ValueError(f"GpuPolynomialDetrender.from_json_dict: polydeg={polydeg!r} is not an integer")
        nt_chunk = d['nt_chunk'] if d['nt_chunk'] else (nt_unpadded + nt_postpadding)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, int(polydeg), d['epsilon'], nt_chunk)


# The yaml keys of GpuSplineDetrender: its constructor's argument names after the geometry,
# plus 'axis', which the old json carries and which must be 'freq' (the only axis this class
# implements).
SPLINE_DETRENDER_YAML_KEYS = ('nbins', 'epsilon', 'axis')


@ksgpu.inject_methods(GpuSplineDetrender)
class GpuSplineDetrenderInjections:
    # No class docstring here: GpuSplineDetrender's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform;
    # this injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``nbins``, ``epsilon``, and ``axis: freq``."""
        return {'class_name': 'GpuSplineDetrender', 'nbins': int(self.nbins),
                'epsilon': float(self.epsilon), 'axis': 'freq'}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry."""
        cls.check_yaml_keys(d, SPLINE_DETRENDER_YAML_KEYS)
        if d['axis'] != 'freq':
            raise ValueError(f"GpuSplineDetrender.from_yaml_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'freq' only (as did the old code)")
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['nbins'], d['epsilon'])

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From the legacy rf_pipelines json element (``class_name: spline_detrender``).

        The element's ``nt_chunk`` is a processing granularity with no effect on the result (the
        fit is per time sample), and is ignored."""
        check_json_keys(d, 'spline_detrender', ['axis', 'nbins', 'epsilon', 'nt_chunk'])
        if axis_from_json(d['axis']) != 'freq':
            raise ValueError(f"GpuSplineDetrender.from_json_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'freq' only (as did the old code)")
        if d['nt_chunk'] < 0:
            raise ValueError(f"GpuSplineDetrender.from_json_dict: nt_chunk={d['nt_chunk']} < 0")
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['nbins'], d['epsilon'])


# -------------------------------------------------------------------------------------------------
#
# GpuNestedBoxClipper: not a port, so it has no legacy json form. The injection adds the yaml pair.
# The factory takes dt_sample from the chain reader (yaml_context_keys), for the memory.


# The yaml keys of GpuNestedBoxClipper, which are also its constructor's argument names after the
# geometry.
NESTED_BOX_CLIPPER_YAML_KEYS = ('outer', 'inner', 'sigma', 'lags', 'memory')


@ksgpu.inject_methods(GpuNestedBoxClipper)
class GpuNestedBoxClipperInjections:
    # No class docstring here: GpuNestedBoxClipper's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform.

    # See GpuTransform's docstring: the chain reader passes this to from_yaml_dict().
    yaml_context_keys = ('dt_sample',)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``outer``, ``inner``, ``sigma``, ``lags`` and ``memory``. Not
        ``dt_sample``, which is a property of the data."""
        return {'class_name': 'GpuNestedBoxClipper',
                'outer': [int(n) for n in self.outer], 'inner': [int(n) for n in self.inner],
                'sigma': float(self.sigma),
                'lags': None if (self.lags is None) else [int(l) for l in self.lags],
                'memory': None if (self.memory is None) else [float(x) for x in self.memory]}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dt_sample=None):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        ``dt_sample`` is the chain reader's. All keys are required. Raises unless
        ``nfreq == nfreq_rfi``, and if ``memory`` is not None but ``dt_sample`` is."""
        cls.check_yaml_keys(d, NESTED_BOX_CLIPPER_YAML_KEYS)
        _check_clipper_geometry(cls, 'from_yaml_dict', nfreq, nfreq_rfi)
        if (d['memory'] is not None) and (dt_sample is None):
            raise ValueError('GpuNestedBoxClipper.from_yaml_dict: this chain contains a GpuNestedBoxClipper with'
                             ' a memory, which needs the length of a time sample: pass dt_sample= (in seconds)'
                             ' to the reader (read_yaml_file(), or chimefrb.utils.transform_from_yaml_dict())')
        return cls(nbeams, nfreq, nt_unpadded, nt_postpadding, *(d[k] for k in NESTED_BOX_CLIPPER_YAML_KEYS),
                   dt_sample=dt_sample)


# -------------------------------------------------------------------------------------------------
#
# GpuJointDetrender: the CUDA joint detrender. Not a port (it has no legacy json form): its
# injection checks the constructor's arguments, as the python-facing rules of the class (the C++
# constructor checks the rest), and adds the yaml pair.


# The yaml keys of GpuJointDetrender, which are also its constructor's argument names after the
# geometry.
JOINT_DETRENDER_YAML_KEYS = ('nt_node', 'nfreq_intervals', 'mask_if_unconverged')


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _check_joint_fit_args(name, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, mask_if_unconverged, maxiter):
    """The checks on arguments that the transforms with a joint spline fit share.

    They are GpuJointDetrender, MaskFillingJointDetrender, CautiousVarianceEstimator,
    CautiousDetrender and WeightedJointDetrender. ``name`` is the one that calls."""
    if not (_is_int(nt_node) and (nt_node >= 32) and (nt_node % 32 == 0)):
        raise ValueError(f'{name}: expected nt_node to be a positive multiple of 32, got {nt_node!r}')
    if (nt_unpadded % nt_node) or (nt_postpadding < nt_node) or (nt_postpadding % nt_node):
        raise ValueError(f'{name}: expected nt_unpadded and nt_postpadding to be multiples of'
                         f' nt_node={nt_node}, with nt_postpadding >= nt_node, got nt_unpadded={nt_unpadded},'
                         f' nt_postpadding={nt_postpadding}')
    if not (_is_int(nfreq_intervals) and (nfreq_intervals >= 1)):
        raise ValueError(f'{name}: expected nfreq_intervals to be an integer >= 1, got {nfreq_intervals!r}')
    if not isinstance(mask_if_unconverged, bool):
        raise ValueError(f'{name}: expected mask_if_unconverged to be a bool, got {mask_if_unconverged!r}')
    if not ((maxiter is None) or (_is_int(maxiter) and (maxiter >= 1))):
        raise ValueError(f'{name}: expected maxiter to be None or an integer >= 1, got {maxiter!r}')


@ksgpu.inject_methods(GpuJointDetrender)
class GpuJointDetrenderInjections:
    # No class docstring here: GpuJointDetrender's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this
    # injector checks the constructor's arguments and adds the yaml methods (utils.py).

    # Save reference to C++ method
    _cpp_init = GpuJointDetrender.__init__

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                 mask_if_unconverged, *, maxiter=None):
        """Create a GpuJointDetrender.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with the rules of the class docstring.
        nt_node : int
            The time node spacing: 32, 64 or a multiple of 128.
        nfreq_intervals : int
            The number of equal frequency intervals, 1 to 7.
        mask_if_unconverged : bool
            If True, a beam whose solve fails (see the class docstring) has its mask cleared for
            the block.
        maxiter : int or None, optional, keyword-only
            FOR TESTS: the most solver iterations per beam and launch, 1 to 16 (None: 16);
            ``maxiter=1`` forces a flag on a mask that needs iterations. Not in
            the yaml.

        Raises
        ------
        ValueError
            If nt_node is not a positive multiple of 32, nt_unpadded or nt_postpadding not a
            multiple of it, nt_postpadding < nt_node, nfreq_intervals not an integer >= 1,
            mask_if_unconverged not a bool, or maxiter not None or an integer >= 1.
        RuntimeError
            On the other geometry rules of the class docstring (checked by the C++ constructor).
        """
        _check_joint_fit_args('GpuJointDetrender', nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                              mask_if_unconverged, maxiter)
        args = (int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding), nt_node,
                nfreq_intervals, mask_if_unconverged)
        if maxiter is None:
            self._cpp_init(*args)     # the C++ default: 16
        else:
            self._cpp_init(*args, maxiter=maxiter)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``nt_node``, ``nfreq_intervals`` and ``mask_if_unconverged``.
        (``maxiter`` is for tests and not in the yaml.)"""
        return {'class_name': 'GpuJointDetrender', 'nt_node': int(self.nt_node),
                'nfreq_intervals': int(self.nfreq_intervals), 'mask_if_unconverged': bool(self.mask_if_unconverged)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry. All three keys are required."""
        cls.check_yaml_keys(d, JOINT_DETRENDER_YAML_KEYS)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['nt_node'], d['nfreq_intervals'],
                   d['mask_if_unconverged'])


# -------------------------------------------------------------------------------------------------
#
# BonsaiMaskFiller and MaskFillingJointDetrender: the transforms that fill the mask with noise. Their
# yaml factories take values from the chain reader (yaml_context_keys): dt_sample, a property of the
# data, and the seed, which a pipeline file stores once, as its root key 'seed'.


def _check_filler_context(name, dt_sample, seed):
    """Check the reader context that the yaml factory of the mask filler ``name`` needs.

    Neither value may be None. The messages say where each comes from."""
    if dt_sample is None:
        raise ValueError(f'{name}.from_yaml_dict: this chain contains a mask filler ({name}),'
                         ' which needs the length of a time sample: pass dt_sample= (in seconds) to the reader'
                         ' (read_yaml_file(), or chimefrb.utils.transform_from_yaml_dict())')
    if seed is None:
        raise ValueError(f"{name}.from_yaml_dict: this chain contains a mask filler ({name}),"
                         " which needs a random seed: put the root key 'seed' in the pipeline file, or pass"
                         " seed= to the reader")


# The yaml keys of BonsaiMaskFiller: its constructor's argument names after the geometry and
# dt_sample, except the seed.
BONSAI_MASK_FILLER_YAML_KEYS = ('variance_timescale', 'reweighting_timescale', 'prelude_timescale')


@ksgpu.inject_methods(BonsaiMaskFiller)
class BonsaiMaskFillerInjections:
    # No class docstring here: BonsaiMaskFiller's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this injector
    # converts the constructor's arguments, and adds the yaml methods (utils.py) with the
    # reader context they take.

    # Save reference to C++ method
    _cpp_init = BonsaiMaskFiller.__init__

    # See GpuTransform's docstring: the chain reader passes these to from_yaml_dict().
    yaml_context_keys = ('dt_sample', 'seed')

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample, variance_timescale,
                 reweighting_timescale, prelude_timescale, seed):
        """Create a BonsaiMaskFiller.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`); ``nt_unpadded`` must be a multiple of 128.
        dt_sample : float
            The length of a time sample, in seconds.
        variance_timescale, reweighting_timescale, prelude_timescale : float
            In seconds (see the class docstring). ``prelude_timescale`` may be 0.
        seed : int
            Selects the fill noise: an integer in [0, 2**64).

        Raises
        ------
        ValueError
            If ``seed`` is not an integer in [0, 2**64).
        TypeError
            If a time is not a number.
        RuntimeError
            On the other rules of the class docstring (checked by the C++ constructor).
        """
        # The times are passed on unconverted, so that pybind11 refuses a non-number (a yaml
        # string, say) as the other transforms' constructors do.
        seed = _checked_seed(seed, 'BonsaiMaskFiller: the seed')
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding),
                       dt_sample, variance_timescale, reweighting_timescale, prelude_timescale, seed)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the three timescales.

        Not ``dt_sample``, a property of the data, nor the seed, which a pipeline file stores at its
        root."""
        return {'class_name': 'BonsaiMaskFiller', 'variance_timescale': float(self.variance_timescale),
                'reweighting_timescale': float(self.reweighting_timescale),
                'prelude_timescale': float(self.prelude_timescale)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dt_sample=None, seed=None):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        ``dt_sample`` and ``seed`` are the chain reader's (keyword-only; see
        ``yaml_context_keys``). All three keys are required, and so are ``dt_sample`` and
        ``seed``: None raises ValueError, with a message that says where each comes from."""
        cls.check_yaml_keys(d, BONSAI_MASK_FILLER_YAML_KEYS)
        _check_filler_context('BonsaiMaskFiller', dt_sample, seed)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample, d['variance_timescale'],
                   d['reweighting_timescale'], d['prelude_timescale'], seed)


# The yaml keys of MaskFillingJointDetrender: its constructor's argument names after the geometry and
# dt_sample, except the seed.
MASK_FILLING_JOINT_DETRENDER_YAML_KEYS = ('nt_node', 'nfreq_intervals', 'variance_timescale', 'reweighting_timescale',
                                          'prelude_timescale', 'mask_fill_variance_floor', 'mask_if_unconverged')


@ksgpu.inject_methods(MaskFillingJointDetrender)
class MaskFillingJointDetrenderInjections:
    # No class docstring here: MaskFillingJointDetrender's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this injector checks
    # the constructor's arguments, adds the yaml methods (utils.py) with the reader context they take,
    # and gives launch_for_test() its python form.

    # Save references to C++ methods
    _cpp_init = MaskFillingJointDetrender.__init__
    _cpp_launch_for_test = MaskFillingJointDetrender.launch_for_test

    # See GpuTransform's docstring: the chain reader passes these to from_yaml_dict().
    yaml_context_keys = ('dt_sample', 'seed')

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample, nt_node, nfreq_intervals,
                 variance_timescale, reweighting_timescale, prelude_timescale, mask_fill_variance_floor,
                 mask_if_unconverged, seed, *, maxiter=None):
        """Create a MaskFillingJointDetrender.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with the rules of the class docstring.
        dt_sample : float
            The length of a time sample, in seconds.
        nt_node, nfreq_intervals : int
            The splines, as in :class:`GpuJointDetrender`.
        variance_timescale, reweighting_timescale, prelude_timescale : float
            In seconds, as in :class:`BonsaiMaskFiller`.
        mask_fill_variance_floor : float
            In (0, 1] (see the class docstring).
        mask_if_unconverged : bool
            Whether a beam with a failed fit is treated as fully masked for the block.
        seed : int
            Selects the noise: an integer in [0, 2**64).
        maxiter : int or None, optional, keyword-only
            FOR TESTS, as in GpuJointDetrender. Not in the yaml.

        Raises
        ------
        ValueError
            On the checks that GpuJointDetrender's constructor makes, and if ``seed`` is not an
            integer in [0, 2**64).
        TypeError
            If a time or the floor is not a number.
        RuntimeError
            On the other rules of the class docstring (checked by the C++ constructor).
        """
        _check_joint_fit_args('MaskFillingJointDetrender', nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                              mask_if_unconverged, maxiter)
        seed = _checked_seed(seed, 'MaskFillingJointDetrender: the seed')
        kwargs = {} if (maxiter is None) else dict(maxiter=maxiter)      # the C++ default: 16
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding), dt_sample,
                       nt_node, nfreq_intervals, variance_timescale, reweighting_timescale, prelude_timescale,
                       mask_fill_variance_floor, mask_if_unconverged, seed, **kwargs)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the parameters.

        Without ``dt_sample`` and the seed (as for :class:`BonsaiMaskFiller`) and ``maxiter``
        (for tests)."""
        return {'class_name': 'MaskFillingJointDetrender', 'nt_node': int(self.nt_node),
                'nfreq_intervals': int(self.nfreq_intervals), 'variance_timescale': float(self.variance_timescale),
                'reweighting_timescale': float(self.reweighting_timescale),
                'prelude_timescale': float(self.prelude_timescale),
                'mask_fill_variance_floor': float(self.mask_fill_variance_floor),
                'mask_if_unconverged': bool(self.mask_if_unconverged)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dt_sample=None, seed=None):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        ``dt_sample`` and ``seed`` are the chain reader's. Every key is required, and so are the
        two values, as for :class:`BonsaiMaskFiller`."""
        cls.check_yaml_keys(d, MASK_FILLING_JOINT_DETRENDER_YAML_KEYS)
        _check_filler_context('MaskFillingJointDetrender', dt_sample, seed)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample,
                   *(d[k] for k in MASK_FILLING_JOINT_DETRENDER_YAML_KEYS), seed)

    def launch_for_test(self, intensity, rfi_mask, ctx, *, force_fail=None, stream=None):
        """FOR TESTS: :meth:`launch`, which also returns what the stages hand to each other.

        The arguments are those of :meth:`launch`. Returns a dict of new cupy arrays: ``r`` and ``z``, shape
        (nbeams, nfreq, nt_window), the residual of fit 1 and the filled data; ``V``, ``W`` and
        ``w2``, shape (nbeams, nfreq, nt_window/32), the estimates per segment and fit 2's weights
        before the mask; ``vbar``, shape (nbeams,), the median variance, 0 if there is none.

        ``force_fail``, an array of shape (nbeams, 2), treats fit 1 or fit 2 of a beam as failed where it is
        nonzero (the counters do not count it)."""
        import cupy as cp
        if stream is None:
            stream = cp.cuda.get_current_stream()
        force_fail = cp.zeros((0,), dtype=cp.int32) if (force_fail is None) else cp.asarray(force_fail, dtype=cp.int32)
        return self._cpp_launch_for_test(intensity, rfi_mask, ctx, stream_ptr=stream.ptr, force_fail=force_fail)


# -------------------------------------------------------------------------------------------------
#
# CautiousVarianceEstimator: the running variance per channel, for a later detrender. Its yaml factory takes
# dt_sample from the chain reader (yaml_context_keys).


# The yaml keys of CautiousVarianceEstimator: its constructor's argument names after the geometry and dt_sample.
CAUTIOUS_VARIANCE_ESTIMATOR_YAML_KEYS = ('nt_node', 'nfreq_intervals', 'variance_timescale', 'variance_correction',
                                         'prelude_timescale')


@ksgpu.inject_methods(CautiousVarianceEstimator)
class CautiousVarianceEstimatorInjections:
    # No class docstring here: CautiousVarianceEstimator's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this injector checks
    # the constructor's arguments, adds the yaml methods (utils.py) with the reader context they take,
    # and gives launch_for_test() its python form.

    # Save references to C++ methods
    _cpp_init = CautiousVarianceEstimator.__init__
    _cpp_launch_for_test = CautiousVarianceEstimator.launch_for_test

    # See GpuTransform's docstring: the chain reader passes this to from_yaml_dict().
    yaml_context_keys = ('dt_sample',)

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample, nt_node, nfreq_intervals,
                 variance_timescale, variance_correction, prelude_timescale, *, maxiter=None):
        """Create a CautiousVarianceEstimator.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with the rules of :class:`GpuJointDetrender`.
        dt_sample : float
            The length of a time sample, in seconds.
        nt_node, nfreq_intervals : int
            The splines, as in :class:`GpuJointDetrender`.
        variance_timescale, prelude_timescale : float
            In seconds, as in :class:`BonsaiMaskFiller`.
        variance_correction : float
            Factor on the mean squares, positive (see the class docstring).
        maxiter : int or None, optional, keyword-only
            FOR TESTS, as in GpuJointDetrender. Not in the yaml.

        Raises
        ------
        ValueError
            On the checks that GpuJointDetrender's constructor makes.
        TypeError
            If a time or the correction is not a number.
        RuntimeError
            On the other rules of the class docstring (checked by the C++ constructor).
        """
        _check_joint_fit_args('CautiousVarianceEstimator', nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                              True, maxiter)      # (it has no parameter mask_if_unconverged)
        kwargs = {} if (maxiter is None) else dict(maxiter=maxiter)      # the C++ default: 16
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding), dt_sample,
                       nt_node, nfreq_intervals, variance_timescale, variance_correction, prelude_timescale, **kwargs)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the parameters.

        It is without ``dt_sample``, which is a property of the data, and ``maxiter`` (for tests)."""
        return {'class_name': 'CautiousVarianceEstimator', 'nt_node': int(self.nt_node),
                'nfreq_intervals': int(self.nfreq_intervals), 'variance_timescale': float(self.variance_timescale),
                'variance_correction': float(self.variance_correction),
                'prelude_timescale': float(self.prelude_timescale)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dt_sample=None):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        It needs the chain reader's ``dt_sample``. Every key is required, and so is ``dt_sample``: None
        raises ValueError."""
        cls.check_yaml_keys(d, CAUTIOUS_VARIANCE_ESTIMATOR_YAML_KEYS)
        if dt_sample is None:
            raise ValueError('CautiousVarianceEstimator.from_yaml_dict: this chain contains a CautiousVarianceEstimator,'
                             ' which needs the length of a time sample: pass dt_sample= (in seconds) to the reader'
                             ' (read_yaml_file(), or chimefrb.utils.transform_from_yaml_dict())')
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample,
                   *(d[k] for k in CAUTIOUS_VARIANCE_ESTIMATOR_YAML_KEYS))

    def launch_for_test(self, intensity, rfi_mask, ctx, *, force_fail=None, stream=None):
        """FOR TESTS: :meth:`launch`, which also returns sums of squares of the residual.

        The arguments are those of :meth:`launch`. The sums are over the good samples, before the
        correction: a new cupy array of shape (nbeams, nfreq, nt_unpadded/32).

        ``force_fail``, an array of shape (nbeams,), treats the fit of a beam as failed where it is nonzero (the
        counters do not count it)."""
        import cupy as cp
        if stream is None:
            stream = cp.cuda.get_current_stream()
        force_fail = cp.zeros((0,), dtype=cp.int32) if (force_fail is None) else cp.asarray(force_fail, dtype=cp.int32)
        return self._cpp_launch_for_test(intensity, rfi_mask, ctx, stream_ptr=stream.ptr, force_fail=force_fail)


# -------------------------------------------------------------------------------------------------
#
# CautiousDetrender: detrends the data, and scales every channel to a slowly varying variance. Its yaml factory takes
# dt_sample, the seed and the dedispersion config, for the band, from the chain reader (yaml_context_keys).


def _freq_range_from_config(name, dedispersion_config, nfreq):
    """The band (lowest, highest) in MHz, for a transform whose channels have equal widths.

    Raises ValueError if the config is None, or doesn't have a single frequency zone of ``nfreq`` channels. ``name`` is the
    transform's class name, for the message."""
    if dedispersion_config is None:
        raise ValueError(f'{name}.from_yaml_dict: needs the dedispersion config, for the frequencies of the'
                         f' channels (the dedispersion_config= argument of the reader)')
    (zones, edges) = (list(dedispersion_config.zone_nfreq), list(dedispersion_config.zone_freq_edges))
    if zones != [nfreq]:
        raise ValueError(f'{name}.from_yaml_dict: expected a dedispersion config with a single frequency zone of'
                         f' {nfreq} channels, got zone_nfreq={zones}')
    return tuple(edges)


# The yaml keys of CautiousDetrender: its constructor's argument names after the geometry and dt_sample, except freq_range
# and the seed.
CAUTIOUS_DETRENDER_YAML_KEYS = ('nt_node', 'nfreq_intervals', 'n_out_timescale', 'mask_fill_variance_floor', 'spectral_index')


@ksgpu.inject_methods(CautiousDetrender)
class CautiousDetrenderInjections:
    # No class docstring here: CautiousDetrender's docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md). launch() is inherited from GpuTransform; this injector checks the constructor's
    # arguments, adds the yaml methods (utils.py) with the reader context they take, and gives
    # launch_for_test() its python form.

    # Save references to C++ methods
    _cpp_init = CautiousDetrender.__init__
    _cpp_launch_for_test = CautiousDetrender.launch_for_test

    # See GpuTransform's docstring: the chain reader passes these to from_yaml_dict().
    yaml_context_keys = ('dt_sample', 'seed', 'dedispersion_config')

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample, nt_node, nfreq_intervals,
                 n_out_timescale, mask_fill_variance_floor, spectral_index, freq_range, seed, *, maxiter=None):
        """Create a CautiousDetrender.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with the rules of the class docstring.
        dt_sample : float
            The length of a time sample, in seconds.
        nt_node, nfreq_intervals : int
            The splines, as in :class:`GpuJointDetrender`.
        n_out_timescale : float
            The time constant of the running averages in ``N_out``, in seconds.
        mask_fill_variance_floor : float
            In (0, 1] (see the class docstring).
        spectral_index : float
            ``N_out`` is multiplied by the channel's frequency to the power ``2*spectral_index``.
        freq_range : (float, float)
            The band (lowest, highest) in MHz, (400, 800) for CHIME. Channel 0 has the HIGHEST frequency.
        seed : int
            Selects the noise: an integer in [0, 2**64).
        maxiter : int or None, optional, keyword-only
            FOR TESTS, as in GpuJointDetrender. Not in the yaml.

        Raises
        ------
        ValueError
            On the checks that GpuJointDetrender's constructor makes, if ``freq_range`` is not a pair, and if
            ``seed`` is not an integer in [0, 2**64).
        TypeError
            If another argument is not a number.
        RuntimeError
            On the other rules of the class docstring (checked by the C++ constructor).
        """
        _check_joint_fit_args('CautiousDetrender', nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                              True, maxiter)      # (it has no parameter mask_if_unconverged)
        seed = _checked_seed(seed, 'CautiousDetrender: the seed')
        if len(freq_range) != 2:
            raise ValueError(f'CautiousDetrender: expected freq_range to be a pair (lowest, highest), got {freq_range!r}')
        kwargs = {} if (maxiter is None) else dict(maxiter=maxiter)      # the C++ default: 16
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding), dt_sample,
                       nt_node, nfreq_intervals, n_out_timescale, mask_fill_variance_floor, spectral_index,
                       tuple(freq_range), seed, **kwargs)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the parameters.

        It is without what the reader supplies (``dt_sample``, ``freq_range`` and the seed), and ``maxiter``
        (for tests)."""
        return {'class_name': 'CautiousDetrender', 'nt_node': int(self.nt_node),
                'nfreq_intervals': int(self.nfreq_intervals), 'n_out_timescale': float(self.n_out_timescale),
                'mask_fill_variance_floor': float(self.mask_fill_variance_floor),
                'spectral_index': float(self.spectral_index)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dt_sample=None, seed=None,
                       dedispersion_config=None):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        Every key is required, and so are the chain reader's ``dt_sample``, ``seed`` and
        ``dedispersion_config``: None raises ValueError. The band is the config's. It must have a
        single frequency zone, so that all channels have the same width."""
        cls.check_yaml_keys(d, CAUTIOUS_DETRENDER_YAML_KEYS)
        _check_filler_context('CautiousDetrender', dt_sample, seed)
        freq_range = _freq_range_from_config('CautiousDetrender', dedispersion_config, nfreq)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample,
                   *(d[k] for k in CAUTIOUS_DETRENDER_YAML_KEYS), freq_range, seed)

    def launch_for_test(self, intensity, rfi_mask, ctx, *, force_fail=None, stream=None):
        """FOR TESTS: :meth:`launch`, which also returns intermediate results.

        The arguments are those of :meth:`launch`. Returns a dict of new cupy arrays: ``vbar``, shape
        (nbeams,), the median variance, 0 if there is none; ``w2`` and ``scale``, shape (nbeams,
        nfreq, nt_window/32), the first fit's weights before the mask, and the factor
        sqrt(``N_out``/Nhat); ``scaled``, shape (nbeams, nfreq, nt_window), the data before the
        final detrend.

        ``force_fail``, an array of shape (nbeams,), treats the fit of a beam as failed where it is nonzero (the
        counters do not count it)."""
        import cupy as cp
        if stream is None:
            stream = cp.cuda.get_current_stream()
        force_fail = cp.zeros((0,), dtype=cp.int32) if (force_fail is None) else cp.asarray(force_fail, dtype=cp.int32)
        return self._cpp_launch_for_test(intensity, rfi_mask, ctx, stream_ptr=stream.ptr, force_fail=force_fail)


# -------------------------------------------------------------------------------------------------
#
# AspirationalVarianceEstimator: the variance of every channel at every moment, and the weights of the search. Its yaml
# factory takes dt_sample and the dedispersion config, for the band, from the chain reader (yaml_context_keys).


# The yaml keys of AspirationalVarianceEstimator: its constructor's argument names after the geometry and dt_sample,
# except freq_range.
ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS = ('nt_lookback', 'max_drift', 'max_sigma', 'min_V_local', 'min_V_band', 'alpha',
                                             'prelude_timescale')


@ksgpu.inject_methods(AspirationalVarianceEstimator)
class AspirationalVarianceEstimatorInjections:
    # No class docstring here: AspirationalVarianceEstimator's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from GpuTransform; this injector converts
    # the constructor's arguments, and adds the yaml methods (utils.py) with the reader context they take.

    # Save reference to C++ method
    _cpp_init = AspirationalVarianceEstimator.__init__

    # See GpuTransform's docstring: the chain reader passes these to from_yaml_dict().
    yaml_context_keys = ('dt_sample', 'dedispersion_config')

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample, nt_lookback, max_drift, max_sigma,
                 min_V_local, min_V_band, alpha, prelude_timescale, freq_range):
        """Create an AspirationalVarianceEstimator.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with the rules of the class docstring.
        dt_sample : float
            The length of a time sample, in seconds.
        nt_lookback : int
            ``V`` and ``W`` start this many samples before the block: a multiple of 32, can be 0.
        max_drift : float
            The fastest change of the noise that a source in the beam can make, as a fraction per second.
        max_sigma : float
            ``V`` is not used if its relative error is this large or larger.
        min_V_local, min_V_band : float
            In [0, 1): ``V`` is not used if it is less than this times its median over the channels within 12.5 MHz, or
            over the band. 0 means no test.
        alpha : float
            The spectrum of the bursts to look for: intensity proportional to ``f^alpha``.
        prelude_timescale : float
            In seconds, 0 for no prelude (see the class docstring).
        freq_range : (float, float)
            The band (lowest, highest) in MHz, (400, 800) for CHIME. Channel 0 has the HIGHEST frequency.

        Raises
        ------
        ValueError
            If ``freq_range`` is not a pair.
        TypeError
            If another argument is not a number.
        RuntimeError
            On the other rules of the class docstring (checked by the C++ constructor).
        """
        if len(freq_range) != 2:
            raise ValueError(f'AspirationalVarianceEstimator: expected freq_range to be a pair (lowest, highest), got {freq_range!r}')
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding), dt_sample,
                       nt_lookback, max_drift, max_sigma, min_V_local, min_V_band, alpha, prelude_timescale, tuple(freq_range))

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the parameters.

        It is without ``dt_sample`` and ``freq_range``, which the reader supplies."""
        return {'class_name': 'AspirationalVarianceEstimator', 'nt_lookback': int(self.nt_lookback),
                **{k: float(getattr(self, k)) for k in ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS[1:]}}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dt_sample=None,
                       dedispersion_config=None):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry.

        Every key is required, and so are the chain reader's ``dt_sample`` and ``dedispersion_config``: None
        raises ValueError. The band is the config's. It must have a single frequency zone, so that all
        channels have the same width."""
        cls.check_yaml_keys(d, ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS)
        if dt_sample is None:
            raise ValueError('AspirationalVarianceEstimator.from_yaml_dict: needs the length of a time sample: pass dt_sample='
                             ' (in seconds) to the reader (read_yaml_file(), or chimefrb.utils.transform_from_yaml_dict())')
        freq_range = _freq_range_from_config('AspirationalVarianceEstimator', dedispersion_config, nfreq)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dt_sample,
                   *(d[k] for k in ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS), freq_range)


# -------------------------------------------------------------------------------------------------
#
# WeightedJointDetrender: the joint detrender with the weights of the search, which an earlier transform has chosen.


WEIGHTED_JOINT_DETRENDER_YAML_KEYS = ('nt_node', 'nfreq_intervals')


@ksgpu.inject_methods(WeightedJointDetrender)
class WeightedJointDetrenderInjections:
    # No class docstring here: WeightedJointDetrender's docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md). launch() is inherited from GpuTransform; this injector checks the constructor's
    # arguments, adds the yaml methods (utils.py), and gives launch_for_test() its python form.

    # Save references to C++ methods
    _cpp_init = WeightedJointDetrender.__init__
    _cpp_launch_for_test = WeightedJointDetrender.launch_for_test

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, *, maxiter=None):
        """Create a WeightedJointDetrender.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with the rules of :class:`GpuJointDetrender`.
        nt_node, nfreq_intervals : int
            The splines, as in :class:`GpuJointDetrender`.
        maxiter : int or None, optional, keyword-only
            FOR TESTS: the most solver iterations per beam and launch, 1 to 64 (None: 64). Not in the yaml.

        Raises
        ------
        ValueError
            On the checks that GpuJointDetrender's constructor makes.
        RuntimeError
            On the other geometry rules (checked by the C++ constructor), and if ``maxiter`` is above 64.
        """
        _check_joint_fit_args('WeightedJointDetrender', nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                              True, maxiter)      # (it has no parameter mask_if_unconverged)
        kwargs = {} if (maxiter is None) else dict(maxiter=maxiter)      # the C++ default: 64
        self._cpp_init(int(nbeams), int(nfreq), int(nfreq_rfi), int(nt_unpadded), int(nt_postpadding), nt_node,
                       nfreq_intervals, **kwargs)

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name, ``nt_node`` and ``nfreq_intervals``."""
        return {'class_name': 'WeightedJointDetrender', 'nt_node': int(self.nt_node),
                'nfreq_intervals': int(self.nfreq_intervals)}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry. Both keys are required."""
        cls.check_yaml_keys(d, WEIGHTED_JOINT_DETRENDER_YAML_KEYS)
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['nt_node'], d['nfreq_intervals'])

    def launch_for_test(self, intensity, rfi_mask, ctx, force_fail, stream=None):
        """FOR TESTS: :meth:`launch`, but treats the fit of a beam as failed where ``force_fail`` is nonzero.

        ``force_fail`` has shape (nbeams,). The counters do not count these failures."""
        import cupy as cp
        if stream is None:
            stream = cp.cuda.get_current_stream()
        self._cpp_launch_for_test(intensity, rfi_mask, ctx, stream_ptr=stream.ptr, force_fail=cp.asarray(force_fail, dtype=cp.int32))

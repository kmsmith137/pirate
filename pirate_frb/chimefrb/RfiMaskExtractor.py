"""RfiMaskExtractor: the transform that marks where in a chain the RFI mask is taken, and
copies it out.

The pirate counterpart of the old rf_pipelines mask_counter in its one interesting role --
the point at which the CHIME L1 server captured the mask it saved. See the class docstring for
how the mask leaves a launch.
"""

from .GpuPythonTransform import GpuPythonTransform
from .utils import check_json_keys


class RfiMaskExtractor(GpuPythonTransform):
    """Copies the RFI mask at its position in a chain into an array that the caller planted.

    ITS POSITION IN THE CHAIN DEFINES THE MASK: the mask is copied as it is when the chain
    reaches this transform. Nothing is modified; the intensity and the mask pass through
    untouched. The copy has the bytes of the mask (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask`):
    one row per (beam, mask channel), LSB-first within each byte, a SET bit meaning GOOD data,
    which is the layout of a chimefrb data file's ``rfi_mask``.

    This is the pirate form of the old ``mask_counter`` in its mask-saving role. The CHIME L1
    server saved the mask at the LAST mask_counter of its chain, so ``pirate_frb cfrb
    json2yaml`` turns that element into one of these and skips the others, which only fed
    monitoring statistics (see ``pirate_frb.chimefrb.utils``).

    WHERE THE MASK GOES. A transform's ``launch()`` carries only the block and what describes it
    (see :class:`GpuTransform`), so the destination is PLANTED beforehand with
    :meth:`set_dst_rfi_mask`: a cupy uint8 array of shape ``(m, nbeams, nfreq_rfi, nt_unpadded //
    (8*m))``, C-contiguous. A launch copies window ``i`` of the UNPADDED part of the block's time
    axis, ``nt_unpadded/m`` samples wide, into slice ``i``, so that a driver feeding the chain
    from 1024-sample chunks plants ``m = nt_unpadded/1024`` and gets one contiguous mask per chunk
    without this transform knowing what a chunk is; ``m = 1`` is the whole block's mask. The
    postpadding (the last ``nt_postpadding`` samples, see :class:`GpuTransform`) is never copied:
    it is the next block's data, whose mask comes from that block. Each window must be a multiple
    of 32 samples (one word of the mask).
    Launching with nothing planted raises: the mask is this transform's only output, so a chain
    containing one is always run by something that wants the mask, or that plants a throwaway
    array to say it does not (``pirate_frb cfrb time_pipeline`` does the latter).

    A planted array makes the chain not stream-reentrant: plant and launch from one thread at
    a time. :class:`ChimePreDedisperser` is the driver that does all of this for a stream of
    :class:`AssembledChunk` files.

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the geometry, from the constructor.
    - ``scratch_nelts``, ``pstate_nelts`` -- always 0.
    - ``dst_rfi_mask`` -- the planted destination, or None.
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """Create an RfiMaskExtractor.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry at this transform's position in the chain (see :class:`GpuTransform`).
        """
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        self._dst_rfi_mask = None      # the planted destination (see the class docstring)

    @property
    def dst_rfi_mask(self):
        """The planted destination (see :meth:`set_dst_rfi_mask`), or None."""
        return self._dst_rfi_mask

    def set_dst_rfi_mask(self, dst_rfi_mask):
        """Plant the array that later launches copy the mask into, or unplant with None.

        Parameters
        ----------
        dst_rfi_mask : cupy.ndarray or None
            uint8, C-contiguous, on the GPU, of shape ``(m, nbeams, nfreq_rfi, nt_unpadded //
            (8*m))`` for some ``m >= 1`` dividing ``nt_unpadded`` into windows that are multiples
            of 32 samples. Window ``i`` of the unpadded part of the time axis is copied into
            ``dst_rfi_mask[i]``. None unplants, after which a launch raises.

        Raises
        ------
        TypeError
            If ``dst_rfi_mask`` is not a cupy uint8 array.
        ValueError
            If its shape, contiguity or window width is wrong.
        """
        if dst_rfi_mask is None:
            self._dst_rfi_mask = None
            return

        import cupy as cp

        who = 'RfiMaskExtractor.set_dst_rfi_mask()'
        if not isinstance(dst_rfi_mask, cp.ndarray):
            raise TypeError(f'{who}: expected a cupy array (on the GPU), got {type(dst_rfi_mask).__name__}')
        if dst_rfi_mask.dtype != cp.uint8:
            raise TypeError(f'{who}: expected dtype uint8, got {dst_rfi_mask.dtype}')
        if dst_rfi_mask.ndim != 4:
            raise ValueError(f'{who}: expected a 4-d array (m, nbeams, nfreq_rfi, nt_unpadded//(8*m)),'
                             f' got shape {dst_rfi_mask.shape}')

        m = int(dst_rfi_mask.shape[0])
        if (m < 1) or (self.nt_unpadded % m != 0) or ((self.nt_unpadded // m) % 32 != 0):
            raise ValueError(f'{who}: the leading axis ({m}) must divide nt_unpadded={self.nt_unpadded}'
                             f' into windows that are multiples of 32 samples')

        w = self.nt_unpadded // m
        want = (m, self.nbeams, self.nfreq_rfi, w // 8)
        if tuple(dst_rfi_mask.shape) != want:
            raise ValueError(f'{who}: expected shape {want} for {m} window(s) of {w} samples,'
                             f' got {tuple(dst_rfi_mask.shape)}')
        if not dst_rfi_mask.flags.c_contiguous:
            raise ValueError(f'{who}: expected a C-contiguous array')

        self._dst_rfi_mask = dst_rfi_mask

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        dst = self._dst_rfi_mask
        if dst is None:
            raise RuntimeError('RfiMaskExtractor: no destination is planted; call set_dst_rfi_mask()'
                               ' before launching a chain that contains an RfiMaskExtractor')

        # One copy: the mask, viewed as bytes (nbeams, nfreq_rfi, nt_padded/8), is cut to its
        # first nt_unpadded/8 bytes per row (the unpadded part; with postpadding this is a
        # strided view), split into m windows along time, and the window axis moved to the
        # front. The pipeline's stream is current, and cupy copies on it.
        m = dst.shape[0]
        nb = self.nt_unpadded // 8
        src = rfi_mask.view('uint8')[:, :, :nb].reshape(self.nbeams, self.nfreq_rfi, m, nb // m)
        dst[...] = src.transpose(2, 0, 1, 3)

    def get_mask_extractor(self):
        """This transform (see :meth:`GpuTransform.get_mask_extractor`)."""
        return self

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskExtractor'}``: the transform has no parameters, since its
        position is its whole meaning."""
        return {'class_name': 'RfiMaskExtractor'}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry."""
        cls.check_yaml_keys(d, [])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From a legacy rf_pipelines ``mask_counter`` element -- the one the conversion
        marked as the extraction point (see ``chimefrb.utils.legacy_chain_from_json``). Its
        ``nt_chunk`` (the old per-file packing granularity) and ``where`` (a label for the
        statistics we do not port) are ignored."""
        check_json_keys(d, 'mask_counter', ['nt_chunk', 'where'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

    def __repr__(self):
        planted = '' if (self._dst_rfi_mask is None) else f', {self._dst_rfi_mask.shape[0]} window(s) planted'
        return (f'RfiMaskExtractor(nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_rfi={self.nfreq_rfi},'
                f' nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding}{planted})')

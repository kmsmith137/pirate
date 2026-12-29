"""RfiMaskExtractor: the transform that marks where in a chain the RFI mask is taken.

It also copies the mask out. This is the pirate counterpart of the old rf_pipelines mask_counter in
its one interesting role -- the point at which the CHIME L1 server captured the mask it saved. See
the class docstring for where the mask goes.
"""

from .GpuPythonTransform import GpuPythonTransform
from .utils import check_json_keys


class RfiMaskExtractor(GpuPythonTransform):
    """Copies the RFI mask at its position in a chain into a global array.

    ITS POSITION IN THE CHAIN DEFINES THE MASK: the mask is copied as it is when the chain
    reaches this transform. Nothing is modified; the intensity and the mask pass through
    untouched.

    This is the pirate form of the old ``mask_counter`` in its mask-saving role. The CHIME L1
    server saved the mask at the LAST mask_counter of its chain, so ``pirate_frb cfrb
    json2yaml`` turns that element into one of these and skips the others, which only fed
    monitoring statistics (see ``pirate_frb.chimefrb.utils``).

    WHERE THE MASK GOES. The transform creates the global ``array_name`` (see
    :class:`PipelineContext`), of shape ``(nbeams, nfreq_rfi, nt_unpadded//32)``, uint32: the UNPADDED part
    of the mask, in the mask's own format (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask`). The
    postpadding (the last ``nt_postpadding`` samples, see :class:`GpuTransform`) is not copied:
    it is the next block's data, whose mask comes from that block.

    The global is exported: an extractor inside an :class:`RfiMaskPipeline`, where most chains have it,
    creates it in the outermost pipeline. So the code that launches the chain gets the mask with
    ``ctx.get_global(array_name)``, or, if ``array_name`` is the default, with
    :meth:`ChimePipeline.get_rfimask`. A chain can have several extractors with different array names, e.g. to
    compare the masks at different points of the chain.

    In a yaml file, ``array_name`` can be omitted if it is the default.

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the geometry, from the constructor.
    - ``array_name`` (str) -- the name of the global.
    """

    DEFAULT_ARRAY_NAME = 'extracted_rfi_mask'     # the one that ChimePipeline reads

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, array_name=DEFAULT_ARRAY_NAME):
        """Create an RfiMaskExtractor.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry at this transform's position in the chain (see :class:`GpuTransform`).
        array_name : str, optional
            The name of the global that the mask is copied to. The default is the one that
            :class:`ChimePipeline` reads.
        """
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        if not (isinstance(array_name, str) and array_name):
            raise ValueError(f'RfiMaskExtractor: expected array_name to be a nonempty string, got {array_name!r}')
        self.array_name = array_name

    def declare_arrays(self, ctx):
        self.pa_mask = self.create_global(ctx, self.array_name, (self.nbeams, self.nfreq_rfi, self.nt_unpadded // 32),
                                          'uint32', export=True)

    def launch_checked(self, intensity, rfi_mask, ctx):
        ctx[self.pa_mask][...] = rfi_mask[:, :, :self.nt_unpadded // 32]

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskExtractor'}``, and ``array_name`` if it is not the default."""
        d = {'class_name': 'RfiMaskExtractor'}
        if self.array_name != self.DEFAULT_ARRAY_NAME:
            d['array_name'] = self.array_name
        return d

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry."""
        has_name = isinstance(d, dict) and ('array_name' in d)
        cls.check_yaml_keys(d, ['array_name'] if has_name else [])
        array_name = d['array_name'] if has_name else cls.DEFAULT_ARRAY_NAME
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, array_name)

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From the legacy rf_pipelines ``mask_counter`` element that marks the extraction point.

        The conversion marks it (see ``chimefrb.utils.legacy_chain_from_json``). The element's
        ``nt_chunk`` (the old per-file packing granularity) and ``where`` (a label for the
        statistics we do not port) are ignored."""
        check_json_keys(d, 'mask_counter', ['nt_chunk', 'where'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

    def __repr__(self):
        return (f'RfiMaskExtractor(nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_rfi={self.nfreq_rfi},'
                f' nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding},'
                f' array_name={self.array_name!r})')

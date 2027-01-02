"""RfiMaskExtractor: the transform that marks where in a pipeline the RFI mask is taken, and copies it out."""

from .PythonTransform import PythonTransform
from .utils import register_transform


@register_transform
class RfiMaskExtractor(PythonTransform):
    """Copies the RFI mask, as it is at this position in the pipeline, to the global ``extracted_rfi_mask``.

    The data and the mask are not modified.

    An extractor is an element of the toplevel :class:`Pipeline`, normally directly after the :class:`RfiMaskPipeline`. A
    pipeline can have one, or none if nobody needs the mask.

    The global has shape ``(nbeams, nfreq_coarse, nt_unpadded//32)``, uint32, in the format of the RFI mask
    (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask`). This is the mask of the CHUNK. The postpadding is not copied: it
    belongs to the next chunk, whose mask comes from that chunk.

    The driver (the code that launches the pipeline) decides whether to use the mask::

        ctx = PipelineContext(pipeline, plan, beam_ids, initial_t0)
        save_rfi_mask = ctx.has_global('extracted_rfi_mask')      # is there an extractor?
        ...
        pipeline.launch(ctx)
        if save_rfi_mask:
            mask = ctx.get_global('extracted_rfi_mask')

    For one beam of CHIME data, :func:`~pirate_frb.chimefrb.get_file_masks` does this, and splits the mask into those of the data files.

    The old CHIME search marked this point with its last ``mask_counter``.

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the geometry, see :class:`PipelineTransform`.
    """

    def initialize_inner(self, ctx):
        self.pa_mask = self.create_array(ctx, 'extracted_rfi_mask', (self.nfreq_coarse, self.nt_unpadded // 32), 'uint32',
                                         is_global=True, persistent=False)

    def launch_inner(self, ctx):
        ctx[self.pa_mask][...] = ctx.rfi_mask[:, :, :self.nt_unpadded // 32]

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskExtractor'}``."""
        return {'class_name': 'RfiMaskExtractor'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`."""
        cls.check_yaml_keys(d, [])
        return cls(params)

    def __repr__(self):
        return f'RfiMaskExtractor({self._repr_geometry()})'

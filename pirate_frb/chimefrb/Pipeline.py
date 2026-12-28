"""Pipeline: run a list of chimefrb transforms in order on one block of data.

A python port of rf_pipelines::pipeline, the container the old CHIME FRB search's RFI chain
was built from. Its companion RfiMaskPipeline (rf_pipelines::wi_sub_pipeline) runs a list of
transforms on a copy of the intensity downsampled to the resolution of the RFI mask
instead. Both are containers (GpuContainerBase, which supplies what they share) and
transforms themselves, so they nest.
"""

from .GpuContainerBase import GpuContainerBase
from .utils import check_json_keys


class Pipeline(GpuContainerBase):
    """An ordered list of transforms, run one after another on the same block of data.

    A port of rf_pipelines::pipeline, the container the old CHIME FRB search's RFI chain was
    built from. Each transform sees the output of the one before it. A Pipeline is itself a
    transform (a :class:`GpuContainerBase`, so it may hold other containers), so pipelines
    nest, and an :class:`RfiMaskPipeline` -- the old code's downsampled sub-pipeline -- can be
    one of its elements. ``launch()`` runs every transform in order, on the caller's intensity
    and RFI mask; whichever arrays they modify, it modifies.

    One ``launch()`` processes exactly one (nbeams, nfreq, nt_padded) block. Assembling that
    block from the data source (four 1024-sample AssembledChunks for the production chain, whose
    clippers need 4096 samples) is the caller's job; the pipeline knows nothing about streams
    of chunks. A chain of stateless transforms (``pstate_nelts == 0``, as in the production chain
    configs/chimefrb/rfi_21_03_07.yml) run block by block reproduces the old streaming pipeline
    exactly, provided ``nt_postpadding`` is 0 and ``nt_unpadded`` is the old clippers'
    ``nt_chunk`` (a clipper's chunk is the block) and a multiple of the polynomial detrenders'.

    A transform that keeps state between blocks keeps it in the caller's ``pstate`` (see
    :class:`GpuTransform`); the pipeline's ``pstate`` holds each element's, in a slice of its own
    (see :class:`GpuContainerBase`). The variance estimates ``bonsai_varest``, by contrast, are one
    array: the pipeline uses them if any element does, and passes the whole array to each element
    that does. The instance itself holds no per-launch state, so one instance may be launched on
    several streams at once, provided each stream has its own scratch, pstate and bonsai_varest arrays.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the transforms, in launch order.
    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the geometry, shared by every transform.
    - ``scratch_nelts`` (int) -- float32 scratch elements ``launch()`` needs: the largest of
      the transforms', since they run in sequence and share one array.
    - ``pstate_nelts`` (int) -- float32 elements of persistent state ``launch()`` needs: the
      SUM of the transforms', each padded to 128 bytes, since each keeps its own.
    - ``uses_variance_estimates`` (bool) -- True if any of the transforms uses ``bonsai_varest``.
    """

    def __init__(self, transforms):
        """Create a Pipeline.

        Parameters
        ----------
        transforms : sequence
            One or more transforms (:class:`GpuTransform` subclasses), all with the same
            (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding).
        """
        (transforms, (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)) = self.check_transforms(transforms)
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
                         scratch_nelts=self.max_scratch_nelts(transforms),
                         pstate_nelts=self.pstate_layout(transforms)[1],
                         uses_variance_estimates=self.any_uses_variance_estimates(transforms))
        self.transforms = transforms

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        # 'scratch' is the largest any of them needs, 'pstate' holds every one's state, and
        # the pipeline's stream is current (GpuTransform.launch() made it so), which each
        # transform's launch() defaults to.
        self.launch_transforms(intensity, rfi_mask, bonsai_varest=bonsai_varest, pstate=pstate, scratch=scratch,
                               beam_id=beam_id, t0=t0)

    def to_yaml_dict(self):
        """``{'class_name': 'Pipeline', 'transforms': [...]}``, each element its own
        ``to_yaml_dict()``."""
        return {'class_name': 'Pipeline', 'transforms': self.transforms_yaml_list()}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes=None, **context):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry. ``classes`` and the reader
        context (``dt_sample``, ``seed``) are passed to the reader of each element (see
        :meth:`read_yaml_file`)."""
        cls.check_yaml_keys(d, ['transforms'])
        return cls(cls.transforms_from_yaml_list(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes,
                                                 **context))

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From a legacy rf_pipelines ``pipeline`` element. Its ``name`` is ignored; elements
        with no pirate counterpart that do not modify the data are skipped with a printed note
        (see ``chimefrb.utils``)."""
        check_json_keys(d, 'pipeline', ['elements'])
        return cls(cls.transforms_from_json_elements(d['elements'], nbeams, nfreq, nfreq_rfi, nt_unpadded,
                                                     nt_postpadding, 'pipeline'))

    def __repr__(self):
        return (f'Pipeline(nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_rfi={self.nfreq_rfi},'
                f' nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding},'
                f' {len(self.transforms)} transform(s))')

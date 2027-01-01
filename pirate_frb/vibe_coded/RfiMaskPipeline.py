"""RfiMaskPipeline: run a list of transforms at the resolution of the RFI mask.

They run on a copy of the intensity downsampled to the frequency resolution of the mask, and on
the pipeline's mask.

A python port of rf_pipelines::wi_sub_pipeline. See the class docstring, and Pipeline.py
for the plain (undownsampled) container.
"""

from ..pirate_pybind11 import DedispersionPlan
from .PipelineContainerBase import PipelineContainerBase
from .cpp_transforms import GpuWiDownsamplingKernel
from .utils import register_transform


@register_transform
class RfiMaskPipeline(PipelineContainerBase):
    """An ordered list of transforms, run at the frequency resolution of the RFI mask.

    They run on a downsampled copy of the intensity and on the pipeline's mask.

    A port of rf_pipelines::wi_sub_pipeline. The old CHIME FRB search ran most of its RFI
    chain this way: at 1024 channels instead of 16384, so that 108 clippers cost a sixteenth
    of what they would at full resolution. One launch does two things:

    1. Downsample the intensity from ``nfreq`` to ``nfreq_coarse`` channels, into a scratch array, with
       :class:`GpuWiDownsamplingKernel`: each downsampled sample is the mean of the good
       samples of its ``nfreq/nfreq_coarse`` channels, or 0 if there are none. The time axis is
       not downsampled.
    2. Run the transforms, in order, on the downsampled intensity, which is then their ``ctx.intensity``, and the SAME mask as outside, which
       has ``nfreq_coarse`` channels already. So whatever they mask is masked for the transforms after the RfiMaskPipeline, too.

    Two consequences worth knowing: ``launch()`` never modifies the full-resolution INTENSITY,
    and whatever the transforms do to the downsampled intensity is discarded.
    The transforms' geometry is (nbeams, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding), so
    they are initialized with a dedispersion config that has ``zone_nfreq = zone_nfreq_coarse``. The
    pipeline's own is (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding). The downsampled
    intensity covers all ``nt_padded`` samples.

    Since the transforms work at another frequency resolution, they have globals of their own (see
    :class:`PipelineContext`): they don't see those of the enclosing pipeline, and what they create can't be
    seen outside, unless it is exported (as :class:`RfiMaskExtractor` does). So a mask filler doesn't belong in an
    RfiMaskPipeline: its output would be discarded, and later transforms would not find its variance estimates.

    An RfiMaskPipeline is itself a transform (a :class:`PipelineContainerBase`), so it is normally
    one element of a :class:`Pipeline`.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the transforms, in launch order, at the inner geometry.
    - ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the FULL-RESOLUTION geometry.
    """

    def __init__(self, transforms):
        """Create an RfiMaskPipeline.

        Parameters
        ----------
        transforms : sequence
            One or more transforms, all with the same params. The initialization tells them that the intensity has one channel per
            channel of the mask.

        Raises
        ------
        ValueError
            If the params disagree, or if a transform has ``uses_dedispersion_weights=True``: the search needs the data at
            full resolution. The initialization raises it if ``nfreq == nfreq_coarse``, or if ``nfreq_coarse`` is not a multiple of 32.
        """
        (transforms, params) = self.check_transforms(transforms)

        for t in transforms:
            if t.uses_dedispersion_weights:
                raise ValueError(f'RfiMaskPipeline: {type(t).__name__} is a part of the search (it has uses_dedispersion_weights=True), which needs'
                                 f' the data at full resolution, so it must come after the RfiMaskPipeline, not inside')
        super().__init__(params, transforms)

    def initialize_checked(self, ctx):
        (nfreq, nfreq_coarse) = (self.nfreq, self.nfreq_coarse)

        if nfreq == nfreq_coarse:
            raise ValueError(f'RfiMaskPipeline: nfreq == nfreq_coarse == {nfreq} is not supported. The'
                             f' pipeline would only copy the intensity, and would still discard the'
                             f" transforms' changes to it. Use a Pipeline if you do not need the"
                             f' downsampling')
        if nfreq_coarse % 32:
            raise ValueError(f'RfiMaskPipeline: nfreq_coarse={nfreq_coarse} must be a multiple of 32, the'
                             f' output tile of GpuWiDownsamplingKernel')

        self._downsampler = GpuWiDownsamplingKernel(nfreq // nfreq_coarse, 1, False)

        # The downsampled intensity. It is declared before the transforms are initialized, so that their scratch
        # arrays come after it.
        self.pa_i_ds = self.create_array(ctx, 'i_ds', (self.nfreq_coarse, self.nt_padded), 'float32', is_global=False, persistent=False)

        # The transforms get the downsampled data. None of them runs dedispersion kernels, so a minimal plan is enough.
        config = self.dedispersion_plan.config         # (this is a copy)
        config.zone_nfreq = config.zone_nfreq_coarse
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)

        ctx.push_scope(self.pa_i_ds)        # the transforms get another intensity, and globals of their own
        self.initialize_transforms(plan, ctx)
        ctx.pop_scope()

    def launch_checked(self, ctx):
        # Step 1 of the class docstring.
        self._downsampler.launch_masked(ctx[self.pa_i_ds], None, ctx.intensity, ctx.rfi_mask)

        # Step 2. Between push_scope() and pop_scope(), ctx.intensity is the downsampled array.
        ctx.push_scope(self.pa_i_ds)
        for t in self.transforms:
            t.launch(ctx)
        ctx.pop_scope()

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskPipeline', 'transforms': [...]}``."""
        return {'class_name': 'RfiMaskPipeline', 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Raises ValueError on a dict with the keys ``Df``, ``Dt`` or ``w_cutoff``, which an
        RfiMaskPipeline does not take, with a message that says what to do."""

        extra = [k for k in ('Df', 'Dt', 'w_cutoff') if (isinstance(d, dict) and (k in d))]
        if extra:
            raise ValueError(f'RfiMaskPipeline.from_yaml_dict: got the key(s) {extra}, which an RfiMaskPipeline'
                             f' does not take: it always downsamples from nfreq to nfreq_coarse channels, and'
                             f' not in time, and its transforms modify the same RFI mask as those outside. Delete'
                             f' these lines from the file. The chain is then the one the file described if'
                             f' Df = nfreq/nfreq_coarse, Dt = 1 and w_cutoff = 0; otherwise it cannot be expressed')

        cls.check_yaml_keys(d, ['transforms'])
        return cls(cls.transforms_from_yaml_list(d, params))

    def __repr__(self):
        return f'RfiMaskPipeline({self._repr_geometry()}, {len(self.transforms)} transform(s))'

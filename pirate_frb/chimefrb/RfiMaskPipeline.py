"""RfiMaskPipeline: run a list of chimefrb transforms at the resolution of the RFI mask.

They run on a copy of the intensity downsampled to the frequency resolution of the mask, and on
the caller's mask.

A python port of rf_pipelines::wi_sub_pipeline. See the class docstring, and Pipeline.py
for the plain (undownsampled) container.
"""

from .GpuContainerBase import GpuContainerBase
from .cpp_transforms import GpuWiDownsamplingKernel
from .utils import check_json_keys


class RfiMaskPipeline(GpuContainerBase):
    """An ordered list of transforms, run at the frequency resolution of the RFI mask.

    They run on a downsampled copy of the intensity and on the caller's mask.

    A port of rf_pipelines::wi_sub_pipeline. The old CHIME FRB search ran most of its RFI
    chain this way: at 1024 channels instead of 16384, so that 108 clippers cost a sixteenth
    of what they would at full resolution. One launch does two things:

    1. Downsample the intensity from ``nfreq`` to ``nfreq_coarse`` channels, into a scratch array, with
       :class:`GpuWiDownsamplingKernel`: each downsampled sample is the mean of the good
       samples of its ``nfreq/nfreq_coarse`` channels, or 0 if there are none. The time axis is
       not downsampled.
    2. Run the transforms, in order, on the downsampled intensity and the CALLER's mask, which
       has ``nfreq_coarse`` channels already. So whatever they mask is masked in the caller's mask.

    Two consequences worth knowing: ``launch()`` never modifies the full-resolution INTENSITY,
    and whatever the transforms do to the downsampled intensity is discarded.
    The transforms' geometry is (nbeams, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding), so
    their dedispersion config has ``zone_nfreq = zone_nfreq_coarse``. The
    pipeline's own is (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding). The downsampled
    intensity covers all ``nt_padded`` samples.

    Since the transforms work at another frequency resolution, they have globals of their own (see
    :class:`PipelineContext`): they don't see those of the enclosing pipeline, and what they create can't be
    seen outside, unless it is exported (as :class:`RfiMaskExtractor` does). So a mask filler doesn't belong in an
    RfiMaskPipeline: its output would be discarded, and later transforms would not find its variance estimates.

    An RfiMaskPipeline is itself a transform (a :class:`GpuContainerBase`), so it is normally
    one element of a :class:`Pipeline`.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the transforms, in launch order, at the inner geometry.
    - ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the FULL-RESOLUTION geometry.
    """

    def __init__(self, transforms, nfreq):
        """Create an RfiMaskPipeline.

        Parameters
        ----------
        transforms : sequence
            One or more transforms, all with the same params. Their dedispersion config has ``zone_nfreq =
            zone_nfreq_coarse``: their intensity has one channel per channel of the mask.
            ``nfreq_coarse`` must be a multiple of 32 (the output tile of GpuWiDownsamplingKernel).
        nfreq : int
            The channels of the full-resolution intensity: a multiple of ``nfreq_coarse``, and
            not equal to it. (With nothing to downsample, the pipeline would only copy the
            intensity, and discard the transforms' changes to it; a Pipeline is what to use.)

        Raises
        ------
        ValueError
            On a geometry that breaks those rules, or if a transform has ``uses_dedispersion_weights=True``: the search needs the data at
            full resolution.
        """
        (transforms, params) = self.check_transforms(transforms)       # of the transforms, with nfreq = nfreq_coarse
        (nfreq_in, nfreq_coarse) = (params.get_nfreq(), params.get_nfreq_coarse())

        for t in transforms:
            if t.uses_dedispersion_weights:
                raise ValueError(f'RfiMaskPipeline: {type(t).__name__} is a part of the search (it has uses_dedispersion_weights=True), which needs'
                                 f' the data at full resolution, so it must come after the RfiMaskPipeline, not inside')
        if nfreq_in != nfreq_coarse:
            raise ValueError(f'RfiMaskPipeline: the transforms must run at the resolution of the mask'
                             f' (nfreq == nfreq_coarse), got nfreq={nfreq_in}, nfreq_coarse={nfreq_coarse}')
        if not isinstance(nfreq, int):
            raise ValueError(f'RfiMaskPipeline: expected nfreq to be an integer, got {nfreq!r}')
        if (nfreq < 1) or (nfreq % nfreq_coarse):
            raise ValueError(f'RfiMaskPipeline: expected nfreq to be a multiple of the channels of the'
                             f' mask (nfreq_coarse={nfreq_coarse}), got nfreq={nfreq}')
        if nfreq == nfreq_coarse:
            raise ValueError(f'RfiMaskPipeline: nfreq == nfreq_coarse == {nfreq} is not supported. The'
                             f' pipeline would only copy the intensity, and would still discard the'
                             f" transforms' changes to it. Use a Pipeline if you do not need the"
                             f' downsampling')
        if nfreq_coarse % 32:
            raise ValueError(f'RfiMaskPipeline: nfreq_coarse={nfreq_coarse} must be a multiple of 32, the'
                             f' output tile of GpuWiDownsamplingKernel')

        super().__init__(params.replace_config(zone_nfreq=[nfreq]), transforms)
        self._downsampler = GpuWiDownsamplingKernel(nfreq // nfreq_coarse, 1, False)

    def declare_arrays(self, ctx):
        # The downsampled intensity. Declared before 'pos' is taken, so that the transforms' scratch arrays
        # come after it.
        self.pa_i_ds = self.add_scratch(ctx, 'i_ds', (self.nbeams, self.nfreq_coarse, self.nt_padded), 'float32')

        ctx.push_globals()              # the transforms get globals of their own
        pos = ctx.scratch_pos
        for t in self.transforms:
            ctx.scratch_pos = pos       # all transforms use the same scratch memory
            t.declare_arrays(ctx)
        ctx.pop_globals()

    def launch_checked(self, intensity, rfi_mask, ctx):
        # Steps 1-2 of the class docstring. The pipeline's stream is current
        # (GpuTransform.launch() made it so), and every launch below defaults to it.
        i_ds = ctx[self.pa_i_ds]
        self._downsampler.launch_masked(i_ds, None, intensity, rfi_mask)
        for t in self.transforms:
            t.launch(i_ds, rfi_mask, ctx)

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskPipeline', 'transforms': [...]}``."""
        return {'class_name': 'RfiMaskPipeline', 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    @classmethod
    def from_yaml_dict(cls, d, params, classes=None):
        """The inverse of :meth:`to_yaml_dict`. See :meth:`read_yaml_file` for the arguments.

        ``params`` has the FULL-RESOLUTION number of channels. The transforms get a copy with ``zone_nfreq = zone_nfreq_coarse``.

        Raises ValueError on a dict with the keys ``Df``, ``Dt`` or ``w_cutoff``, which an
        RfiMaskPipeline does not take, with a message that says what to do."""

        extra = [k for k in ('Df', 'Dt', 'w_cutoff') if (isinstance(d, dict) and (k in d))]
        if extra:
            raise ValueError(f'RfiMaskPipeline.from_yaml_dict: got the key(s) {extra}, which an RfiMaskPipeline'
                             f' does not take: it always downsamples from nfreq to nfreq_coarse channels, and'
                             f' not in time, and its transforms modify the RFI mask of the caller. Delete'
                             f' these lines from the file. The chain is then the one the file described if'
                             f' Df = nfreq/nfreq_coarse, Dt = 1 and w_cutoff = 0; otherwise it cannot be expressed')

        cls.check_yaml_keys(d, ['transforms'])
        transforms = cls.transforms_from_yaml_list(d, params.replace_config(zone_nfreq=[params.get_nfreq_coarse()]), classes)
        return cls(transforms, params.get_nfreq())

    @classmethod
    def from_json_dict(cls, d, params):
        """From a legacy rf_pipelines ``wi_sub_pipeline`` element.

        ``params`` has the FULL-RESOLUTION number of channels. The old object could be given (Df, Dt)
        directly, or as the downsampled channel count ``nfreq_out`` and the downsampled time
        resolution ``nds_out``, with 0 meaning "not given"; both spellings are resolved as the old
        bind step did. The element is refused unless it downsamples ``nfreq`` to ``nfreq_coarse``
        channels, does not downsample in time, and has ``w_cutoff = 0``, since that is the one
        thing an RfiMaskPipeline does. The old ``sub_pipeline`` is always a ``pipeline`` in
        practice; its elements become this object's transforms (skipping the inert unported ones,
        see ``chimefrb.utils``), and a bare transform is accepted as a list of one.
        """
        check_json_keys(d, 'wi_sub_pipeline', ['sub_pipeline', 'w_cutoff', 'nfreq_out', 'nds_out', 'Df', 'Dt'])
        (Df_j, Dt_j, nfreq_out, nds_out) = (int(d['Df']), int(d['Dt']), int(d['nfreq_out']), int(d['nds_out']))
        who = 'RfiMaskPipeline.from_json_dict'
        (nfreq, nfreq_coarse) = (params.get_nfreq(), params.get_nfreq_coarse())

        if min(Df_j, Dt_j, nfreq_out, nds_out) < 0:
            raise ValueError(f'{who}: Df, Dt, nfreq_out and nds_out must all be >= 0 (0 means unspecified)')
        if (Df_j == 0) and (nfreq_out == 0):
            raise ValueError(f'{who}: either nfreq_out or Df must be specified')
        if (Dt_j == 0) and (nds_out == 0):
            raise ValueError(f'{who}: either nds_out or Dt must be specified')

        if Df_j:
            Df = Df_j
            if nfreq_out and (nfreq != nfreq_out * Df):
                raise ValueError(f'{who}: nfreq={nfreq} does not match nfreq_out*Df = {nfreq_out}*{Df}')
        else:
            if nfreq % nfreq_out:
                raise ValueError(f'{who}: nfreq={nfreq} is not a multiple of nfreq_out={nfreq_out}')
            Df = nfreq // nfreq_out

        # The data arriving here are not downsampled in time, so nds_out is Dt.
        Dt = Dt_j if Dt_j else nds_out
        if nds_out and (nds_out != Dt):
            raise ValueError(f'{who}: nds_out={nds_out} does not match Dt={Dt}')

        if (nfreq % Df) or (nfreq // Df != nfreq_coarse):
            raise ValueError(f'{who}: this wi_sub_pipeline runs its transforms at nfreq/Df = {nfreq}/{Df} channels,'
                             f' but the RFI mask has nfreq_coarse={nfreq_coarse}. An RfiMaskPipeline runs its'
                             f' transforms at the resolution of the mask, so the chain cannot be read at this'
                             f' geometry; it can be read with nfreq_coarse = nfreq/Df')
        if Dt != 1:
            raise ValueError(f'{who}: this wi_sub_pipeline downsamples in time by Dt={Dt}. An RfiMaskPipeline'
                             f' runs its transforms at full time resolution, so the chain cannot be read')
        if float(d['w_cutoff']) != 0.0:
            raise ValueError(f'{who}: this wi_sub_pipeline has w_cutoff={d["w_cutoff"]}. An RfiMaskPipeline'
                             f' has no cutoff (a sample of the mask is good or masked), which is the old'
                             f' code with w_cutoff = 0, so the chain cannot be read')

        sub = d['sub_pipeline']
        if isinstance(sub, dict) and (sub.get('class_name') == 'pipeline'):
            check_json_keys(sub, 'pipeline', ['elements'])
            elements = sub['elements']
        else:
            elements = [sub]
        transforms = cls.transforms_from_json_elements(elements, params.replace_config(zone_nfreq=[nfreq_coarse]), 'sub_pipeline')

        return cls(transforms, nfreq)

    def __repr__(self):
        return (f'RfiMaskPipeline(nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_coarse={self.nfreq_coarse},'
                f' nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding},'
                f' {len(self.transforms)} transform(s))')

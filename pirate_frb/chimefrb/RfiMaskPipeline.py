"""RfiMaskPipeline: run a list of chimefrb transforms on a copy of the intensity downsampled to
the frequency resolution of the RFI mask, and on the caller's mask.

A python port of rf_pipelines::wi_sub_pipeline. See the class docstring, and Pipeline.py
for the plain (undownsampled) container.
"""

from .GpuContainerBase import GpuContainerBase
from .cpp_transforms import GpuWiDownsamplingKernel
from .utils import check_json_keys, padded_scratch_nelts


class RfiMaskPipeline(GpuContainerBase):
    """Transforms run at the frequency resolution of the RFI mask, on a downsampled copy of the
    intensity and on the caller's mask.

    A port of rf_pipelines::wi_sub_pipeline. The old CHIME FRB search ran most of its RFI
    chain this way: at 1024 channels instead of 16384, so that 108 clippers cost a sixteenth
    of what they would at full resolution. One launch does two things:

    1. Downsample the intensity from ``nfreq`` to ``nfreq_rfi`` channels, into scratch, with
       :class:`GpuWiDownsamplingKernel`: each downsampled sample is the mean of the good
       samples of its ``nfreq/nfreq_rfi`` channels, or 0 if there are none. The time axis is
       not downsampled.
    2. Run the transforms, in order, on the downsampled intensity and the CALLER's mask, which
       has ``nfreq_rfi`` channels already. So whatever they mask is masked in the caller's mask.

    Two consequences worth knowing: ``launch()`` never modifies the full-resolution INTENSITY,
    and whatever the transforms do to the downsampled intensity is discarded with the scratch.
    For the same reason, a transform that uses the variance estimates (``uses_variance_estimates``,
    see :class:`GpuTransform`), which are per channel of the full-resolution intensity, is
    refused: the pipeline itself never uses them, and its transforms are launched without them.
    The block's ``beam_id`` and ``t0`` are passed on to the transforms.
    The transforms' geometry is (nbeams, nfreq_rfi, nfreq_rfi, nt_unpadded, nt_postpadding); the
    pipeline's own is (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding). The downsampled
    intensity covers all ``nt_padded`` samples.

    An RfiMaskPipeline is itself a transform (a :class:`GpuContainerBase`), so it is normally
    one element of a :class:`Pipeline`. Like a Pipeline it holds no per-launch state (its
    transforms' persistent state is in the caller's ``pstate``, one slice each), so one
    instance may be launched on several streams at once with one scratch and one pstate per
    stream; and one ``launch()`` processes exactly one block, which the caller assembles.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the transforms, in launch order, at the inner geometry.
    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --
      the FULL-RESOLUTION geometry.
    - ``scratch_nelts`` (int) -- float32 scratch elements ``launch()`` needs: the downsampled
      intensity plus what the transforms need.
    - ``pstate_nelts`` (int) -- float32 elements of persistent state ``launch()`` needs: the
      sum of the transforms' (see :class:`GpuContainerBase`); the pipeline keeps none of its own.
    - ``uses_variance_estimates`` (bool) -- always False.
    """

    def __init__(self, transforms, nfreq):
        """Create an RfiMaskPipeline.

        Parameters
        ----------
        transforms : sequence
            One or more transforms, all with the same geometry (nbeams, nfreq_rfi, nfreq_rfi,
            nt_unpadded, nt_postpadding): their intensity has one channel per channel of the mask.
            ``nfreq_rfi`` must be a multiple of 32 (the output tile of GpuWiDownsamplingKernel).
        nfreq : int
            The channels of the full-resolution intensity: a multiple of ``nfreq_rfi``, and
            not equal to it. (With nothing to downsample, the pipeline would only copy the
            intensity, and discard the transforms' changes to it; a Pipeline is what to use.)

        Raises
        ------
        ValueError
            On a geometry that breaks those rules, or a transform with
            ``uses_variance_estimates`` (see the class docstring).
        """
        (transforms, (nbeams, nfreq_in, nfreq_rfi, nt_unpadded, nt_postpadding)) = self.check_transforms(transforms)

        if nfreq_in != nfreq_rfi:
            raise ValueError(f'RfiMaskPipeline: the transforms must run at the resolution of the mask'
                             f' (nfreq == nfreq_rfi), got nfreq={nfreq_in}, nfreq_rfi={nfreq_rfi}')
        if not isinstance(nfreq, int):
            raise ValueError(f'RfiMaskPipeline: expected nfreq to be an integer, got {nfreq!r}')
        if (nfreq < 1) or (nfreq % nfreq_rfi):
            raise ValueError(f'RfiMaskPipeline: expected nfreq to be a multiple of the channels of the'
                             f' mask (nfreq_rfi={nfreq_rfi}), got nfreq={nfreq}')
        if nfreq == nfreq_rfi:
            raise ValueError(f'RfiMaskPipeline: nfreq == nfreq_rfi == {nfreq} is not supported. The'
                             f' pipeline would only copy the intensity, and would still discard the'
                             f" transforms' changes to it. Use a Pipeline if you do not need the"
                             f' downsampling')
        if nfreq_rfi % 32:
            raise ValueError(f'RfiMaskPipeline: nfreq_rfi={nfreq_rfi} must be a multiple of 32, the'
                             f' output tile of GpuWiDownsamplingKernel')
        for (i, t) in enumerate(transforms):
            if t.uses_variance_estimates:
                raise ValueError(f'RfiMaskPipeline: transforms[{i}] ({type(t).__name__}) uses variance'
                                 f' estimates, which an RfiMaskPipeline cannot give it: its transforms run on'
                                 f' a discarded copy of the intensity downsampled to nfreq_rfi channels, and'
                                 f' bonsai_varest is per channel of the full-resolution intensity. Put it in the'
                                 f' enclosing Pipeline instead')

        # Scratch layout: the downsampled intensity, then the transforms' own scratch. The first
        # piece is padded to a 128-byte boundary (padded_scratch_nelts()), so that the second
        # starts on a cache line.
        nt_padded = nt_unpadded + nt_postpadding
        ds_nelts = nbeams * nfreq_rfi * nt_padded
        sub_offset = padded_scratch_nelts(ds_nelts)
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
                         scratch_nelts=sub_offset + self.max_scratch_nelts(transforms),
                         pstate_nelts=self.pstate_layout(transforms)[1])

        self.transforms = transforms
        self._downsampler = GpuWiDownsamplingKernel(nfreq // nfreq_rfi, 1, False)
        self._ds_shape = (nbeams, nfreq_rfi, nt_padded)
        self._ds_nelts = ds_nelts
        self._sub_offset = sub_offset

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        # Steps 1-2 of the class docstring. The pipeline's stream is current
        # (GpuTransform.launch() made it so), and every launch below defaults to it. 'bonsai_varest'
        # is empty (the pipeline's uses_variance_estimates is false), and no transform here
        # uses it, so none is passed in.
        i_ds = scratch[:self._ds_nelts].reshape(self._ds_shape)
        sub = scratch[self._sub_offset:]

        self._downsampler.launch_masked(i_ds, None, intensity, rfi_mask)
        self.launch_transforms(i_ds, rfi_mask, bonsai_varest=None, pstate=pstate, scratch=sub, beam_id=beam_id, t0=t0)

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskPipeline', 'transforms': [...]}``."""
        return {'class_name': 'RfiMaskPipeline', 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes=None, **context):
        """The inverse of :meth:`to_yaml_dict`, at the given FULL-RESOLUTION geometry; the
        transforms are built at (nbeams, nfreq_rfi, nfreq_rfi, nt_unpadded, nt_postpadding).
        ``classes`` and the reader context (``dt_sample``, ``seed``) are passed to the reader of
        each element (see :meth:`read_yaml_file`).

        Raises ValueError on a dict with the keys ``Df``, ``Dt`` or ``w_cutoff``, which an
        RfiMaskPipeline does not take, with a message that says what to do."""

        extra = [k for k in ('Df', 'Dt', 'w_cutoff') if (isinstance(d, dict) and (k in d))]
        if extra:
            raise ValueError(f'RfiMaskPipeline.from_yaml_dict: got the key(s) {extra}, which an RfiMaskPipeline'
                             f' does not take: it always downsamples from nfreq to nfreq_rfi channels, and'
                             f' not in time, and its transforms modify the RFI mask of the caller. Delete'
                             f' these lines from the file. The chain is then the one the file described if'
                             f' Df = nfreq/nfreq_rfi, Dt = 1 and w_cutoff = 0; otherwise it cannot be expressed')

        cls.check_yaml_keys(d, ['transforms'])
        # The elements are built at the INNER geometry: that is what they will be launched at.
        transforms = cls.transforms_from_yaml_list(d, nbeams, nfreq_rfi, nfreq_rfi, nt_unpadded, nt_postpadding,
                                                   classes, **context)
        return cls(transforms, nfreq)

    @classmethod
    def from_json_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """From a legacy rf_pipelines ``wi_sub_pipeline`` element, at the given FULL-RESOLUTION
        geometry.

        The old object could be given (Df, Dt) directly, or as the downsampled channel count
        ``nfreq_out`` and the downsampled time resolution ``nds_out``, with 0 meaning "not
        given"; both spellings are resolved as the old bind step did. The element is refused
        unless it downsamples ``nfreq`` to ``nfreq_rfi`` channels, does not downsample in time,
        and has ``w_cutoff = 0``, since that is the one thing an RfiMaskPipeline does. The old
        ``sub_pipeline`` is always a ``pipeline`` in practice; its elements become this
        object's transforms (skipping the inert unported ones, see ``chimefrb.utils``), and a
        bare transform is accepted as a list of one.
        """
        check_json_keys(d, 'wi_sub_pipeline', ['sub_pipeline', 'w_cutoff', 'nfreq_out', 'nds_out', 'Df', 'Dt'])
        (Df_j, Dt_j, nfreq_out, nds_out) = (int(d['Df']), int(d['Dt']), int(d['nfreq_out']), int(d['nds_out']))
        who = 'RfiMaskPipeline.from_json_dict'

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

        if (nfreq % Df) or (nfreq // Df != nfreq_rfi):
            raise ValueError(f'{who}: this wi_sub_pipeline runs its transforms at nfreq/Df = {nfreq}/{Df} channels,'
                             f' but the RFI mask has nfreq_rfi={nfreq_rfi}. An RfiMaskPipeline runs its'
                             f' transforms at the resolution of the mask, so the chain cannot be read at this'
                             f' geometry; it can be read with nfreq_rfi = nfreq/Df')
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
        transforms = cls.transforms_from_json_elements(elements, nbeams, nfreq_rfi, nfreq_rfi, nt_unpadded,
                                                       nt_postpadding, 'sub_pipeline')

        return cls(transforms, nfreq)

    def __repr__(self):
        return (f'RfiMaskPipeline(nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_rfi={self.nfreq_rfi},'
                f' nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding},'
                f' {len(self.transforms)} transform(s))')

# Pirate - Perimeter Institute RAdio Transient Engine

An experimental GPU-based fast transient search for CHORD.

% Anchor (not a heading) for the sidebar's "Tex notes" dropdown, which links
% here. A heading would pull the toctree below into a "Tex notes" section.
(tex-notes)=
Tex notes -- mathematical details of the search, in six parts:

- <a href="_static/dedispersion.pdf" target="_blank" rel="noopener">Dedispersion (PDF)</a> -- tree gridding, tree dedispersion, subband search, peak-finding, downsampled trees and early triggers, and the GPU implementation.
- <a href="_static/detrending.pdf" target="_blank" rel="noopener">Detrending (PDF)</a> -- projection detrenders: why a posterior-sample mask fill makes the RFI mask statistically invisible after a projection detrender, the joint time + frequency spline detrender (GpuJointDetrender): its splines, solver, numerics and GPU kernels; the detrender that also fills the mask (MaskFillingJointDetrender); and known numerical breakdowns.
- <a href="_static/detrending_old.pdf" target="_blank" rel="noopener">Detrending, older detrenders (PDF)</a> -- the two 1-d time detrenders (local polynomial subtraction, Kalman filter) and the 2-d (frequency-time) spline detrender, which the projection detrenders supersede.
- <a href="_static/variance_map.pdf" target="_blank" rel="noopener">Variance map (PDF)</a> -- the per-output variances used to normalize the peak-finder: their definition, the analytic and brute-force algorithms, and the theorems they rest on.
- <a href="_static/inpainting.pdf" target="_blank" rel="noopener">Inpainting (PDF)</a> -- 1-d Kalman inpainting: replacing masked samples with a fitted baseline plus simulated noise, so that downstream variances don't depend on the mask.
- <a href="_static/chimefrb.pdf" target="_blank" rel="noopener">Old CHIME pipeline (PDF)</a> -- the old CHIME FRB search, stage by stage (decoding, RFI removal, mask filling, dedispersion, peak finding, normalization), and what pirate has in place of each stage.

```{toctree}
---
maxdepth: 2
caption: User Guide
---
notes/install
notes/intro
notes/quick_start
notes/developer
notes/grouper_interface
notes/build
notes/hardware
cli
formats
python_class_reference
llm_context
```

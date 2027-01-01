# Pirate - Perimeter Institute RAdio Transient Engine

An experimental GPU-based fast transient search for CHORD.

% Anchor (not a heading) for the sidebar's "Tex notes" dropdown, which links
% here. A heading would pull the toctree below into a "Tex notes" section.
(tex-notes)=
Tex notes -- mathematical details of the search, in two documents:

- <a href="_static/pirate.pdf" target="_blank" rel="noopener">Pirate (PDF)</a> -- the stages of our CHIME pipelines; detrending (the theory of projection detrenders, how filling the RFI mask with noise makes it statistically invisible, the joint fit of splines in time and frequency, and what each detrender computes); dedispersion (tree gridding, tree dedispersion, subband search, peak-finding, downsampled trees and early triggers, and the GPU implementation); the variance map, which is used to normalize the peak-finder; the grouper; and appendices with derivations and numerical pitfalls.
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
classes/chimefrb/index
cli
formats
python_class_reference
llm_context
```

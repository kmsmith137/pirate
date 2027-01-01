# Python class reference

This section is deliberately **incomplete**. It documents the classes a TYPICAL python
caller works with -- not the whole binding surface.

A class is left out when a caller only ever receives an instance from somewhere else and
never names the type (most of the `*Params` classes, `MegaRingbuf`), or when it exists for
tests and variance studies rather than for use (`GpuSbDedispersionKernel`,
`ReferencePfSquare`). Such a class carries a short comment at its pybind11 binding, or at
its python method-injector, saying it is omitted on purpose. Being referenced from a
docstring on some other page is NOT by itself a reason to add a page here: judge by who
uses the class, not by where its name appears.

This is a judgement call about typical usage, and typical usage changes -- so revisit it
when it stops matching how callers actually write code.

The classes of the `pirate_frb.chimefrb` subpackage have their own section, [Chimefrb](classes/chimefrb/index.md).

% maxdepth is 1 on purpose. Raising it does NOT expand classes/vibe_coded/index in this
% list -- that page's own toctree is :hidden:, so it feeds the sidebar and not a parent toctree.
% All a deeper maxdepth does here is pull in each page's py:class object entry (sphinx's
% toc_object_entries, on by default since 5.2), so every class is listed twice. The sidebar
% submenu works at maxdepth 1: furo builds it from the global toctree, not from this one.

```{toctree}
---
maxdepth: 1
---
classes/vibe_coded/index
classes/Acquisition
classes/AssembledFrame
classes/AssembledFrameAllocator
classes/AssembledFrameSet
classes/BumpAllocator
classes/ChordIncoherentFile
classes/CudaStreamPool
classes/DedispersionConfig
classes/DedispersionPlan
classes/DedispersionTree
classes/FakeXEngine
classes/FileSubscriber
classes/FileWriter
classes/FrbEventList
classes/FrbGrouperClient
classes/FrbGrouperServer
classes/FrbSearchClient
classes/FrbServer
classes/FrbSifterClient
classes/FrbSnrMap
classes/FrequencySubbands
classes/GpuBowtieGrouper
classes/GpuDedisperser
classes/GpuGrouperBase
classes/GpuGrouperHistogram
classes/GrouperConfig
classes/GrouperHistogram
classes/Hardware
classes/OfflineDedisperser
classes/PrimaryTree
classes/PythonGrouper
classes/Receiver
classes/ReferenceDedisperser
classes/SimulatedFrameFactory
classes/SinglePulse
classes/SlabAllocator
classes/SnrMapFile
classes/SnrMapWriter
classes/ThreadAffinity
classes/ToyGrouper
classes/TwoStageGrouper
classes/XEngineMetadata
```

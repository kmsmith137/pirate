# pipeline

The subpackage `pirate_frb.pipeline`: chains of transforms, launched on one chunk of GPU data after another. A pipeline can be anything from RFI
removal to a whole search.

Start with [`Pipeline`](Pipeline.md), which is a list of transforms, usually read from a yaml file, and [`PipelineContext`](PipelineContext.md),
which owns the GPU arrays, and shows how to run a pipeline. To write a transform of your own, see {ref}`writing-transform`.

Nearly all transforms are in two other subpackages, which are built on this one: [vibe_coded](../vibe_coded/index.md) and
[chimefrb](../chimefrb/index.md). The section [Chimefrb](../../chimefrb.md) says what each class of the three subpackages does, and how the
classes are related. [notes/pipeline](../../notes/pipeline.md) has more about the interface that every transform follows.

```{toctree}
:maxdepth: 1

ExamplePythonTransform
Pipeline
PipelineContext
PipelineDedisperser
PipelineTransform
PipelineTransformParams
PythonTransform
RfiMaskExtractor
RfiMaskPipeline
```

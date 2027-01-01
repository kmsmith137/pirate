# vibe_coded

Exploratory code for searching data with pipelines: the pipelines themselves (`Pipeline`, `PipelineContext`, `PipelineTransform`), and the
transforms that are not ports of the old CHIME search. Most of it was written with an LLM, and not reviewed line by line.

The ports, and the programs that search CHIME's saved data, are in [chimefrb](../chimefrb/index.md), which is built on this subpackage.
This subpackage doesn't use `chimefrb`, and the rest of pirate uses neither.

The section [Chimefrb](../../chimefrb.md) says what each class of both subpackages does, and how the classes are related. To write a
transform of your own, see {ref}`writing-transform`.

```{toctree}
:maxdepth: 1

AspirationalDataWeights
AspirationalSnrmapWeights
CautiousDetrender
CautiousSnrmapWeights
ChimeDedisperser
ExamplePythonTransform
GpuNestedBoxClipper
GpuWiDownsamplingKernel
GpuWrmsKernel
IntensityVarianceEstimator
joint_spline_fit
JointDetrender
JointFitTransform
Pipeline
PipelineContainerBase
PipelineContext
PipelineTransform
PipelineTransformParams
PythonTransform
RfiMaskExtractor
RfiMaskPipeline
```

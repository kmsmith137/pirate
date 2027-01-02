# vibe_coded

The subpackage `pirate_frb.vibe_coded`: exploratory code for searching data with pipelines. It has the transforms that are not ports of the old
CHIME search. Most of it was written with an LLM, and not reviewed line by line. It is built on [pipeline](../pipeline/index.md), which has the
pipelines themselves.

The ports, and the programs that search CHIME's saved data, are in [chimefrb](../chimefrb/index.md), which is built on this subpackage.
This subpackage doesn't use `chimefrb`, and the rest of pirate uses neither.

The section [Chimefrb](../../chimefrb.md) says what each class of these subpackages does, and how the classes are related. To write a
transform of your own, see {ref}`writing-transform`.

```{toctree}
:maxdepth: 1

AspirationalDataWeights
AspirationalSnrmapWeights
CautiousDetrender
CautiousSnrmapWeights
ChimeDedisperser
GpuNestedBoxClipper
GpuWrmsKernel
IntensityVarianceEstimator
joint_spline_fit
JointDetrender
JointFitTransform
```

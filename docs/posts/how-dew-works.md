# How Dew works, from a model to kernels on the GPU

[How Dew works](../design/architecture.md) traces a full training run through Dew: from a plain Flax model and Grain dataset through the single `OuterProgram` compile seam, automatic memory-planner rung ladder, and persistent compilation cache down to native GPU execution and lossless bit-plane checkpoints.

Its companion deep dive, [Compiler, algebra, and Rime](../concepts/compiler-engine.md), walks through the engine underneath: typed e-graph saturation with untrusted HiGHS MILP extraction and Lean-proved primal/dual optimality certificates (`rime-algebra`), physics-bounded cost pricing backed by `nvgpu-lean` SASS tie-breaking and 2-second online silicon calibration (`rime-facts`), unified CuTe layout lowering and `certify_kernel` auditing (`rime-cute`, `rime-ptx`), and execution via both Stage 5 (`librime_xla.so` inside XLA:GPU) and Stage 6 (`rime_cuda` PJRT monolithic shape-polymorphic CUDA graphs).

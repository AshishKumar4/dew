# Dew roadmap

Work to complete or qualify, grouped by area. Numbers and identifiers in brackets are stable finding references. They do not imply that a reviewed branch has landed or that a runtime path has been qualified.

Correctness, contract gaps and duplicated paths come first. After those close, measure single-GPU training on every supported accelerator, then multiple GPUs and hosts. The target is 50–60% or more real-token MFU on each workload that matters; a result below 50% gets a profile and fixes for its three largest losses. Higher utilization targets and new model breadth follow that work. [Performance](performance.md) holds measurements; [design records](design/architecture.md) hold contracts.

This page groups open public references under theme subjects or, when unthemed, by area and priority.

## Kernels and performance

- GEMM cells at parity: the template the default on every NVIDIA cell. [6318, 12687, 13508, 15380, 1295, 153, 2109, 5363, 5634, 5666, 13557, 13743, 13751]
- Inference through the templates. [3424, 2031, 3602, 4044, 4045, 17573, 5385]
- One recurrence algebra, the template for every form and product, and port retirement. [10525, 13064, 2076, 3426, 3427]
- Family toolkit: resources derived and checked against ptxas, one planner, one traversal. [5665, 12699, 12889, 2987, 6010, 14189, 14190, 14210, 14493, 17056, 17057, 17175, 17177, 17302]
- The kernel challenge's lessons in the templates. [5271]
- Carried JAX fixes upstream. [5486, 10742]
- Default-mode performance, reference-aligned precision, unnecessary guards, and Blackwell low-precision throughput. [16506, 16564, 16566, 17329, 17525, 17526, 17541, 17551, 17574, 17592, 17596]
- P0 findings. [16706, 17566]
- Cached and block visibility on the template's spans. [245]
- Low-precision and decode-size GEMMs. [483, 4518]
- Performance measurements. [569, 1378]
- One attention algebra: state, visibility, hooks. [1293]
- The template beats FA2 and FA3, its resources the model's. [7190, 1299, 13509, 6216, 5284, 5285, 5293]
- Model consumers fused through the template's hooks. [1376, 3422, 14084, 16683]
- The recurrence suite's wall: every case within CI's group target. [15232, 15261]
- Derived resources: tiles, registers, residency and issued work. [17520]
- P1 findings. [17575]
- Further attention variants. [1461, 1462, 1465, 1317, 4860, 6301]
- Native TPU GEMM dispatch. [14327, 1560]
- Exact on every path, every edge and every derivative order. [6267, 2656]
- Attention tests to the testing spec's rules and native qualification. [5250]
- Attention stability: check 1 on the accurate form, finiteness on the default, everywhere. [14611, 5327]
- Recurrent layers on the template's hooks, decode and conv on the toolkit, and entering memory. [14093]
- kernel-templates.md's attention as built. [14191]
- P2 findings. [17163, 17164]
- Hand the frameworks what they do well: JAX, Flax, XLA, Optax, Orbax, Grain, cuDNN and cuBLAS. [15464]
- MoE transport, role-aware low precision and observability. [4515]
- Carried upstream fixes, deleted with their releases. [15044, 15062, 15083]
- Other findings. [16802]

## Models and interop

- A looped sparse-MoE multimodal decoder with block attention residuals and cross-pass messages: architecture, interop and serving. [17583]
- Formats read and written. [871, 2548, 2534, 2535, 13744, 17584]
- Every recurrence transition and state family. [1300, 1450, 1451, 1452, 1456, 1457, 1459, 1460, 1646]
- The suite's wall. [5478, 15245, 15248, 15253, 15254]
- Stacks, scans and looped models. [15351]
- Generalized residual-write loop refinement and continuous endpoint fields across backbones and objectives. [16804, 16805]
- P1 findings. [17601]
- The remaining releases' media towers. [851, 879]
- Looped residuals: InfiLoop on Dory. [1314]
- Every nn and interop primitive, seam, contract and derivative has one owner. [5625]

## Training and parallelism

- Time to first step: the compile path's re-derivations. [5556, 16020]
- Memory Planner Miss-Driven ≤2-Step Search, Fast XLA Sizing & Cold-Compile Elimination. [6593, 8527, 8541, 12300, 16062, 16011, 16107, 16109, 16222, 16230, 16551, 17532]
- Runtime, planning, and recovery reliability, every item answered at its cause. [12352, 16545, 17534, 17535, 17555, 17556, 17559, 17560, 17561, 17562, 17564, 17576, 17580, 17598, 17600]
- P0 findings. [16816, 16817, 17557, 17558]
- 4B Real-Token MFU Breakthrough from Existing Profiles. [11942]
- Distributed and memory training modes. [6638, 6646, 6698, 156, 873, 1306, 617]
- The first compile fits. [4090]
- Diffusion solvers on par with their sources under check 1. [13657]

## Data

- P0 findings. [16800]
- The saved data plan as recorded rules, one last version, and the resume modes. [17579, 17581]
- P1 findings. [16021]
- Training and serving efficiency. [5292]
- The shared-prefix fork as the GPU default, priced where it enters a recurrence. [5476, 5353]
- Other findings. [17597]

## RL and serving

- P0 findings. [16709]
- Looped decoders that compute only what they need: one precision policy, fast cross-pass messages, real early exit, every backbone. [17480, 17536, 17578]
- RL batch-fill and microbatch-split invariants, rollout start/evaluation compilation and RL suite cost cuts. [17291]
- Serving and RL measured where users run them. [5315, 5568]
- RL: lossless records, composed methods and real publication. [579, 729, 605]
- H-Net dynamic chunking: general recursive architecture and Cartesia presets + interop. [12389, 12390]

## Algebra

- One token layout, and every layout and placement trains and serves. [1903, 14631, 17582]
- P0 findings. [17599]
- One assertion generation: every float site on check 1, the one-draw rules and floor judges deleted. [4813, 1305, 1569, 5234, 5235, 5239]
- algebra.md and the engine agree. [17447]
- Released checkpoints judged on GPUs. [1703, 1549, 11674]
- Dory: the release qualified and its tests' oracles. [638]
- Qwix's quantized convolution from its fork alone. [783]
- The monograph's transformer pieces as configurations of the shared seams. [1404]
- Every model comparison on check 1. [2300, 5212]
- TFDS decoder identity, derived source preparation, cache close cancellation, conventional fields, prepared-dataset concatenation, and export/tokenizer contracts. [5778]

## Tutorials and docs

- Site, docs and tutorials. [846, 1565, 5465]

## CI and tooling

- The JAX fork, releases and installs. [15335, 15342, 15343, 15345, 15346, 3569, 4092, 16578, 16580]
- XLA:CPU edges. [14456, 14606]
- dew-ops: the land queue, the GPU fleet and its tier. [15773, 15400, 15403, 15404, 15406]
- CI cache reuse and wall back to the targets, against the setup trains flowed on. [16117, 17577, 17589, 17590, 17591]
- P0 findings. [16588]
- Dew's CI, test cache and compile-ahead tests. [6421, 11756, 15436, 5670, 14356]
- Delivery and verification follow-ups: CI, test suite, models and fleet. [15564, 15565, 15569, 15572, 15574, 15575, 15576, 15579, 15580, 15633]

# Dew roadmap

Work to complete or qualify, grouped by area. Numbers and identifiers in brackets are stable finding references. They do not imply that a reviewed branch has landed or that a runtime path has been qualified.

Correctness, contract gaps and duplicated paths come first. After those close, measure single-GPU training on every supported accelerator, then multiple GPUs and hosts. The target is 50–60% or more real-token MFU on each workload that matters; a result below 50% gets a profile and fixes for its three largest losses. Higher utilization targets and new model breadth follow that work. [Performance](performance.md) holds measurements; [design records](design/architecture.md) hold contracts.

This page groups open public references under theme subjects or, when unthemed, by area and priority.

## Kernels and performance

- GEMM cells at parity: the template the default on every NVIDIA cell. [1295, 153, 2109, 5363, 5623, 5634, 5666, 13557, 13562, 13588, 13743, 13751, 15242]
- One recurrence algebra, the template for every form and product, and port retirement. [2076, 3426, 3427]
- Family toolkit: resources derived and checked against ptxas, one planner, one traversal. [2987, 6010, 14179, 14189, 14190, 14210, 14311, 14370, 14462, 14493]
- The kernel challenge's lessons in the templates. [5271]
- Carried JAX fixes upstream. [5403, 5486, 10742]
- P0 findings. [14606, 15407]
- Cached and block visibility on the template's spans. [245]
- Low-precision and decode-size GEMMs. [483, 4518, 4519, 5387]
- Performance measurements. [569, 1378]
- One attention algebra: state, visibility, hooks. [1293]
- The template beats FA2 and FA3, its resources the model's. [1299, 13509, 15336, 15337, 15338, 5284, 5285, 5293]
- Inference through the templates. [3424, 2031, 3602, 4044, 4045, 5385]
- Attention tests to the testing spec's rules and native qualification. [5250, 15147, 15238, 15239, 15243, 15246, 15265, 15276]
- P1 findings. [5665, 13064, 15155, 15342, 15345, 15667]
- The recurrence suite's wall: every case within CI's group target. [15232, 15233, 15249, 15261]
- Hand the frameworks what they do well: JAX, Flax, XLA, Optax, Orbax, Grain, cuDNN and cuBLAS. [15444, 15446, 15447, 15448, 15449, 15464]
- Model consumers fused through the template's hooks. [1376, 3422, 3428, 822, 14084]
- Further attention variants. [1461, 1462, 1465, 1317, 1466]
- Native TPU GEMM dispatch. [1560]
- The JAX fork, releases and installs. [3569, 4092]
- P2 findings. [4860, 6267, 6301, 7087, 7190, 13508, 14191, 14297, 15127, 15380, 15431, 15488, 15664, 15665, 15666, 15775, 15779, 15788, 15796]
- Attention stability: check 1 on the accurate form, finiteness on the default, everywhere. [14611, 5327]
- Recurrent layers on the template's hooks, decode and conv on the toolkit, and entering memory. [14093, 14095]
- Every hand-declared derivative derived by the algebra's one binder. [15663]
- P3 findings. [6318, 12687, 12692, 12699, 12889]
- Exact on every path, every edge and every derivative order. [2656, 15315]
- MoE transport, role-aware low precision and observability. [4515]
- Other findings. [6216, 6593, 10525, 14327, 15504, 15505, 15507, 15509, 15511, 15512, 15514, 15515, 15527, 15528]
- Carried upstream fixes, deleted with their releases. [15044, 15062, 15083]

## Models and interop

- Every recurrence transition and state family. [1300, 1448, 1450, 1451, 1452, 1454, 1456, 1457, 1459, 1460, 1646]
- The suite's wall. [5478, 15148, 15245, 15248, 15253, 15254]
- P1 findings. [15351]
- P3 findings. [13744]
- The remaining releases' media towers. [851, 879]
- Formats read and written. [871, 2548, 2534, 2535]
- Looped residuals: InfiLoop on Dory. [1314]
- Every nn and interop primitive, seam, contract and derivative has one owner. [5625]
- Other findings. [15676]

## Training and parallelism

- Time to first step: the compile path's re-derivations. [5556]
- P0 findings. [12714]
- Training & Data's tests on check 1. [15401, 15402]
- 4B Real-Token MFU Breakthrough from Existing Profiles. [11942]
- Memory Planner Miss-Driven ≤2-Step Search, Fast XLA Sizing & Cold-Compile Elimination. [12465]
- CI time: every test within 120 seconds. [15125, 15163, 15241, 15252, 15255, 15256, 15268, 15272]
- P1 findings. [15240, 15257]
- Distributed and memory training modes. [156, 873, 1306, 617]
- The first compile fits. [4090]
- P2 findings. [6646, 6698, 15537]
- Diffusion solvers on par with their sources under check 1. [13657]
- P3 findings. [6638, 8527]
- Other findings. [12300]

## Data

- P1 findings. [15269]
- Training and serving efficiency. [5292]
- The shared-prefix fork as the GPU default, priced where it enters a recurrence. [5476, 5353]
- P2 findings. [8541]
- Other findings. [8792]

## RL and serving

- Serving and RL measured where users run them. [5315, 5568]
- P2 findings. [15727, 15793]
- P3 findings. [15795]
- RL: lossless records, composed methods and real publication. [579, 729, 605]
- H-Net dynamic chunking: general recursive architecture and Cartesia presets + interop. [12389, 12390]

## Algebra

- P0 findings. [15741]
- One assertion generation: every float site on check 1, the one-draw rules and floor judges deleted. [4813, 1305, 1569, 5234, 5235, 5239]
- P1 findings. [15264]
- Released checkpoints judged on GPUs. [1703, 1549, 11674]
- Dew's CI, test cache and compile-ahead tests. [5670, 14356]
- P2 findings. [15659, 15694]
- Other findings. [638]
- Qwix's quantized convolution from its fork alone. [783]
- The monograph's transformer pieces as configurations of the shared seams. [1404]
- Reference comparisons held by derived bounds. [1719]
- One token layout, and every layout and placement trains and serves. [1903]
- Every model comparison on check 1. [2300, 3722, 5212]
- TFDS decoder identity, derived source preparation, cache close cancellation, conventional fields, prepared-dataset concatenation, and export/tokenizer contracts. [5778]

## Decision

- P0 findings. [15718]
- P3 findings. [14631]

## Tutorials and docs

- Site, docs and tutorials. [846, 1565, 5465]

## CI and tooling

- P0 findings. [15335]
- dew-ops: the land queue, the GPU fleet and its tier. [15400, 15403, 15404, 15406, 15719]
- P1 findings. [15343, 15346, 15436, 15782]
- Delivery and verification follow-ups: CI, test suite, models and fleet. [15564, 15565, 15569, 15572, 15574, 15575, 15576, 15579, 15580, 15628, 15633]
- P2 findings. [15773]
- P3 findings. [6421, 11756]
- Other findings. [12352, 14456]

# Dew roadmap

Work to complete or qualify, grouped by area. Numbers and identifiers in brackets are stable finding references. They do not imply that a reviewed branch has landed or that a runtime path has been qualified.

Correctness, contract gaps and duplicated paths come first. After those close, measure single-GPU training on every supported accelerator, then multiple GPUs and hosts. The target is 50–60% or more real-token MFU on each workload that matters; a result below 50% gets a profile and fixes for its three largest losses. Higher utilization targets and new model breadth follow that work. [Performance](performance.md) holds measurements; [design records](design/architecture.md) hold contracts.

This page groups open public references under theme subjects or, when unthemed, by area and priority.

## Kernels and performance

- GEMM cells at parity: the template the default on every NVIDIA cell. [6318, 12687, 13508, 15380, 1295, 153, 2109, 5363, 5634, 5666, 13557, 13743, 13751, 17930, 17964, 20616, 20653, 20654]
- Low-precision and decode-size GEMMs. [483, 4518, 20643, 20652]
- Performance measurements. [569, 1378, 20615, 20636, 20664]
- Model consumers fused through the template's hooks. [1376, 3422, 14084, 20644, 20650, 20651]
- One recurrence algebra, the template for every form and product, and port retirement. [10525, 13064, 2076, 3426, 3427]
- Family toolkit: resources derived and checked against ptxas, one planner, one traversal. [5665, 12889, 2987, 14189, 14190, 14493, 19611]
- The kernel challenge's lessons in the templates. [5271]
- Default-mode performance, reference-aligned precision, unnecessary guards, and Blackwell low-precision throughput. [16506, 16564, 16566, 17827, 17914, 17947, 18985, 19380, 19640, 19641, 19914, 19967, 20007, 20389, 20390, 20400, 20607, 20611, 20612, 20614, 20672]
- P0 findings. [16706, 20045, 20046, 20063]
- The full November-December audit's findings, each fixed at its cause. [19717, 19718, 19721, 19723, 19724, 19726, 19728, 19729, 20348, 20393, 20394, 20609, 20665]
- Cached and block visibility on the template's spans. [245]
- One attention algebra: state, visibility, hooks. [1293]
- The template beats FA2 and FA3, its resources the model's. [7190, 1299, 13509, 6216, 5284, 5285, 5293]
- Inference through the templates. [3424, 2031, 3602, 4044, 4045, 5385]
- The JAX fork, releases and installs. [15342, 3569, 4092, 16578, 16580, 19946]
- P1 findings. [19588, 19665, 19759, 19773, 20044, 20191]
- The recurrence suite's wall: every case within CI's group target. [20658]
- Further attention variants. [1461, 1462, 1465, 1317, 4860, 6301]
- Native TPU GEMM dispatch. [14327, 1560]
- Exact on every path, every edge and every derivative order. [6267, 2656]
- Attention stability: check 1 on the accurate form, finiteness on the default, everywhere. [14611, 5327]
- Recurrent layers on the template's hooks, decode and conv on the toolkit, and entering memory. [14093]
- kernel-templates.md's attention as built. [14191]
- P2 findings. [17163, 17164]
- MoE transport, role-aware low precision and observability. [4515]
- Carried upstream fixes, deleted with their releases. [15044, 15062, 15083]

## Models and interop

- Formats read and written. [871, 2548, 2534, 2535, 13744, 20622]
- Every recurrence transition and state family. [1300, 1450, 1451, 1452, 1456, 1457, 1459, 1460, 1646]
- The suite's wall. [5478, 15245, 15248, 15253, 15254, 20661]
- Stacks, scans and looped models. [15351]
- The remaining releases' media towers. [851, 879]
- Looped residuals: InfiLoop on Dory. [1314]

## Training and parallelism

- Time to first step: the compile path's re-derivations. [5556, 16020]
- Memory Planner Miss-Driven ≤2-Step Search, Fast XLA Sizing & Cold-Compile Elimination. [6593, 8527, 8541, 12300, 16107, 16222, 16230, 16551, 20627, 20628, 20646]
- P0 findings. [16816, 16817]
- Metamorphic run flows: a run equals its saved, reloaded and restarted self. [20638]
- Training & Data's tests on check 1. [20656]
- 4B Real-Token MFU Breakthrough from Existing Profiles. [11942]
- Generalized residual-write loop refinement and continuous endpoint fields across backbones and objectives. [16805]
- Distributed and memory training modes. [6638, 6646, 6698, 156, 873, 1306, 617]
- The first compile fits. [4090]
- Diffusion solvers on par with their sources under check 1. [13657]

## Data

- P0 findings. [16800]
- The saved data plan as recorded rules, one last version, and the resume modes. [20647, 20648, 20649]
- P1 findings. [16021]
- Training and serving efficiency. [5292]
- The shared-prefix fork as the GPU default, priced where it enters a recurrence. [5476, 5353]
- Other findings. [17597]

## RL and serving

- RL: lossless records, composed methods and real publication. [729, 605, 20620, 20621, 20626, 20655, 20657]
- Serving and RL measured where users run them. [5568, 20246, 20610, 20625, 20630]
- Every nn and interop primitive, seam, contract and derivative has one owner. [20623, 5625]
- P0 findings. [16709]
- Every decoder scans: one stacked program from training to serving. [20629]
- H-Net dynamic chunking: general recursive architecture and Cartesia presets + interop. [12389, 12390]

## Algebra

- One assertion generation: every float site on check 1, the one-draw rules and floor judges deleted. [4813, 1305, 1569, 5234, 5235, 5239, 20633]
- One token layout, and every layout and placement trains and serves. [1903, 14631]
- Unified physics-guided probabilistic cost model, minimum-regret autotuner, and nvgpu-lean single source of truth. [19612, 20645, 20660]
- Attention tests to the testing spec's rules and native qualification. [20634, 20659]
- algebra.md and the engine agree. [20618]
- Released checkpoints judged on GPUs. [1703, 1549, 11674]
- Dory: the release qualified and its tests' oracles. [638]
- Qwix's quantized convolution from its fork alone. [783]
- The monograph's transformer pieces as configurations of the shared seams. [1404]
- Every model comparison on check 1. [2300, 5212]
- TFDS decoder identity, derived source preparation, cache close cancellation, conventional fields, prepared-dataset concatenation, and export/tokenizer contracts. [5778]

## Tutorials and docs

- Site, docs and tutorials. [846, 1565, 5465]

## CI and tooling

- Runtime, planning, and recovery reliability, every item answered at its cause. [12352, 16545, 19915, 19927, 20047, 20613, 20624]
- P0 findings. [16588]
- dew-ops: the land queue, the GPU fleet and its tier. [19469, 20632, 20640]
- Final post18 native wheels and Python correction. [19945]
- CI cache reuse and wall back to the targets, against the setup trains flowed on. [20635, 20641, 20642]
- Dew's CI, test cache and compile-ahead tests. [11756, 14356, 20663]
- Delivery and verification follow-ups: CI, test suite, models and fleet. [15572, 15574, 15575, 15576, 15579, 15580]
- P1 findings. [19771]
- The whole suite's wall as CI's own cost. [20662]

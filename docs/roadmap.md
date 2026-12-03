# Dew roadmap

Work to complete or qualify, grouped by area. Numbers and identifiers in brackets are stable finding references. They do not imply that a reviewed branch has landed or that a runtime path has been qualified.

Correctness, contract gaps and duplicated paths come first. After those close, measure single-GPU training on every supported accelerator, then multiple GPUs and hosts. The target is 50–60% or more real-token MFU on each workload that matters; a result below 50% gets a profile and fixes for its three largest losses. Higher utilization targets and new model breadth follow that work. [Performance](performance.md) holds measurements; [design records](design/architecture.md) hold contracts.

This page is generated from the maintainers' findings ledger as each change lands: one line per theme or finding, highest priority first, its ledger rows in brackets.

## Kernels and performance

- GEMM cells at parity: the template the default on every NVIDIA cell. [1295, 153, 2109, 5623, 5634, 5666, 13557, 13562, 13588, 13734, 13740, 13743, 13751, 14208, 15242]
- One recurrence algebra, the template for every form and product, and port retirement. [2076, 3426, 3427]
- Family toolkit: resources derived and checked against ptxas, one planner, one traversal. [2987, 6010, 14179, 14189, 14190, 14210, 14311, 14370, 14462, 14493]
- The kernel challenge's lessons in the templates. [5271]
- XLA:CPU's YNNPACK fusion drops an explicit bfloat16 rounding. [14606]
- A grouped launch's exact tuning pin keyed before its epilogue is bound reads a user's unbound hook as one marker ('unbound hook', grouped_launch.traced, row…. [15303]
- A100 (sm80) Mosaic GEMM with a hook whose sides are bf16 vectors (a [rows] row vector, a [depth] depth vector) fails to lower. [15309]
- Cached and block visibility on the template's spans. [245]
- Low-precision and decode-size GEMMs. [483, 4518, 4519]
- Performance measurements. [569, 1378]
- One attention algebra: state, visibility, hooks. [1293]
- The template beats FA2 and FA3, its resources the model's. [1299, 13509, 5284, 5285, 5293]
- Inference through the templates. [3424, 3602]
- Carried JAX fixes upstream. [5403, 10742]
- Convolution repairs above their owner. [5665]
- The recurrence template refuses the gated delta net's training on sm120. [13064]
- The recurrence suite's wall: every case within CI's group target. [14410, 14446, 15232, 15233, 15249, 15261]
- A named grouped scaled GEMM (FP8 step-scaled, MX or packed Mosaic launch, generation.chosen(grouped_matmul='mosaic')) whose hook no fragment computes (a…. [15130]
- Attention tests to the bible's §6 and §7 test rules. [15147, 15238, 15239, 15243, 15246, 15265, 15276]
- Certification fidelity for Pallas-Triton launches. [15155]
- Base escape (review of the hook-signature class, 2026-12-03). [15228]
- Model consumers fused through the template's hooks. [1376, 3422, 3428, 822, 14084]
- Further attention variants. [1461, 1462, 1465, 1317, 1466]
- Native TPU GEMM dispatch. [1560]
- Flax's dot_product_attention with force_fp32_for_softmax keeps the softmax's float32 probabilities into the PV product (a float32 output), a legitimate…. [4860]
- Attention stability: check 1 on the accurate form, finiteness on the default, everywhere. [14611, 5327]
- A forked chunked call whose readout reads the memory entering its token or weighs its own write (recurrence.Hooks.reads 'before', Hooks.own_weight: RWKV6's)…. [6267]
- Block-selected attention's other selections as mixers. [6301]
- Pallas's interpreter compiles a thread map's body once per leased CPU client. [7087]
- CuDNN's response to a non-finite K or V at a key a query does not see is unknown. [7190]
- A gathered gemm call through a narrow prologue rounds each route's operand cotangent at the prologue's dtype before the token's wide sum. [13508]
- Recurrent layers on the template's hooks, decode and conv on the toolkit, and entering memory. [14093, 14095]
- Spec-alignment pass (kernel-templates.md §4:208-211). [14191]
- The register model does not hold an H100's one-consumer gated kernel gradient. [14297]
- A query prologue held in an H100's consumers (attention_mosaic_forward._prologued) whose product reads a 16-bit operand tile against an fp32 width parameter…. [15127]
- Base escape (review of the hook-signature class). [15230]
- The JAX fork, releases and installs. [3569]
- Sm120's scaled GEMM forwards are derived at a tile their compile spills. [12687]
- Mosaic GPU async_copy's 1D bulk shortcut (jax fork, launch_context.py is_simple_contiguous_copy) clips a contiguous slice at the whole buffer's end, linearly. [12692]
- The Mosaic GPU decode merge's device bytes (merged._launch_for_block's geometry) charge each block's columns of every slice three times, once a pass, where its…. [12699]
- A Mosaic GPU kernel's reduction along a tile's rows issues its butterfly's shuffles (SHFL) and cross-lane combines, which emission does not count. [12889]
- Exact on every path, every edge and every derivative order. [2656, 15205, 15301, 15315]
- MoE transport, role-aware low precision and observability. [4515]
- The attention forward's derivation ranking does not predict its time on most cells measured. [6216]
- A 4B decision start's cold fit spends 152.8 s (template) and 162.2 s (vendor) in 12 traces of templates/report.py's certification program pulled_back…. [6593]
- Log-linear attention 6.6x fla's forward on a GH200. [10525]
- TPU GEMM VMEM follow-ups from theme 40's review. [14327]
- Carried upstream fixes, deleted with their releases. [15044, 15062, 15083]

## Models and interop

- Every recurrence transition and state family. [1300, 1448, 1450, 1451, 1452, 1454, 1457, 1459, 1460, 1646]
- The suite's wall. [5478, 14449, 14506, 15123, 15148, 15162, 15234, 15245, 15248, 15251, 15253, 15254, 15258, 15260, 15262, 15266, 15267, 15279]
- Accuracy: Gemma 3n's MobileNet tower backward in float32 is about 1.5x the reference's (torch) error from float64 on every CPU class. [15310]
- Dew's per-destination publication lock (dew._files._publishing, theme 63c) is keyed by the destination's name as given. [13744]
- The remaining releases' media towers. [851, 879]
- Formats read and written. [871, 2548]
- Looped residuals: InfiLoop on Dory. [1314]
- Every nn and interop primitive, seam, contract and derivative has one owner. [5625]
- H-Net Cartesia presets and checkpoint interop. [12390]

## Training and parallelism

- Time to first step: the compile path's re-derivations. [5556]
- A single process driving two H100s (Mesh fsdp=2, CUDA 12, driver 570.148.08, NCCL_RUNTIME_CONNECT=0, Dew's default XLA_FLAGS) deadlocks at the first execution…. [12714]
- 4B Real-Token MFU Breakthrough from Existing Profiles. [11942]
- CI time: every test within 120 seconds. [15125, 15163, 15241, 15252, 15255, 15256, 15268, 15272]
- 3.12:tests/test_step_memory_3.py#4/4 took 365 s. [15240]
- 3.12:tests/test_step_memory_4.py#3/4 took 289 s. [15257]
- Distributed and memory training modes. [156, 873, 1306, 617]
- A fact and a question for the step's owner. [6646]
- Gradients held to an update placed after the backward are parameter-sized temporaries. [6698]
- The published schedulers' walks (SourceSchedule over Diffusers' own scheduler classes, tests/test_source_schedulers.py…. [13657]
- Narrow copies at the Qwen3.5-4B decision step. [6638]
- A program compiled ahead without its GPU that holds a convolution is refused and compiled on its GPU. [8527]
- sampled_passes over a loop that chooses its passes itself. [12300]

## Data

- 3.12:tests/test_per_shard.py#test_a_kernel_runs_per_shard[gated_delta_rule-mosaic_gpu-data] took 258 s. [15269]
- Training and serving efficiency. [5292]
- The shared-prefix fork as the GPU default, priced where it enters a recurrence. [5476, 5353]
- A device-plan search whose devices hold no plan walks the whole remat/head ladder before refusing. [8541]
- The BFC bound places a step's non-aliased outputs beside its temporaries at XLA's raw sizes (memory.placed_beside: stats.output - stats.alias), where each…. [8792]

## RL and serving

- RL: lossless records, composed methods and real publication. [579, 729, 605]
- Serving and RL measured where users run them. [5315]
- H-Net general composable recursive dynamic-chunking architecture. [12389]

## Algebra

- One assertion generation: every float site on check 1, the one-draw rules and floor judges deleted. [4813, 1305, 1569, 5234, 5235]
- 3.12:tests/test_algebra_laws.py#test_every_structure_of_the_forward_is_certified took 269 s. [15264]
- Released checkpoints judged on GPUs. [1703, 11674]
- Dew's CI, test cache and compile-ahead tests. [5670, 14356]
- VLLM engine's last_loop cache diverges from its own model code past the sliding window. [638]
- The monograph's transformer pieces as configurations of the shared seams. [1404]
- Reference comparisons held by derived bounds. [1719]
- One token layout, and every layout and placement trains and serves. [1903]
- Every model comparison on check 1. [2300, 3722, 5212]
- TFDS decoder identity, derived source preparation, cache close cancellation, conventional fields, prepared-dataset concatenation, and export/tokenizer contracts. [5778]

## Decision

- A decision run's config cannot select a packed joint row. [14631]

## Tutorials and docs

- Site, docs and tutorials. [846, 1565]

## CI and tooling

- Tests/test_gpu_mesh.py and tests/test_gpu_systems.py each span three lanes' code. [6421]
- Tools that import their siblings by putting tools/ on sys.path at import time. [11756]
- Jaxlib/XLA fork (abort a GPU's NCCL cliques when an execution fails on one rank, so its peers end instead of hanging in a running collective). [12352]
- Dew sets --xla_backend_extra_options=xla_cpu_max_fusion_operands=0. [14456]

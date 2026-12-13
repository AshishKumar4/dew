"""Builders of timing cases: each `builder(cell, implementation)` returns
`(call, draw)`, a compiled call and a draw of its arguments by index.

`dense`: the dense cells of real model projections at a training step's tokens, each product a consumer
launches: the forward (x @ W) and input gradient (dy @ W.T) in bf16, and the kernel gradient (x.T @ dy) into
a training master's fp32 (`gemm_t`'s out_dtype, XLA's preferred_element_type). `implementation` is "xla"
(XLA's dot, cuBLAS) or a grouped matmul's kernel by name ("mosaic", "triton"), chosen while the call
lowers, which is when a choice acts.

    {"builder": "tools/timing_cases.py:dense", "cells": [{"shape": "llama-3-8b qkv", "product": "forward"}],
     "arms": [{"name": "xla", "implementation": "xla"}, {"name": "mosaic", "implementation": "mosaic"}]}

`fused`: a SwiGLU projection's two products with their biases and gating, through the program Dew compiles,
the algebra pass's fusion on ("pass") or off ("nopass").

    {"builder": "tools/timing_cases.py:fused", "cells": [{"shape": "qwen3.5-4b up"}],
     "arms": [{"name": "pass", "implementation": "pass"}, {"name": "nopass", "implementation": "nopass"}]}

`gated`: a model-width dense SwiGLU MLP with `GatedMLP` named `wide`, `fused` or `apart`. The arm
must take that route (a handoff is not a comparison). Its forward (cell kind `forward`) or its output
and gradients of the input and all three kernels (`train`) use one seeded draw per arm (row 1958).
A cell's `retained` residual names match the decoder rung it represents (empty unless stated).

    {"builder": "tools/timing_cases.py:gated", "cells": [{"model": "qwen3.5-4b", "kind": "train"}],
     "arms": [{"name": "fused", "implementation": "fused"}, {"name": "apart", "implementation": "apart"}]}

`experts`: a MoE model's grouped SwiGLU experts (`moe.gated_experts`, `EXPERTS`) with the gated MLP named
`fused` or `apart`, as `gated`'s arms and within its rung (`retained` likewise): the rows sorted by expert,
or read where they lie (`gathered`: the tokens, each slot's row gathered by the launch and written back at
its slot).

    {"builder": "tools/timing_cases.py:experts", "cells": [{"model": "qwen3-30b-a3b", "kind": "train"}],
     "arms": [{"name": "fused", "implementation": "fused"}, {"name": "apart", "implementation": "apart"}]}

`normed`, `swiglu`, `joined`: a standalone kernel's call at a model's width through its selector named by the
arm, each against XLA's or the projections apart (the receipts norm_swiglu's `RECEIVED` and joined's
`_join` state): the RMS norm's residual seam
(`form` "seam") or the linear attention's gated norm (`form` "gated", `heads` of their width), "pallas"
or "xla"; the SiLU product of the MLP's gate and up outputs, "pallas" or "xla"; the dense MLP's gate and
up projections (`join` "gate_up", its MLP apart) or a gated delta net's b and a gates (`join`
"delta_gates", `heads` each), "joined" or "apart". Each its forward (`kind` "forward") or its output and
its operands' gradients (`train`), one seeded draw per arm; the arm must take its route. These and `gated`
read a cell's `tokens` as its rows (a step's microbatch), `TOKENS` where it names none.

    {"builder": "tools/timing_cases.py:normed", "cells": [{"model": "qwen3.5-4b", "form": "gated",
     "heads": [32, 128], "kind": "train"}],
     "arms": [{"name": "fused", "implementation": "pallas"}, {"name": "xla", "implementation": "xla"}]}

`stepped`: a perf gate step case's training step, compiled and run as a run's step is, with the
default rule sets (`every`), one excluded (`without <set>`), or one dev-time set enabled
(`with <set>`). A receipt compares an actual executable change against the same-session A/A.

    {"builder": "tools/timing_cases.py:stepped", "cells": [{"case": "step lm-dense 4x1024"}],
     "arms": [{"name": "every", "implementation": "every"},
              {"name": "without linear", "implementation": "without linear"}]}

A cell's `objective` trains the case's decoder by another objective (`benchmark_cases.Case`'s
`decoder_objective`: "dpo", "grpo").

`flowed`: a GPU model flow's program (tests/model_flows.py's `FLOWS`, its training step or decode loop) on
the routes Dew takes for it on this GPU, compiled and run as Dew compiles a program, under every registered
rule set or without one, as `stepped`'s arms. Each arm's env is the flow's variant: its XLA flags in
XLA_FLAGS (`lane_environment.REPEATABLE_GPU_FLAGS` for a lane's flow, `USERS_GPU_FLAGS` for a user's, which
Dew's import joins to its own, `model_flows.flow_flags`) and its matmul precision in
JAX_DEFAULT_MATMUL_PRECISION (`Flow.precision`: "highest" for a lane's flow, unset for a user's); a worker of
another variant is refused (`model_flows.WrongProcess`). A lane's flow:

    {"builder": "tools/timing_cases.py:flowed", "cells": [{"flow": "delta attention (KDA)", "kind": "train"}],
     "arms": [{"name": "every", "implementation": "every", "env": LANE},
              {"name": "without linear", "implementation": "without linear", "env": LANE}]}

with LANE = {"XLA_FLAGS": f"--xla_gpu_deterministic_ops=true {TRITON} --xla_gpu_autotune_level=0",
"JAX_DEFAULT_MATMUL_PRECISION": "highest"}, TRITON tests/lane_environment.py's DETERMINISTIC_TRITON (the
lane's Triton GEMMs as upstream XLA keeps them under deterministic ops); a user's flow's arms take
{"XLA_FLAGS": "--xla_gpu_deterministic_ops=false --xla_gpu_autotune_level=0"}.
"""
import atexit
import contextlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

TOKENS = 8192
"""A training step's tokens per projection (2 x 4096)."""

DENSE = {
    "llama-3-8b qkv": (4096, 6144),
    "llama-3-8b o": (4096, 4096),
    "llama-3-8b gate_up": (4096, 28672),
    "llama-3-8b down": (14336, 4096),
    "qwen3-8b gate_up": (4096, 24576),
    "qwen3-8b down": (12288, 4096),
    "qwen3-32b qkv": (5120, 10240),
    "qwen3-32b gate_up": (5120, 51200),
    "qwen3-32b down": (25600, 5120),
    "llama-3-70b down": (28672, 8192),
    "qwen3.5-4b up": (2560, 9216),
    "qwen3.5-4b down": (9216, 2560),
    "qwen3.5-4b key": (2560, 1024),
}
"""Each projection's width in and width out (its weight's shape)."""

EXPERTS = {
    "qwen3-30b-a3b": (2048, 768, 128, 8),
    "qwen3-235b-a22b": (4096, 1536, 128, 8),
}
"""Each MoE model's expert layer: its width, an expert's hidden width, its experts and the experts each token
takes."""


def _products(implementation: str) -> dict:
    """Each product's function of (x, w, dy): XLA's dot, or the GEMM template through its launch by name."""
    if implementation == "xla":
        return {"forward": lambda x, w, dy: jnp.dot(x, w),
                "input_gradient": lambda x, w, dy: jnp.dot(dy, w.T),
                "kernel_gradient": lambda x, w, dy: jnp.dot(x.T, dy, preferred_element_type=jnp.float32)}
    from dew.nn.kernels import gemm

    return {"forward": lambda x, w, dy: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16),
            "input_gradient": lambda x, w, dy: gemm.gemm(dy, w, None, transpose_rhs=True,
                                                          out_dtype=jnp.bfloat16),
            "kernel_gradient": lambda x, w, dy: gemm.gemm_t(x, dy, None, out_dtype=jnp.float32)}


def dense(cell: dict, implementation: str) -> tuple:
    """`cell`'s product (`cell["product"]`) at its shape (`cell["shape"]`, `DENSE`), compiled for
    `implementation` at the template's tile the cell names where it names one (`_pinned`), and its one draw
    of inputs (seed 0)."""
    from dew.nn.kernels import generation

    width_in, width_out = DENSE[cell["shape"]]
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(TOKENS, width_in)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(width_in, width_out)) / np.sqrt(width_in), jnp.bfloat16)
    dy = jnp.asarray(rng.normal(size=(TOKENS, width_out)), jnp.bfloat16)
    chosen = (generation.chosen() if implementation == "xla"
              else generation.chosen(grouped_matmul=implementation))
    with chosen, _pinned(cell):
        compiled = jax.jit(_products(implementation)[cell["product"]]).lower(x, w, dy).compile()
    return compiled, lambda index: (x, w, dy)


def _pinned(cell: dict):
    """The template's tile a dense cell names (`tile`: `[block_m, block_n, block_k]`, a TPU core's two-slot
    ring), pinned for its product's launch while it lowers; none where it names none."""
    if "tile" not in cell:
        return contextlib.nullcontext()
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    block_m, block_n, block_k = cell["tile"]
    launch = grouped_matmul.MosaicTgmm if cell["product"] == "kernel_gradient" else grouped_matmul.MosaicGmm
    return tuning.pinned({launch: tiling.Tiles(block_m, block_n, block_k, 2, 1, family="mxu")})


def fused(cell: dict, implementation: str) -> tuple:
    """A SwiGLU projection at `cell`'s shape (`cell["shape"]`, `DENSE`: each of its gate and up products),
    each product with its bias, silu(x @ W_gate + b_gate) * (x @ W_up + b_up), compiled as Dew compiles a
    program (`dew.nn.kernels.options.program`) under the GEMM template's launch (grouped_matmul
    "mosaic"), the algebra pass on (`implementation` "pass": each product fused with its consumers where
    the template takes them, `dew.algebra.fusion`) or off ("nopass"), and its one draw of inputs (seed 0).
    The pass acts as the program traces, so every call holds its switch."""
    from dew.algebra.program import passes
    from dew.nn.kernels import generation
    from dew.nn.kernels.options import program

    width_in, width_out = DENSE[cell["shape"]]
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(TOKENS, width_in)), jnp.bfloat16)
    weights = [jnp.asarray(rng.normal(size=(width_in, width_out)) / np.sqrt(width_in), jnp.bfloat16)
               for _ in range(2)]
    biases = [jnp.asarray(rng.normal(size=(width_out,)), jnp.bfloat16) for _ in range(2)]
    inputs = (x, weights[0], biases[0], weights[1], biases[1])

    def swiglu(x, w_gate, b_gate, w_up, b_up):
        return jax.nn.silu(jnp.dot(x, w_gate) + b_gate) * (jnp.dot(x, w_up) + b_up)

    compiled = program(swiglu)

    def call(*arguments):
        with passes(on=implementation == "pass"), generation.chosen(grouped_matmul="mosaic"):
            return compiled(*arguments)

    jax.block_until_ready(call(*inputs))
    return call, lambda index: inputs


def gated(cell: dict, implementation: str) -> tuple:
    """The model's dense SwiGLU layer with a named MLP route, compiled at a production width."""
    choices = {"grouped_matmul": "mosaic"} if implementation == "fused" else {}
    return _mlp(cell, "gated_mlp", implementation, {"gated_mlp": implementation, **choices})


def experts(cell: dict, implementation: str) -> tuple:
    """`cell["model"]`'s grouped SwiGLU experts (`EXPERTS`, `moe.gated_experts`) over the cell's tokens
    (`_rows`), each routed to `top_k` experts drawn apart (seed 0), the slots sorted by expert as the local
    dispatch sorts them: the tokens' rows sorted so before the timed call, or the tokens read where they lie
    (`cell["gathered"]`, `moe.Gathered`: each slot's row gathered by the launch, the output written at its
    slot), the same seeded tokens either way. The gated MLP named `implementation` ("fused": the paired
    product's epilogue the gated product and the down product's prologue it; "apart"), the arm refused where
    it takes another route, as `gated`'s; the routing held fixed, so a "train" cell's gradients are its rows'
    (or tokens') and its three kernel stacks'. Within a decoder's rung, as `gated`'s MLP is: nothing
    recomputed, the cell's `retained` names kept (`moe.gated_experts` keeps the formed gated product for the
    down kernel gradient where the rung keeps it, `gated_mlp.kept_gated_product`)."""
    from dew.nn import moe
    from dew.nn.residuals import recomputing

    width, hidden, count, top_k = EXPERTS[cell["model"]]
    rng = np.random.default_rng(0)
    chosen = np.argsort(rng.random((_rows(cell), count)), axis=-1)[:, :top_k].ravel()
    order = np.argsort(chosen, kind="stable").astype(np.int32)
    sizes = jnp.asarray(np.bincount(chosen, minlength=count), jnp.int32)
    rows = jnp.asarray(order // top_k)
    keys = jax.random.split(jax.random.key(0), 4)
    tokens = jax.random.normal(keys[0], (_rows(cell), width), jnp.bfloat16)
    shapes = ((count, width, hidden), (count, width, hidden), (count, hidden, width))
    stacks = tuple((jax.random.normal(key, shape) * shape[1] ** -0.5).astype(jnp.bfloat16)
                   for key, shape in zip(keys[1:], shapes, strict=True))
    slots = jnp.asarray(order)

    def gathered(x, gate, up, down):
        return moe.gated_experts(moe.Gathered(x, rows, slots), gate, up, down, sizes, jnp.bfloat16, "auto",
                                 None, "swiglu", None, scatter=slots)

    def sorted_rows(x, gate, up, down):
        return moe.gated_experts(x, gate, up, down, sizes, jnp.bfloat16, "auto", None, "swiglu", None)

    layer, x = (gathered, tokens) if cell.get("gathered") else (sorted_rows, tokens[rows])
    choices = {"grouped_matmul": "mosaic"} if implementation == "fused" else {}
    with recomputing((), retained=tuple(cell.get("retained", ()))):
        return _taken(cell, layer, (x, *stacks), rng, "gated_mlp", implementation,
                      {"gated_mlp": implementation, **choices})


def _mlp(cell: dict, choice: str, implementation: str, choices: dict) -> tuple:
    """`cell["model"]`'s dense SwiGLU layer at the cell's rows (`_rows`), its routes named by `choices`
    (`generation.chosen`), the arm `choice`'s route `implementation` (`_taken`)."""
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import recomputing

    hidden, width = DENSE[f"{cell['model']} down"]
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(_rows(cell), width)), jnp.bfloat16)
    kernels = tuple(jnp.asarray(rng.normal(size=shape) / np.sqrt(shape[0]), jnp.bfloat16)
                    for shape in ((width, hidden), (width, hidden), (hidden, width)))
    params = {f"{name}_proj": {"kernel": kernel}
              for name, kernel in zip(("gate", "up", "down"), kernels, strict=True)}
    layer = GatedMLP(hidden_features=hidden, out_features=width, activation="swiglu", dtype=jnp.bfloat16)
    with recomputing((), retained=tuple(cell.get("retained", ()))):
        return _taken(cell, layer.apply, ({"params": params}, x), rng, choice, implementation, choices)


EPSILON = 1e-6
"""A norm's epsilon, its models' own."""


def _rows(cell: dict) -> int:
    """The rows a cell's call reads: its `tokens` where it names them (a training step's microbatch), else
    `TOKENS`."""
    return int(cell.get("tokens", TOKENS))


def normed(cell: dict, implementation: str) -> tuple:
    """`cell["model"]`'s RMS norm at the cell's rows (`_rows`) through its selector named `implementation`
    ("pallas", the fused kernel; "xla"): the residual seam (`form` "seam": the stream's add and its norm over
    the model's width, its weight offset by one, its statistics fp32, a decoder's pre-norm's) or the linear
    attention's gated norm (`form` "gated": `cell["heads"]`, their count and width, a SiLU gate): bf16 rows
    and gates, the weight an fp32 master as the norms store it (`RMSNorm`, `RMSNormGated`), which the fused
    kernel's plan reads and its gradient keeps."""
    from dew.nn import norms

    width, rows = DENSE[f"{cell['model']} down"][1], _rows(cell)
    rng = np.random.default_rng(0)

    def drawn(*shape, scale=1.0, dtype=jnp.bfloat16):
        return jnp.asarray(rng.normal(size=shape) * scale, dtype)

    def seam(x, branch, scale):
        return norms.stream_rms_normalized(x, branch, scale, EPSILON, jnp.bfloat16, True, False, True,
                                           implementation=implementation)

    def gated_norm(x, gate, scale):
        return norms.gated_rms_normalized(x, gate, scale, EPSILON, jnp.bfloat16, "silu",
                                          implementation=implementation)

    if cell["form"] == "seam":
        operands = (drawn(rows, width), drawn(rows, width), drawn(width, scale=0.1, dtype=jnp.float32))
        return _taken(cell, seam, operands, rng, "rms_norm", implementation)
    heads, head = cell["heads"]
    operands = (drawn(rows, heads, head), drawn(rows, heads, head),
                drawn(head, scale=0.1, dtype=jnp.float32) + 1)
    return _taken(cell, gated_norm, operands, rng, "rms_norm", implementation)


def swiglu(cell: dict, implementation: str) -> tuple:
    """`cell["model"]`'s SiLU product of its MLP's gate and up outputs (the cell's rows, `_rows`, of its
    hidden width, bf16) through its selector named `implementation` ("pallas", the fused kernel; "xla")."""
    from dew.nn import activations

    hidden = DENSE[f"{cell['model']} down"][0]
    rng = np.random.default_rng(0)
    operands = tuple(jnp.asarray(rng.normal(size=(_rows(cell), hidden)), jnp.bfloat16) for _ in range(2))
    product = activations.gated_product("swiglu", implementation=implementation)
    return _taken(cell, product, operands, rng, "swiglu", implementation)


def joined(cell: dict, implementation: str) -> tuple:
    """A join's projections of one input through its selector named `implementation` ("joined": one GEMM of
    their kernels; "apart"): `cell["model"]`'s dense MLP's gate and up (`join` "gate_up", the MLP's own route
    apart), or a gated delta net's b and a gates over the cell's rows (`_rows`) of the model's width (`join`
    "delta_gates", `cell["heads"]` each, their kernels fp32 masters as a training run's)."""
    from flax import linen as nn

    from dew.nn.dense import Dense
    from dew.nn.joined import joined_dense, joins
    from dew.nn.kernels.generation import Choice

    if cell["join"] == "gate_up":
        return _mlp(cell, "gate_up", implementation, {"gated_mlp": "apart", "gate_up": implementation})

    class Gates(nn.Module):
        """A gated delta net's b and a gates (`dew.nn.linear`'s), joined where the join's selector says, each
        returned apart as the layer reads them."""

        heads: int

        def setup(self):
            self.b = Dense(self.heads, use_bias=False, dtype=jnp.bfloat16)
            self.a = Dense(self.heads, use_bias=False, dtype=jnp.bfloat16)

        def __call__(self, x):
            gates = (self.b, self.a)
            if joins(gates, Choice.DELTA_GATES, x):
                b, a = jnp.moveaxis(joined_dense(x, gates, axis=-1), -1, 0)
                return b, a
            return self.b(x), self.a(x)

    width = DENSE[f"{cell['model']} down"][1]
    layer = Gates(cell["heads"])
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(_rows(cell), width)), jnp.bfloat16)
    params = layer.init(jax.random.key(0), x[:1])
    return _taken(cell, layer.apply, (params, x), rng, "delta_gates", implementation,
                  {"delta_gates": implementation})


def _differentiated(function, operands: tuple, kind: str, rng) -> tuple:
    """`function` and its arguments for a cell's `kind`: `function` over `operands` ("forward"), or its output
    and its operands' gradients at a seeded draw (`rng`) of its output's cotangent, an argument beside them
    ("train")."""
    if kind == "forward":
        return function, operands
    cotangent = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(size=leaf.shape), leaf.dtype),
                             jax.eval_shape(function, *operands))

    def trained(*arguments):
        out, pulled = jax.vjp(function, *arguments[:-1])
        return out, pulled(arguments[-1])

    return trained, (*operands, cotangent)


def _taken(cell: dict, function, operands: tuple, rng, choice: str, implementation: str,
           choices: dict | None = None) -> tuple:
    """`cell`'s `function` over `operands` for its kind (`_differentiated`, its cotangent drawn from `rng`),
    compiled, and its draw: its output's type read and its call lowered under `choices`
    (`generation.chosen`) and any scope the caller holds, its routes those of the timed lowering alone. The
    arm is refused where `choice`'s route is not `implementation`: a handoff is not a comparison. Its routes
    are logged by cell, as a receipt reads them."""
    from dew.nn.kernels import generation

    with generation.chosen(**(choices or {})):
        timed, arguments = _differentiated(function, operands, cell["kind"], rng)
        with generation.routes() as routes:
            lowered = jax.jit(timed).lower(*arguments)
    taken = {route.kernel for route in routes if route.choice == choice}
    if taken != {implementation}:
        raise ValueError(f"{choice} {cell}: arm {implementation!r} cannot be timed as {taken}")
    print(f"{choice} {cell}: {implementation} routes: {[(r.choice, r.kernel) for r in routes]}",
          file=sys.stderr)
    return lowered.compile(), lambda index: arguments


def stepped(cell: dict, implementation: str) -> tuple:
    """`cell["case"]`'s training step (tools/perf_gate.py's `STEP_CASES`) as a run compiles and runs it
    (`benchmark_models.compiled_step`, on its first batch each call), under the algebra pass with every
    registered rule set (`implementation` "every") or without the one it names ("without <set>",
    `dew.algebra.program.passes`' `without`): each call steps the state the last left, its loss the output.
    The pass acts as the program traces, so its compile and every call hold its switch; the step's batches
    stay placed for the worker's life, the block that placed them closed at its exit."""
    from benchmark_cases import Case
    from benchmark_models import build_trainer, compiled_step
    from perf_gate import STEP_CASES

    objective = {"decoder_objective": cell["objective"]} if "objective" in cell else {}
    case = Case(**STEP_CASES[cell["case"]], **objective)
    placed = contextlib.ExitStack()
    with _algebra_arm(implementation):
        step = placed.enter_context(compiled_step(case, build_trainer(case), fixed_batch=True))
    state = [step.state]

    def call():
        with _algebra_arm(implementation):
            state[0], loss, _ = step.step(state[0])
        return loss

    # The block that placed the step's batches, held for the worker process's life and closed at its exit,
    # before the interpreter tears its modules down.
    atexit.register(placed.close)
    jax.block_until_ready(call())
    return call, lambda index: ()


@contextlib.contextmanager
def _algebra_arm(implementation: str):
    """Keep the normal rule sets, leave one out, or add only the named development set."""
    from dew.algebra.program import passes
    from dew.algebra.rules import enabling_dev

    if implementation.startswith("with "):
        with enabling_dev(implementation.removeprefix("with ")):
            yield
        return
    without = () if implementation == "every" else (implementation.removeprefix("without "),)
    with passes(without=without):
        yield


def flowed(cell: dict, implementation: str) -> tuple:
    """`cell["flow"]`'s program of `cell["kind"]` (tests/model_flows.py: its training step or its decode
    loop, Dew's arm), on the routes Dew takes for it on this GPU, compiled on it as Dew compiles a program
    (`dew.nn.kernels.options.program`), under the algebra pass with every registered rule set
    (`implementation` "every") or without the one it names ("without <set>"), and its first draw of inputs
    (`Flow.draw`), in a worker of the flow's variant (its arm's env, the module's docstring), which it
    refuses otherwise (`model_flows.held_process`). The pass acts as the program traces, so every call holds
    its switch."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import model_flows

    from dew.nn.kernels.options import program

    flow = model_flows.flow_named(cell["flow"])
    model_flows.held_process(flow)
    flat, _ = model_flows.programs_of(flow)[f"{cell['kind']} dew"]
    # The program's arguments: the parameters' leaves and the draw's inputs (`programs_of`'s order), a token
    # flow's ids or a diffusion flow's latents, times and targets.
    inputs = jax.device_put(jax.tree.leaves(flow.draw(0)))
    compiled = program(flat)

    def call(*arguments):
        with _algebra_arm(implementation):
            return compiled(*arguments)

    jax.block_until_ready(call(*inputs))
    return call, lambda index: inputs

"""Decode Check-1 matrix: dense and paged serving decode parity across
generations, layouts, head shapes, hooks, dtypes, and kernels."""

import contextlib

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from arm_store import ShapedAlike
from attention_oracle import traced_attention_terms
from kernel_matrix import AXES, head_shapes, matrix_cell, ran_alone
from reference_error import assert_as_exact

from dew.nn import attention_kernels
from dew.nn.attention import attention_case, scaled_dot_product_attention
from dew.nn.kernels import generation, selection
from dew.nn.kv_cache import PAGED, KVCache, KVSpec, KVStore, PagedCase

ROWS, CAPACITY, PAGE = 4, 512, 16
LENGTHS = (1, 63, 300, 512)
CHOICES = frozenset({"decode", "paged_decode", "attention_mainloop", "merge"})
KERNELS = {"decode": frozenset({"cudnn", "template"}),
           "paged_decode": frozenset({"triton", "template", "tpu"})}
CAP = 30.0
SEEDS = 8
HEADS = {"gqa-16-8": (16, 8), "mha-8": (8, 8)}


def _choice(case: dict[str, str]) -> str:
    return "decode" if case["layout"] == "dense" else "paged_decode"


def _hooks(case: dict[str, str], sinks):
    return {"softcap": CAP if case["hook"] == "softcap" else None,
            "sinks": sinks if case["hook"] == "sinks" else None}


def _precision(case: dict[str, str]):
    return jax.default_matmul_precision(None) if case["generation"] == "v5e" else contextlib.nullcontext()


def supported(case: dict[str, str]) -> bool:
    heads, kv_heads, width, dtype = head_shapes(case, HEADS)
    with generation.assumed(case["generation"]), _precision(case):
        if case["layout"] == "dense":
            query = jnp.zeros((ROWS, 1, heads, width), dtype)
            key = jnp.zeros((ROWS, CAPACITY, kv_heads, width), dtype)
            sinks = jnp.zeros((heads,), jnp.float32)
            called = attention_case(query, key, key_value_seq_lengths=jnp.asarray(LENGTHS, jnp.int32),
                                    **_hooks(case, sinks))
            op, called = attention_kernels.DECODE, called if attention_kernels.decodes(called) else None
        else:
            op = PAGED
            called = PagedCase(heads=heads, kv_heads=kv_heads, head_dim=width, value_dim=width, dtype=dtype,
                               pool=dtype, page_size=PAGE, quantized=None, groups=1, head_shards=1,
                               softcap=CAP if case["hook"] == "softcap" else None, arithmetic=False,
                               named="auto", rows=ROWS, queries=1, keys=CAPACITY,
                               sinks=case["hook"] == "sinks")
        if called is None or case["kernel"] not in KERNELS[_choice(case)]:
            return False
        try:
            return selection.select(op, called, case["kernel"]).kernel == case["kernel"]
        except selection.KernelRefused:
            return False
        except selection.Unlowerable as unlowered:
            return unlowered.kernel == case["kernel"]


class _Paged(nn.Module):
    softcap: float | None

    @nn.compact
    def __call__(self, key, value, query, lengths, sinks):
        rows, _, kv_heads, width = key.shape
        store = KVStore.open(self, KVSpec(KVCache(page_size=PAGE), rows, CAPACITY, kv_heads, width,
                                          key.dtype))
        if not self.has_variable("cache", "written"):
            self.variable("cache", "written", lambda: True)
            return None
        store.write(key, value, jnp.broadcast_to(jnp.arange(CAPACITY), (rows, CAPACITY)))
        kernel = store.paged_kernel(query, softcap=self.softcap, arithmetic=False, named="auto",
                                    sinks=sinks is not None)
        assert kernel is not None
        return store.decode(query, lengths, kernel, self.softcap, sinks=sinks)


def _step(case: dict[str, str], *, reference: bool):
    lengths = np.asarray(LENGTHS, np.int32)

    def step(*operands):
        if reference:
            return stepped(*operands)
        with generation.chosen(**{_choice(case): case["kernel"]}):
            return stepped(*operands)

    def stepped(query, key, value, dout, sinks):
        hooks = _hooks(case, sinks)
        if case["layout"] == "paged" and not reference:
            paged = _Paged(hooks["softcap"])
            cache = paged.init(jax.random.key(0), key, value, query[:, 0], lengths, hooks["sinks"])["cache"]
            return (paged.apply({"cache": cache}, key, value, query[:, 0], lengths, hooks["sinks"],
                                mutable=["cache"])[0][:, None],)

        def attended(q, k, v):
            return scaled_dot_product_attention(q, k, v, key_value_seq_lengths=lengths,
                                                implementation="reference" if reference else "auto", **hooks)

        if case["layout"] == "paged":
            return (attended(query, key, value),)
        out, pull = jax.vjp(attended, query, key, value)
        return (out, *pull(dout.astype(out.dtype)))

    return step


def _terms(case: dict[str, str]):
    keep = (np.arange(CAPACITY)[None, :] < np.asarray(LENGTHS)[:, None])[:, None, None, :]

    def terms(query, key, value, dout, sinks):
        hooks = _hooks(case, sinks)
        with jax.enable_x64(new_val=True):
            sunk = None if hooks["sinks"] is None else jnp.asarray(hooks["sinks"], jnp.float64)
            out, dq, dk, dv, *_ = traced_attention_terms(query, key, value, dout, keep, sinks=sunk,
                                                         softcap=hooks["softcap"])
        return (out,) if case["layout"] == "paged" else (out, dq, dk, dv)

    return terms


def _drawn(case: dict[str, str]):
    heads, kv_heads, width, dtype = head_shapes(case, HEADS)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 5)
        query, dout = (jax.random.normal(stream, (ROWS, 1, heads, width), dtype) for stream in streams[:2])
        key, value = (jax.random.normal(stream, (ROWS, CAPACITY, kv_heads, width), dtype)
                      for stream in streams[2:4])
        return query, key, value, dout, jax.random.normal(streams[4], (heads,), jnp.float32)

    return draw


CASES = (
    ('sm90', 'dense', 'mha-8', 'plain', 'float32', '64', 'template'),
    ('sm80', 'dense', 'gqa-16-8', 'softcap', 'float32', '128', 'template'),
    ('sm90', 'paged', 'gqa-16-8', 'sinks', 'bfloat16', '64', 'triton'),
    ('sm80', 'paged', 'mha-8', 'sinks', 'float16', '64', 'template'),
    ('sm90', 'dense', 'gqa-16-8', 'sinks', 'float16', '128', 'template'),
    ('sm80', 'dense', 'mha-8', 'plain', 'bfloat16', '64', 'cudnn'),
    ('sm90', 'paged', 'mha-8', 'softcap', 'bfloat16', '128', 'triton'),
    ('sm90', 'dense', 'mha-8', 'plain', 'float16', '128', 'cudnn'),
    ('sm90', 'paged', 'gqa-16-8', 'plain', 'bfloat16', '64', 'template'),
    ('sm80', 'dense', 'gqa-16-8', 'softcap', 'bfloat16', '64', 'template'),
    ('sm80', 'paged', 'gqa-16-8', 'plain', 'bfloat16', '64', 'triton'),
    ('sm90', 'dense', 'gqa-16-8', 'sinks', 'float32', '64', 'template'),
    ('sm90', 'dense', 'gqa-16-8', 'softcap', 'float16', '64', 'template'),
    ('v5e', 'paged', 'gqa-16-8', 'plain', 'bfloat16', '128', 'tpu'),
    ('v5e', 'paged', 'mha-8', 'softcap', 'bfloat16', '128', 'tpu'),
)


@matrix_cell("decode", CASES)
def a_decode_step_is_on_par(case: tuple[str, ...]) -> None:
    named = dict(zip(AXES["decode"], case, strict=True))
    with _precision(named), generation.routes() as routes:
        assert_as_exact(jax.jit(_step(named, reference=False)), jax.jit(_step(named, reference=True)),
                        _drawn(named), "-".join(case), seeds=SEEDS, terms=_terms(named))
    ran_alone(routes, (_choice(named), named["kernel"]), CHOICES, ("xla", "reference"))


def per_shard(choice: str, kernel: str) -> dict:
    from flax import linen as nn
    from jax.sharding import PartitionSpec
    from sharded import Shard

    from dew.mesh import DEFAULT_RULES

    layout = "dense" if choice == "decode" else "paged"
    cases = [dict(zip(AXES["decode"], case, strict=True)) for case in CASES
             if case[1] == layout and case[-1] == kernel]
    if not cases:
        return {}
    case = next((c for c in cases if c["generation"] == "sm90"), cases[0])

    def specs(mesh) -> list:
        del mesh
        heads = PartitionSpec(None, None, "tensor")
        return [heads, heads, heads, heads, PartitionSpec("tensor")]

    @contextlib.contextmanager
    def shard_context():
        with nn.logical_axis_rules(DEFAULT_RULES), _precision(case):
            yield

    return {"tensor": Shard(_step(case, reference=False), _drawn(case), specs, _step(case, reference=True),
                            SEEDS, "tensor", context=shard_context, target=case["generation"])}


def assert_paged_decode_on_par(model, label: str, *, seeds: int, steps: int = 8, ref_impl: str = "auto"):
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kv_cache import KVCache

    def decoded(layout, dtype, implementation="auto"):
        def run(params, tokens):
            decoder = model(layout, dtype)
            found, cache = [], decoder.apply(params, 2, method=CausalTransformer.init_cache,
                                             mutable=["cache"])[1]["cache"]
            for step in range(tokens.shape[1]):
                logits, updated = decoder.apply({**params, "cache": cache},
                                                tokens[:, step:step + 1], decode=True, mutable=["cache"])
                cache = updated["cache"]
                found.append(logits.astype(jnp.promote_types(logits.dtype, jnp.float32)))
            return jnp.stack(found)

        compiled = jax.jit(run)
        if implementation == "auto":
            return compiled

        def on_kernel(params, tokens):
            with generation.chosen(attention=implementation):
                return compiled(params, tokens)

        return on_kernel

    initialized = jax.jit(model(KVCache(), "bfloat16").init)

    @ShapedAlike
    def draw(seed):
        tokens = jax.random.randint(jax.random.key(seed), (2, steps), 0, 64)
        return initialized(jax.random.key(seed + 1000), tokens), tokens

    assert_as_exact(decoded(KVCache(page_size=16), "bfloat16"),
                    decoded(KVCache(), "bfloat16", ref_impl), draw, label,
                    seeds=seeds, truth_fn=decoded(KVCache(), "float64", "reference"))

"""Token and packed-document references, upstream FLA calls and fused decode inputs."""

import itertools
import os
import subprocess
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import fla_prefix
from reference_error import with_gradients

from dew.nn.kernels import fla_gdn, recurrence_mainloop
from dew.nn.kernels.recurrence import CHUNK_SIZE

CHUNKED = 64
"""The port's chunk length for the plain prefix."""


def rule_math(q, k, v, g, beta, h0, *, scale: float | None = None, delta: bool = True,
              readout: str = 'after', own=None):
    """The gated delta rule token by token, in whatever dtype it is given: the reference both paths
    are held to, run in float64. `g` decays per head `[B, T, H]`, or per key dimension `[B, T, H, K]`
    (Kimi's delta attention). The query is scaled by `scale`, the width's inverse root by default. Without
    `delta` the linear rule's, `S' = D S + beta k v^T` (GLA's, Mamba-2's). Each query reads the state after
    its token's update (`readout` 'after'), the state entering it ('before', RWKV6's) or that state decayed,
    its own write apart ('apart', Mamba-3's); `own` `[H, K]`, where given, weighs that write in it, `o +=
    scale ((q own k) . 1) beta v` (RWKV6's bonus)."""
    scale = q.shape[-1] ** -0.5 if scale is None else scale

    def step(state, inputs):
        qt, kt, vt, gt, bt = inputs
        entering = state
        state = state * jnp.exp(gt).reshape(*gt.shape[:2], -1, 1)
        decayed = state
        erased = jnp.einsum('bhk,bhkv->bhv', kt, state) if delta else 0.0
        delta_v = (vt - erased) * bt[..., None]
        state = state + jnp.einsum('bhk,bhv->bhkv', kt, delta_v)
        read = {'after': state, 'before': entering, 'apart': decayed}[readout]
        out = jnp.einsum('bhk,bhkv->bhv', qt * scale, read)
        if own is not None:
            out = out + (scale * jnp.sum(qt * own * kt, axis=-1) * bt)[..., None] * vt
        return state, out

    final, out = jax.lax.scan(step, h0, tuple(jnp.moveaxis(x, 1, 0) for x in (q, k, v, g, beta)))
    return jnp.moveaxis(out, 0, 1), final


def sixteen_bit_chunked(query, key, value, log_decay, beta, state, reads=None, *, chunk: int = CHUNKED,
                        scale: float | None = None, delta: bool = True, skip=None):
    """The delta rule chunked as the upstream's kernels round it, an implementation of its own: 16-bit
    products into fp32 sums (fla 0.5.2 ops/gated_delta_rule's WY form, chunk_h and chunk_o), the check 1
    reference of a 16-bit call no upstream release computes (a read erase's reads apart from its keys, an
    untied erase's laid tokens). Each chunk of `chunk` tokens solves its corrected writes `x = T (beta v) -
    T (beta r e^G) S`, `T = (I + A)^-1`, `A[t, s] = beta_t (r_t e^{G_t}) . (k_s e^{-G_s})` below the
    diagonal, its decay cumulated within it (`G`, natural log, a head's `[B, T, Hv]` or a key dimension's
    `[B, T, Hv, Dk]`), `T`, the corrected writes, the scaled keys and reads, the entering memory read by a
    product and the scores rounded to the tokens' dtype, its memory carried fp32: `S' = e^{G_C} S + sum_s
    (k_s e^{G_C - G_s}) x_s^T`, each token reading `q^T S_t` after its write, times `scale` (`Dk^-1/2` where
    None). `reads` `[B, T, Hk, Dk]` its correction's reads (its keys where None), the keys, reads and queries
    each key head's over its value heads. Without the delta rule (`delta`) its writes are its gated values,
    `x = beta v`, rounded: a write gate's linear rule (Mamba-2's step written at its gate). `(output in the
    values' dtype, final memory fp32)`; with a `skip` `D` `[Hv]`, the output `D v` added to it in fp32 and
    left fp32, as the chunked op adds its skip before the output rounds."""
    reads = key if reads is None else reads
    narrow, wide = value.dtype, jnp.promote_types(value.dtype, jnp.float32)
    group = value.shape[2] // key.shape[2]
    query, key, reads = (jnp.repeat(x, group, axis=2) for x in (query, key, reads))
    batch, length, heads, width = key.shape
    count = -(-length // chunk)
    padding = count * chunk - length

    def chunks(x):
        # The last chunk's padding writes nothing: no key, value or write gate, no decay.
        x = jnp.pad(x, ((0, 0), (0, padding), *((0, 0),) * (x.ndim - 2)))
        return jnp.moveaxis(x.reshape(batch, count, chunk, *x.shape[2:]), 1, 0)

    def rounded(x):
        return x.astype(narrow).astype(wide)

    per_key = log_decay.ndim == 4
    decays = log_decay.astype(wide) if per_key else log_decay.astype(wide)[..., None]
    lower = jnp.tril(jnp.ones((chunk, chunk), bool), -1)
    causal = jnp.tril(jnp.ones((chunk, chunk), bool))

    def one(memory, given):
        q, k, v, g, b, r = given
        cumulated = jnp.cumsum(g, axis=1)                                     # [B, C, H, K | 1]
        q, k, r = (x.astype(wide) for x in (q, k, r))
        rising = jnp.exp(cumulated)
        gated = rounded(v.astype(wide) * b[..., None])
        if delta:
            read, written = rounded(r * rising), rounded(k * jnp.exp(-cumulated))
            scores = jnp.einsum('bthk,bshk->bhts', read, written) * jnp.moveaxis(b, 1, 2)[..., None]
            inverse = rounded(jnp.linalg.inv(jnp.eye(chunk) + jnp.where(lower, scores, 0.0)))
            weighed = rounded(jnp.einsum('bhts,bshk->bthk', inverse, rounded(read * b[..., None])))
            updates = rounded(jnp.einsum('bhts,bshv->bthv', inverse, gated))
            corrected = rounded(updates - jnp.einsum('bthk,bhkv->bthv', weighed, rounded(memory)))
            attended = rounded(jnp.where(causal, jnp.einsum('bthk,bshk->bhts', rounded(q * rising), written),
                                         0.0))
        else:
            # Each score's decay its tokens' own, `e^{G_t - G_s}` at most one on and below the diagonal, as
            # a simple GLA's kernel forms it: a chunk's strong decay overflows no exponent.
            gaps = cumulated[:, :, None] - cumulated[:, None, :]                       # [B, t, s, H, K | 1]
            weights = jnp.exp(jnp.where(causal[None, :, :, None, None], gaps, -jnp.inf))
            weights = jnp.broadcast_to(weights, (*weights.shape[:-1], q.shape[-1]))
            corrected, attended = gated, rounded(jnp.einsum('bthk,bshk,btshk->bhts', q, k, weights))
        last = cumulated[:, -1:]
        decayed = rounded(k * jnp.exp(last - cumulated))
        leaving = (memory * jnp.moveaxis(jnp.exp(last), 1, -1)
                   + jnp.einsum('bthk,bthv->bhkv', decayed, corrected))
        own = jnp.einsum('bhts,bshv->bthv', attended, corrected)
        out = (jnp.einsum('bthk,bhkv->bthv', rounded(q * rising), rounded(memory)) + own) * factor
        return leaving, out if skip is not None else out.astype(narrow)

    factor = width ** -0.5 if scale is None else scale
    tokens = (query, key, value, decays, beta.astype(wide), reads)
    final, out = jax.lax.scan(one, state.astype(wide), tuple(chunks(x) for x in tokens))
    out = jnp.moveaxis(out, 0, 1).reshape(batch, count * chunk, heads, -1)[:, :length]
    return (out if skip is None else out + skip.astype(wide)[:, None] * value.astype(wide)), final


def checkpointed(chunk: int):
    """`rule_math`, its tokens scanned a `chunk` at a time with each chunk's scan recomputed on the way back,
    so its gradient keeps one memory a chunk rather than one a token: the float64 oracle at a model's real
    shape (`gdn_cases`), whose memory a token would not fit a GPU. Its values are `rule_math`'s."""
    def rule(q, k, v, g, beta, h0):
        def blocked(x):
            return jnp.moveaxis(x.reshape(x.shape[0], x.shape[1] // chunk, chunk, *x.shape[2:]), 1, 0)

        @jax.checkpoint
        def block(state, inputs):
            out, state = rule_math(*inputs, state)
            return state, out

        final, out = jax.lax.scan(block, h0, tuple(blocked(x) for x in (q, k, v, g, beta)))
        return jnp.moveaxis(out, 0, 1).reshape(v.shape), final

    return rule


def document_spans(cuts, length):
    """Include the prefix before the first reset and preserve row order."""
    return [(row, lo, hi) for row, begins in enumerate(cuts)
            for lo, hi in itertools.pairwise((*sorted({0, *begins}), length))]


def joined_documents(out, final, spans, rows):
    """Unpad a batch of independent documents, retaining each row's last state."""
    pieces = [[] for _ in range(rows)]
    last = [0] * rows
    for i, (row, lo, hi) in enumerate(spans):
        pieces[row].append(out[i, :hi - lo])
        last[row] = i
    return jnp.stack([jnp.concatenate(row) for row in pieces]), final[jnp.asarray(last)]


def stacked_documents(x, spans, longest: int, value: float = 0.0):
    """Each document `(row, begin, end)` of `spans` of `x` `[B, T, ...]` a row of one batch
    `[len(spans), longest, ...]`, padded after its own tokens with `value`, a token that leaves a recurrence's
    memory as it is (every operand zero: no decay, no write, a zero output; a gate's pre-activation far below
    zero, whose softplus and sigmoid are 0), so a program traces a rule once however many documents it
    holds, its outputs cut back to each document's `end - begin` tokens."""
    return jnp.stack([jnp.pad(x[row, begin:end], [(0, longest - (end - begin))] + [(0, 0)] * (x.ndim - 2),
                              constant_values=value) for row, begin, end in spans])


def recurrence(q, k, v, g, beta, h0, cuts=None, rule=rule_math):
    """`rule` (the token recurrence, `rule_math`, by default) with value heads reading their key head,
    each row through its documents (`cuts`, each row's first tokens, the first 0; None, one a row):
    each from a zero memory but a row's first, which takes the row's, the row's final memory its last
    document's. The documents run as one batch (`stacked_documents`): four documents traced apart filled a
    cold check-1 task with their compiles."""
    group = v.shape[2] // q.shape[2]
    q, k = jnp.repeat(q, group, axis=2), jnp.repeat(k, group, axis=2)
    if cuts is None:
        return rule(q, k, v, g, beta, h0)
    pieces = document_spans(cuts, q.shape[1])
    longest = max(end - begin for _, begin, end in pieces)
    entering = jnp.stack([h0[row] if begin == 0 else jnp.zeros_like(h0[row]) for row, begin, _ in pieces])
    out, final = rule(*(stacked_documents(x, pieces, longest) for x in (q, k, v, g, beta)), entering)
    return joined_documents(out, final, pieces, len(cuts))


def through(rule, do, dht):
    """`rule`'s output, final memory and its operands' gradients under the cotangents `do`, `dht`, each
    cast to its output's dtype, pulled back through the gate (`reference_error.with_gradients`)."""
    def run(*args):
        out, final = jax.eval_shape(rule, *args)
        (out, final), *grads = with_gradients(rule)(*args, (do.astype(out.dtype), dht.astype(final.dtype)))
        return out, final, *grads

    return run


FLA_SIDE = '''
import sys, numpy as np, torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.kda import chunk_kda
given, dtype = np.load(sys.argv[1]), getattr(torch, sys.argv[3])
kinds = dict(zip(("q", "k", "v", "g", "beta", "h0", "do", "dht"), str(given["dtypes"]).split(",")))
load = lambda name, as_dtype: torch.from_numpy(given[name]).to("cuda", as_dtype)
q, k, v, g, beta, h0, do, dht = (load(n, getattr(torch, kinds[n])) for n in kinds)
cu_seqlens = load("cu_seqlens", torch.long) if "cu_seqlens" in given else None
leaves = [x.requires_grad_() for x in (q, k, v, g, beta, h0)]
rule = chunk_kda if g.dim() == 4 else chunk_gated_delta_rule
# Each leaf in its own dtype, its copy in the kernels' (fla's layer's common dtype), so a gradient
# rounds back to its leaf's dtype as a mixed call's does.
o, final = rule(*(x.to(dtype) for x in leaves[:3]), leaves[3].float(), leaves[4].to(dtype),
                scale=q.shape[-1] ** -0.5, initial_state=leaves[5].float(), output_final_state=True,
                cu_seqlens=cu_seqlens)
torch.autograd.backward((o, final), (do.to(o.dtype), dht.float()))
np.savez(sys.argv[2], **{name: x.detach().float().cpu().numpy() for name, x in
                         zip(sys.argv[4:], (o, final, *(leaf.grad for leaf in leaves)), strict=True)})
'''
"""fla's side of the comparison, in the interpreter `DEW_FLA_PYTHON` names: fla 0.5.2's `chunk_kda`, or
`chunk_gated_delta_rule` for a decay per head, on the operands of an npz, each leaf in the dtype it
names and the kernels in the given one, its outputs and gradients into another under the names it is
given (`NAMES`); packed documents as its varlen sequences, each with a memory of its own."""

NAMES = ("o", "final", "dq", "dk", "dv", "dg", "dbeta", "dh0")
"""The outputs and gradients each side gives, in `through`'s order."""


def fla_side(inputs, cuts, dtype) -> list[np.ndarray]:
    """fla's outputs and gradients on `inputs` (one row), run in a process of its own, its kernels in
    `dtype` and each input a leaf in its own dtype. Packed into documents at `cuts`, the row's memory
    is its first document's and its final memory and cotangent its last's: the others start from
    zero and give theirs no cotangent."""
    given = dict(zip(("q", "k", "v", "g", "beta", "h0", "do", "dht"),
                     (np.asarray(x, np.float32) for x in inputs), strict=True))
    given["dtypes"] = np.asarray(",".join(jnp.dtype(x.dtype).name for x in inputs))
    if cuts is not None:
        others = np.zeros((len(cuts) - 1, *given["h0"].shape[1:]), np.float32)
        given["h0"] = np.concatenate([given["h0"], others])
        given["dht"] = np.concatenate([others, given["dht"]])
        given["cu_seqlens"] = np.asarray([*cuts, given["q"].shape[1]], np.int64)
    found = fla_run(FLA_SIDE, given, jnp.dtype(dtype).name, *NAMES)
    theirs = {name: found[name].astype(np.float64) for name in NAMES}
    theirs["final"], theirs["dh0"] = theirs["final"][-1:], theirs["dh0"][:1]
    return [theirs[name] for name in NAMES]


FLA_LAYER_SIDE = '''
import sys, time, numpy as np, torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.kda import chunk_kda
from fla.modules import FusedRMSNormGated


def fla_layer(given, form, dtype):
    begun = time.perf_counter()
    dtype = getattr(torch, dtype)
    leaves = str(given["leaves"]).split(",")
    kinds = dict(zip(leaves, str(given["dtypes"]).split(",")))
    cu_seqlens = torch.from_numpy(given["cu_seqlens"]).to("cuda", torch.long)
    entering, last = (torch.from_numpy(given[name]).to("cuda", torch.long) for name in ("entering", "last"))
    held = {name: torch.from_numpy(given[name]).to("cuda", getattr(torch, kinds[name])).requires_grad_()
            for name in leaves}
    draws, rows, length = held["query"].shape[:3]
    def fold(x):
        # [N, B, S, H, ...] to fla's one varlen row, each draw's heads its own: [1, B S, N H, ...].
        x = x.movedim(0, 2)
        return x.reshape(1, rows * length, -1, *x.shape[4:])
    def unfold(x):
        return x.reshape(rows, length, draws, -1, *x.shape[3:]).movedim(2, 0)
    states = held["state"].float().movedim(0, 1)[entering.clamp(min=0)]
    states = torch.where((entering >= 0)[:, None, None, None, None], states, torch.zeros_like(states))
    states = states.reshape(len(entering), -1, *states.shape[3:])
    q, k, v = (fold(held[name]).to(dtype) for name in ("query", "key", "value"))
    scale = q.shape[-1] ** -0.5
    torch.cuda.synchronize()
    staged = time.perf_counter()
    if form == "gdn":
        a = held["log_a"].float().exp()[:, None, None, :]
        g = -a * F.softplus(held["gate"].float() + held["bias"].float()[:, None, None, :])
        beta = fold(held["beta"].sigmoid()).to(dtype)
        o, final = chunk_gated_delta_rule(q, k, v, fold(g), beta, scale=scale, initial_state=states,
                                          output_final_state=True, cu_seqlens=cu_seqlens,
                                          use_qk_l2norm_in_kernel=True)
        o = unfold(o)
    else:
        decay, beta = fold(held["log_decay"]).float(), fold(held["beta"]).to(dtype)
        o, final = chunk_kda(q, k, v, decay, beta, scale=scale, initial_state=states, output_final_state=True,
                             cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True)
        o, norms = unfold(o), []
        # fla's gated norm, its weight a draw's own: a launch a draw over the draw's outputs.
        for draw in range(draws):
            norm = FusedRMSNormGated(o.shape[-1], eps=float(given["epsilon"]), activation="swish")
            norms.append(norm.to("cuda"))
            norms[-1].weight = torch.nn.Parameter(held["weight"][draw].detach().float())
        o = torch.stack([norm(o[draw].float(), held["z"][draw].float()).to(dtype)
                         for draw, norm in enumerate(norms)])
    final = final[last].reshape(rows, draws, -1, *final.shape[2:]).movedim(1, 0)
    d_out, d_final = (torch.from_numpy(given[name]).to("cuda", torch.float32)
                      for name in ("d_out", "d_final"))
    torch.autograd.backward((o.float(), final.float()), (d_out, d_final))
    if form == "kda":
        held["weight"].grad = torch.stack([norm.weight.grad for norm in norms])
    torch.cuda.synchronize()
    ran = time.perf_counter()
    found = {"out": o, "final": final, **{f"d_{n}": held[n].grad for n in leaves}}
    answer = {name: value.detach().float().cpu().numpy() for name, value in found.items()}
    print(f"K fla {form} {draws} draws: staged {staged - begun:.2f} s, kernels {ran - staged:.2f} s, "
          f"back {time.perf_counter() - ran:.2f} s", flush=True)
    return answer


if __name__ == "__main__":
    np.savez(sys.argv[2], **fla_layer(dict(np.load(sys.argv[1])), sys.argv[3], sys.argv[4]))
'''
"""fla's own layer, in the interpreter `DEW_FLA_PYTHON` names, over a block of draws run as one call (each
draw's heads its own heads of one varlen row, a draw's gates and parameters per head): Qwen3.5's gated delta
net (`gdn`, fla's GatedDeltaNet gates, `-exp(A_log) softplus(a + dt_bias)` and `sigmoid(b)`, into
`chunk_gated_delta_rule`) or Kimi Linear's (`kda`, `chunk_kda` and fla's gated RMS norm), its queries' and
keys' l2 norm in the kernel, each leaf in its own dtype and the kernels in the given one; each row's
documents fla's varlen sequences (`cu_seqlens`), a sequence's memory its row's where it continues the row
(`entering`), and each row's final memory its last sequence's (`last`)."""


def fla_request(form: str, leaves: dict, cotangents: tuple, starts, dtype, *, epsilon: float = 0.0) -> dict:
    """A request of fla's layer (`FLA_LAYER_SIDE`'s `fla_layer`) on draws stacked on a leading axis, `leaves`
    its operands by name `[N, B, S, ...]` and `cotangents` of its output and final memory, the kernels in
    `dtype`: each operand in fp32 beside its own dtype's name, and `starts` `[B, S]` marking the rows'
    documents (None: one sequence a row), each a varlen sequence, a row's tokens before its first document
    continuing its memory."""
    rows, length = next(iter(leaves.values())).shape[1:3]
    marks = np.zeros((rows, length), bool) if starts is None else np.asarray(starts, bool)
    cuts, entering, last = [0], [], []
    for row, begun in enumerate(marks):
        bounds = sorted({0, *np.flatnonzero(begun).tolist(), length})
        entering += [-1 if (begin > 0 or begun[0]) else row for begin in bounds[:-1]]
        cuts += [row * length + end for end in bounds[1:]]
        last.append(len(cuts) - 2)
    given = {name: np.asarray(value, np.float32) for name, value in leaves.items()}
    return given | {
        "leaves": np.asarray(",".join(leaves)),
        "dtypes": np.asarray(",".join(jnp.dtype(value.dtype).name for value in leaves.values())),
        "cu_seqlens": np.asarray(cuts, np.int64), "entering": np.asarray(entering, np.int64),
        "last": np.asarray(last, np.int64), "d_out": np.asarray(cotangents[0], np.float32),
        "d_final": np.asarray(cotangents[1], np.float32), "epsilon": np.asarray(epsilon),
        "form": np.asarray(form), "dtype": np.asarray(jnp.dtype(dtype).name)}


def fla_layer_side(form: str, leaves: dict, cotangents: tuple, starts, dtype, *,
                   epsilon: float = 0.0) -> dict:
    """fla's layer (`FLA_LAYER_SIDE`) on a request of stacked draws (`fla_request`) in the interpreter
    `DEW_FLA_PYTHON` names: its outputs and every leaf's gradient by name (`out`, `final`, `d_<leaf>`),
    each stacked."""
    given = fla_request(form, leaves, cotangents, starts, dtype, epsilon=epsilon)
    return fla_run(FLA_LAYER_SIDE, given, form, jnp.dtype(dtype).name)


def fla_run(script: str, given: dict, *arguments: str) -> dict:
    """`script` run in the interpreter `DEW_FLA_PYTHON` names (fla 0.5.2 and torch, the GPU tier's
    reference) on the arrays `given`, an npz its first argument, writing the arrays it finds to its second,
    its `arguments` after them: what it found, by name."""
    python = os.environ.get("DEW_FLA_PYTHON")
    if not python:
        pytest.fail("DEW_FLA_PYTHON names no interpreter with fla 0.5.2 and torch: the GPU tier's reference, "
                    "which a run selecting fla's gate gives it")
    with tempfile.TemporaryDirectory() as root:
        np.savez(Path(root) / "in.npz", **given)
        written = Path(root) / "out.npz"
        ran = subprocess.run([python, "-c", script, Path(root) / "in.npz", written, *arguments],
                             capture_output=True, text=True)
        # Its failure names its stage and its own words: an A100's lightning cell's script died of an abort
        # its log kept one line of, whether before its outputs or after them unknown (row 12914).
        if ran.returncode:
            stage = "after writing its outputs" if written.exists() else "before its outputs"
            raise RuntimeError(f"fla's script exited {ran.returncode} {stage}: {ran.stderr[-4000:]}")
        with np.load(written) as found:
            return dict(found)


def math(q, k, v, g, beta, h0, starts=None):
    """The portable rule (`recurrence_mainloop.xla_mainloop`), value heads reading their key head, a decay per
    head `[B, T, H]` or per key dimension `[B, T, H, K]`, a row's packed documents starting at `starts`
    (`[B, T]`), as the port runs them."""
    starts = None if starts is None else jnp.asarray(starts)
    tiles = recurrence_mainloop.Tiles(CHUNK_SIZE)
    return recurrence_mainloop.xla_mainloop(tiles, q, k, v, g, beta, h0, starts, scale=k.shape[-1] ** -0.5,
                                         delta=True)


def plain_prefix(g, chunk: int = CHUNKED):
    """`g` re-cut from the port's plain fp32 prefix (`recurrence.cumulated`, fla's, `fla_prefix`): each chunk
    of `chunk` tokens from the row's start summed, then scaled to base 2 (`fla_gdn.RCP_LN2`), each
    token's decay the difference of its prefix and the one before carried back to natural log. The
    portable rule, rebuilding the prefixes, then takes every range as the port does, the difference
    of two rounded base-2 prefixes. Its gradient passes to `g` unchanged."""
    batch, length = g.shape[:2]
    padded = jnp.pad(g, ((0, 0), (0, -length % chunk), *((0, 0),) * (g.ndim - 2)))
    prefix = fla_prefix(padded, chunk).reshape(batch, -1, chunk, *g.shape[2:])
    earlier = jnp.pad(prefix[:, :, :-1], ((0, 0), (0, 0), (1, 0), *((0, 0),) * (g.ndim - 2)))
    recut = ((prefix - earlier) / fla_gdn.RCP_LN2).reshape(padded.shape)[:, :length]
    return g + jax.lax.stop_gradient(recut - g)


def fla_math(q, k, v, g, beta, h0, starts=None):
    """The portable rule (`math`) on fla's plain prefix (`plain_prefix`): a float32 sample of the formula the
    port runs, fla's arithmetic (its decay cumulated in base 2 in fp32 within each chunk), which check 1 holds
    the port to on the host, where fla does not run. Its prefix chunks each row from the row's start, where
    fla chunks a packed row's documents each from its own (`starts`): the same rounding, at most a chunk's
    terms a sum, at other places."""
    return math(q, k, v, plain_prefix(g), beta, h0, starts)


def fused_step(hooks, token, held, taps, gate, beta, log_a, bias, z, weight, state, *, dtype, active=None,
               several: bool = False, **launch):
    """`(output, history', state')` of a gated delta net's decode token whole in the recurrence's step
    (`dew.nn.kernels.recurrence.step`) under the layer's own `hooks` (`GatedDeltaNet._fused_hooks`), the
    layer's operands in the order its fused token hands them: the conv's token, history and taps, the
    gates before their activations, A_log and dt_bias, the output gate and the gated norm's weight, and the
    state; or a staged call's `several` tokens, each token's own operands on an axis after the rows
    (`recurrence.steps`); `launch` the step's other options (its `kernel`, a staged call's `last`)."""
    from dew.nn.kernels import recurrence

    operands = recurrence.Step(state, token=token, held=held, taps=taps, gate=gate, beta=beta, log_a=log_a,
                               bias=bias, z=z, weight=weight, active=active)
    return (recurrence.steps if several else recurrence.step)(hooks, operands, dtype=dtype, **launch)

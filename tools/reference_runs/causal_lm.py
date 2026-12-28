"""Compare one packed causal LM update on a single GPU with Megatron-Core.

Supply a tokenized training batch as two integer NPZ arrays, text and segment_ids,
each [batch, sequence + 1]. Documents start at 1 in each row and padding is 0.
Both runs replay that batch. Timing excludes warmup and the trailing CUPTI window.
With --megatron-cuda-graph, supply one unpadded document per row. Both arms then
use whole rows. Megatron captures its forward, backward and optimizer during warmup.
Weights are deterministic draws at the requested geometry. No pretrained weights
or synthetic tokens are substituted. The comparison describes this pair of windows.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_runs import common
from reference_source import dew_revision, git_head

ROOT = Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class Decoder:
    layers: int
    width: int
    intermediate: int
    heads: int
    kv: int
    head_dim: int
    vocab: int
    theta: int
    epsilon: float
    linear_heads: tuple[int, int] | None = None
    linear_dim: int = 128
    conv: int = 4

    @property
    def hybrid(self) -> bool:
        return self.linear_heads is not None

    @property
    def pattern(self) -> tuple[bool, ...]:
        return tuple(self.hybrid and (i + 1) % 4 != 0 for i in range(self.layers))

    @property
    def rotary(self) -> float:
        return .25 if self.hybrid else 1.

    def dew(self, length: int):
        from dew.nn.backbones.causal_transformer import CausalTransformer
        from dew.nn.backbones.layer_plan import LayerKind
        from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer

        kinds = {}
        if self.linear_heads:
            keys, values = self.linear_heads
            kinds = {"linear_attention": LayerKind(mixer=GatedDeltaNetMixer(
                linear_num_key_heads=keys, linear_num_value_heads=values, linear_key_head_dim=self.linear_dim,
                linear_value_head_dim=self.linear_dim, linear_conv_kernel_dim=self.conv))}
        return CausalTransformer(
            vocab_size=self.vocab, emb_features=self.width, num_heads=self.heads, num_kv_heads=self.kv,
            head_dim=self.head_dim, num_layers=self.layers, mlp_features=self.intermediate,
            dtype="bfloat16", max_seq_len=length, norm_eps=self.epsilon, rope_theta=self.theta,
            partial_rotary_factor=self.rotary, partial_rotary_type="default", qk_norm=self.hybrid,
            tie_embeddings=self.hybrid, output_gate=self.hybrid, scale_offset=self.hybrid,
            layer_types=tuple("linear_attention" if linear else "full_attention" for linear in self.pattern),
            kinds=kinds)

    def core(self) -> dict:
        """TransformerConfig fields shared by the dense and hybrid Transformer Engine specs."""
        fields: dict = dict(num_layers=self.layers, hidden_size=self.width, ffn_hidden_size=self.intermediate,
                      num_attention_heads=self.heads, num_query_groups=self.kv, kv_channels=self.head_dim,
                      layernorm_epsilon=self.epsilon, layernorm_zero_centered_gamma=self.hybrid,
                      qk_layernorm=self.hybrid, attention_output_gate=self.hybrid)
        if self.linear_heads:
            keys, values = self.linear_heads
            fields.update(experimental_attention_variant="gated_delta_net",
                          linear_attention_freq=list(map(int, self.pattern)),
                          linear_num_key_heads=keys, linear_num_value_heads=values,
                          linear_key_head_dim=self.linear_dim, linear_value_head_dim=self.linear_dim,
                          linear_conv_kernel_dim=self.conv)
        return fields


# Qwen/Qwen3.5-{0.8B,4B} config.json text_config, excluding prediction depths.
MODELS = {
    "qwen3.5-0.8b": Decoder(24, 1024, 3584, 8, 2, 256, 248320, 10_000_000, 1e-6, (16, 16)),
    "qwen3.5-4b": Decoder(32, 2560, 9216, 16, 4, 256, 248320, 10_000_000, 1e-6, (16, 32)),
    "dense-8b": Decoder(32, 4096, 14336, 32, 8, 128, 128256, 500_000, 1e-5),
}
ADAM = {"lr": 2e-5, "b1": .9, "b2": .95, "eps": 1e-8, "weight_decay": .1}


@dataclasses.dataclass(frozen=True)
class Pack:
    text: np.ndarray
    segments: np.ndarray

    @classmethod
    def read(cls, path: Path, model: Decoder) -> Pack:
        with np.load(path, allow_pickle=False) as data:
            text, segments = data["text"], data["segment_ids"]
        if text.ndim != 2 or text.shape != segments.shape or not text.size or text.shape[1] < 2:
            raise ValueError("text and segment_ids must both be [batch, sequence + 1]")
        if text.dtype.kind not in "iu" or text.min() < 0 or text.max() >= model.vocab:
            raise ValueError("token ids must index the model's vocabulary")
        if segments.dtype.kind not in "iu" or segments.min() < 0 or segments.max() > text.shape[1]:
            raise ValueError("invalid packed document ids")
        pack = cls(text.astype(np.int32), segments.astype(np.int32))
        left, right = pack.segments[:, :-1], pack.segments[:, 1:]
        if np.any(left[:, 0] > 1) or np.any((right != 0) & ((left == 0) | (right < left)
                                                           | (right > left + 1))):
            raise ValueError("each row needs consecutive documents starting at one and padding at the end")
        if not pack.targets.any():
            raise ValueError("the pack has no same-document prediction target")
        return pack

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.text), self.text.shape[1] - 1

    @property
    def targets(self) -> np.ndarray:
        return (self.segments[:, 1:] == self.segments[:, :-1]) & (self.segments[:, 1:] != 0)

    @property
    def tokens(self) -> int:
        return int(np.count_nonzero(self.segments[:, :-1]))

    def thd(self) -> tuple[np.ndarray, np.ndarray]:
        """THD boundaries include every row break and isolate padding in unscored spans."""
        ids = self.segments[:, :-1]
        starts = np.flatnonzero(np.diff(ids, axis=1, prepend=-1)).astype(np.int32)
        boundaries = np.append(starts, np.int32(ids.size))
        offsets = np.arange(ids.size, dtype=np.int32) - np.repeat(starts, np.diff(boundaries))
        return boundaries, offsets

    def dew(self) -> dict:
        from dew.layout import coordinates

        return {"text": self.text, "text_coordinates": coordinates(
            segments=self.segments, max_segments=int(self.segments.max()), xp=np)}


class Weights:
    """Stream one logical layer at a time to each framework, hashing before any packing.
    Draws on a power-of-two grid are exactly representable in bf16 and the fp32 masters."""

    def __init__(self, model: Decoder, seed: int):
        self.model = model
        self.random = np.random.default_rng(seed)
        self.digest = hashlib.sha256()
        self.elements = 0

    def matrix(self, *shape: int, unit: int = 4096) -> np.ndarray:
        value = self.random.integers(-128, 128, size=shape, dtype=np.int8).astype(np.float32)
        value /= unit
        return value

    def layers(self) -> Iterator[tuple[str, dict]]:
        m = self.model
        h = m.width
        yield "embed_tokens", {"embedding": self.matrix(m.vocab, h)}
        def norm(n):
            return {"scale": np.full(n, 0 if m.hybrid else 1, np.float32)}

        for i, linear in enumerate(m.pattern):
            if linear and m.linear_heads:
                keys, values = m.linear_heads
                qkv, z = (2 * keys + values) * m.linear_dim, values * m.linear_dim
                attn = {
                    "in_proj_qkv": {"kernel": self.matrix(h, qkv)},
                    "in_proj_z": {"kernel": self.matrix(h, z)},
                    "in_proj_b": {"kernel": self.matrix(h, values)},
                    "in_proj_a": {"kernel": self.matrix(h, values)},
                    "conv1d": {"weight": self.matrix(qkv, 1, m.conv, unit=256)},
                    "A_log": np.zeros(values, np.float32), "dt_bias": np.ones(values, np.float32),
                    "norm": {"weight": np.ones(m.linear_dim, np.float32)},
                    "out_proj": {"kernel": self.matrix(z, h)},
                }
            else:
                q, kv = m.heads * m.head_dim, m.kv * m.head_dim
                attn = {"q_proj": {"kernel": self.matrix(h, q * (2 if m.hybrid else 1))},
                        "k_proj": {"kernel": self.matrix(h, kv)}, "v_proj": {"kernel": self.matrix(h, kv)},
                        "o_proj": {"kernel": self.matrix(q, h)}}
                if m.hybrid:
                    attn.update(q_norm=norm(m.head_dim), k_norm=norm(m.head_dim))
            mlp = {"gate_proj": {"kernel": self.matrix(h, m.intermediate)},
                   "up_proj": {"kernel": self.matrix(h, m.intermediate)},
                   "down_proj": {"kernel": self.matrix(m.intermediate, h)}}
            yield f"layers_{i}", {"self_attn": attn, "input_layernorm": norm(h),
                                  "post_attention_layernorm": norm(h), "mlp": mlp}
        yield "norm", norm(h)
        if not m.hybrid:
            yield "lm_head", {"kernel": self.matrix(h, m.vocab)}

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        def record(tree):
            if isinstance(tree, dict):
                for name, child in tree.items():
                    self.digest.update(name.encode())
                    record(child)
            else:
                self.elements += tree.size
                self.digest.update(memoryview(tree).cast("B"))

        for name, layer in self.layers():
            record({name: layer})
            yield name, layer

    def megatron(self):
        """Map the logical weights onto MCore's TP=1 fused column and row layouts."""
        m = self.model
        for name, row in self:
            if name == "embed_tokens":
                yield "embedding.word_embeddings.weight", row["embedding"]
            elif name == "lm_head":
                yield "output_layer.weight", row["kernel"].T
            elif name == "norm":
                yield "decoder.final_layernorm.weight", row["scale"]
            else:
                base = f"decoder.layers.{name.removeprefix('layers_')}."
                a, mlp = row["self_attn"], row["mlp"]
                attention = base + "self_attention."
                if "in_proj_qkv" in a:
                    yield attention + "in_proj.weight", np.concatenate(
                        [a["in_proj_" + k]["kernel"].T for k in ("qkv", "z", "b", "a")])
                    yield attention + "in_proj.layer_norm_weight", row["input_layernorm"]["scale"]
                    yield attention + "conv1d.weight", a["conv1d"]["weight"]
                    for k in ("A_log", "dt_bias"):
                        yield attention + k, a[k]
                    # TE zero-centers all RMSNorm parameters. Dew stores the actual gated scale.
                    yield attention + "out_norm.weight", a["norm"]["weight"] - 1
                    yield attention + "out_proj.weight", a["out_proj"]["kernel"].T
                else:
                    q, k, v = (a[p + "_proj"]["kernel"].T.reshape(m.kv, -1, m.width) for p in "qkv")
                    if m.hybrid:
                        # Dew interleaves query/gate per head. MCore concatenates them per KV group.
                        q = q.reshape(m.kv, -1, 2, m.head_dim, m.width).swapaxes(1, 2).reshape(q.shape)
                        for p in "qk":
                            yield attention + p + "_layernorm.weight", a[p + "_norm"]["scale"]
                    fused = np.concatenate([q, k, v], axis=1)
                    yield attention + "linear_qkv.weight", fused.reshape(-1, m.width)
                    yield attention + "linear_qkv.layer_norm_weight", row["input_layernorm"]["scale"]
                    yield attention + "linear_proj.weight", a["o_proj"]["kernel"].T
                yield base + "mlp.linear_fc1.layer_norm_weight", row["post_attention_layernorm"]["scale"]
                yield base + "mlp.linear_fc1.weight", np.concatenate(
                    (mlp["gate_proj"]["kernel"].T, mlp["up_proj"]["kernel"].T))
                yield base + "mlp.linear_fc2.weight", mlp["down_proj"]["kernel"].T


@dataclasses.dataclass(frozen=True)
class Run:
    model: str
    seed: int
    warmup: int
    steps: int
    profile: int
    data: str
    session: str
    megatron_cuda_graph: bool = False

    @property
    def total(self) -> int:
        return self.warmup + self.steps + self.profile

    def pack(self, model: Decoder) -> Pack:
        """Core's packed GDN reads sequence bounds on the host. CUDA graphs need full rows."""
        pack = Pack.read(Path(self.data), model)
        if self.megatron_cuda_graph and not np.all(pack.segments == 1):
            raise ValueError("CUDA graphs require one full document per row, including its final target")
        return pack

    def record(self, arm, pack, weights, device, peak, seconds, losses, norms, work, packages,
               precision, storage):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{arm} has no positive timed window")
        if any(len(series) != self.total or not np.isfinite(series).all() for series in (losses, norms)):
            raise ValueError(f"{arm} did not complete every update with finite loss and gradient norm")
        if work.tokens_per_step != pack.tokens or work.batch_shape != pack.text.shape:
            raise ValueError("the analytic work describes a different token batch")
        return {
            "arm": arm, "host": common.host(), "device": device, "packages": packages,
            "commit": git_head(ROOT), "run": dataclasses.asdict(self),
            "decoder": dataclasses.asdict(weights.model), "work": dataclasses.asdict(work),
            "optimizer": ADAM, "precision": precision, "storage": storage,
            "batch": pack.shape[0], "sequence": pack.shape[1], "targets": int(pack.targets.sum()),
            "tokens": pack.tokens, "text_sha256": hashlib.sha256(pack.text.tobytes()).hexdigest(),
            "segments_sha256": hashlib.sha256(pack.segments.tobytes()).hexdigest(),
            "initial_sha256": weights.digest.hexdigest(), "parameters": weights.elements,
            "peak_allocated_bytes": peak, "loss": losses.tolist(), "grad_norm": norms.tolist(),
            "timing": common.throughput(seconds, self.steps, pack.tokens),
        }


def train_dew(root: Path, run: Run) -> None:
    import jax
    from reference_runs.work import measure

    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, OptimConfig
    from dew.training import Trainer
    from dew.training.runtime import prepare_process

    if dew_revision() != git_head(ROOT):
        raise ValueError("the imported Dew and training benchmark have different revisions")
    prepare_process(multi_host=False)
    device, = jax.devices("gpu")
    spec = MODELS[run.model]
    pack = run.pack(spec)
    weights = Weights(spec, run.seed)
    model = spec.dew(pack.shape[1])
    objective = LMObjective(model, pack.shape[1], token_accuracy=False,
                            variables={"params": dict(weights)})
    batch = {"text": pack.text} if run.megatron_cuda_graph else pack.dew()
    work = measure(objective, batch)
    if int(objective.scored_tokens(batch).sum()) != int(pack.targets.sum()):
        raise ValueError("the native loss scores a different set of targets")
    work.write(root / "work.json")
    adam = AdamW(b1=ADAM["b1"], b2=ADAM["b2"], eps=ADAM["eps"], weight_decay=ADAM["weight_decay"])
    solver = OptimConfig(optimizer=adam, lr=ADAM["lr"], clip=0.).build(run.total)
    trainer = Trainer(objective, solver, key=jax.random.key(run.seed), remat="none", split=1, tracker=None)
    state, _, _ = trainer.place()
    placed = jax.device_put(batch)
    step = trainer.compile(state, placed)
    params = jax.tree.leaves(state.variables["params"])
    if sum(x.size for x in params) != weights.elements or any(x.dtype != np.float32 for x in params):
        raise ValueError("Dew did not place the specified fp32 masters")
    if trainer.layout.host or trainer.host_master:
        raise ValueError("the matched run requires device-resident state")
    trace = root / "dew"
    window = common.TracedWindow(run.total, run.warmup, run.profile, trace)
    losses, norms, valid = [], [], []
    for i in range(run.total):
        window.before(i, state)
        state, loss, _, finite, _, commit = step(state, placed)
        if commit is None:
            raise ValueError("the Dew step reported no optimizer commit")
        losses.append(loss)
        norms.append(commit.norm)
        valid.append(finite)
    elapsed = window.close(state)
    if int(state.updates) != run.total or not np.asarray(valid).all():
        raise ValueError("Dew rejected one or more updates")
    moments = {x.dtype.name for x in jax.tree.leaves(state.opt_state)
               if jax.numpy.issubdtype(x.dtype, jax.numpy.floating)}
    compute = jax.numpy.dtype(model.dtype).name
    precision = {"compute": compute, "rotary": compute if model.narrow_rotary_tables else "float32",
                 "masters": sorted({x.dtype.name for x in params}), "moments": sorted(moments)}
    copies = jax.tree.leaves(state.compute)
    storage = {"copy_elements": sum(x.size for x in copies),
               "copy_dtypes": sorted({x.dtype.name for x in copies}),
               "gradient_norm_dtype": norms[-1].dtype.name}
    record = run.record("dew", pack, weights, device.device_kind, window.whole_peak["peak_device_bytes"],
                        elapsed, np.asarray(losses), np.asarray(norms), work, {"jax": jax.__version__},
                        precision, storage)
    record.update({part: window.whole_peak[part] for part in ("peak_in_use_bytes", "peak_reserved_bytes")})
    common.attach_xplane_profile(record, trace, run.profile)
    common.write_record(root / "dew.json", record)


def compare(dew: dict, megatron: dict, hardware_peak: float) -> dict:
    """Require the same session, device, initialization, packing, optimizer and analytic numerator."""
    if not (math.isfinite(hardware_peak) and hardware_peak > 0):
        raise ValueError("unknown dense bf16 peak")
    if dew["precision"] != {"compute": "bfloat16", "rotary": "float32",
                            "masters": ["float32"], "moments": ["float32"]}:
        raise ValueError("the comparison requires bf16 arithmetic with fp32 masters and AdamW moments")
    for key in ("run", "decoder", "optimizer", "precision", "batch", "sequence", "tokens", "targets",
                "initial_sha256", "parameters", "text_sha256", "segments_sha256", "work", "commit", "device"):
        if dew[key] != megatron[key]:
            raise ValueError(f"unmatched {key}")
    for key in ("hostname", "cuda_visible_devices"):
        if dew["host"][key] != megatron["host"][key]:
            raise ValueError(f"unmatched {key}")
    summary = {}
    for arm, record in (("dew", dew), ("megatron", megatron)):
        if record["arm"] != arm or record["profile"].get("profiled_steps") != record["run"]["profile"]:
            raise ValueError(f"{arm} has no complete device profile")
        timed = record["timing"]
        seconds, steps = timed["window_seconds"], timed["timed_steps"]
        if steps != record["run"]["steps"] or not (math.isfinite(seconds) and seconds > 0):
            raise ValueError(f"{arm} has no valid timing for the requested steps")
        rate = record["work"]["training_flops_per_step"] * steps / seconds
        summary[arm] = {"mfu": rate / hardware_peak, "model_flops_per_s": rate,
                        "real_tokens_per_s": record["tokens"] * steps / seconds,
                        "peak_allocated_bytes": record["peak_allocated_bytes"]}
    return {"bf16_peak_flops_per_s": hardware_peak, "arms": summary,
            "peak_scope": "allocator peak from process startup through timing, before the profile",
            "dew_over_megatron": summary["dew"]["real_tokens_per_s"] /
            summary["megatron"]["real_tokens_per_s"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument("--megatron-python", default=os.environ.get("DEW_MEGATRON_PYTHON"))
    parser.add_argument("--megatron-cuda-graph", action="store_true",
                        help="use full CUDA graphs for one unpadded document per row on both native layouts")
    args = parser.parse_args()
    if not args.megatron_python:
        parser.error("supply the Megatron interpreter with --megatron-python or DEW_MEGATRON_PYTHON")
    if min(args.warmup, args.steps, args.profile_steps) < 1:
        parser.error("warmup, timing and profile windows each need at least one update")
    if args.megatron_cuda_graph and args.warmup < 2:
        parser.error("CUDA graphs need an eager warmup update and a capture update before timing")
    run = Run(args.model, args.seed, args.warmup, args.steps, args.profile_steps,
              str(args.data.resolve()), uuid.uuid4().hex, args.megatron_cuda_graph)
    root = args.out.resolve()
    root.mkdir(parents=True)
    common.write_record(root / "run.json", dataclasses.asdict(run))
    # Fresh interpreters release all CUDA allocations before the next arm takes the GPU.
    script = Path(__file__).resolve()
    subprocess.run([sys.executable, script, "--dew", root], check=True)
    subprocess.run([args.megatron_python, script.with_name("megatron_lm.py"), root], check=True)
    dew, reference = (json.loads((root / f"{arm}.json").read_text()) for arm in ("dew", "megatron"))
    peak = common.peak_flops(dew["device"])
    if peak is None:
        raise ValueError(f"no dense bf16 peak for {dew['device']}")
    comparison = compare(dew, reference, peak)
    common.write_record(root / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--dew"]:
        folder = Path(sys.argv[2])
        train_dew(folder, Run(**json.loads((folder / "run.json").read_text())))
    else:
        main()

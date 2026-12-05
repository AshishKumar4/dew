"""Scratch (never for main): where the 0.8B-shaped looped decision step's first lowering spends its ~180 s of
tracing, compile-only on one sm90: the step lowered once under cProfile (no compile), its top functions by
cumulative and by own time, Dew's and JAX's."""
import cProfile
import io
import pstats
import time

import jax
from decision_support import decision_rows
from test_compile_ahead import gpus

from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, DecisionObjective, Example, Specials
from dew.decision.layout import SegmentLayout
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.optim import Muon, OptimConfig
from dew.training import MeshSpec, Trainer, planning
from dew.training.ahead import compile_ahead

SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
ASKED = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})


class Lowered(Exception):
    pass


def test_trace_profile():
    model = CausalTransformer(
        vocab_size=248_320, emb_features=1024, num_layers=24, num_heads=8, num_kv_heads=2, head_dim=256,
        mlp_features=3584, max_seq_len=1024, dtype="bfloat16",
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
            "linear_num_key_heads": 16, "linear_num_value_heads": 16, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128}}}},
        loop=Loop(4, layers=(12, 24), implicit=True, step_norm=False, theta_passes=4))
    layout = SegmentLayout.state_first_row(option_text="described", max_len=1024)
    objective = DecisionObjective(model, tokenizer=ByteTokenizer(), specials=SPECIALS, layout=layout,
                                  pass_weights=(0.1, 0.15, 0.25, 0.5))
    examples = [Example(f"case {index}: " + "charged twice and the site is down " * 7, {"team": ASKED},
                        {"team": ("billing", "technical", "sales")[index % 3]}) for index in range(16 * 14)]
    data = decision_rows(examples, 16, objective=objective.data(), tokens=16 * 1024)
    optimizer = OptimConfig(optimizer=Muon(consistent_rms=0.2, state_dtype=("bfloat16", "float32")),
                            lr=7e-6).build(1000)
    trainer = Trainer(objective, optimizer, key=jax.random.key(0),
                      mesh=MeshSpec().build(gpus("sm90", 1, limit=86_249_570_304)), accumulation=4)
    lowering = planning.FitSearch.lowering
    profile = cProfile.Profile()
    took = []

    def profiled(self, split):
        # The first candidate unprofiled, the second under the profiler: what each candidate traces again.
        begun = time.perf_counter()
        if took:
            profile.enable()
        try:
            found = lowering(self, split)
        finally:
            profile.disable()
            took.append(time.perf_counter() - begun)
        if len(took) == 2:
            raise Lowered
        return found

    planning.FitSearch.lowering = profiled
    try:
        compile_ahead(trainer, next(iter(data.train(DataPartition()))))
    except Lowered:
        pass
    finally:
        planning.FitSearch.lowering = lowering
    stats = pstats.Stats(profile, stream=io.StringIO())
    import collections
    groups = collections.Counter()
    for (path, _, name), stat in stats.stats.items():
        if "/src/dew/" in path:
            rel = path.split("/src/dew/")[-1]
            parts = rel.split("/")
            group = "dew/" + rel
        elif "site-packages/" in path:
            rel = path.split("site-packages/")[-1]
            group = "/".join(rel.split("/")[:3])
        else:
            group = "builtin:" + name.split(" ")[0][:30]
        groups[group] += stat[2]
    total = sum(groups.values())
    print("ZZ lowering took", took, "own total", round(total, 1), flush=True)
    for group, seconds in groups.most_common(28):
        print(f"ZZ {seconds:7.1f} {group}", flush=True)
    print("ZZEND", flush=True)

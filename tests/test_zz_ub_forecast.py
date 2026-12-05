"""Scratch (never for main): the 0.8B-shaped looped decision step at 16 rows on one compile-only GH200 at its
real limit (86,249,570,304 B), where the real one's search asked split 1, then 4, then 2: each forecast's miss
(its scaled bytes, its shortfall), the live set's scaled and unknown bytes and its largest buffers, and how long
each lowering and each measured compile took."""
import functools
import logging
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
GIB = 1024 ** 3


def test_forecast(caplog):
    said: list[str] = []
    begun = time.perf_counter()

    def at() -> str:
        return f"{time.perf_counter() - begun:7.1f}s"

    forecast, lowering, measured = (planning.FitSearch.forecast, planning.FitSearch.lowering,
                                    planning.FitSearch.measured)

    def traced_forecast(self, candidates, index):
        found = forecast(self, candidates, index)
        key = (self.rung(), candidates[index])
        miss, live = self.misses.get(key), self.live.get(key)
        held = "" if live is None else " largest " + ", ".join(
            f"{size / GIB:.2f}:{','.join(names) or '-'}" for size, _, names in sorted(live.made, reverse=True)[:6])
        said.append(f"{at()} FORECAST at {candidates[index]} of {list(candidates)} -> {found}: "
                    f"scaled {None if miss is None else round(miss.scaled / GIB, 2)} GiB short "
                    f"{None if miss is None else round(miss.shortfall / GIB, 2)} factor "
                    f"{None if miss is None else miss.factor}; live scaled "
                    f"{None if live is None else round(live.scaled / GIB, 2)} unknown "
                    f"{None if live is None else round(live.unknown / GIB, 2)}{held}")
        return found

    def timed(name, method):
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            start = time.perf_counter()
            try:
                return method(self, *args, **kwargs)
            finally:
                said.append(f"{at()} {name} {args[0] if args and isinstance(args[0], int) else ''} took "
                            f"{time.perf_counter() - start:.1f}s")
        return run

    from collections import Counter

    from dew.training import live_buffers, memory

    of = memory.LiveSet.of

    def traced_of(executable, rows, *, profiled=False):
        found = of(executable, rows, profiled=profiled)
        read = live_buffers.assignment_of(executable)
        if read is not None and len(said) < 400:
            groups: Counter = Counter()
            samples: dict = {}
            for buffer in read.live():
                if buffer.kind == "parameter":
                    continue
                scaled = any(dimension is not None and dimension & rows for dimension in buffer.dims)
                unknown = any(dimension is None for dimension in buffer.dims)
                key = (buffer.kind, "unknown" if unknown else "scaled" if scaled else "fixed",
                       "stack" if buffer.stack is not None else "-", buffer.role or "-")
                groups[key] += buffer.bytes
                if key[2] == "fixed" or not scaled:
                    samples.setdefault(key, []).append(buffer)
            said.append(f"{at()} LIVE rows {sorted(rows)}: " + "; ".join(
                f"{key} {size / GIB:.2f} GiB" for key, size in groups.most_common()))
            for key, buffers in samples.items():
                for buffer in sorted(buffers, key=lambda each: -each.bytes)[:4]:
                    said.append(f"   {key} {buffer.bytes / GIB:.3f} {buffer.dtype}{list(buffer.shape)} "
                                f"dims {buffer.dims} instr {buffer.instruction[:40]} op {buffer.op_name[-110:]}")
        return found

    memory.LiveSet.of = staticmethod(traced_of)
    planning.FitSearch.forecast = traced_forecast
    planning.FitSearch.lowering = timed("LOWERING", lowering)
    planning.FitSearch.measured = timed("MEASURED", measured)
    try:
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
        said.append(f"{at()} data built")
        optimizer = OptimConfig(optimizer=Muon(consistent_rms=0.2, state_dtype=("bfloat16", "float32")),
                                lr=7e-6).build(1000)
        trainer = Trainer(objective, optimizer, key=jax.random.key(0),
                          mesh=MeshSpec().build(gpus("sm90", 1, limit=86_249_570_304)), accumulation=4)
        said.append(f"{at()} trainer built")
        with caplog.at_level(logging.INFO):
            plan = compile_ahead(trainer, next(iter(data.train(DataPartition())))).plan
        ended = f"planned split {plan.get('split')}, {len(plan.get('probes', []))} compiles"
        spent = [(probe.get("split"), probe.get("compile_seconds"), probe.get("spent")) for probe in plan["probes"]]
    finally:
        planning.FitSearch.forecast, planning.FitSearch.lowering, planning.FitSearch.measured = (
            forecast, lowering, measured)
        memory.LiveSet.of = staticmethod(of)
    searched = [f"SEARCHED {record.getMessage()[:300]}" for record in caplog.records if record.msg is planning.SEARCHED]
    raise AssertionError("\n".join([*said, *searched, f"SPENT {spent}"[:1500], f"ENDED {at()} {ended}"]))

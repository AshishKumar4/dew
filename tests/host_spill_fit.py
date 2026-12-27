"""A fit's report for `test_gpu_host_spill`, run as a process of its own (`python host_spill_fit.py MODE`) at
the pool its environment's share states: in `needs` mode its step's need with Adam's moments on the GPU and in
the host's memory, each the bytes a fit's plan admitted its step by; else a fresh fit's layout and the field
sets its choice tried."""

import json
import sys

import jax
import numpy as np
import optax

from dew.data import Loading, Memory
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import Layout, Trainer, TrainerAdvanced
from dew.training.memory import least_limit

VOCAB = 8192


def trainer(layout: Layout | None) -> Trainer:
    """Its parameters and Adam's moments its step's arguments, its activations few: a step a pool holds with
    the moments in the host's memory and not beside its parameters and gradients."""
    model = CausalTransformer(vocab_size=VOCAB, emb_features=1024, num_layers=4, num_heads=8,
                              mlp_features=4096, max_seq_len=32, dtype="float32")
    return Trainer(LMObjective(model, 32), optax.adam(1e-4), key=jax.random.key(0),
                   advanced=TrainerAdvanced(layout=layout))


def data():
    rows = [{"text": (np.arange(33, dtype=np.int32) * 7 + row) % VOCAB} for row in range(8)]
    return Memory(rows).repeat().batch(2).read("memory").loading(Loading(workers=0))


def main(mode: str) -> dict:
    device = jax.devices()[0]
    limit = device.memory_stats()["bytes_limit"]
    if mode == "needs":
        needs = {}
        for name, layout in (("device", None), ("spilled", Layout(host=("opt_state",)))):
            fitted = trainer(layout)
            fitted.fit(data(), steps=1, log_every=100)
            probe = next(probe for probe in fitted.plan["probes"] if probe["fits"])
            # The bytes its fit check admitted the step by (`room.admission`): its own, where the pool's
            # headroom also reads what the process holds beside it (the earlier fit's programs and state).
            needs[name] = least_limit(device, [probe["admitted"]])
        return {"limit": limit, **needs}
    chosen = trainer(None)
    state = chosen.fit(data(), steps=2, log_every=100)
    assert chosen.layout_choice is not None
    assert {leaf.sharding.memory_kind for leaf in jax.tree.leaves(state.opt_state) if leaf.ndim} == {
        "pinned_host"}
    return {"limit": limit, "host": list(chosen.layout.host),
            "spilled": [list(each) for each in chosen.layout_choice.spilled], "step": int(state.step)}


if __name__ == "__main__":
    print("SPILL " + json.dumps(main(sys.argv[1])))

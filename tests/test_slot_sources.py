"""Released slot decisions through the native composite loader and task export."""

import functools
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from model_support import attending
from reference_error import as_given, assert_as_exact
from test_decision_batches import MARGIN, discrete
from tool_support import run_from

from dew.decision import Choice, Decide
from dew.distributed.placement import MeshSpec
from dew.interop import Pretrained

BACKBONE = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"

SCORED_SEEDS = 16
"""Check 1's declared seeds for a body's logits scored after another body's (`assert_scored_after_another`),
sized by `seeds_for`, paired, over draws of one row length (16, 2026-12-11)."""

WORDS = ("refund", "billing", "login", "card", "password", "invoice", "error", "account")


def slot_release(tmp_path, readout, n_slots=32):
    import torch

    source = tmp_path / "release"
    shutil.copytree(BACKBONE, source)
    config = {"readout": "slot_lm" if readout == "slot_lm" else "head",
              "head_dim": 8, "n_slots": n_slots}
    (source / "readout.json").write_text(json.dumps(config))
    stored = {"slot": np.arange(32 * 32, dtype=np.float32).reshape(32, 32) / 1024,
              "q.weight": np.arange(8 * 32, dtype=np.float32).reshape(8, 32) / 256,
              "k.weight": np.arange(8 * 32, dtype=np.float32).reshape(8, 32) / 512}
    if readout == "head":
        torch.save({name: torch.from_numpy(value) for name, value in stored.items()},
                   source / "readout_head.pt")
    return source, stored


def test_the_runtime_qualifications_native_phase_serves_its_pool_through_a_scoring_server(tmp_path):
    """The runtime qualification's native phase (tools/slot_runtime_qualification.py) serves a slot
    release's pool through `ScoringServer.from_task`, its observer of the release's scoring task
    compiling as the task does, and records each question's option logits from batched passes (ledger
    2056: the observer had no `compile`, so the phase raised before serving)."""
    source, _ = slot_release(tmp_path, "slot_lm")
    with run_from("slot_runtime_qualification", "tools") as tool:
        requests = {str(seed): tool.request(seed, questions=4, short_words=2, long_words=6)
                    for seed in range(2)}
        values, metadata = tool.native(SimpleNamespace(source=source, dtype="float32"),
                                       {"pilot": [0], "verdict": [1], "requests": requests})
    asked = {name: question for body in requests.values() for name, question in body["questions"].items()}
    assert {name: len(value) for name, value in values.items()} == {
        name: len(question["criteria"]) for name, question in asked.items()}
    assert max(metadata["batch_rows"]) >= 2


@attending("xla")
def test_a_block_slot_source_trains_checkpoints_exports_and_serves_its_updated_readout(tmp_path):
    import optax
    from decision_support import decision_rows

    from dew.batch import part
    from dew.checkpoints import Checkpoints
    from dew.decision import DecisionObjective, Example
    from dew.inference import ScoringServer
    from dew.training import Trainer

    source, _ = slot_release(tmp_path, "head", 16)
    config = json.loads((source / "config.json").read_text())
    config["modeling_overrides"] = {
        "readout": "head", "head_dim": 8, "n_slots": 16,
        "attention": {"full_attention": "block_bidirectional", "linear_attention": "causal"}}
    (source / "config.json").write_text(json.dumps(config))
    (source / "readout.json").unlink()
    bundle = Pretrained.load(source, dtype="float32")
    task = bundle.pipeline()
    task = replace(task, layout=replace(task.layout, max_len=512))
    request = {"state": "Refund requested.", "questions": {
        "team": {"type": "choice", "instructions": "Which team?",
                 "criteria": {"billing": None, "technical": None}}}}
    examples = [Example.of({**request, "answers": {"team": 0}})]
    objective = DecisionObjective(task, shuffle_options=False)
    data = decision_rows(examples, 1, objective=objective.data())
    mesh = MeshSpec().build(devices=jax.devices()[:1])
    with Checkpoints(str(tmp_path / "run"), keep=1) as checkpoints:
        trained = Trainer(objective, optax.sgd(1e-4), key=7, mesh=mesh, checkpoints=checkpoints).fit(
            data, steps=1, checkpoint_every=1, log_every=100)
        checkpoints.wait()
        loaded = Decide.from_run(str(tmp_path / "run"))
    for component in ("backbone", "head"):
        assert any(not np.array_equal(before, after) for before, after in zip(
            jax.tree.leaves(part(task.variables, component)),
            jax.tree.leaves(part(trained.variables, component)), strict=True))
    updated = replace(bundle, variables=part(trained.variables, "backbone"),
                      head_variables=part(trained.variables, "head"))
    updated.save(tmp_path / "updated")
    exported = Decide.from_pretrained(tmp_path / "updated", dtype="float32")
    question = {"team": Choice("Which team?", ["billing", "technical"])}
    rows = loaded.layout.rows(loaded.tokenizer, loaded.specials, request["state"], question)
    # Both loads hold one layout of the weights, the run's packed and the export's apart packed alike
    # (ledger 2299), and one model: the export's weights placed as the run's (over its mesh's devices, whose
    # windows a pass splits among them) score in the run's task as its own do, under one program. Two
    # programs, each task's own compile, may round apart on a host whose vectors are wider (AVX-512).
    assert jax.tree.structure(loaded.variables) == jax.tree.structure(exported.variables)
    assert exported.model == loaded.model
    placed = jax.device_put(exported.variables, jax.tree.map(lambda leaf: leaf.sharding, loaded.variables))
    np.testing.assert_array_equal(loaded.scored(rows), replace(loaded, variables=placed).scored(rows))
    # A body's answer is its own whatever its batch-mates (`Decide.systemone`): first in its pass, in the
    # same window, alone and beside another body and one the task refuses, it answers alike to the bit.
    other = {"state": "Refund requested twice, please.", "questions": request["questions"]}
    refused = {"state": request["state"], "questions": {}}
    alone = exported.systemone(request)
    beside = exported.systemone([request, other, refused])
    assert beside[0] == alone and isinstance(beside[2], ValueError)
    # Through a server stepping it after another body, in another window, whose place a CPU's arithmetic may
    # round apart: its discrete fields exactly, its margin clear (`test_decision_batches.DISCRETE`), its
    # continuous ones on par with its scores alone (check 1).
    # Wire probabilities are rounded to four places; even their maximum rounding leaves a clear gap.
    probabilities = sorted(alone["answers"]["team"]["probabilities"].values())
    assert probabilities[-1] - probabilities[-2] > MARGIN + 1e-4
    server = ScoringServer.from_task(*exported.scoring())
    _, after = server.submit(other), server.submit(request)
    server.step()
    assert not server.busy
    assert discrete(after.result()) == discrete(alone)
    assert_scored_after_another(exported, tmp_path / "updated", question, other["state"])


def assert_scored_after_another(task, path: Path, question, before: str) -> None:
    """Check 1 of the continuous fields a served body answers (`test_decision_batches.DISCRETE`): its rows'
    logits scored after another body's rows (`before`'s), in the pass's next windows, as a server's pass
    scores it, on par from float64 with its rows scored alone, over drawn states of one row length."""
    exact = functools.cache(lambda: Decide.from_pretrained(path, dtype="float64"))

    @functools.cache
    def rows_of(seed):
        # A drawn order of the same words: every draw's rows are as long, so each arm compiles its pass once.
        state = "Customer writes: " + " ".join(np.random.default_rng([0x5107, int(seed)]).permutation(WORDS))
        return task.layout.rows(task.tokenizer, task.specials, state, question)

    def options(rows, scores) -> np.ndarray:
        # Each question's real options' logits, its row's slots past them being no option's.
        return np.concatenate([np.asarray(score)[slot, :len(laid.order)]
                               for row, score in zip(rows, scores, strict=True)
                               for slot, laid in enumerate(row.questions)])

    others = task.layout.rows(task.tokenizer, task.specials, before, question)

    def after(seed) -> np.ndarray:
        rows = rows_of(int(seed))
        return options(rows, task.scored([*others, *rows])[len(others):])

    def alone(seed) -> np.ndarray:
        rows = rows_of(int(seed))
        return options(rows, task.scored(rows))

    @as_given
    def truth(seed) -> np.ndarray:
        with jax.enable_x64(new_val=True):
            rows = rows_of(int(seed))
            return options(rows, exact().scored(rows))

    assert_as_exact(as_given(after), as_given(alone), lambda seed: (np.int64(seed),),
                    "a served body's logits after another body's", seeds=SCORED_SEEDS, truth_fn=truth)

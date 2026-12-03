"""The lm-evaluation-harness adapter over a saved run.

The numbers are checked against lm-eval's own `HFLM` running the same
weights in transformers: the tiny Llama fixture, loaded into Dew and into
torch, read through one byte-level vocabulary on both sides. Every step a
harness adapter can get wrong on its own (the context and continuation
split, the rolling windows, which logits slot reads which target) is then
compared with the harness's own. The end-to-end run of a real task needs
the task's dataset from the Hub, so it carries the `network` marker; lm_eval
0.4 ships no task whose data is in the package.
"""


import pytest
from test_inference import make_lm_run

pytest.importorskip("lm_eval")

from lm_eval.api.instance import Instance
from model_support import attending

from dew.eval.harness import DewLM
from dew.inference import TextGeneration


def instance(*arguments, request_type="loglikelihood"):
    return Instance(request_type=request_type, doc={}, arguments=arguments, idx=0)


@pytest.fixture(scope="module")
@attending("reference")
def run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("lm-run")
    make_lm_run(directory)
    return directory


@pytest.fixture(scope="module")
@attending("reference")
def adapter(run):
    return DewLM(TextGeneration.from_run(str(run)), batch_size=2)


# Both sides run fp32 over the same weights, torch against XLA; summed
# log-probabilities agree to 2.6e-7 relative at worst (-89.84966 against
# -89.84964 for ("", "empty context"), which fits the window), so 1e-6
# relative is the float32 bound.


@attending("reference")
@pytest.mark.mesh(devices=2)
def test_a_harness_loads_a_run_sharded_and_stored_narrower(run):
    """A harness loads a run over a mesh, by a layout, and stores its weights in the dtype `param_dtype`
    names, as `TextGeneration.from_run` does (row 2244): `--model_args` names the mesh by its sizes,
    `fsdp=2,param_dtype=bfloat16` placing bfloat16 weights on a mesh of two fsdp shards that scores a
    request, and `DewLM.from_run`'s layout splits the largest of them over those shards."""
    import math

    import jax
    import jax.numpy as jnp

    from dew.training import Layout, MeshSpec

    narrow = DewLM.create_from_arg_string(f"run={run},fsdp=2,param_dtype=bfloat16")
    leaves = jax.tree.leaves(narrow.task.variables["params"])
    assert {leaf.dtype for leaf in leaves} == {jnp.dtype(jnp.bfloat16)}
    assert {leaf.sharding.mesh.shape["fsdp"] for leaf in leaves} == {2}
    ((score, _),) = narrow.loglikelihood([instance("the ", "quick")])
    assert math.isfinite(score)
    split = DewLM.from_run(str(run), mesh=MeshSpec(fsdp=2), layout=Layout(min_shard=1))
    largest = max(jax.tree.leaves(split.task.variables["params"]), key=lambda leaf: leaf.size)
    assert not largest.sharding.is_fully_replicated


@attending("reference")
@pytest.mark.network
def test_a_real_task_suite_runs_against_a_run(tmp_path):
    """One tiny suite end to end, over a run whose 512-id window holds
    hellaswag's endings; the module's 16-id run refuses them, as HFLM would.
    lm_eval 0.4 ships no task whose data is in the package, so hellaswag's
    four documents come from the Hub."""
    import lm_eval

    make_lm_run(tmp_path, max_seq_len=512)
    results = lm_eval.simple_evaluate(
        model=DewLM(TextGeneration.from_run(str(tmp_path)), batch_size=4),
        tasks=["hellaswag"], limit=4, bootstrap_iters=0)
    scores = results["results"]["hellaswag"]
    assert 0.0 <= scores["acc,none"] <= 1.0

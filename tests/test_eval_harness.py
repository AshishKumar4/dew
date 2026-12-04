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

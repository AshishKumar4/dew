"""The Objective seam: an objective built on a compile-only GPU computes nothing (row 12259's witness), and
an objective holding others answers each capability they add."""

import jax
import pytest


def lm_objective(variables=None, **options):
    """A tiny decoder's language-model objective."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective

    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=1,
                              mlp_features=16, max_seq_len=8)
    return LMObjective(model, seq_len=4, variables=variables, **options)


def test_a_decision_objective_is_built_computing_nothing():
    """A decision objective over a decoder, built with a compile-only GPU the default device, on which
    nothing computes (a GPU tier's prepare): its head's width read of its backbone's states traced for
    shapes alone (`DecoderWrapper.head_size`), its tokens and key made within the trace, where made outside
    they raised on such a device (row 12259)."""
    from dew.data.text import ByteTokenizer
    from dew.decision import DecisionObjective, Specials
    from dew.decision.layout import SegmentLayout
    from dew.nn.kernels.generation import compile_only_gpus

    layout = SegmentLayout.state_first_row(max_len=32, head_max_len=24, option_tokens=6)
    with jax.default_device(compile_only_gpus("sm80")[0]):
        objective = DecisionObjective(lm_objective().model, tokenizer=ByteTokenizer(),
                                      specials=Specials(None, 10, 0, "\x00", 255), layout=layout)
    assert objective.model is not None


def held_objectives():
    """Each objective a run builds holding others, by name: a distillation of one decoder into another and a
    PPO policy beside its critic, whose actor is a GRPO objective."""
    from objective_cases import SEQ_LEN, decoder

    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.lm import LMObjective
    from dew.objectives.rl.ppo import PPOObjective, ValueHead

    return {"distillation": lambda: DistillationObjective(LMObjective(decoder(), SEQ_LEN),
                                                          LMObjective(decoder(), SEQ_LEN)),
            "ppo": lambda: PPOObjective(decoder(), SEQ_LEN, critic=ValueHead(decoder()))}


@pytest.mark.parametrize("name", ["distillation", "ppo"])
def test_an_objective_holding_others_answers_each_capability_they_state(name):
    """An objective holding others (a distillation's student and teacher, a PPO's actor) answers each
    capability of the objective protocol (`Objective`) a held one states otherwise than the protocol's
    default: delegated or composed, or named with the reason it answers by none (`undelegated`, over its
    classes), so a run of it drops nothing its held ones do (row 17565: a distillation dropped its
    student's `unfuse_head` and `tiles_first`, which the fit ladder reads, and stayed on a fused head)."""
    from dew.objectives.base import Objective

    def owner(klass: type, method: str) -> type:
        return next(each for each in klass.__mro__ if method in vars(each))

    wrapper = held_objectives()[name]()
    stated = {method for klass in type(wrapper).__mro__ for method in vars(klass).get("undelegated", {})}
    protocol = [method for method, value in vars(Objective).items() if not method.startswith("_")
                and (callable(value) or isinstance(value, (property, classmethod, staticmethod)))]
    dropped = sorted((held, method) for held, inner in vars(wrapper).items() if isinstance(inner, Objective)
                     for method in protocol if owner(type(inner), method) is not Objective
                     and owner(type(wrapper), method) is Objective and method not in stated)
    assert not dropped, dropped


def test_a_ppo_steps_work_counts_its_critics_forward_beside_its_actors():
    """A PPO policy's step's work (`model_flops`, `training_flops`, which a run's MFU reads) counts its
    critic's forward beside its actor's: a critic over a decoder adds that decoder's forward over the
    actor's inputs, and trains whole, three times it (row 17565: the MFU counted the actor's alone)."""
    from objective_cases import decoder
    from rl_cases import packed

    from dew.nn.flops import counted_flops
    from dew.objectives.rl.ppo import PPOObjective, ValueHead

    critic = decoder()
    objective, batch = packed(lambda seq_len: PPOObjective(decoder(), seq_len, critic=ValueHead(critic)))
    trunk, actor = counted_flops(critic, objective.real_lengths(batch)), objective.actor
    assert trunk > 0
    assert objective.model_flops(None, batch) == actor.model_flops(None, batch) + trunk
    assert objective.training_flops(None, batch) == actor.training_flops(None, batch) + 3 * trunk

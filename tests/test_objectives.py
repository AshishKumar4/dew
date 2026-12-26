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
    student's `tiles_first`, which the fit ladder reads)."""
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


@pytest.mark.mesh(devices=2)
def test_ppo_with_unbanked_looped_actor_plans_gathers_and_matches_sharded_updates():
    """Public `PPOObjective` with a packed rollout, an unbanked four-pass actor (`Loop(gathered=False)`),
    and a non-looped critic exposes the actor's loop and policy subtree for FSDP gathered planning,
    honors saved gathered-rung replay, and matches sharded actor/critic updates (row 17953)."""
    import dataclasses

    import jax.numpy as jnp
    import numpy as np
    import optax
    from bank_support import identical
    from jax.sharding import NamedSharding, PartitionSpec
    from reference_error import assert_computes_the_oracle
    from test_run_artifact import ppo_batch

    from dew.distributed.batches import batch_shardings, shard_batch
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.objectives.rl import PPOObjective, ValueHead
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training._candidates import candidate_for
    from dew.training.narrow import stored_root
    from dew.training.planning import FitSearch

    def to_f64(tree):
        return jax.tree.map(
            lambda x: jax.device_put(np.asarray(x, jnp.float64), x.sharding)
            if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating) else x,
            tree,
        )

    seq_len = 2
    with jax.enable_x64(new_val=True):
        actor_model = CausalTransformer(
            vocab_size=32, emb_features=16, num_layers=4, num_heads=2, head_dim=8, mlp_features=32,
            max_seq_len=32, dtype=jnp.float64, loop=Loop(4, layers=(1, 3), gathered=False))
        critic_model = ValueHead(CausalTransformer(
            vocab_size=32, emb_features=16, num_layers=2, num_heads=2, head_dim=8, mlp_features=32,
            max_seq_len=32, dtype=jnp.float64))
        ppo = PPOObjective(actor_model, seq_len, critic=critic_model, beta=0.0)
        sharded_ppo = PPOObjective(actor_model.clone(loop=Loop(4, layers=(1, 3), gathered="sharded")),
                                   seq_len, critic=critic_model.clone(), beta=0.0)
        mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
        advanced = TrainerAdvanced(layout=Layout(min_shard=1))
        trainer_g = Trainer(ppo, optax.sgd(0.1), key=0, mesh=mesh, checkpoints=None, tracker=None,
                            advanced=advanced)
        trainer_s = Trainer(sharded_ppo, optax.sgd(0.1), key=0, mesh=mesh, checkpoints=None, tracker=None,
                            advanced=advanced)
        batch = to_f64(shard_batch(mesh, ppo_batch(ppo, trainer_g, count=2)))
        assert ppo.loop_input_shape(batch) == (2, seq_len)

        state_g, _, _ = trainer_g.place()
        state_s, _, _ = trainer_s.place()
        state_g = dataclasses.replace(state_g, variables=to_f64(state_g.variables))
        state_s = dataclasses.replace(state_s, variables=to_f64(state_s.variables))
        looped = ppo.looped(state_g.variables)
        assert looped is not None and stored_root(state_g.variables, looped[1]) == ("policy",)

        with trainer_g._traced_on(mesh) as schedule:
            in_shard = batch_shardings(mesh, batch)
            replicated = NamedSharding(mesh, PartitionSpec())
            candidate = candidate_for(trainer_g._stepping(), state_g, batch, schedule,
                                      in_shard, replicated, 1, narrow=False)
            search = FitSearch(lambda split, narrow, *_: candidate_for(
                trainer_g._stepping(), state_g, batch, schedule, in_shard, replicated, split, narrow),
                lambda _: None, ppo, mesh, xla_defaults=False, narrow=False,
                ns_group=None, base=None, resumed=None)
            copy_bytes = search.gathered_copy(candidate)
            assert copy_bytes is not None and copy_bytes > 0, copy_bytes

        trainer_g._compiler.climb_to({"loop_gathered": True})
        assert trainer_g._compiler.stated_gathering(trainer_g._stepping(), state_g.variables) is True
        trainer_s._compiler.climb_to({"loop_gathered": True})
        assert trainer_s._compiler.stated_gathering(trainer_s._stepping(), state_s.variables) is False

        # Only the actor's gathered layers need their individual paths.
        assert "stages" in state_g.variables["params"]["critic"]["backbone"]
        # A supplied state can use the same stage count but stack both decoders. The
        # receiving trainer has to convert the policy and its mirrors back to layers.
        received = trainer_g._as_step(state_s)
        assert jax.tree.structure(received) == jax.tree.structure(state_g)
        identical(trainer_s.stored(state_s).variables, trainer_g.stored(received).variables)
        initial = trainer_g.stored(state_g)
        before = {part: [np.asarray(x) for x in jax.tree.leaves(initial.variables["params"][part])]
                  for part in ("policy", "critic")}
        step_g = trainer_g.compile(state_g, batch)
        step_s = trainer_s.compile(state_s, batch)
        next_g, loss_g, *_ = step_g(state_g, batch)
        next_s, loss_s, *_ = step_s(state_s, batch)
        assert_computes_the_oracle(np.asarray(loss_g), np.asarray(loss_s),
                                   "gathered vs sharded PPO loss", roundings=10_000)
        # Compare each trainer's state on its stored layers, regardless of the policy's layout.
        stored_g, stored_s = trainer_g.stored(next_g), trainer_s.stored(next_s)
        for part_name in ("policy", "critic"):
            g_leaves = jax.tree.leaves(stored_g.variables["params"][part_name])
            s_leaves = jax.tree.leaves(stored_s.variables["params"][part_name])
            assert any(not np.array_equal(np.asarray(a), b)
                       for a, b in zip(g_leaves, before[part_name], strict=True))
            for idx, (got, ref) in enumerate(zip(g_leaves, s_leaves, strict=True)):
                assert_computes_the_oracle(np.asarray(got), np.asarray(ref),
                                           f"PPO {part_name} leaf {idx}", roundings=10_000)


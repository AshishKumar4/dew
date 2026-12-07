"""The language-model run, as one typed record.

`LMRunConfig` is what an LM run parses from its command line and writes as
`run.json` next to the checkpoints. Every run records the model, the data,
the optimizer and the trainer. A decoder run also records the tokenizer its
ids came from and the preview policy it generates with.
`TextGeneration.from_run` and `Pretrained.from_run` read those two fields back
from that file, so a run that does not record them loads as weights with no
way to turn text into ids.

The three objectives a decoder can be trained under are one field, because
they share every other field. `lm` is the next-token loss, `masked_diffusion`
is MDLM over a bidirectional model, and `block_diffusion` is DiffusionGemma's
own fine-tuning objective. `run` trains it on the token files `dew tokenize`
wrote, which decide the vocabulary.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import tyro

from dew._records import integer, text
from dew.config import DecoderRunConfig, MetricConfig, ObjectiveConfig, Prepared
from dew.data.text import HFTokenizer, tokenizer_for
from dew.objectives.drawn import WHOLE, drawn_once
from dew.objectives.lm.objective import LMObjective, Perplexity, Samples
from dew.objectives.rl.rollout import Reward
from dew.optim import AdamW, OptimConfig
from dew.registry import ModelConfig, imported_argument, objectives
from dew.sampling.text import Sampling

if TYPE_CHECKING:
    from dew.objectives.rl.methods import PromptSettings, RolloutSettings


class Tokens(NamedTuple):
    """The token windows an LM run trains on (`LMRunConfig.tokens`)."""
    tokenizer: str
    vocab_size: int
    seq_len: int
    packed: bool


@dataclasses.dataclass(frozen=True)
class ServedRollout:
    """A prompt rollout drawn ahead of the trainer from Dew's own server (`RolloutScheduler.served`):
    `slots` rows the server decodes at once, `ahead` batches submitted before the trainer reads them, a
    rollout at most `max_lag` updates behind the trainer, and the weights pushed every `sync_every`
    updates. A `max_lag` above 0 trains on stale rollouts, which the objective's behavior importance
    weights (the objective's `behavior_importance`). With `page_size` the server pages its cache and shares
    prompt pages, so a group's samples of one prompt prefill it once; 'whole' keeps each row's cache whole;
    None pages it for the prompts a group's samples repeat, as a server's `PagedKV(shared=True)` does."""

    slots: int = 8
    ahead: int = 1
    max_lag: int = 1
    sync_every: int = 1
    page_size: int | Literal["whole"] | None = None


@dataclasses.dataclass(frozen=True)
class PromptRollout:
    """GRPO's synchronous rollout over a run's prompts (`RolloutScheduler.sampled`): `groups`
    completions of each prompt the policy draws under `sampling`, each at most `max_new_tokens`, each
    scored by `reward` against its prompt's record, their advantages by `estimator` (`group` by
    default), a completion that runs out of its budget trained as `truncation` says, and `admit` of a
    batch's prompts' groups trained on (every one by default). A step short of its groups after dynamic
    sampling (dapo's) draws the run's next prompt batches too, `generation_batches` in all at most
    (`RolloutScheduler.generation_batches`).

    `method` names a composition (`dew.objectives.rl.methods`: grpo, dapo, dr_grpo, gspo, cispo, gmpo,
    reinforce_pp, rloo), which fixes the objective's settings it names, stated as the objective's fields
    arguments refused, and the rollout's estimator, dynamic sampling and overlong punishment over
    `max_new_tokens`, ramping over its last `overlong_cache` tokens (a quarter of it where None);
    `estimator` is then the method's.

    `reward` is a function of a completion's text and its prompt's record (`dew.objectives.rl.Reward`), an
    instance of a class whose instances are (`dew.rl.sandbox.MathReward()`), or such a class, which the
    rollout calls an instance of at its defaults, recorded by its import path as a function is; the command
    line names a function or a class by its import path (`--rollout.reward dew.rl.sandbox:MathReward`). A
    reward outside Dew is imported before the run loads, as any class a run names is
    (`dew.registry.imported`).

    `served`, where given, draws the completions ahead of the trainer from Dew's own server
    (`ServedRollout`, `--rollout.served.slots 8`) in place of each step's own generation."""

    reward: Annotated[Reward, imported_argument()]
    groups: int = 4
    max_new_tokens: int = 32
    estimator: str | None = None
    truncation: str = "score"
    sampling: Sampling = dataclasses.field(default_factory=lambda: Sampling(temperature=1.0))
    method: str | None = None
    admit: int | None = None
    overlong_cache: int | None = None
    generation_batches: int = 1
    served: Annotated[ServedRollout, tyro.conf.subcommand("served")] | None = None

    def __post_init__(self) -> None:
        from dew.objectives.rl.methods import method
        from dew.objectives.rl.sessions import check_estimator, check_truncation

        if not callable(self.reward):
            raise ValueError("reward is a function of a completion and its prompt's record, not "
                             f"{self.reward!r}")
        if type(self.groups) is not int or self.groups < 2:
            raise ValueError("groups is the completions drawn of each prompt, at least two for an advantage")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens is a positive budget of completion tokens")
        if self.method is not None:
            method(self.method)
            if self.estimator is not None:
                raise ValueError(f"the method {self.method} fixes the estimator; leave "
                                 "--rollout.estimator out")
        if self.estimator is not None:
            check_estimator(self.estimator)
        check_truncation(self.truncation)
        if self.admit is not None and (type(self.admit) is not int or self.admit < 1):
            raise ValueError("admit is a positive number of each batch's prompts' groups, or None for all")
        if type(self.generation_batches) is not int or self.generation_batches < 1:
            raise ValueError("generation_batches is the most prompt batches a step draws, at least its own")
        if self.overlong_cache is not None and (
                self.method is None or not method(self.method).overlong
                or type(self.overlong_cache) is not int
                or not 0 < self.overlong_cache <= self.max_new_tokens):
            raise ValueError("overlong_cache is the last tokens of the budget a method's overlong punishment "
                             "ramps over (dapo's): positive, within max_new_tokens")

    def objective_settings(self) -> Mapping[str, object]:
        """The objective settings `method` fixes, which the run derives (`ObjectiveConfig.build`)."""
        from dew.objectives.rl.methods import method

        return {} if self.method is None else method(self.method).settings(self.max_new_tokens)

    def scheduler_settings(self) -> RolloutSettings:
        """The scheduler's settings: `method`'s (`Method.rollout`, its overlong window `overlong_cache`'s),
        else the estimator's, `group` by default."""
        from dew.objectives.rl.methods import RolloutSettings, method

        if self.method is None:
            return RolloutSettings(estimator=self.estimator or "group")
        return method(self.method).rollout(self.max_new_tokens, self.overlong_cache)

    def build(self, objective, decode, tasks: int):
        """The scheduler drawing over `objective`'s policy, decoding completions with `decode`, a batch
        of `tasks` prompts a process."""
        from numbers import Real

        from dew.data.prompts import PromptRecord
        from dew.objectives.rl import RolloutScheduler

        # A class names its instance at its defaults, the reward it calls (`MathReward`).
        scorer = self.reward() if isinstance(self.reward, type) else self.reward

        def reward(text: str, record: PromptRecord) -> float:
            score = scorer(text, record)
            if not isinstance(score, Real):
                raise ValueError(f"the reward {scorer!r} scored {type(score).__name__}, not a number")
            return float(score)
        settings: PromptSettings = {"decode": decode, "groups": self.groups,
                                    "max_new_tokens": self.max_new_tokens, "truncation": self.truncation,
                                    "sampling": self.sampling, "admit": self.admit,
                                    "generation_batches": self.generation_batches,
                                    **self.scheduler_settings()}
        served = self.served
        if served is None:
            return RolloutScheduler.sampled(objective, reward, **settings)
        return RolloutScheduler.served(objective, reward, tasks=tasks, slots=served.slots, ahead=served.ahead,
                                       max_lag=served.max_lag, sync_every=served.sync_every,
                                       page_size=served.page_size, **settings)


@dataclasses.dataclass(frozen=True)
class LMRunConfig(DecoderRunConfig):
    """A decoder's run (`DecoderRunConfig`) plus the settings specific to language models."""

    RESUMABLE: ClassVar[tuple[str, ...]] = (*DecoderRunConfig.RESUMABLE, "prompt", "max_new_tokens",
                                            "sampling")

    objective: ObjectiveConfig = dataclasses.field(
        default_factory=lambda: ObjectiveConfig(functools.partial(LMObjective)))
    """The objective and its arguments: lm, masked_diffusion (MDLM),
    block_diffusion (the official DiffusionGemma fine-tuning objective), or
    any objective by its import path that `LMObjective`'s arguments build:
    the decoder, `seq_len`, its starting `variables`, `samples` and
    `processor`. A step whose optimizer clips by the attention logit maxima
    (`muonclip`) asks the objective for them (`Step.qk_stats`), whichever
    objective it is."""
    # Its compute dtype is the run's numerics' (`TrainerConfig.precision`) unless its record states one.
    model: ModelConfig = dataclasses.field(
        default_factory=DecoderRunConfig.transformer_model)
    # GPT-3 Small's (Brown et al. 2020, table 2.1 and appendix B): peak rate 6e-4, weight decay 0.1,
    # the gradient's global norm clipped at 1.0, as nanoGPT trains its 124M model.
    optim: OptimConfig = dataclasses.field(
        default_factory=lambda: OptimConfig(lr=6e-4, optimizer=AdamW(weight_decay=0.1),
                                            clip=1.0))
    tokenizer: str = "byte"
    """The tokenizer the ids were written with: 'byte', or an HF tokenizer name."""
    prompt: str = ""
    """The prompt that validation samples continue; an empty prompt continues a newline."""
    max_new_tokens: int = 128
    """The number of tokens generated per validation sample; 0 logs no text."""
    sampling: Sampling = dataclasses.field(
        default_factory=lambda: Sampling(temperature=0.8, top_k=40))
    """The preview policy, recorded with the run for inference."""
    pretrained: str | None = None
    """The Hugging Face decoder to continue training from: a hub repo id,
    `repo@revision` (a branch, tag or commit), or a local directory in that
    layout. A run records a hub repo as `repo@commit`, with the commit it
    resolved to. The checkpoint sets the architecture, so of its fields
    the model's max_seq_len alone may be set."""
    rollout: Annotated[PromptRollout, tyro.conf.subcommand("rollout")] | None = None
    """The rollout a GRPO run trains on (`--rollout.reward`), over its chain's prompts
    (`dew.data.presets.prompts`): GRPO needs one, and another objective takes none. The model's
    context is a prompt and its completion."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.pretrained is None and self.loops:
            raise ValueError("a run's loop and passes run a --pretrained checkpoint's block; a fresh decoder "
                             "states its loop in --model")
        if self.objective.name == objectives.paths["block_diffusion"] and self.pretrained is None:
            raise ValueError("block_diffusion fine-tuning requires --pretrained")
        if (self.rollout is None) == (self.objective.name == objectives.paths["grpo"]):
            raise ValueError("a GRPO run trains on the completions its rollout draws (--rollout.reward), "
                             "and another objective on its data alone, with no rollout")

    def build_run(self) -> Prepared:
        """The objective this run names over its token files.

        The files decide the vocabulary; training and sampling decide the
        context, since generation decodes into a cache sized once at build
        time. A `pretrained` checkpoint decides the architecture instead, and
        the run records it as the commit it was read at. A fresh model records
        its vocabulary and context; a fine-tune records only its model choices,
        since the source supplies its geometry on every load. The objective's
        inference record holds the built model for `dew.pipeline`. An adapter
        binds to the model and the tree training starts from, the loaded weights
        or a fresh draw from the run's key, so the objective trains its factors
        alone. Each validation pass scores `val_metrics`, perplexity by default.
        """
        tokens = self.tokens()
        if objectives.label(self.objective.name) == "block_diffusion" and tokens.packed:
            raise ValueError("block_diffusion trains on spans of the stream, not packed documents")
        written, vocab_size = tokens.tokenizer, tokens.vocab_size
        if self.tokenizer != written:
            # Decoding with a different tokenizer than the ids were written with
            # produces text that says nothing about the model.
            raise ValueError(f"--tokenizer {self.tokenizer} does not match the token files, which were "
                             f"written with {written}")
        kind = objectives.label(self.objective.name)
        samples = None if kind == "block_diffusion" else self.samples()
        # The model reaches as far as its longest generation: a preview's, and a rollout's whole budget past
        # a full-width prompt, one token past the windows it learns on.
        generated = max(0 if samples is None else len(samples.prompt) + samples.max_new_tokens,
                        0 if self.rollout is None else tokens.seq_len + 1)
        context = tokens.seq_len + 1 if samples is None else max(tokens.seq_len, generated)
        run, source, own = self, None, None
        if self.pretrained is None:
            self.built_fresh()
            # A fresh masked-diffusion model may corrupt to the id past the
            # tokenizer's, as MDLM does, so the table covers its mask id too.
            mask = self.model.arguments.get("mask_token_id")
            table = max(vocab_size, mask + 1) if isinstance(mask, int) else vocab_size
            fields = {**self.model.fields, "max_seq_len": context, "vocab_size": table}
            model = self.model.build(max_seq_len=context, vocab_size=table, **self.numerics_fields())
            # The run records the model it built, the widths its data derived among its fields.
            run = dataclasses.replace(run, model=self.model.with_fields(max_seq_len=context,
                                                                         vocab_size=table))
        elif (own := self.resumed_own()) is not None:
            # Resumed, the run trains the model its own step built, as it recorded it, its loop and adapter
            # among it, at the remat the run configures (`unclimbed`, its plan's rung restored from the step's
            # rung record), over that step's shapes, with what its task took from its source (row 15505):
            # its source neither read nor exported (row 15383).
            from dew.inference.tasks import saved_model
            from dew.training.memory import unclimbed

            built = saved_model(own.run.record, None)
            model, fields = unclimbed(built.build()), dict(built.fields)
        else:
            source = self.pretrained_source(written, vocab_size, context)
            source = self.looped(source)
            # Its fields name the mask id a masked objective reads, which a loop leaves as loaded.
            model, fields = source.model, dict(source.model_config)
        variables = own.shapes if own is not None else None if source is None else source.variables
        if self.lora is not None and own is None:
            if source is None:
                key = jax.random.key(self.trainer.key)
                # One program, not each operation's (row 8732).
                base = drawn_once(lambda _, draw: model.init(draw, jnp.zeros((1, tokens.seq_len), jnp.int32)),
                                  None, key, WHOLE)
                adapter = self.lora.apply(model, base, key=jax.random.fold_in(key, 1))
                model, variables = adapter.model, adapter.variables
            else:
                source = source.adapt(self.lora, key=self.trainer.key)
                model, variables = source.model, source.variables
        # A resume binds its step's model as the source its task took settings from (`ResumedStep.source`).
        start = own.source(model) if own is not None else source
        if kind == "masked_diffusion":
            objective = self.masked_objective(model, fields, variables, start)
        elif kind == "block_diffusion":
            objective = self.block_objective(model, variables, start)
        else:
            # A rollout's method fixes the objective settings it names (`PromptRollout.method`). A new run's
            # fresh model whose own loop gates its exits takes the exit objective too (`fresh_gate`), its
            # weight recorded among the objective's arguments, so a resume reads it as the run trained it
            # (`recorded_gate`), where one started before reads none.
            exits = self.exit_settings()
            resumed = None if exits or source is not None else self.resumed_run()
            gate = ({} if exits or source is not None else self.recorded_gate(model, resumed)
                    if resumed is not None else {} if own is not None else self.fresh_gate(model))
            if gate:
                run = dataclasses.replace(run, objective=run.objective.with_fields(**gate))
            objective = run.objective.build(
                model=model if start is None else start, seq_len=tokens.seq_len, variables=variables,
                samples=samples, processor=self.processor(), **exits,
                **({} if self.rollout is None else self.rollout.objective_settings()))
        # Compiled once: the run's length and its cadences are read off this loader, which `train` trains on.
        loaded, held = self.compiled(objective.data(), self.chain(), self.validation)
        scored = self.trainer.eval_interval(loaded) is not None and bool(held)
        validation = run.validation_metrics(validates=scored)
        decode = tokenizer_for(written).decode
        if self.rollout is None:
            return Prepared(run, objective, loaded, metrics=validation, validation=held)
        rollout = self.rollout.build(objective, decode, loaded.batch // jax.process_count())
        # The stream as the rollout reads it: one drawn ahead registers each batch as the trainer reads it.
        return Prepared(run, objective, rollout.tasks(loaded), metrics=validation, validation=held,
                        rollout=rollout)

    def fresh_gate(self, model) -> dict[str, float]:
        """The exit objective's weight (`EXIT_ENTROPY`) for the model a new run builds fresh where its own
        loop gates its exits (`Loop.exit_gate`), which the run's loop states none of (`exit_settings`): its
        gate, drawn at zero, is trained by that objective alone (row 15793). Only for a language model's
        objective, which weighs it, stating neither `exit_entropy` nor `pass_weights` (each a weighing of the
        passes, which it keeps as given); none else."""
        from dew.nn.backbones.looping import EXIT_ENTROPY
        from dew.nn.protocols import Looped

        loop = model.loop if isinstance(model, Looped) else None
        objective = self.objective.bound.func
        stated = self.objective.fields
        if (loop is None or not loop.exit_gate or not (isinstance(objective, type)
                                                       and issubclass(objective, LMObjective))
                or "exit_entropy" in stated or "pass_weights" in stated):
            return {}
        return {"exit_entropy": EXIT_ENTROPY}

    def recorded_gate(self, model, directory: str) -> dict[str, float]:
        """The exit objective's weight the record of the run this one resumes (in `directory`) holds, where
        this run would derive it fresh (`fresh_gate`), its caller stating it no more than that run's did: the
        weight it trained with, so its objective is rebuilt as it recorded it and its resume continues it
        (row 15821: a resume of the unchanged config derived none and was refused); none where the record
        holds none, a run started before the weight was derived. The record holds a derived weight as it holds
        one its caller stated, so a resume that drops a weight its run stated continues with it too."""
        name = self.trainer.name
        if name is None or not self.fresh_gate(model):
            return {}
        with self.trainer.checkpoints(name) as checkpoints:
            saved = self._saved_record(directory, checkpoints)
        recorded = None if saved is None else self._saved_as(saved)
        held = None if recorded is None else recorded.objective.fields.get("exit_entropy")
        return {"exit_entropy": float(held)} if isinstance(held, int | float) else {}

    def default_metrics(self, *, validates: bool) -> tuple[MetricConfig, ...]:
        """Perplexity, where the run evaluates a validation split it holds."""
        return (MetricConfig(functools.partial(Perplexity)),) if validates else ()

    def tokens(self) -> Tokens:
        """The token windows this run trains on, as its chain states them (`Dataset.facts`): their
        tokenizer, vocabulary and length. Raises ValueError for a chain that states none, which an LM
        run cannot size its model for."""
        facts = self.chain().facts()
        if self.rollout is not None:
            return self._prompted(facts, self.rollout)
        missing = [name for name in ("tokenizer", "vocab_size", "seq_len") if facts.get(name) is None]
        if missing:
            raise ValueError(f"an LM run trains on token windows (dew.data.presets.lm, sft or "
                             f"token_windows); this chain states no {', '.join(missing)}")
        return Tokens(text(facts["tokenizer"], "tokenizer"), integer(facts["vocab_size"], "vocab_size"),
                      integer(facts["seq_len"], "seq_len"), bool(facts.get("packed", False)))

    @staticmethod
    def _prompted(facts, rollout: PromptRollout) -> Tokens:
        """A rollout run's tokens: its prompts' tokenizer and vocabulary, and a context of a prompt
        (`dew.data.presets.prompts`'s width) and its completion, less the last token, which no
        position predicts from."""
        from dew.data.prompts import PROMPT_KEY

        shape = facts.get("fields", {}).get(PROMPT_KEY) if isinstance(facts.get("fields"), dict) else None
        if facts.get("tokenizer") is None or not shape:
            raise ValueError("a rollout run trains on rendered prompts (dew.data.presets.prompts); this "
                             "chain states no prompt width or tokenizer")
        tokenizer = text(facts["tokenizer"], "tokenizer")
        width = integer(shape[-1], "prompt width")
        return Tokens(tokenizer, tokenizer_for(tokenizer).vocab_size, width + rollout.max_new_tokens - 1,
                      packed=False)

    def processor(self):
        """The run's tokenizer as its checkpoints record it for every loader."""
        from dew.inference import RunProcessor

        return RunProcessor(tokenizer_for(self.tokenizer))

    def samples(self) -> Samples:
        """What the objective generates and decodes at every validation. The
        policy is kept with no preview budget too: the run records it, and its
        export and `dew.pipeline` decode with it."""
        if self.max_new_tokens <= 0:
            return Samples(prompt=[], max_new_tokens=0, sampling=self.sampling)
        tokenizer = tokenizer_for(self.tokenizer)
        return Samples(prompt=tokenizer.encode(self.prompt or "\n"), max_new_tokens=self.max_new_tokens,
                       sampling=self.sampling, decode=tokenizer.decode)

    def pinned(self) -> LMRunConfig:
        """This run with its Hub sources at their commits (`RunConfig.pinned`), `pretrained` among them
        (`SourceReference.pinned`)."""
        from dew.interop.sources import pinned_source

        if self.pretrained is None:
            return super().pinned()
        if (resumed := self.resumed_run()) is not None:
            # A resume's source pinned as its record names it, its source read nowhere.
            return super().pinned().pinned_as_resumed(resumed, "source.step", "pretrained")
        run = super().pinned().with_pinned_run(self.pretrained)
        pretrained = pinned_source(self.pretrained)
        return run if pretrained == self.pretrained else dataclasses.replace(run, pretrained=pretrained)

    def pretrained_source(self, written: str, vocab_size: int, context: int):
        """The bundle `pretrained` names, at the commit the run pinned it to (`pinned`).

        The checkpoint decides every architecture field, so the model flags
        may say only how far the KV cache reaches, the compute dtype and the
        attention kernel. The token files' tokenizer has to be the
        checkpoint's: continuing pretraining on ids from another vocabulary
        trains the embedding table against noise.
        """
        from dew.interop import Pretrained
        from dew.interop.sources import SourceReference

        assert self.pretrained is not None
        self.sourced_model()
        choices = ("max_seq_len", "dtype")
        overridden = sorted(set(self.model.fields) - set(choices))
        if overridden:
            raise ValueError(f"the run's model sets {overridden}, which the checkpoint at {self.pretrained} "
                             f"decides. Only {', '.join(choices)} are still choices.")
        reach = self.model.fields.get("max_seq_len", context)
        if reach is not None and not isinstance(reach, int):
            raise ValueError(f"the model's max_seq_len is {reach!r}; the context a checkpoint is reloaded at "
                             "is a number of tokens")
        reference = SourceReference.parse(self.pretrained)
        # The checkpoint computes in the run's compute dtype and stores its parameters as its source
        # keywords say, by whether the run trains it.
        loaded = Pretrained.load(reference.name, dtype=jnp.dtype(self.compute_dtype()),
                                 max_seq_len=reach, revision=reference.revision,
                                 # An adapter keeps its source as it is.
                                 **self.source_keywords(frozen=self.lora is not None))
        if not same_vocabulary(written, loaded, reference.name):
            raise ValueError(f"the token files were written with {written}, and {self.pretrained} "
                             "expects its own tokenizer's ids. Retokenize with "
                             f"--tokenizer {reference.name}.")
        # A decoder's embedding table is usually padded past the tokenizer's ids
        # (Qwen3 stores 151936 rows for 151669 tokens), so covering them is the
        # requirement, not matching the count.
        if loaded.model.vocab_size < vocab_size:
            raise ValueError(f"{self.pretrained} has room for {loaded.model.vocab_size} ids and the token "
                             f"files use {vocab_size}")
        return loaded

    def masked_objective(self, model, fields, variables, source=None):
        """MDLM over a bidirectional model, its mask id from the model's fields.

        A `pretrained` diffusion checkpoint carries `mask_token_id`; a
        from-scratch run names it beside the model's causal=False. A token window is
        `seq_len + 1` ids wide, and masked diffusion has no shift, so it
        denoises the whole row. The validation text is the unmasked rows
        decoded with the run's tokenizer, or bare ids with no preview budget. A loaded `source` is
        what the objective binds, so its end-of-sequence ids reach the task."""
        from dew.diffusion.discrete import MDLM

        mask = fields.get("mask_token_id")
        if mask is None:
            raise ValueError("masked_diffusion trains a model with a mask token id: continue a --pretrained "
                             "diffusion checkpoint, which carries one, or name the model's mask_token_id "
                             "beside causal=False")
        decode = None if self.max_new_tokens <= 0 else tokenizer_for(self.tokenizer).decode
        return self.objective.build(model=model if source is None else source,
                                    process=MDLM(mask_id=int(mask))(), seq_len=self.tokens().seq_len + 1,
                                    decode=decode, variables=variables, processor=self.processor())

    def block_objective(self, model, variables, source=None):
        """Each complete token-window row split into the clean prompt the run
        names (the objective's `prompt_length`) and response canvases, over a loaded `source`
        where there is one, whose end-of-sequence ids the task takes."""
        from dew.nn.protocols import BlockDenoiser

        if not isinstance(model, BlockDenoiser):
            raise ValueError("block_diffusion requires a model that denoises canvases, as "
                             "DiffusionGemma does")
        prompt = self.objective.fields.get("prompt_length")
        width = self.objective.fields.get("canvas_size") or model.canvas_length
        if not isinstance(prompt, int) or not isinstance(width, int):
            raise ValueError("block_diffusion splits each row at its objective's prompt_length")
        response = self.tokens().seq_len + 1 - prompt
        if width < 1 or response < width or response % width:
            raise ValueError("seq_len + 1 must equal prompt_length plus whole training canvases")
        return self.objective.build(model=model if source is None else source, num_canvases=response // width,
                                    variables=variables, processor=self.processor())


def same_vocabulary(written: str, loaded, name: str) -> bool:
    """Whether the token files' tokenizer `written` is the vocabulary of the
    checkpoint `loaded`, read as `name`.

    An export carries its tokenizer's own files, not the name it was made
    with, so the vocabularies are compared: the byte vocabulary, which has
    no files, by the `byte` an export records for it; an HF one by its
    token-to-id table, against the files in the checkpoint's directory, or
    by name where the checkpoint carries none.
    """
    if written == "byte" or loaded.tokenizer == "byte":
        return written == loaded.tokenizer
    match loaded.tokenizer:
        case HFTokenizer() as held:
            # A saved run's own tokenizer, the copy it holds (`dew.data.text.tokenizer_for(..., held=run)`).
            carried = held.tokenizer
        case _ if loaded.processor is None:
            return written == name
        case _:
            carried = HFTokenizer(str(loaded.source), local_files_only=True).tokenizer
    return HFTokenizer(written).tokenizer.get_vocab() == carried.get_vocab()


__all__ = ["LMRunConfig"]

"""Masked diffusion language modelling (MDLM, by Sahoo and coauthors, 2024).

A row of token ids is corrupted by masking each position with the process's
probability at a drawn time. The model reads the whole corrupted row, its
states attending both ways (`dew.nn.protocols.TokenModel` with `causal` False),
and predicts the original tokens through its head. The loss
is the cross entropy at the masked positions, under a distribution that
gives the mask token no mass (MDLM's SUBS parameterization), weighted by
the process's NELBO weight and averaged over every position of the batch.
That average is the continuous-time negative ELBO the paper trains. The
cross entropy runs the head by the one policy every token objective takes
(`dew.objectives.lm.head`): its whole logits kept where they fit, tiled where
the fit ladder moves it.

Evaluation scores every row's corruption loss as `TokenScores`, so
perplexity-style metrics read the negative ELBO; the preview hook alone
generates, and decodes the configured display count.

`pretrained` continues from a released masked-diffusion checkpoint (LLaDA,
Dream) instead of a fresh init. It reaches the trainer's state JIT as data
through `held_variables`, so the loaded tree is an argument of that
compilation rather than a constant embedded in the executable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.artifacts import TokenScores
from dew.batch import DOCUMENTS_FIELD, TEXT_KEY, Batch, Variables, counted_passes, thaw
from dew.diffusion.discrete import MDLM_STEPS, REVEALED_UNDEFINED, Confident, DiscreteProcess, Unmask, aligned
from dew.inference.tasks import MaskedGeneration, MaskedSettings, processor_settings
from dew.inputs import Field, InputSpec, OutsideTable
from dew.layout import field_coordinates, flat_field, real_slots
from dew.nn.kernels.options import collected
from dew.nn.moe import ROUTER_COLLECTION
from dew.nn.precision import at_least_fp32
from dew.nn.progress import progressed
from dew.nn.protocols import REFINEMENT, Lacks, TokenModel
from dew.objectives.base import (
    OMITTED,
    Aux,
    EMASpec,
    Omitted,
    Pooled,
    Ratio,
    Shown,
    Source,
    Step,
    ended,
    model_rngs,
)
from dew.objectives.lm.chunked import final_read, read_method, refuse_without_logits
from dew.objectives.lm.head import HeadedObjective
from dew.objectives.lm.objective import batch_text, text_preview
from dew.objectives.refinement import (
    RefinementLoss,
    estimate,
    mass_weighted,
    owned_masses,
    owners,
    query_rngs,
    refinement_terms,
    token_documents,
    walks,
    with_term,
)
from dew.objectives.routing import ExpertBalance, RoutedStatistics, apply_routed, reduce_routed
from dew.sampling.walks import sample

if TYPE_CHECKING:
    from dew.inference.tasks import Processor
    from dew.interop.decoder_parts import MaskedWalk

_DEFAULT_SOLVER = Unmask()


@runtime_checkable
class Walking(Protocol):
    """A loaded source that names the walk its release generates by, its solver, steps, block and the time
    its grid runs to, or None, as `dew.interop.PretrainedMaskedDecoder` does (`masked_walk`)."""

    @property
    def masked_walk(self) -> MaskedWalk | None: ...


class MaskedDiffusionObjective(HeadedObjective[Ratio | RoutedStatistics, Variables]):
    """Trains a masked diffusion model on the MDLM negative ELBO.

    A batch holds `[B, seq_len]` token ids under `batch["text"]`, and packed
    windows also their `text_coordinates` (`dew.layout.Coordinates`).
    `head_chunks` and `head_tile` set how the head is scored, as an LM's
    (`LMObjective`). `balance` trains the routers of a mixture as an LM's does
    (`ExpertBalance`, `dew.objectives.routing`).
    """

    untraced: ClassVar[Mapping[str, str]] = {
        "samples": "its preview's count (`preview`), which its loss, draw and optimizer do not read",
        "decode": "its preview's decoding of ids to text (`preview`), which its loss, draw and optimizer do "
                  "not read"}

    saved_task = MaskedGeneration
    settings = MaskedSettings
    passes_progress = True
    shown: Mapping[str, Shown] = {
        "masked_accuracy": Shown(better="higher", percent=True), "masked_fraction": Shown(percent=True)}

    def __init__(
        self,
        model: nn.Module | Source,
        process: DiscreteProcess,
        seq_len: int,
        *,
        head_chunks: int = 4,
        head_tile: tuple[int, int] | Literal['whole', 'tiled'] | None = None,
        balance: ExpertBalance | None = None,
        ema_decay: float | None = 0.999,
        solver: Unmask | Confident | None = None,
        steps: int | None = None,
        block: int | None | Omitted = OMITTED,
        samples: int = 4,
        decode: Callable[[Sequence[int]], str] | None = None,
        variables: Variables | None | Omitted = OMITTED,
        processor: Processor | None | Omitted = OMITTED,
        eos_token_ids: Sequence[int] | Omitted = OMITTED,
        refinement: RefinementLoss | None = None,
    ):
        """Build an MDLM objective over `model` for `seq_len`-token rows.

        `model` gives its logits, from its final states through its head or
        from its tokens (`chunked.reads_states`, `Logits`), and its states
        attend both ways (`TokenModel` with `causal` False), as
        `CausalTransformer(causal=False)`'s do. `solver`, `steps` and `block`
        set how generation unmasks in the task `pipeline` returns, and `solver`
        and `steps` how the preview does, which walks whole rows; None for
        `solver` or `steps` takes a loaded source's own walk where its family
        declares one (`masked_walk`, LLaDA2.0's blocks, Dream's grid), else
        `Unmask` over MDLM's steps, and an omitted `block` the source's walk's
        where the solver is omitted too, else the whole response. Taking the
        source's walk takes the time its grid runs to into `process` where
        `process` states none (`DiscreteProcess.endpoint`), so the run's task,
        saved and served, walks the release's grid.
        `samples` is how many rows the preview draws. `decode` turns a row of ids into the text the artifact
        shows;
        with None, the artifact shows the ids alone.

        `model` may be a loaded source, such as a released LLaDA or Dream
        checkpoint, and `variables` and `processor` override its own
        (`Objective.bind_model`), as `eos_token_ids`, the ids its task's
        responses stop at, overrides the source's (`ended`)."""
        self.eos_token_ids = ended(model, eos_token_ids)
        # The source's own walk, where its family declares one, for what the caller omits.
        walk = model.masked_walk if isinstance(model, Walking) else None
        own_solver, own_steps, own_block = ((_DEFAULT_SOLVER, MDLM_STEPS, None) if walk is None
                                            else (walk.solver, walk.steps, walk.block))
        if walk is not None and solver is None and walk.endpoint is not None and process.endpoint is None:
            process = replace(process, endpoint=walk.endpoint)
        # A walk the caller names (its solver) keeps the block it names, none where it names none.
        block = (own_block if solver is None else None) if block is OMITTED else block
        solver = own_solver if solver is None else solver
        steps = own_steps if steps is None else steps
        model = self.bind_model(model, variables=variables, processor=processor)
        if not isinstance(model, TokenModel) or model.causal:
            raise Lacks("bidirectional",
                        "a masked diffusion model reads the whole corrupted row, so its states attend "
                        "both ways (TokenModel with causal False), as CausalTransformer(causal=False)'s do")
        refuse_without_logits(model, "masked diffusion")
        self.model = model
        self.process = process
        self.seq_len = seq_len
        self.balance = balance
        self.refinement = refinement.require_scores() if refinement is not None else None
        self.use_head(head_chunks, head_tile)
        self.solver = solver
        self.steps = steps
        self.block = block
        self.samples = samples
        self.decode = decode
        text = Field.indexing(TEXT_KEY, (seq_len,), model)
        # The mask id is placed inside the compiled step, where no host check of a batch sees it.
        if text.table is not None and not text.admits(process.mask_id):
            raise OutsideTable("the masking process's mask_id", process.mask_id, text.table.rows)
        self.inputs = InputSpec(sample=text)
        self.ema = EMASpec.constant(ema_decay)

    @property
    def _sample(self):
        return self.program('sample', self._sample_impl, static_argnames=("count",))

    def data(self, tokenizer=None):
        from dew.data.pipeline import ObjectiveData
        from dew.data.steps.text import FixedTokens

        geometry = FixedTokens(self.seq_len)
        return ObjectiveData(train=(geometry,), evaluate=(geometry,))

    def task_settings(self) -> MaskedSettings:
        """The row length, response budget, process, solver, sampling steps, end-of-sequence ids, and
        tokenizer or source processor: the task's own."""
        return MaskedSettings(seq_len=self.seq_len, max_new_tokens=self.seq_len, process=self.process,
                              solver=self.solver, sampling_steps=self.steps, block=self.block,
                              eos_token_ids=self.eos_token_ids,
                              **processor_settings(self.processor))

    def fresh_variables(self, key: jax.Array, held: Variables | None) -> Variables:
        return self.model.init(key, jnp.zeros((1, self.seq_len), jnp.int32))

    def row_tokens(self, batch: Batch) -> int | None:
        """The tokens of each row, every one of them a slot the corruption may mask."""
        return self.inputs.sample.held(batch)[-1] if self.inputs is not None else None

    def loss(self, variables, batch, step: Step):
        if step.training and self.refinement is not None:
            self.refinement.check_count(batch)
        nelbo, aux, _ = self._scored(variables, batch, step, train=step.training, refine=step.training)
        return nelbo, aux

    def training_flops(self, model, batch: Batch) -> float:
        """Three passes of the model's forward, and three of the refinement term's one query where the
        objective states one (`refinement`)."""
        model = self.model if model is None else model
        lengths = self.real_lengths(batch)
        query = 0.0 if self.refinement is None else self.refinement.work(model, lengths)
        return super().training_flops(model, batch) + query

    def _evaluation_scores(self, params, batch, step) -> TokenScores:
        """Return the negative ELBO of every token in the batch.

        One noise level and one masking are drawn by each example, as in
        training (`Step.sample`), with dropout off. Every real token counts: a masked token
        scores its weighted cross entropy, a visible one scores zero, and a
        packed window's padding has no weight. So `perplexity` over a
        validation pass is the exponential of the ELBO bound per token, the
        number MDLM reports."""
        return self._scored(params, batch, step, train=False)[2]

    def _validation_scores(self, params, batch, step: Step) -> tuple[Ratio | RoutedStatistics, TokenScores]:
        nelbo, _, scores = self._scored(params, batch, step, train=False)
        return nelbo, scores

    @property
    def reads_pass_counts(self) -> bool:
        """Its loss runs its model at a microbatch's count (`counted_passes`), as a language model's does."""
        return self.refinement is None or not self.refinement.needs_fixed_count

    def counted_forward(self, module: nn.Module) -> str | None:
        """The method its loss reads its model by (`chunked.read_method`), which takes a call's count."""
        return read_method(module) if module is self.model else None

    def reduce_loss(self, stats: Ratio | RoutedStatistics) -> tuple[jax.Array, jax.Array]:
        return reduce_routed(self.balance, stats)

    def apply_effects(self, variables: Variables, effects: Variables) -> Variables:
        return apply_routed(self.balance, variables, effects)

    def _scored(self, params, batch, step: Step, *, train: bool, refine: bool = False
                ) -> tuple[Ratio | RoutedStatistics, Aux[Variables], TokenScores]:
        """The negative ELBO, its reports and the per-token scores, from one corruption of the batch,
        with the attention logit maxima of its forward where the step asks for them (`Step.qk_stats`),
        the routers' balance terms where the objective balances them (`balance`), and the refinement term
        where `refine` asks for the one it states (`refinement`), each document weighed by its real
        tokens, as the ELBO's mass weighs them."""
        tokens, losses, weights, counted, predicted, real, sown, refined = self._token_losses(
            params, batch, step, train=train, refine=refine and self.refinement is not None)
        prediction = Ratio(self.row_mean(losses, batch, weights=weights).total,
                           self.row_mean(real.astype(at_least_fp32(losses.dtype)), batch).total)
        correct = predicted == tokens
        reported: dict[str, jax.Array | Pooled] = {
            "masked_accuracy": self.accuracy(correct.astype(losses.dtype), batch, counted),
            "masked_fraction": Ratio(jnp.sum(counted, dtype=losses.dtype), jnp.sum(real, dtype=losses.dtype)),
        }
        if refined is not None:
            assert self.refinement is not None
            prediction = with_term(prediction, refined, self.refinement.weight)
            reported["refinement"] = refined
        statistics: Ratio | RoutedStatistics = prediction
        effects = None
        if self.balance is not None:
            fields = batch_text(batch).token_fields
            rows = tokens.shape[0]
            queries = real_slots(fields, tokens.shape) & (self.row_weights(batch, rows) > 0)[:, None]
            routing = sown.get(ROUTER_COLLECTION, {})
            statistics, effects, metrics = self.balance.compose(
                params, prediction, routing, batch, queries, fields)
            reported.update(metrics)
        qk, inspected, amax = step.observed(sown)
        aux = Aux(metrics=reported, qk_stats=qk, effects=effects, inspected=inspected, amax=amax)
        return statistics, aux, TokenScores(losses * weights, real.astype(losses.dtype), correct)

    def _token_losses(self, params, batch, step: Step, *, train: bool, refine: bool = False):
        """Corrupt the batch once, each row's noise level and mask its example's own (`Step.sample`),
        and score it, with its documents' refinement terms and masses where `refine` asks for them
        (`_refined`, its weighted `Ratio`), else None, last.

        Returns the rows, their per-token cross entropies under that
        corruption, the time weight of each masked token, the mask itself,
        the argmax prediction, which slots hold text, and the collections the forward sowed: `qk` where
        the step asks for it (`Step.qk_stats`) and the routers' where the objective balances them.

        The model reads every field the batch's `ModelInputs` carries, and a
        model that takes no such field refuses it. A packed batch
        (``presets.lm(..., pack="first-fit")``) lays each window's documents out in
        `text_coordinates`, segment 0 for the padded tail, with their
        positions. Each document then attends to itself alone, in both
        directions, with its own positions, and the tail is neither masked
        nor scored: a packed window scores as its documents would one by one.
        Padding that the validity marks (`attention_mask`, or the coordinates'
        `valid`) is not masked or scored either (`real_slots`), and a media
        placeholder (`image_indices` or `audio_indices` at or above zero) is
        the media's slot, which the model reads and nothing masks or predicts.
        """
        params = thaw(params)
        prepared = batch_text(batch)
        tokens = prepared.tokens
        if tokens.shape[-1] != self.seq_len:
            raise ValueError(
                f"the objective was built for {self.seq_len}-token rows, got {tokens.shape[-1]}")
        fields = prepared.token_fields
        real = real_slots(fields, tokens.shape)
        for media in ("image_indices", "audio_indices"):
            indices = flat_field(fields, media)
            if indices is not None:
                real &= indices < 0
        rows = tokens.shape[0]
        # MDLM's antithetic times: each example a point in its own stratum of the update's examples.
        places, count = step.places(rows)
        uniforms = step.sample("time uniforms", jax.random.uniform, (), rows=rows)
        t = step.boundary("times", self.process.stratified(uniforms, places, count))
        draws = step.sample("mask uniforms", jax.random.uniform, tokens.shape[1:], rows=rows)
        _, is_masked = self.process.masked(draws, tokens, t)
        is_masked = step.boundary("mask", is_masked & real)
        dropout_key = jax.random.fold_in(step.key, 2)
        masked = jnp.where(is_masked, self.process.mask_id, tokens)

        # Each position's prediction, as the checkpoint's logits line up with its inputs.
        opened = step.sown(*([ROUTER_COLLECTION] if self.balance is not None else []),
                           *([REFINEMENT] if refine else []))
        observed = final_read(self.model, params, masked, train=train,
                              rngs=model_rngs(dropout_key, training=train),
                              mutable=opened or False, capture_intermediates=False,
                              **prepared.kwargs(), **progressed(self.model, self.progress(step)),
                              **counted_passes(batch))
        read, sown = observed if opened else (observed, {})
        read = aligned(self.model, read, fields)
        # MDLM's SUBS parameterization gives the mask token no mass: it is
        # never a target, so the partition and the prediction leave it out.
        mask_id = self.process.mask_id
        losses, predicted, _ = self.head_terms(self.model, params, read, tokens, excluded=mask_id)
        # A slot that holds no text scores nothing: its token may be the mask's, which the partition
        # leaves out, and its +inf times a zero weight would be NaN.
        losses = jnp.where(real, losses, 0.0)
        counted = is_masked.astype(losses.dtype)
        weights = step.boundary("loss weights", self.process.weight(t))
        refined = self._refined(params, sown, masked, prepared, real, batch, step) if refine else None
        return (tokens, losses, counted * weights[:, None], counted, predicted, real, sown, refined)

    def _refined(self, params, sown, masked: jax.Array, prepared, real: jax.Array, batch: Batch,
                 step: Step) -> Ratio:
        """The refinement term of each document the corrupted rows `masked` hold
        (`dew.objectives.refinement`, a numbered pack's by `DOCUMENTS_FIELD`, a row its own else), its query
        over the forward's own inputs, its `real` tokens alone, each document weighed by them as the ELBO's
        mass counts them, a filled row's none (`row_weights`)."""
        documents, segments = token_documents(batch.get(DOCUMENTS_FIELD),
                                              field_coordinates(prepared.token_fields, masked.shape))

        given = {**prepared.kwargs(), **progressed(self.model, self.progress(step))}

        def query(_site, anchor, at, tau, store):
            def asked(module, *point):
                return module.refined(*point, train=True, store=store, **given)
            return estimate(self.model.apply(params, anchor, at, tau, masked, rngs=query_rngs(step.key),
                                             method=asked), at)

        rows = masked.shape[0]
        terms = refinement_terms(query, walks(sown), step, rows=rows, documents=documents, segments=segments,
                                 real=real, term=self.refinement, model=self.model)
        counted = real.astype(jnp.float32) * self.row_weights(batch, rows)[:, None]
        owned = owners(rows, documents, counted if segments is None else segments)
        return mass_weighted(terms, owned_masses(counted, owned, terms.shape[0]))

    def _sample_impl(self, params, key, *, count: int):
        """`count` rows sampled from noise, and whether a position stayed masked, its scores holding
        no distribution (`Unmask`)."""
        denoise = self.process.denoiser(self.model, thaw(params))
        x_T = self.process.noise(key, (count, self.seq_len))
        sampled = sample(denoise, x_T, self.steps, solver=self.solver, key=key)
        return sampled, jnp.any(sampled == self.process.mask_id)

    @property
    def draws_preview(self) -> bool:
        """Whether the preview draws a row (`samples`): one of none draws nothing, so a tracked run skips it
        (`dew.config.RunConfig.skipped_preview`)."""
        return self.samples > 0

    def preview(self, params, batch, step: Step, *, scored=None):
        """Generate `samples` rows on every process, then decode them on process zero.

        The other processes return None. Without `decode`, the artifact holds
        the ids alone.
        """
        def generate(prepared):
            weights, count = prepared
            sampled, undefined = self._sample(weights, step.key, count=count)
            if collected():
                # Its programs compiled ahead of the evaluation that draws it (`collecting`), nothing drawn.
                return None
            if bool(jax.device_get(undefined)):
                raise ValueError(REVEALED_UNDEFINED)
            return sampled, None, None

        return text_preview("masked diffusion preview",
                             lambda: (self.evaluation_variables(params, step), self.samples), generate,
                             self.decode)

    def preview_programs(self, params, batch, step: Step, *, scored: bool) -> None:
        """Its sampler's programs (`Objective.preview_programs`): its own preview's, which draws nothing while
        they compile (`collected`), whatever a subclass's `preview` reads."""
        MaskedDiffusionObjective.preview(self, params, batch, step)

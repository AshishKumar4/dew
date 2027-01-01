"""What the serving tests share: the decoders they serve, a flow of requests through a server held to what
each request draws alone, and check 1 of a server's draws against a full forward of its decoder."""

import contextlib
import dataclasses
import functools
import hashlib
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence

import cache_roundings
import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from reference_error import Followed, Rounded, as_given, assert_as_exact, widened

from dew._hashing import array_fingerprint
from dew.batch import Variables
from dew.inference.loading import place
from dew.inference.serving import Server
from dew.inference.serving_kernel import AdmittedSize, Piece
from dew.inference.serving_rows import PagedRows
from dew.inference.serving_sizes import Padding
from dew.inference.tasks import RunProcessor, TextGeneration
from dew.interop.decoder_parts import decoder_axes
from dew.nn.attention_terms import RelativeBias
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.inputs import ModelInputs
from dew.nn.kernels import generation as kernels
from dew.nn.kv_cache import KVCache
from dew.nn.mixers import AttentionMixer
from dew.nn.sharding import boxed
from dew.nn.visibility import with_served_blocks
from dew.sampling import Sampling, Speculative
from dew.sampling.text import Generation
from dew.training import Layout, MeshSpec

SERVED_BUDGET = 3
"""The tokens each served request draws, where a site names no other."""
VOCAB = 13
EOS = 12
PROMPTS = ["12", "5", "1234567", "98", "321"]
BUDGETS = [5, 9, 3, 12, 7]

DELTA_NET = {"linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 6,
             "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}
"""`hybrid_model`'s gated delta net's fields."""
LAUNCHED_DELTA_NET = {**DELTA_NET, "linear_key_head_dim": 16, "linear_value_head_dim": 16}
"""A gated delta net whose heads are as wide as the narrowest a GPU's chunked launches take."""
THIN_DELTA_NET = {"linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 4,
                  "linear_value_head_dim": 4, "linear_conv_kernel_dim": 2}
"""A delta net of one 4-by-4 value head and a two-tap convolution: a row state of 224 bytes, under half
a page of four tokens' keys (512 bytes, beside their values' bounds), so a host tier holds more states than
pages."""


def hybrid_model(vocab_size: int = VOCAB, width: int = 16, delta_net: Mapping = DELTA_NET
                 ) -> CausalTransformer:
    """Qwen3.5's stack at toy size: two gated-delta-net layers (`delta_net`'s fields), whose recurrent
    memory and conv tail are each row's own state, and one full-attention layer, whose keys a paged server
    pages."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=3, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=128, dtype="float32",
        layer_types=("linear_attention",) * 2 + ("full_attention",),
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": delta_net}}})


def parallel_hybrid_model(vocab_size: int = VOCAB, width: int = 16) -> CausalTransformer:
    """Falcon-H1's stack at toy size: every layer Mamba-2 beside attention on one norm, each branch scaled in
    and out, the Mamba-2 branch's state and conv tail each row's own and the attention branch's keys a paged
    server's pages."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=128, dtype="float32",
        mixer={"class": "parallel", "fields": {"branches": [
            {"name": "mamba", "input_multiplier": 1.3, "output_multiplier": 0.7,
             "mixer": {"class": "mamba2", "fields": {"num_heads": 4, "head_dim": 8, "state_size": 8,
                                                     "n_groups": 1, "chunk_size": 4}}},
            {"name": "attention", "input_multiplier": 0.8, "output_multiplier": 0.6,
             "mixer": {"class": "attention", "fields": {}}}]}})


def hybrid_task(stack=hybrid_model) -> TextGeneration:
    """A hybrid `stack`'s greedy task over drawn weights."""
    from model_support import Digits, initialized

    model = stack()
    return TextGeneration(model, initialized(model), RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))


def alternating() -> Sampling:
    """A sampled policy under a repetition penalty and a grammar alternating odd and even ids, a preempted
    row's draws read again as its history and its grammar state."""
    from dew.sampling.guided import Grammar
    from dew.sampling.strategies import Sample

    classes = jnp.asarray(np.arange(VOCAB) % 2, jnp.int32)
    transitions = jnp.asarray([[1, 2], [-1, 2], [1, -1]], jnp.int32)
    return Sampling(temperature=0.8, repetition_penalty=1.25, strategy=Sample(Grammar(transitions, classes)))


@functools.cache
def flow_task(kind: str) -> TextGeneration:
    """The task a flow of `kind` serves, over weights moved from where they are drawn, sampled unless its kind
    says: its draws hang on every key, state and score they read, as those of a small model just drawn do on
    little but the token before, and a drafter's on what it proposes. Speculative: two prediction
    depths (`depths`, `priced` where a row drafts as deep as it pays), a stack of recurrent and attention
    layers with one (`hybrid depths`), a block drafter's (`drafter`; `ring drafter`, one of whose layers keeps
    each row's last few places in a ring of its own), and a loop's first passes (`loop`), of
    recurrent and attention layers too (`looped hybrid`, whose rows a stop ends). Not speculative, among the
    rest: attention under a relative bias and each query's own sinks (`biased`), as Inkling 2's. Its weights
    lie on the host, as a load's do, so its decode scans each run of like layers (`tasks.resident`), of which
    every stack holds one; a kind's first word `int8` or `fp8` quantizes them for serving, a mixture's
    (`int8 experts`) its experts' banks among them."""
    from model_support import decoder, initialized
    from speculative_support import longrope_drafter

    from dew.nn.block_draft import MarkovBlockDraft
    from dew.quantization import Quantization

    plain, looped = decoder().clone(max_seq_len=128, num_layers=2), {"loop": Loop(3, step_norm=False)}
    models = {
        "hybrid": hybrid_model, "thin hybrid": lambda: hybrid_model(delta_net=THIN_DELTA_NET),
        "hybrid bf16": lambda: hybrid_model(delta_net=LAUNCHED_DELTA_NET).clone(dtype="bfloat16"),
        "hybrid bf16 depth": lambda: hybrid_model(delta_net=LAUNCHED_DELTA_NET).clone(
            dtype="bfloat16", num_nextn_predict_layers=1),
        "long hybrid": lambda: hybrid_model(delta_net={
            **LAUNCHED_DELTA_NET, "linear_conv_kernel_dim": 100}).clone(dtype="bfloat16", max_seq_len=256),
        "depths": lambda: plain.clone(num_nextn_predict_layers=2),
        "hybrid depths": lambda: hybrid_model().clone(num_nextn_predict_layers=1),
        "drafter": lambda: longrope_drafter().clone(rope_scaling=None),
        "ring drafter": lambda: plain.clone(block_draft=MarkovBlockDraft(
            layers=2, num_heads=2, num_kv_heads=2, head_dim=8, mlp_features=32, block_size=3, taps=(0, 2),
            markov_rank=4, rope_theta=1e4, norm_eps=1e-6, local_layers=(0,), window=6)),
        "loop": lambda: plain.clone(**looped), "looped hybrid": lambda: hybrid_model().clone(**looped),
        "experts": lambda: plain.clone(num_nextn_predict_layers=1, mixture=Mixture(
            experts=4, top_k=2, dispatch="global")),
        "context": lambda: plain.clone(max_seq_len=32, context_length=256),
        "wide": lambda: plain.clone(dtype="bfloat16", emb_features=64, num_heads=8, num_kv_heads=2,
                                    head_dim=16),
        "wide fp32": lambda: plain.clone(emb_features=64, num_heads=8, num_kv_heads=2, head_dim=16),
        "sunk depths": lambda: plain.clone(dtype="bfloat16", emb_features=64, num_heads=8, num_kv_heads=2,
                                           head_dim=16, num_nextn_predict_layers=1,
                                           mixer=AttentionMixer(projected_sinks=True)),
        "wide depths": lambda: plain.clone(dtype="bfloat16", emb_features=64, num_kv_heads=1, head_dim=64,
                                           num_nextn_predict_layers=2),
        "wide loop": lambda: plain.clone(dtype="bfloat16", emb_features=64, num_kv_heads=1, head_dim=64,
                                         loop=Loop(3, step_norm=False)),
        "biased": lambda: plain.clone(dtype="bfloat16", emb_features=64, num_kv_heads=1, head_dim=64,
                                      mixer=AttentionMixer(projected_sinks=True, relative_bias=RelativeBias(
                                          rank=3, extent=5, clip=2.0)))}
    models["priced"] = models["depths"]
    models["int8 experts"] = lambda: plain.clone(mixture=Mixture(experts=4, top_k=2, dispatch="global"))
    model = models.get(kind, lambda: plain)()
    plan = {"depths": {}, "hybrid depths": {}, "drafter": {}, "ring drafter": {}, "experts": {},
            "wide depths": {}, "sunk depths": {}, "hybrid bf16 depth": {},
            "loop": {"draft_passes": 2}, "wide loop": {"draft_passes": 2},
            "looped hybrid": {"draft_passes": 2},
            "priced": {"block": 6, "price": 0.4}}.get(kind)
    # A draw that hangs on every pair of tokens its row holds, in order, and goes back to those it drew.
    told = {"no_repeat_ngram_size": 2, "frequency_penalty": -4.0} if kind in (
        "wide", "wide depths", "hybrid bf16", "hybrid bf16 depth", "long hybrid") else {}
    policy = alternating() if kind == "guided" else Sampling(
        eos_token_ids=5 if kind == "looped hybrid" else None, pad_token_id=0, **told,
        strategy=None if plan is None else Speculative(**{"block": 3, **plan}))
    # Over more tokens than the model has prediction depths; moved on the host, as drawing each leaf on the
    # device compiles longer than the initializer.
    rng, drawn = np.random.default_rng(1), jax.device_get(initialized(model, jnp.ones((1, 4), jnp.int32)))
    task = TextGeneration(model, jax.tree.map(lambda leaf: (
        leaf + 0.3 * rng.standard_normal(leaf.shape)).astype(leaf.dtype), drawn), sampling=policy)
    dtype = kind.split()[0]
    return task.quantized(Quantization(dtype=dtype, weight_only=True)) if dtype in ("int8", "fp8") else task


def padded(prompt: Sequence[int], width: int = 8) -> ModelInputs:
    """`prompt` padded before its first token to a multiple of `width`, so lone calls of many lengths compile
    a program a width."""
    lead = -len(prompt) % width
    return ModelInputs(jnp.asarray([[0] * lead + list(prompt)], jnp.int32),
                       {"attention_mask": jnp.asarray([[False] * lead + [True] * len(prompt)])})


def lone_shape(prompts: Sequence[Sequence[int]], budgets: Sequence[int], room: int) -> tuple[int, int] | None:
    """The width every prompt is padded to and the budget each is drawn to, so one program draws each alone:
    the longest prompt's, in eights, and the largest, where a cache of `room` slots holds both; else None,
    each at its own. A call pads and rounds alike only where its cache holds the rounded shapes
    (`tasks._bucketed`)."""
    width, most = -(-max(map(len, prompts)) // 8) * 8, max(budgets)
    return (width, most) if width + most <= room else None


@functools.cache
def drawn_alone(kind: str, prompt: tuple[int, ...], budget: int, key: int, width: int,
                impl: str | None = None, target: str | None = None) -> Generation:
    """What `kind`'s task draws after `prompt` alone at `key`, padded to `width`, under row keys of `impl` and
    the kernels of `target` where given, each of its layers run apart."""
    from dew.nn.kernels import generation

    apart = contextlib.nullcontext() if target else generation.chosen(layer_scan="plain")
    task = flow_task(kind)
    with contextlib.nullcontext() if impl is None else jax.default_prng_impl(impl), kernels_of(target), apart:
        return task(padded(prompt, width), budget, key=key).host()


def drew(generation, budget: int) -> tuple[list[int], int, bool]:
    """A generation of one row's drawn tokens, how many of its `budget` it drew, and whether a stop ended
    them, each as it states it: a server's result that miscounts its draws reads so."""
    held = generation.host()
    return held.tokens[0, -budget:].tolist(), int(held.lengths[0]), bool(held.terminated[0])


def drew_first(alone, budget: int, drawn: int) -> tuple[list[int], int, bool]:
    """What a lone draw of up to `drawn` tokens (`lone_shape`) holds of a request of `budget`: past it, cut
    back as a call cuts the budget it rounds up (`tasks._cut`); at it, as `drew` reads it. The reference's
    alone: a server's result is never cut."""
    tokens, length, stopped = drew(alone, drawn)
    if drawn == budget:
        return tokens, length, stopped
    return tokens[:budget], min(length, budget), stopped and length <= budget


def kernels_of(target: str | None):
    """The kernels a flow for a GPU `target` runs as Rime's plugin compiles them for it, each run here as what
    it states it computes, over a scanned stack; as they come where None."""
    stack = contextlib.ExitStack()
    if target is not None:
        stack.enter_context(kernels.assumed(target, rime=True))
        stack.enter_context(kernels.chosen(layer_scan="scanned"))
    return stack


MESHES = {
    "groups": lambda: MeshSpec().build(jax.devices()[:2]),
    "experts": lambda: MeshSpec(expert=4).build(jax.devices()[:4]),
    "tensor": lambda: MeshSpec(tensor=2).build(jax.devices()[:4]),
    "sequence": lambda: MeshSpec(sequence=2).build(jax.devices()[:4]),
}
"""Each mesh a flow's weights lie on: rows split over two devices, a mixture's experts over four, heads over
two groups of rows' two devices, or a prompt's positions."""


def placed(task: TextGeneration, mesh) -> TextGeneration:
    """`task` over its weights placed on `mesh`, every leaf split that its axes let."""
    with boxed(decoder_axes(task.model)):
        return task.bind(place(task.variables, mesh, Layout(min_shard=1, tolerance=1.0)))


@dataclasses.dataclass(frozen=True)
class Flow:
    """Requests through a server: the task (`flow_task`), rounds of requests submitted together, each a prompt
    and its budget, and the server's settings; the mesh its weights lie on (`MESHES`), and whether its prompts
    prefill on two devices of their own (`apart`); its rows' key implementation, the GPU whose kernels it runs
    as Rime's plugin compiles them (`kernels_of`), and the kernels `chosen` for its steps. What its mechanisms
    leave to see: `hits`, the prompt tokens read from pages after each round, or after them all; `idle`, the
    first steps, which run pieces of prompts and draw nothing; whether its rows outgrow their pool
    (`preempts`); and, where `prepared` for its prompts, no step of its own compiled."""

    kind: str
    rounds: tuple[tuple[tuple[Sequence[int], int], ...], ...]
    options: Mapping = dataclasses.field(default_factory=dict)
    slots: int = 4
    admission: int = 2
    mesh: str | None = None
    apart: bool = False
    narrows: bool = False
    """Whether each step runs what its rows take from the next on (`narrowing`), not once that pays."""
    hits: int | tuple[int, ...] | None = None
    idle: int = 0
    preempts: bool = False
    prepared: bool = False
    impl: str | None = None
    target: str | None = None
    chosen: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @property
    def devices(self) -> int:
        """The devices its server runs over."""
        return {None: 3 if self.apart else 1, "groups": 2}.get(self.mesh, 4)

    def opened(self) -> Server:
        """Its server, drawing nothing yet."""
        task, options = flow_task(self.kind), dict(self.options)
        if self.mesh is not None:
            task = placed(task, MESHES[self.mesh]())
            if self.kind == "experts":
                task = dataclasses.replace(task, model=task.model.clone(
                    mixture=dataclasses.replace(task.model.mixture, dispatch="exchange")))
        if self.apart:
            options["prefill_mesh"] = MeshSpec(fsdp=2).build(jax.devices()[1:3])
        with contextlib.nullcontext() if self.impl is None else jax.default_prng_impl(self.impl):
            return Server.from_task(task, **{"slots": self.slots, "capacity": 64, "admission": self.admission,
                                             **options})


@dataclasses.dataclass
class _Clocked(Padding):
    """A server's ledger that keeps the seconds it was given of its steps, or none, and no others, and each
    step whose draws the server read, in turn (`stepped`)."""

    stepped: list = dataclasses.field(default_factory=list)
    """Each step the server ran, as it read its draws (`Padding.ran`): what a submission ran, where a
    server's `Programs.calls` keeps each kind of call once."""

    def timed(self, step, seconds):
        pass

    def ran(self, step, launched, now, *, waited):
        self.stepped.append(step)
        super().ran(step, launched, now, waited=waited)


class _Free(_Clocked):
    """A server's ledger of what its padding costs, every compile free: a smaller step is paid for as rows
    first come to it. It keeps no clock, so its steps take what the requests alone say."""

    def paid(self, ran, smaller):
        return next(iter(smaller), None)


def steps_run(server: Server) -> list:
    """Each step a clocked server ran (`clocked`, `narrowing`), in turn, as its ledger read their draws
    (`_Clocked.stepped`)."""
    ledger = server.programs.padding
    assert isinstance(ledger, _Clocked), type(ledger)
    return ledger.stepped


def narrowing(server: Server) -> Server:
    """`server`, each smaller step compiling behind the others as its rows first come to it (`_Free`)."""
    server.programs.padding = _Free()
    return server


def clocked(server: Server, drawing: float, prompt: float | Mapping[int, float]) -> Server:
    """`server`, its steps judged by the seconds given of an iteration that only draws and of each of a
    prompt's tokens beside it, or of so many of them, whatever a machine's clock reads (`_Clocked`)."""
    whole = server.sizes.whole
    past = prompt if isinstance(prompt, Mapping) else {tokens: prompt * tokens
                                                       for tokens in (1 << power for power in range(18))}
    server.programs.padding = _Clocked(server.programs.padding.compile_s, {
        (None, whole): drawing * server.sizes.iterations(None),
        **{(AdmittedSize(1, Piece(tokens)), whole): drawing + took for tokens, took in past.items()}})
    return server


def stepped(server: Server) -> None:
    """One step of `server`, and what it left compiling behind it waited for."""
    server.step()
    if server.programs.behind is not None:
        server.programs.behind[1].result()


def assert_draws_alone(tickets: Sequence, flow: Flow, requests: Sequence[tuple], first: int = 0) -> None:
    """Each of `submitted`'s tickets drew what `flow`'s task draws of its request alone (`drawn_alone`)."""
    # Every short prompt at one width, which holds its draws past it, but where each launch's meaning runs: a
    # flow of those holds prompts nearly as long as its cache, and its requests share a shape of their own.
    room = flow_task(flow.kind).model.max_seq_len
    own = 8 if flow.target else min(24, room - 16)
    shape = lone_shape(*zip(*requests, strict=True), room) if flow.target else None
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True), first):
        width, drawn = shape or (own, budget)
        alone = drawn_alone(flow.kind, tuple(prompt), drawn, key, width, flow.impl, flow.target)
        assert drew(ticket.result(), budget) == drew_first(alone, budget, drawn), (key, prompt)


def assert_flows(flow: Flow) -> Server:
    """`flow`'s requests through its server: each draws what it draws alone, whatever drew beside it; the
    flow's mechanisms show as it says; a paged row holds, whatever its blocks proposed, the pages of the
    tokens it kept and of what the calls in flight and next write (row 19309); no piece of a prompt that
    shares no page is wider than the server's `chunk` (row 19438); and every row's slot comes back. The
    server, for what else a test asks of it."""
    from process_support import compiled_on_this_thread, compiled_while

    with kernels_of(flow.target), kernels.chosen(**flow.chosen):
        server, tickets, shared = flow.opened(), [], []
        # Whatever drew over its task before it (row 20001), its layers lie stacked where it names the scan,
        # and where it names neither form unless its weights lie on its mesh's devices already, whose stack
        # would hold them twice; a block drafter's trunk never, each layer handing it a state and run alone.
        named = kernels.kernel_named(kernels.Choice.LAYER_SCAN)
        stacks = named == "scanned" or (named is None and flow.mesh is None)
        assert ("stages" in server.variables["params"]) == (stacks and "drafter" not in flow.kind)
        if flow.narrows:
            narrowing(server)
        elif server.sizes.recurrent and server.sizes.lane is not None:
            # Compare mixed layouts on the same clock, including after a round warms the model.
            clocked(server, drawing=1,
                    prompt={n: n * 2 ** -10 for n in range(64, 2 * server.capacity + 1, 64)})
        if flow.prepared:
            server.prepare({len(prompt) for requests in flow.rounds for prompt, _ in requests})
        with compiled_while(Server, "step") as compiled:
            for at, requests in enumerate(flow.rounds):
                tickets += submitted(server, requests, first=len(tickets))
                if flow.idle and not at:
                    with compiled_on_this_thread() as met:
                        for step in range(flow.idle):
                            server.step()
                            assert not any(ticket.tokens for ticket in tickets)
                            # One prepared for none runs them in the step its last piece takes, which draws.
                            assert server.steps == 0 or not flow.prepared
                            if step == 0:
                                met.clear()
                        server.step()
                    assert server.steps == 1 or not flow.prepared
                    # A server's first step compiles what every piece of its first prompt runs.
                    assert not met, met
                # A step that runs draws a token at least, some again after a preemption.
                drawn = sum(budget for each in flow.rounds[:at + 1] for _, budget in each)
                while server.busy:
                    (stepped if flow.narrows else Server.step)(server)
                    assert_holds_what_it_writes(server)
                    assert server.steps <= 4 * server.decode_steps * drawn, "a request never ends"
                shared.append(server.prefix_hits)
        assert not flow.prepared or not compiled, compiled
    if flow.hits is not None:
        assert (shared[-1] if isinstance(flow.hits, int) else tuple(shared)) == flow.hits, shared
    assert bool(server.preempted) == flow.preempts, server.preempted
    if server.rows.chunk is not None and not shared[-1]:
        widths = [call.size.piece.width for call in server.programs.calls.values() if call.size is not None]
        assert max(widths) <= server.rows.chunk, widths
    assert server.occupancy == server.queued == 0
    assert_draws_alone(tickets, flow, [request for requests in flow.rounds for request in requests])
    return server


def assert_holds_what_it_writes(server: Server) -> None:
    """Each row of a paged `server` whose prompt is prefilled holds the pages of its prompt and its kept
    draws, and of at most what the call in flight and the next write."""
    if not isinstance(server.rows, PagedRows):
        return
    for row in server._rows.values():
        if row.prefilled == len(row.prompt):
            kept = len(row.asked) + len(row.tokens)
            assert len(row.pages) <= server.rows.needed(kept + 2 * server.sizes.written), (kept, row.pages)


@dataclasses.dataclass(frozen=True)
class Served:
    """One served request: its prompt's first `length` tokens of the draw's row, with `flipped` places
    changed, carrying the groups `groups` names (a field's group of each token, -1 for none) and the
    conditioning `conditioning` draws from the row (a cross-attention's context, one row of each
    entry), none where None."""

    length: int
    groups: Mapping[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    flipped: tuple[int, ...] = ()
    conditioning: Callable[[np.ndarray], Mapping[str, np.ndarray]] | None = None

    def conditioned(self, row: np.ndarray) -> dict[str, np.ndarray]:
        """The request's conditioning in the draw of `row`, empty where it has none."""
        return {} if self.conditioning is None else dict(self.conditioning(row))


@contextlib.contextmanager
def projections_priced() -> Iterator[list]:
    """The context each projection called within the block is priced in (`options.price_context`), in turn."""
    from dew.nn.kernels import options

    priced: list = []

    def watched(call, args, kwargs, context):
        if isinstance(context.module, nn.Dense) and context.method_name == "__call__":
            priced.append(options.price_context())
        return call(*args, **kwargs)

    with nn.intercept_methods(watched):
        yield priced


def assert_same_draws(served, alone) -> None:
    """A served request draws what it draws alone: its tokens, length and termination, to the bit. Its
    likelihoods are two programs' of one arithmetic, the server's step's sums and the lone task's, which
    check 1 holds over the server's arithmetic (`assert_served_as_exact`'s sites), not here."""
    served, alone = served.host(), alone.host()
    for field in ("tokens", "lengths", "terminated"):
        np.testing.assert_array_equal(getattr(served, field), getattr(alone, field), err_msg=field)


def submitted(server: Server, requests: Sequence[tuple], first: int = 0) -> list:
    """The tickets of `requests`, a prompt (text or ids) and its budget each, their keys from `first` on."""
    return [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests, first)]


def served(server: Server, requests: Sequence[tuple], first: int = 0) -> list:
    """`submitted`'s tickets once all have drawn."""
    tickets = submitted(server, requests, first)
    server.run()
    return tickets


def assert_drawn_alone(tickets: Sequence, lone: TextGeneration, requests: Sequence[tuple], first: int = 0
                       ) -> None:
    """Each of `submitted`'s tickets drew what `lone` draws of its request alone."""
    from model_support import Digits

    prompts = [Digits().encode(prompt) if isinstance(prompt, str) else prompt for prompt, _ in requests]
    shape = lone_shape(prompts, [budget for _, budget in requests], lone.model.max_seq_len)
    for key, (ticket, ids, (_, budget)) in enumerate(zip(tickets, prompts, requests, strict=True), first):
        width, drawn = shape or (8, budget)
        alone = lone(padded(ids, width), drawn, key=key)
        assert drew(ticket.result(), budget) == drew_first(alone, budget, drawn), (key, ids)


def stacked_runs(model: nn.Module, variables: Variables, rows: int, *, held: Variables | None = None
                 ) -> list[tuple[int, ...]]:
    """The runs of layers a scanned decode step over `held`, `model`'s store of `variables` as a task reads
    it (by default its resident store of `variables` held on the host, `tasks.resident`, which stacks a
    host store's runs before it places them), and the cache its holders open stacks into a bank in its
    program: each concatenate's shape that is a layer's weight or cache leaf stacked over two or more of
    the stack's layers, none where each step reads its runs where they lie (row 14219: 47 concatenates a
    step at `LM_HYBRID`'s first eight layers)."""
    from dew.inference.tasks import resident
    from dew.nn.kernels import generation
    from dew.telemetry import hlo

    with generation.chosen(layer_scan="plain"):
        layered = model.apply(variables, rows, method="init_cache", mutable=["cache"])[1]
    banks = {(count, *leaf.shape) for leaf in jax.tree.leaves((variables, layered))
             for count in range(2, model.num_layers + 1)}
    held = resident(model, jax.device_get(variables)) if held is None else held
    cache = model.apply(held, rows, method="init_cache", mutable=["cache"])[1]["cache"]
    ids = jnp.ones((rows, 1), jnp.int32)
    step = jax.jit(lambda held, cache: model.apply({**held, "cache": cache}, ids, decode=True,
                                                   mutable=["cache"]), donate_argnums=(1,))
    (module,) = step.lower(held, cache).compile().runtime_executable().hlo_modules()
    return sorted({tuple(op.proto.shape.dimensions) for op in hlo.instructions(module)
                   if op.opcode == "concatenate"} & banks)


def assert_same_generation(actual, expected) -> None:
    """Two generations of one program over the same weights and inputs, its draws and both likelihoods to
    the bit: a task and the function it runs, a key given as a seed or as a key, a task and its placed
    copy, a server and one reloaded to the same storage, a cache held on the host and one resident."""
    actual, expected = actual.host(), expected.host()
    for field in ("tokens", "lengths", "terminated", "behavior_log_probs", "raw_log_probs"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)


def served_inputs(row: np.ndarray, request: Served, vocab: int) -> ModelInputs:
    """`request`'s prompt of the draw's `row`, carrying its groups and its conditioning, a flipped token the
    next id of `vocab`."""
    prompt = row[:request.length].copy()
    prompt[list(request.flipped)] = (prompt[list(request.flipped)] + 1) % vocab
    return ModelInputs(jnp.asarray(prompt[None], jnp.int32),
                       {name: jnp.asarray([held], jnp.int32) for name, held in request.groups.items()},
                       {name: jnp.asarray(value) for name, value in request.conditioned(row).items()})


def to_budgets(generations: list, budget: int, label: str) -> list:
    """`generations`, refused unless each drew its whole `budget`: likelihoods past a request's last drawn
    token are padding, which no full forward scores, so the check serves a task that stops at its budget
    alone (a stop id or a length policy ends a request short; one ending on its budget's last token drew
    it whole)."""
    if any(np.any(np.asarray(generation.lengths) != budget) for generation in generations):
        raise ValueError(f"{label}: a request drew fewer tokens than its budget of {budget}; serve a task "
                         "that stops at its budget alone")
    return generations


def full_forward(model: nn.Module):
    """`model`'s log probabilities `[B, S, V]` over its weights, tokens, their fields and a request's
    conditioning (none where it is empty), compiled as Dew's users compile a forward."""
    def logits(weights, tokens, groups, conditioning):
        read = {"conditioning": conditioning} if conditioning else {}
        logits = model.apply(weights, tokens, **groups, **read)
        assert isinstance(logits, jax.Array)
        return jax.nn.log_softmax(logits)

    return jax.jit(logits)


def drawn_scores(forward, weights: Variables, prompt: np.ndarray, tokens: np.ndarray,
                 held: dict[str, np.ndarray], *, per_step: bool, policy: Sampling) -> list[np.ndarray]:
    """Each drawn token's log probability under `forward` (`[B, S, V]` log probabilities over `weights`,
    tokens and their `held` fields) after `prompt` `[1, P]` and the tokens drawn before it: with
    `per_step`, from a forward of its own over the prompt and those tokens, at the width the step that
    drew it reads (ledger 1543: a step's reference at the shapes the step computes); else from one
    forward over the whole row, as a float64 truth, whose products round alike at every shape. Where
    `policy` samples, each token's log probability under its law too (`behavior`), after the raw one."""
    def at(step: int) -> jax.Array:
        tail = np.full((1, step), -1, np.int32)
        logits = forward(weights, jnp.asarray(np.concatenate([prompt, tokens[None, :step]], 1)),
                         {name: jnp.asarray(np.concatenate([value, tail], 1))
                          for name, value in held.items()})
        return logits[0, prompt.shape[1] - 1:]

    steps = len(tokens)
    read = jnp.stack([at(step)[step] for step in range(steps)]) if per_step else at(steps - 1)
    laws = [read] if policy.temperature == 0 else [read, behavior(read, policy)]
    return [np.asarray(jnp.take_along_axis(law, jnp.asarray(tokens)[:, None], -1)[:, 0]) for law in laws]


def behavior(log_probs: jax.Array, policy: Sampling) -> jax.Array:
    """`log_probs` `[steps, V]` under `policy`'s law of a temperature and a top-k, in Transformers' order as
    `Sampling` runs them: the scores over the temperature, all but the `top_k` highest removed (every score
    tied at the cutoff kept), normalized over what is kept."""
    scaled = log_probs / policy.temperature
    if policy.top_k is not None:
        cutoff = jnp.sort(scaled, axis=-1)[:, -min(policy.top_k, scaled.shape[-1])][:, None]
        scaled = jnp.where(scaled < cutoff, -jnp.inf, scaled)
    return jax.nn.log_softmax(scaled, axis=-1)


def full_forward_scores(task: TextGeneration, requests: Sequence[Served], model: nn.Module,
                        variables: Variables, *, wide: bool):
    """The full forward's scores of each request's draws (`scored(row, drawn)`), a host loop over the
    requests whose forward of `model` over `variables` compiles as Dew's users compile it, as the server's
    programs do. The reference arm scores each drawn token from a forward of its own over the prompt and
    the tokens drawn before it, at the width the server's step reads (ledger 1543, the gate's ruling: a
    step's reference at the shapes the step computes); the float64 truth (`wide`: the float64 twin over
    the variables widened), whose products round alike at every shape, scores them all from one forward
    over the whole row. Every request's raw scores, then, where `task` samples, every request's under its
    law, as the served arm orders them."""
    forward, vocab = full_forward(model), task.model.vocab_size

    @as_given
    def scored(row, drawn, _served=None):
        weights = widened(variables) if wide else variables
        # A request whose prompt, draws, fields and conditioning are another's of this call, bit for bit,
        # scores as it does: computed once, each request's scores its own entry still.
        scores, made = [], {}
        for request, tokens in zip(requests, drawn, strict=True):
            inputs = served_inputs(np.asarray(row), request, vocab)
            prompt, tokens = np.asarray(inputs.tokens), np.asarray(tokens)
            carried = {name: np.asarray(value) for name, value in inputs.token_fields.items()}
            held = with_served_blocks(carried, np.ones(prompt.shape, bool), task.prefix)
            given = request.conditioned(np.asarray(row))
            key = fingerprint((prompt, tokens, held, given))
            if key not in made:
                reading = functools.partial(forward, conditioning=widened(given) if wide else given)
                made[key] = drawn_scores(reading, weights, prompt, tokens, held, per_step=not wide,
                                         policy=task.sampling)
            scores.append(made[key])
        return tuple(itertools.chain.from_iterable(zip(*scores, strict=True)))
    return scored


def fingerprint(tree) -> tuple:
    """`tree`'s identity bit for bit: its structure and a digest of its leaves, each fingerprinted as Dew
    fingerprints an array (`dew._hashing.array_fingerprint`: its dtype, shape and bytes)."""
    leaves, structure = jax.tree.flatten(tree)
    hasher = hashlib.sha256()
    for leaf in leaves:
        array_fingerprint(hasher, np.asarray(leaf))
    return structure, hasher.digest()


def served_row(seed: int, vocab: int, width: int) -> np.ndarray:
    """The row of `width` tokens a served check draws at `seed`, which each request's prompt is cut from."""
    return np.random.default_rng([0x1536, seed]).integers(1, vocab, width).astype(np.int32)


def served_rounds(server: Server, requests: Sequence[Served], row: np.ndarray, rounds: Sequence[int],
                  budget: int, hits: Sequence[int] | None, label: str) -> list:
    """`server`'s generations of `row`'s `requests`, each drawing `budget` tokens under its own key, queued
    in `rounds` (how many go in together before the server runs them), the shared prefix tokens after each
    round `hits` where given (`prefix_hits`); a request that ended before its budget is refused
    (`to_budgets`)."""
    vocab = server.model.vocab_size
    tickets, shared, before = [], [], server.prefix_hits
    for end in itertools.accumulate(rounds):
        tickets.extend(server.submit(served_inputs(row, requests[index], vocab), budget, key=index)
                       for index in range(len(tickets), end))
        server.run()
        shared.append(server.prefix_hits - before)
    assert hits is None or shared == list(hits), shared
    return to_budgets([ticket.result().host() for ticket in tickets], budget, label)


def samples(policy: Sampling, label: str) -> bool:
    """Whether `policy` samples, refused where it does under a law the check does not score (`behavior`)."""
    # The law's own controls: which ids end or pad a row is no part of a token's likelihood.
    others = dataclasses.replace(policy, temperature=1.0, top_k=None, eos_token_ids=None, pad_token_id=None)
    if policy.temperature != 0 and others != Sampling():
        raise ValueError(f"{label}: the check scores a sampled draw under a temperature and a top-k alone, "
                         f"not {policy}")
    return policy.temperature != 0


def assert_served_as_exact(task: TextGeneration, requests: Sequence[Served], label: str, *, serving: dict,
                           seeds: tuple[int, int], hits: Sequence[int] | None = None,
                           rounds: Sequence[int] | None = None, budget: int = SERVED_BUDGET,
                           alone: bool = True, truth: tuple[nn.Module, Variables] | None = None) -> None:
    """Check 1 of a server's draws: requests through a server over `task` with `serving`, queued in
    `rounds` (how many go in together before the server runs them; all at once where None, one a round
    where `hits` is given), with `hits` the shared prefix tokens after each round (`prefix_hits`), draw
    what the lone task draws, and score each drawn token's raw log probability on par with a full forward
    of the decoder over the prompt, its groups (the prefix run's where it carries none) and the tokens
    drawn before it, from the float64 twin's. `task` stops at its `budget` alone and draws greedily, or
    samples at a temperature and a top-k, each request under its own key: its behavior log probabilities
    are then held the same way, to the same forward's under that law (`behavior`); a law of other controls
    is refused, which the check does not score.

    Without `alone`, the tokens scored are the server's own draws, each draw one run of it, and the lone
    task's own draws are held to the same full forward after it, so served and alone are each on par with
    it: a model whose products round at boundaries (a quantized memory's moving weights, ledger 2032)
    draws, from one program of its arithmetic and another, tokens that need not agree, a lone task
    batched with itself among them. `truth` is the decoder and float variables whose float64 twin is the
    truth where the task's own do not widen to one (a served quantization's stored codes); the task's by
    default. `seeds` are the served site's and the lone one's declared seeds, sized paired by `seeds_for`
    on armada, never here: sizing a site serves its draws again, run after run."""
    if rounds is None:
        rounds = (len(requests),) if hits is None else (1,) * len(requests)
    sampled = samples(task.sampling, label)
    decoder, variables, vocab = task.model, task.variables, task.model.vocab_size
    held_model, held_variables = (decoder, variables) if truth is None else truth
    wide = held_model.clone(dtype=jnp.float64)
    width = max(request.length for request in requests)

    # One server for every draw, as a deployment serves request after request: its programs compile
    # once, and a draw's prompts share no page with another's, their tokens drawn apart.
    server = Server.from_task(task, **serving)
    services: dict[bytes, list] = {}

    def serve(row) -> list:
        """The server's generations of `row`'s requests (`served_rounds`): each row served once, as a
        deployment serves a prompt, and asked again (the gate's check that a draw and an arm are functions
        of their inputs) the generations of that one service, as a second would read the pages and states
        the first left, which no other draw's prompt shares."""
        if (key := np.asarray(row).tobytes()) not in services:
            services[key] = served_rounds(server, requests, row, rounds, budget, hits, label)
        return services[key]

    def drawn_row(seed) -> np.ndarray:
        return served_row(seed, vocab, width)

    def likelihoods(generations) -> tuple:
        """Each request's raw log probabilities, then, where the task samples, each one's under its law."""
        fields = ("raw_log_probs", "behavior_log_probs") if sampled else ("raw_log_probs",)
        return tuple(np.asarray(getattr(generation, field)[0], np.float32)
                     for field in fields for generation in generations)

    def draw(seed):
        row = drawn_row(seed)
        if not alone:
            # The server's draws and their likelihoods as it scored them, from one run of it.
            generations = serve(row)
            drawn = tuple(np.asarray(generation.tokens)[0, -budget:] for generation in generations)
            return row, drawn, likelihoods(generations)
        drawn = tuple(np.asarray(task(served_inputs(row, request, vocab), budget, key=index).host()
                                 .tokens)[0, -budget:] for index, request in enumerate(requests))
        return row, drawn

    @as_given
    def served(row, drawn, scored=None):
        if scored is not None:
            return scored
        generations = serve(row)
        for generation, tokens in zip(generations, drawn, strict=True):
            np.testing.assert_array_equal(generation.tokens[0, -budget:], tokens)
        return likelihoods(generations)

    # Paired: the server and the full forward run one model's arithmetic over the same weights and tokens,
    # their errors moving together across draws, which a hybrid stack's recurrence spreads too widely for
    # the reference compared with itself to resolve: a caller's seeds are sized paired (`seeds_for`).
    reference = full_forward_scores(task, requests, decoder, variables, wide=False)
    truth = full_forward_scores(task, requests, wide, held_variables, wide=True)
    assert_as_exact(served, reference, draw, label, seeds=seeds[0], truth_fn=truth)
    if alone:
        return

    def drawn_alone(seed):
        """The lone task's draws of the seed's requests and their likelihoods as it scored them."""
        row = drawn_row(seed)
        generations = [task(served_inputs(row, request, vocab), budget, key=index).host()
                       for index, request in enumerate(requests)]
        return row, tuple(np.asarray(generation.tokens)[0, -budget:] for generation in generations), \
            likelihoods(generations)

    # The lone task held to the same full forward: served and alone each on par with it, so with each other.
    lone = as_given(lambda row, drawn, scored: scored)
    assert_as_exact(lone, reference, drawn_alone, f"{label} alone", seeds=seeds[1], truth_fn=truth)


def assert_served_through_its_cache_as_exact(task: TextGeneration, requests: Sequence[Served], label: str, *,
                                             serving: dict, budget: int, seeds: int,
                                             hits: Sequence[int] | None = None) -> None:
    """Check 1 of a server over a quantized cache (`serving`'s `cache`, its `quantized`; ledger 5681):
    `requests` of a drawn row (`served_row`), served one a round, score their own draws'
    raw log probabilities on par with the decoder's own cached decode of each prompt and its draws through
    a cache of the same format. Each arm gives the values its cache rounded and the codes and scales it
    stored (`cache_roundings`), and is held to the float64 forward over the request's tokens that reads the
    codes and scales its own cache held (`Followed`): a float32 rounding a value within its noise of a
    code's boundary decides it either way, so no truth that rounds for itself holds every arm
    (docs/design/testing.md, a quantized computation's truth). Each request is served in a round of its
    own, so the roundings a round reports are its own row's (`Written.row`). Where `hits` is given (a prefix
    cache's: `serving`'s `cache.prefix_cache`), each round reads that many prompt tokens from the pages
    earlier rounds left, and a request's slots before its own writes hold the codes those rounds wrote
    (`cache_roundings.held`). `seeds` is the site's declared count, sized paired by `seeds_for` on armada."""
    quantized = serving["cache"].layout.quantized
    decoder, variables, vocab = task.model, task.variables, task.model.vocab_size
    width = max(request.length for request in requests)

    def named(prefix: str, held: dict) -> dict:
        """A request's roundings by name as the site names them: its values under `rounded/<request>`, its
        decisions under `<request>`."""
        return {f"{prefix}/{name}": value for name, value in held.items()}

    # One server for every draw, its programs traced once under the capture, each request in its own round.
    with cache_roundings.traced():
        server = Server.from_task(task, **serving)
    services: dict[bytes, tuple[Rounded, tuple[np.ndarray, ...]]] = {}

    def serve(row: np.ndarray) -> tuple[Rounded, tuple[np.ndarray, ...]]:
        """The server's scores of `row`'s requests' draws with its cache's roundings, and the draws: each row
        served once, as a deployment serves a prompt (`assert_served_as_exact`'s `serve`)."""
        if (key := row.tobytes()) not in services:
            scores, drawn, rounded, decisions, rounds, shared = [], [], {}, {}, [], []
            for index, request in enumerate(requests):
                before = server.prefix_hits
                with cache_roundings.traced(), cache_roundings.collected() as written:
                    ticket = server.submit(served_inputs(row, request, vocab), budget, key=index)
                    server.run()
                    # What it compiles behind its steps is traced under the capture too.
                    server.programs.drained()
                    generation, = to_budgets([ticket.result().host()], budget, label)
                shared.append(server.prefix_hits - before)
                rounds.append(written)
                drawn.append(np.asarray(generation.tokens)[0, -budget:])
                scores.append(np.asarray(generation.raw_log_probs[0], np.float32))
                values, decided = cache_roundings.held(rounds, request.length + budget - 1)
                rounded.update(named(f"rounded/{index}", values))
                decisions.update(named(str(index), decided))
            assert hits is None or shared == list(hits), shared
            services[key] = Rounded({"scores": tuple(scores), **rounded}, decisions), tuple(drawn)
        return services[key]

    def draw(seed):
        row = served_row(seed, vocab, width)
        return row, serve(row)[1]

    @as_given
    def served(row, drawn):
        del drawn
        return serve(row)[0]

    cached = decoder.with_kv_cache(KVCache(quantized=quantized))
    opened = jax.jit(lambda weights: cached.apply(weights, 1, method="init_cache",
                                                  mutable=["cache"])[1]["cache"])

    @jax.jit
    def stepped(weights, cache, tokens):
        with cache_roundings.traced():
            logits, held = cached.apply({**weights, "cache": cache}, tokens, mutable=["cache"], decode=True)
        return jax.nn.log_softmax(logits[0, -1]), held["cache"]

    @as_given
    def reference(row, drawn):
        """The decoder's own cached decode of each prompt and the tokens the server drew after it, a call a
        token, and its cache's roundings."""
        scores, rounded, decisions = [], {}, {}
        for index, (request, tokens) in enumerate(zip(requests, drawn, strict=True)):
            with cache_roundings.collected() as written:
                read, cache = stepped(variables, opened(variables), served_inputs(row, request, vocab).tokens)
                laws = [read]
                for token in tokens[:-1]:
                    read, cache = stepped(variables, cache, jnp.asarray([[token]], jnp.int32))
                    laws.append(read)
            scores.append(np.asarray(jnp.stack(laws))[np.arange(budget), tokens])
            values, decided = cache_roundings.held([written], request.length + budget - 1)
            rounded.update(named(f"rounded/{index}", values))
            decisions.update(named(str(index), decided))
        return Rounded({"scores": tuple(scores), **rounded}, decisions)

    wide = decoder.clone(dtype=jnp.float64).with_kv_cache(
        KVCache(quantized=quantized))

    @jax.jit
    def forward(weights, tokens, decided):
        with cache_roundings.traced(decided):
            cache = wide.apply(weights, 1, method="init_cache", mutable=["cache"])[1]["cache"]
            logits, _ = wide.apply({**weights, "cache": cache}, tokens, mutable=["cache"], decode=True)
        return jax.nn.log_softmax(logits[0])

    @as_given
    def truth(decisions, row, drawn):
        """Each request's tokens through the float64 twin in one call, its cache reading the codes and scales
        an arm's cache held (`decisions`), and the values its own roundings would have rounded."""
        weights, scores, rounded = widened(variables), [], {}
        for index, (request, tokens) in enumerate(zip(requests, drawn, strict=True)):
            prompt = np.asarray(served_inputs(row, request, vocab).tokens)[0]
            whole = np.concatenate([prompt, tokens[:-1]])[None]
            own = {name.split("/", 1)[1]: held for name, held in decisions.items()
                   if name.split("/", 1)[0] == str(index)}
            with cache_roundings.collected() as written:
                laws = forward(weights, jnp.asarray(whole, jnp.int32), own)
            scores.append(np.asarray(laws[request.length - 1:])[np.arange(budget), tokens])
            rounded.update(named(f"rounded/{index}", cache_roundings.held([written], whole.shape[1])[0]))
        return {"scores": tuple(scores), **rounded}

    followed = Followed(truth, cache_roundings.rounds(quantized))
    assert_as_exact(served, reference, draw, label, seeds=seeds, followed=followed)


def admission_bytes(server, rows: int, width: int, fields: tuple[str, ...] = (), *, alone: bool = False
                    ) -> int:
    """The bytes the program that admits `rows` prompts of `width` tokens carrying `fields` to `server` holds
    and places, as its compile states them (a prefill mesh's, where it has one); `alone`, the one that runs
    them and no iteration after."""
    from dew.inference.serving_kernel import AdmittedSize

    size = AdmittedSize(rows, server.sizes.piece([(0, width, server.rows.chunk or 0)]), fields, alone=alone)
    placed = server.programs.terms(size)[0]
    assert placed is not None
    return sum(placed)


def paged_rows(server: Server) -> PagedRows:
    """The host side of `server`'s rows, which lie in pages."""
    assert isinstance(server.rows, PagedRows)
    return server.rows

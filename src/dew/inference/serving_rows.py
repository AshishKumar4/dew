"""The host side of a server's rows (`dew.inference.serving.Server`): each request's `Ticket`, what its
caller holds of it, and its `Row`, its prompt, budget, key and draws, and the ledgers that seat rows in a
cache's slots (`DenseRows`) or in a paged pool's parts (`PagedRows`), handing each its pages as its draws
reach them."""

from __future__ import annotations

import functools
import hashlib
import secrets
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax.typing import DTypeLike

from dew.batch import VALIDITY_FIELD, Settled
from dew.inference.engine import Timed, called_back
from dew.inference.pages import Pages, States
from dew.inference.prefix_store import Entry, Fetch, Found
from dew.inference.serving_kernel import Admission, Dense, Paged, Placement, prefix_rows, row_states
from dew.inference.serving_keys import KeyData
from dew.inference.serving_sessions import Sessions
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, ModelInputs
from dew.nn.kv_cache import is_paged, pooled_in, row_axis
from dew.sampling.strategies import written_slots

if TYPE_CHECKING:
    from dew.sampling.strategies import DecoderState, Speculative


def admission_counts(waiting: int, share: int) -> list[int]:
    """The counts of rows a group's `share` of an admitting step may take of `waiting` pieces, the most first:
    what each number of them is padded to (`admission_share`), so a step tries those `prepare` compiles."""
    return sorted({admission_share(count, share) for count in range(1, min(waiting, share) + 1)},
                  reverse=True)


def admission_share(waiting: int, share: int) -> int:
    """The rows a group's share of an admitting step is padded to: the
    smallest power of two that holds `waiting` pieces, at most `share`.

    The admitting program prefills every row it is given, so padding one
    arriving prompt to the whole admission prefilled eight. Each width is its
    own compiled program, one per power of two. Serving Qwen3-0.6B on an RTX
    4080 to requests arriving as a Poisson process, 32 slots at 32 a second
    went from 3216 to 3832 tokens a second, TTFT p50 536 to 15.5 ms and the
    p99 token gap 30.2 to 11.2 ms; 128 slots at 56 a second from 5320 to 7064,
    2217 to 34.6 ms and 83.5 to 23.4 ms. A narrower prefill's GEMMs run at
    other shapes, so its bits can differ from the padded one's, within
    tests/reference_error.py's bound (docs/performance.md).
    """
    return min(share, 1 << max(waiting - 1, 0).bit_length())


def call_writes(iterations: int, plan: Speculative | None) -> int:
    """The slots past its held ones a drawing row's call of `iterations` iterations writes at most
    (`Row.due`): a token an iteration, or a speculative block's `block` (its first token and the candidates
    after it)."""
    return iterations * (1 if plan is None else plan.block)


def admitted_writes(plan: Speculative | None, *, mixed: bool = False) -> int:
    """The slots past its prompt the call that admits a row writes at most, its one iteration's: none where
    that feeds the row nothing beside its prompt, a sampled row's first draw being its prompt's and a prompt
    prefilled in the other rows' forward (`mixed`, `Dense.mixed`) drawing its first block an iteration
    later."""
    return 0 if plan is None or mixed else call_writes(1, plan)


class Ticket(Timed):
    """A submitted request's future `Generation`, with when it was
    submitted, admitted to a slot, when its first token reached the host
    and when it finished, in `time.perf_counter` seconds; `admitted`,
    `first` and `finished` are None until they happen. `first` less
    `submitted` is the time to first token.

    `tokens` are the ids the request has drawn so far, further ones each
    time the server reads a step's draws back, so a caller streams the
    request from them; the last value is the generation's own, and it is
    set before the result.

    A request is withdrawn by `Server.cancel`: one waiting in the queue
    (cancelled, `cancel`) is dropped when the server would seat it, and one
    seated is retired at the server's next step, its slots drawing nothing
    more and its pages back, its ticket settled with `CancelledError`."""

    def __init__(self) -> None:
        super().__init__()
        self.first: float | None = None
        self._drawn: tuple[list[int], int] = [], 0
        """The row's own draws and how many of them it has shown, so a step copies none that no caller reads:
        copied each step, a long answer's were copied as many times as it has tokens."""
        self._token_callbacks: list[Callable[[Ticket], None]] = []

    @property
    def tokens(self) -> tuple[int, ...]:
        drawn, count = self._drawn
        return tuple(drawn[:count])

    def add_tokens_callback(self, callback: Callable[[Ticket], None]) -> None:
        """Call `callback(ticket)` on the serving thread after each read that
        adds to `tokens`. As with `add_done_callback`, an exception it raises
        is logged by its text and the server goes on."""
        self._token_callbacks.append(callback)

    def _drew(self, tokens: list[int]) -> None:
        self._drawn = tokens, len(tokens)
        for callback in self._token_callbacks:
            called_back(callback, self)


class RowField(NamedTuple):
    """What an admission's every row holds under one name (`row_fields`): its array's `shape` past the
    rows, its `dtype`, and what a row that admits nothing holds of it."""

    shape: tuple[int, ...]
    dtype: DTypeLike = np.int32
    fill: int | np.ndarray = 0


def row_fields(width: int, grouped: Sequence[str], *, key: KeyData, slots: int, pages: int, capacity: int,
               passes: int, opening: np.ndarray | None, context: tuple[int, int, DTypeLike] | None,
               laned: bool = False) -> dict[str, RowField]:
    """What each row of an admission holds, by name: its piece padded to `width` tokens with the `grouped`
    fields some piece carries (prompts without groups keep the causal call); its request's data, the slot
    past its group's `slots` where it admits none; its `key`, its table of `pages`, its history of `capacity`
    slots and its count of a looped model's `passes`, every one where its request gives none; where rows
    draft by price what each opens at (`opening`); and its cross-attention's context (its slots, features and
    dtype), which every piece carries, so a row going on over a former occupant's slot reads its own. Where
    several pieces are one prompt's (`laned`, `StepSizes.lane`), each names the place its own tokens take in
    the row's history, and whether that is empty before them, in the whole history's stead."""
    history = {"places": RowField(()), "opens": RowField((), np.bool_)} if laned else {
        "history": RowField((capacity,)), "history_valid": RowField((capacity,), np.bool_)}
    return {
        "tokens": RowField((width,)), VALIDITY_FIELD: RowField((width,), np.bool_),
        **dict.fromkeys(grouped, RowField((width,), fill=-1)),
        **({} if context is None else {CONTEXT: RowField(context[:2], context[2]),
                                       CONTEXT_LENGTHS: RowField(())}),
        **dict.fromkeys(("budgets", "cursors", "ran", "steps", "automatons"), RowField(())),
        **dict.fromkeys(("adapters", "pending"), RowField((), fill=-1)),
        "slots": RowField((), fill=slots), "keys": RowField(key.shape, key.dtype),
        "tables": RowField((pages,)), "final": RowField((), np.bool_), "passes": RowField((), fill=passes),
        **history,
        **({} if opening is None else {"acceptance": RowField(opening.shape, opening.dtype, opening)})}


class Shared(NamedTuple):
    """Tokens a row shares with a prompt before its own, which no piece of it holds (`Server._recalled`)."""

    slot: int
    """The row's slot within its group."""
    place: int
    """Where the first of them lies in the row's history (`Admission.places`)."""
    opens: bool
    """Whether they are the first of the row's the history holds."""
    tokens: np.ndarray


def shared_fields(lane: int, *, slots: int) -> dict[str, RowField]:
    """What each lane of `lane` tokens a row shares holds as it is written in the row's history, in the order
    `serving_kernel.remembered` takes them, the slot past its group's `slots` where it writes none."""
    return {"slots": RowField((), fill=slots), "places": RowField(()), "opens": RowField((), np.bool_),
            "tokens": RowField((lane,)), "real": RowField((lane,), np.bool_)}


def admission_of(held: Mapping[str, jax.Array], grouped: Sequence[str]) -> Admission:
    """The admission whose rows hold `held`, by name (`row_fields`)."""
    fields = {name: held[name] for name in (VALIDITY_FIELD, *grouped)}
    conditioning = {name: held[name] for name in (CONTEXT, CONTEXT_LENGTHS) if name in held}
    rows = {name: leaf for name, leaf in held.items() if name not in ("tokens", *fields, *conditioning)}
    return Admission(ModelInputs(held["tokens"], fields, conditioning), **rows, prefilled=None)


class NextPiece(NamedTuple):
    """A seated row's next prompt piece as every process reads it to size a step (`Server._sized`): the tokens
    of its prompt it covers, `start` to `end`; `least`, the end of the shortest it could be instead; `most`,
    the tokens it is padded to at most where it holds no more of them than that (`Row.cut`, else the server's
    `chunk`; 0 for no bound); its prompt's `length`; the group `fields` it carries; and the row's `seat`."""

    start: int
    end: int
    least: int
    most: int
    length: int
    fields: tuple[str, ...]
    seat: int

    @property
    def final(self) -> bool:
        """Whether it ends its prompt."""
        return self.end == self.length


def group_spans(groups: Mapping[str, np.ndarray]) -> list[tuple[int, int]]:
    """The first and last token of each group a prompt's `groups` hold, a block or an image, by field; its
    members need not be adjacent."""
    return [(int(members[0]), int(members[-1])) for held in groups.values()
            for group in np.unique(held[held >= 0]) for members in [np.flatnonzero(held == group)]]


def piece_end(length: int, start: int, *, chunk: int | None, cut: int | None = None, least: int,
              spans: Sequence[tuple[int, int]], kept: Sequence[int]) -> int:
    """Where the piece from token `start` of a prompt of `length` tokens ends: the prompt's end, or `chunk`
    tokens on where the rows prefill in pieces, and `cut` where its devices have room for no more, `least` at
    the fewest, and on past those to the last member of a group the piece would split (`group_spans`). A layer
    reads a group whole, so its tokens' keys and values are computed in one piece: a longer group is one
    longer piece; but where it lies across a `cut`, the tokens before it are a piece where there are some. A
    page boundary whose state the row keeps (`kept`) ends the piece before it, so the state the call leaves is
    that boundary's."""
    most = min((bound for bound in (chunk, cut) if bound is not None), default=None)
    end = bound = length if most is None else min(length, start + max(most, least))
    # The end moves past the last member of every group with members on both sides of it, until none
    # straddles it.
    while (last := max((last for first, last in spans if first < end <= last), default=None)) is not None:
        end = last + 1
    if cut is not None and end > bound:
        end = max((before for before, _ in spans if start + least <= before <= bound
                   and not any(first < before <= last for first, last in spans)), default=end)
    # A boundary whose state is kept for a later prompt ends a piece, where no group straddles it.
    return next((boundary for boundary in kept if start + least <= boundary < end
                 and not any(first < boundary <= last for first, last in spans)), end)


@dataclass(eq=False)
class Row:
    """One request on the host: its prompt, budget and key, and what it drew."""

    prompt: np.ndarray
    budget: int
    seed: int | jax.Array
    """The request's integer seed, or its key's data where it came as a key."""
    fold: int
    """What the row's key is folded by: its index in the batch it came in."""
    ticket: Ticket
    continuation: int = 0
    """Which of its request's continuations the row draws (`TextGeneration.n`), its key folded by it past
    the first (`row_keys`)."""
    tokens: list[int] = field(default_factory=list)
    behavior: list[float] = field(default_factory=list)
    raw: list[float] = field(default_factory=list)
    head_ids: list[np.ndarray] = field(default_factory=list)
    head_log_probs: list[np.ndarray] = field(default_factory=list)
    """Each drawn token's distribution's likeliest tokens and their log-probabilities where the server's
    policy records them (`Sampling.head`)."""
    pages: list[int] = field(default_factory=list)
    prefilled: int = 0
    """Prompt tokens the cache holds for the row: shared prefix pages and pieces run."""
    group: int = 0
    """The group of slots the row is seated in, whose part of a paged pool its pages are."""
    context: np.ndarray | None = None
    """The real tokens of the context a cross-attention decoder reads beside the prompt,
    `[length, features]`; None for none. Every piece of the prompt carries it."""
    salt: bytes = b""
    """What the prompt's keys depend on beside its tokens, its context's digest and its groups with the
    tokens up to its last grouped one, under which its prefix pages are named (`dew.inference.pages`);
    empty for none."""
    unkeyed: bool = False
    """Whether the prompt's keys depend on the request's key too, given as an array (`seed`), whose bits
    `salt` has yet to take (`named`)."""
    writing: tuple[bytes, ...] = ()
    """The hashes of the full prompt pages the row writes that no page names yet (`Pages.reserve`),
    which a prompt sharing them waits for until the row publishes them or ends."""
    leaving: tuple[bytes, ...] = ()
    """The hashes of the pages after which the row has still to leave its state (`snapshots`), which a prompt
    sharing them waits for (`Pages.leaving`)."""
    adapter: int = -1
    """The row's adapter of an adapter set's model, its place in the set's names (`dew.lora.AdapterSet`),
    -1 for the base model alone."""
    passes: int | None = None
    """The count of a looped model's passes the row's request runs (`Server.submit`'s `loop_passes`); None
    for the loop's own, every pass."""
    restore: int | None = None
    """The `States` entry the row's slot starts from after its shared prefix pages, before its first piece;
    None where it starts afresh."""
    ran: int = 0
    """The prompt tokens after which the row's slot holds its drafter's last states (`Admission.ran`): those
    its own pieces ran, and a shared prefix's where a state was restored with them."""
    told: bool = False
    """Whether its slot's history on the device holds its tokens, where pieces write it: what the slot's last
    row left there went as the first of its own were written (`Admission.opens`)."""
    snapshots: tuple[int, ...] = ()
    """The prompt lengths, page boundaries past its shared prefix, after which the row's state is kept for a
    later prompt that shares its pages (`PagedRows.boundaries`)."""
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    """The groups of the prompt's tokens each group field the model reads holds (`dew.nn.kv_cache.GROUPS`),
    -1 for a token in none: the groups the prompt carries, and the blocks the server's prefix run makes
    where it carries none (`with_served_blocks`). Empty where the row reads its prompt causally."""
    resumed: int = 0
    """The draws a preemption folded into `prompt` (`Server._preempted`): the row prefills them again beside
    its request's prompt, its first `len(prompt) - resumed` tokens, and draws on from them."""
    unfed: int = -1
    """A speculative row's last draw, which its next block feeds first (`DecoderState.pending`), -1 where
    none waits: a preempted row's is folded into no prompt, and its seat holds it waiting again
    (`Admission.pending`)."""
    acceptance: np.ndarray | None = None
    """What a speculative row's next block drafts by (`DecoderState.acceptance`), as its last read block left
    it; None before one, or where the server's plan prices no draft."""
    held: int = 0
    """The slots the row's cache holds once every call dispatched so far has run, at most: its prompt's
    pieces, and once it draws, its prompt and every draw read beside what the calls not yet read write
    (`Server._grown`, `Server._settle`)."""
    due: int = 0
    """`held` once the call being prepared runs, which its dispatch makes `held` (`Server.step`)."""
    read: int = 0
    """The prompt tokens its steps read, a piece's rounded up to the narrowest a step pads it to: none of a
    prefix it shares, and a preempted row's again."""
    began: int = 0
    """The iterations its server had run (`Server.steps`) as its first draw was read."""
    synced: int = 0
    """The pages of the row's table the device holds: an admission writes them all, a decoding row's grown
    ones its step writes (`Server._tables`)."""
    seat: int = 0
    """The row's place in its server's seating order: a full pool preempts the row seated last first."""
    slot: int = -1
    """The slot the row is seated in, which a server moves it down from as rows below it end
    (`Server._compacted`)."""
    cut: int | None = None
    """The tokens its next piece holds at most where its devices have room for no more as this step is sized,
    or the compiled step that takes it no more (`Server._sized`); None where the server's `chunk` alone bounds
    it, as at every later step until that is sized."""
    looking: Future[Found] | None = None
    """The look for the waiting row's prompt's pages in the server's prefix store (`PrefixStore.find`), None
    before it began and once the row is seated."""
    fetch: Fetch | None = None
    """What the row reads from the store then (`PagedRows.fetch_ahead`), None before the look ended and once
    it is seated."""
    session: str | None = None
    """The session its request goes on (`Server.submit`'s `session_id`), which owns the pages it reads and
    writes (`dew.inference.pages.Owners`); None for one of no session, or of one closed since."""
    prefetched: bool = False
    """Whether the host's copies of its prefix were asked back while it waited (`PagedRows.prefetch`)."""

    @property
    def unread(self) -> bool:
        """Whether what the store does for the waiting row, its look or the reads after it, has still to end:
        what has ended is a step's to take."""
        if self.fetch is not None:
            return not self.fetch.ready
        return self.looking is not None and not self.looking.done()

    def named(self) -> bool:
        """Whether the row's prefix pages have their names. Where its request's key names them too, `salt`
        takes the key's bits once they are there; while a program is still computing them the pages have none,
        and the host waits for no key (row 19533: a submit read one, and waited out its program)."""
        if self.unkeyed and not (isinstance(self.seed, Settled) and not self.seed.is_ready()):
            self.salt = hashlib.blake2b(self.salt + np.asarray(self.seed).tobytes(), digest_size=16).digest()
            self.unkeyed = False
        return not self.unkeyed

    def streamed(self) -> None:
        """Its tokens so far to its ticket's readers (`Ticket.tokens`): a request's first continuation's,
        which alone it streams."""
        if self.continuation == 0:
            self.ticket._drew(self.tokens)

    @property
    def asked(self) -> np.ndarray:
        """The request's own prompt, without the draws a preemption folded into `prompt`."""
        return self.prompt[:len(self.prompt) - self.resumed]

    @functools.cached_property
    def length(self) -> int:
        """The tokens of the request's own prompt (`asked`), the same however often the row is preempted."""
        return len(self.asked)

    @functools.cached_property
    def most(self) -> int:
        """The slots the row's cache ever holds (`written_slots`) of its request's prompt and budget, a token
        a step or a speculative block a step, as a server draws them."""
        return written_slots(self.length, self.budget)


def _seated_in(group: int, free: list[list[int]], taken: list[int], row: Row) -> tuple[int, Row]:
    """Seat `row` in `group`'s next free slot."""
    row.group = group
    slot = free[group][taken[group]]
    taken[group] += 1
    return slot, row


class DenseRows:
    """The host side of a dense cache: every slot owns `capacity` cache slots.

    A queued request takes a free slot in the group with the most of them,
    up to `admission` a step in each group, and prefills its whole prompt
    in one piece, or in pieces of at most `chunk` tokens, one a step, where
    the server runs the mixed admitting step.
    """

    width = 0
    """Pages in a row's table: a dense row has none."""
    unended: tuple[Row, ...] = ()
    """No store reads for a dense row."""

    def __init__(self, groups: int = 1, chunk: int | None = None) -> None:
        self.chunk = chunk
        self.placement: Placement = Dense(groups, continuing=chunk is not None)

    def check(self, decoder: DecoderState) -> None:
        if is_paged(decoder.cache):
            raise ValueError("a dense server's model keeps a paged cache; serve it with its KVCache")

    def refuse(self, length: int, budget: int) -> None:
        """The capacity check `check_inputs` makes covers a dense row."""

    def seat(self, queue: deque[Row], free: list[list[int]], room: list[int],
             claimed: Callable[[Row], bool]) -> list[tuple[int, Row]]:
        """Seat queued requests in order, as many in each group as its prompt pieces this step leave `room`
        for (`Server._seated`); `free` is each group's free slots. A request whose ticket is no longer
        `claimed` (cancelled while it waited) leaves the queue unseated."""
        seated: list[tuple[int, Row]] = []
        taken = [0] * len(free)
        while queue:
            open_groups = [group for group, slots in enumerate(free)
                           if taken[group] < min(room[group], len(slots))]
            if not open_groups:
                break
            group = max(open_groups, key=lambda group: len(free[group]) - taken[group])
            row = queue.popleft()
            if claimed(row):
                seated.append(_seated_in(group, free, taken, row))
        return seated

    def fetch_ahead(self, queue: deque[Row], rows: int) -> None:
        """No store keeps a dense row's prefix."""
        del queue, rows

    def prefetch(self, queue: deque[Row], rows: int) -> None:
        """No host tier keeps a dense row's prefix."""
        del queue, rows

    def table(self, row: Row) -> list[int]:
        return []

    def prefilled(self, row: Row) -> None:
        """Nothing outlives a dense row's prompt."""

    def finished(self, row: Row, history: np.ndarray) -> int | None:
        """Nothing outlives a dense row's draw: its slot is its storage."""
        del row, history
        return None

    def release(self, row: Row) -> None:
        """A dense row's slot is its storage; freeing the slot frees it."""

    def least(self, after_pages: bool) -> int:
        """The fewest tokens a piece runs: one."""
        del after_pages
        return 1

    def deferred(self, row: Row) -> None:
        """No other row reads a dense row's slots."""
        del row

    def unwritten(self, row: Row) -> set[tuple[int, int]]:
        """No other row reads a dense row's slots."""
        del row
        return set()

    def reloaded(self) -> None:
        """A dense cache shares nothing across rows to invalidate."""


def _nbytes(leaf) -> int:
    """A cache leaf's bytes, an array's or its shape's."""
    return int(np.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize


class PagedRows:
    """The host side of a paged cache: one `Pages` ledger per group hands out its part of the pool.

    A request is seated once a group's part holds its prompt and the `ahead`
    slots the call that seats it writes past it, counting the prefix pages it
    shares; a drawing row takes its next pages as its calls reach them
    (`grow`), as vLLM's blocks are taken, so short requests hold short rows.
    Of the groups with a free slot it takes the one holding the longest
    cached prefix of its prompt, then the one with the most pages free. A
    prompt prefills in pieces of at most `chunk` tokens, one piece a step.
    Each part holds at most `most` pages, the pool it grows to
    (`Server._grow_pool`).
    """

    def __init__(self, pages: list[Pages], chunk: int | None, width: int, *, states: int = 0,
                 every: int | None = None, ahead: int = 0, most: int | None = None) -> None:
        self.pages = pages
        self.chunk = chunk
        self.width = width
        """Pages in a row's table, capacity over the page size."""
        self.ahead = ahead
        """The slots past its prompt the call that seats a row writes (`admitted_writes`), which its pages
        hold."""
        self.opened = pages[0].count
        """The pages a group's part holds as the server opens."""
        self.named = most is None
        """Whether the caller named the pool's pages, which it holds from the first step and no more."""
        self.most = self.opened if most is None else most
        """The pages a group's part holds at most: the pool it starts with, or the one it grows to."""
        self.states = states
        """The row states each group keeps for a shared prefix where its rows hold state beside pages."""
        self.every = every
        """The pages between the states a prompt keeps; None keeps its deepest shared boundary's alone."""
        self.placement: Placement = Paged(len(pages), continuing=chunk is not None
                                          or any(part.prefix_cache for part in pages))
        self.short = 0
        """The pages the last seating lacked for a request a free slot waited for (`seat`)."""
        self.unended: tuple[Row, ...] = ()
        """The waiting requests whose look or reads the last `fetch_ahead` found unended (`Row.unread`), whose
        end alone gives a later one more to take."""
        self.apart = False
        """Whether the rows prefill on a mesh of their own, each over its own pages there (`served_rows`)."""
        self.sessions = Sessions(pages)
        """The sessions its rows' requests go on, which own the pages those read and write."""

    def check(self, decoder: DecoderState) -> None:
        """The pool holds paged attention's keys and values, and every other
        cached leaf is a row's own state (a recurrent mixer's memory, latent
        attention's index keys), kept in the row's slot (`row_states`). A shared
        prefix's pages hold its keys alone, so where rows hold state and share
        prefixes, each group keeps the states prompts left at their page
        boundaries (`dew.inference.pages.States`), and a row reuses a prefix as
        deep as one is kept, starting from it. A cross-attention layer's
        context is not left by the prompt: every piece carries it and writes
        it again, and the pages are named under its digest."""
        if not is_paged(decoder.cache):
            raise ValueError("the model did not take the paged layout: none of its layers keeps a page table")
        leaves = jax.tree_util.tree_leaves_with_path(decoder.cache)
        pooled, own = pooled_in(decoder.cache), row_states(decoder.cache)
        if any(part.prefix_cache for part in self.pages) and any(own(path) for path, _ in leaves):
            # A state gives way to a host slot as a reclaimed page does, as many as the bytes of the pages'
            # host slots hold: a row's state is a whole recurrent memory, a page a few tokens' keys.
            page = sum(_nbytes(leaf) // leaf.shape[row_axis(path) + 1] for path, leaf in leaves
                       if pooled(path))
            state = sum(_nbytes(leaf) // leaf.shape[row_axis(path)]
                        for path, leaf in jax.tree_util.tree_leaves_with_path(prefix_rows(decoder)))
            for part in self.pages:
                # A state of no bytes (a one-tap convolution's empty tail) fits wherever a page does.
                part.states = States(self.states, host=part.host * page // state if state else part.host,
                                     store=part.store, owners=part.owners)

    @property
    def stateful(self) -> bool:
        """Whether a shared prefix is read with the state its prompt left (`check`)."""
        return self.pages[0].states is not None

    def boundaries(self, row: Row, part: Pages | None = None) -> tuple[int, ...]:
        """The page boundaries past the row's shared prefix after which its state is kept, where the pool's
        rows keep states: its deepest shareable one, the pages before its last token; every `every` pages;
        and in `part`, the group's that seats it, where it parts from the prompts before it there
        (`Pages.parting`), which later ones will as well. None names no group: those alone that hold whatever
        each has read, which every process of a pool says alike of a prompt (`Server.prepare`)."""
        if not self.stateful:
            return ()
        size, deepest = self.pages[0].size, self.pages[0].whole(len(row.prompt) - 1)
        kept = {deepest, *(range(self.every, deepest, self.every) if self.every else ()),
                *(() if part is None else (part.parting(row.prompt, row.salt),))}
        return tuple(sorted(page * size for page in kept if page * size > row.prefilled))

    def held_to(self, most: int) -> bool:
        """Hold each group's part to `most` pages, before any row is seated: whether it opens at fewer."""
        self.most = most
        if self.opened <= most:
            return False
        self.opened = most
        for part in self.pages:
            part.restart(most)
        return True

    def refuse(self, length: int, budget: int) -> None:
        needed = self.needed(written_slots(length, budget))
        if needed > self.most:
            where = "" if len(self.pages) == 1 else f" in each of its {len(self.pages)} groups"
            raise ValueError(f"the request needs {needed} pages; the pool holds {self.most}{where}")

    def needed(self, slots: int) -> int:
        """The pages that hold a row's first `slots` slots."""
        return -(-slots // self.pages[0].size)

    def wanted(self, short: int, held: int | None = None) -> int:
        """The pages a group's part of a growing pool holds to take on `short` more than `held`, its own where
        None: doubled until it does, so a pool grows a handful of times over a server's life, at most its most
        (`most`)."""
        held = wanted = self.pages[0].count if held is None else held
        while wanted < held + short and wanted < self.most:
            wanted *= 2
        return min(wanted, self.most)

    def grow(self, row: Row) -> bool:
        """Give `row` the pages its next call's writes reach (`Row.due`), whether its group's part had them;
        it holds as many as it did where not."""
        return self.pages[row.group].grow(row.pages, self.needed(row.due))

    def fetch_ahead(self, queue: deque[Row], rows: int) -> None:
        """Look in the prefix store for the pages of the next `rows` requests' prompts, and start reading
        those found past what a group holds, ahead of their seats: no more at once than fill a row's table in
        each group, one that several prompts share read and counted once, so the host holds that much of the
        store in memory, whatever waits. A request it does not come to waits for its turn (`seat`). Those it
        leaves the store at work for are `unended`, none while another waits for its key alone."""
        store = self.pages[0].store
        if store is None:
            return
        reading: set[Entry] = set()
        waiting, looking, unnamed = list(queue), list[Row](), False
        for row in waiting[:rows]:
            if row.fetch is None:
                if len(reading) >= self.width * len(self.pages):
                    break
                if not row.named():
                    # Its key may be there by its turn (`seat`).
                    unnamed = True
                    continue
                if row.looking is not None and not row.looking.done():
                    looking.append(row)
                    continue
                part = self.pages[0]
                digests = part.names(row.prompt, part.whole(len(row.prompt) - 1), row.salt)

                def holds(digest: bytes) -> bool:
                    return all(each.holds(digest) for each in self.pages)

                if row.looking is None:
                    row.looking = store.find(digests, holds, stateful=self.stateful)
                if not row.looking.done():
                    looking.append(row)
                    continue
                shared = max(len(each.shared(row.prompt, row.salt)) for each in self.pages)
                row.fetch = store.fetch(digests, shared, holds, row.looking.result(), stateful=self.stateful)
            reading.update(row.fetch.entries)
        self.unended = () if unnamed else (
            *looking, *(row for row in waiting if row.fetch is not None and not row.fetch.ready))

    def prefetch(self, queue: deque[Row], rows: int) -> None:
        """Ask back the host's copies of the pages the next `rows` requests left waiting share
        (`Pages.prefetch`), each request's once, in the group that holds most of its prefix, where `seat`
        would seat it: they cross while the rows draw, and the step that seats the request copies none."""
        if not self.pages[0].host:
            return
        # The next to be seated last, so its pages are the last of these to give way.
        for row in reversed(list(queue)[:rows]):
            if not row.prefetched and row.named():
                row.prefetched = True
                max(self.pages, key=lambda part: len(part.shared(row.prompt, row.salt))).prefetch(
                    row.prompt, row.salt)

    def seat(self, queue: deque[Row], free: list[list[int]], room: list[int],
             claimed: Callable[[Row], bool]) -> list[tuple[int, Row]]:
        """Seat queued requests in order while some group's part of the pool covers the next one. A row
        prefilling the rest of its prompt in the step it is seated in, one of the first its group's `room` for
        this step's prompt pieces takes (`Server._seated`), writes its full prompt pages in it, which a prompt
        seated after it in the step names at once (`Pages.reserve`'s `whole`), unless they prefill `apart`,
        where no row's forward reads another's pages; a row seated past that room writes them in a later step,
        which no prompt names before it publishes them; so a request whose ticket is no longer `claimed`
        (cancelled while it waited) gives its reservation back before any later prompt names its pages, and
        leaves the queue unseated. A request whose prefix the store is reading, or has still to look for
        (`fetch_ahead`), waits for it, the requests after it seated past it in the free slots but one for each
        that waits, so none takes the seat its read is for. `short` is the pages a part lacked for the request
        that stopped the seating while a slot was free, 0 where none did: the pages a pool that grows takes on
        (`Server._grow_pool`)."""
        seated: list[tuple[int, Row]] = []
        taken = [0] * len(free)
        self.short, reading = 0, 0
        for row in list(queue):
            if all(taken[group] >= len(slots) for group, slots in enumerate(free)):
                break
            named = not self.pages[0].prefix_cache or row.named()
            # One seated before its key is there takes bits no other row has, and shares no prefix.
            salt = row.salt if named else secrets.token_bytes(16)
            if any(part.waits(row.prompt, salt) for part in self.pages):
                # Another row writes this prompt's next page in a later step: it reads it once written.
                continue
            looked = (not named or self.pages[0].store is None
                      or (row.fetch is not None and row.fetch.ready))
            if not looked and not row.ticket.cancelled():
                reading += 1
                if len(seated) + reading >= sum(map(len, free)):
                    break
                continue
            open_groups = sorted((group for group, slots in enumerate(free) if taken[group] < len(slots)),
                                 key=lambda group: (len(self.pages[group].shared(row.prompt, salt)),
                                                    self.pages[group].available), reverse=True)
            # Its prompt and what the call that admits it writes past it, to its footprint (`Row.most`); its
            # later draws' pages as it reaches them (`grow`).
            total = min(row.most, len(row.prompt) + self.ahead)
            for group in open_groups:
                part = self.pages[group]
                held = len(part.shared(row.prompt, salt)) * part.size
                whole = (not self.apart and taken[group] < room[group]
                         and (self.chunk is None or len(row.prompt) - held <= self.chunk))
                reserved = part.reserve(row.prompt, total, salt, whole=whole, session=row.session)
                if reserved is not None:
                    row.salt, row.unkeyed = salt, False
                    row.pages, row.prefilled, entry, row.writing = reserved
                    row.held = row.due = row.prefilled
                    row.restore = None if entry is None else group * self.states + entry
                    row.ran = 0 if entry is None else row.prefilled
                    row.group = group
                    row.snapshots = self.boundaries(row, part)
                    names = part.names(row.prompt, max(row.snapshots, default=0) // part.size, salt)
                    row.leaving = tuple(names[end // part.size - 1] for end in row.snapshots)
                    part.leaving(row.leaving)
                    break
            else:
                if open_groups:
                    # A free slot, and no part's pages to seat it in.
                    available = max(self.pages[group].available for group in open_groups)
                    self.short = max(1, self.needed(total) - available)
                break
            # By identity: a row is one request, and its arrays compare by value.
            queue.remove(row)
            # What the store read for it is its owed copies' now (`Transfers.uploads`).
            row.looking = row.fetch = None
            row.group = group
            if claimed(row):
                seated.append(_seated_in(group, free, taken, row))
            else:
                self.release(row)
        return seated

    def table(self, row: Row) -> list[int]:
        return row.pages

    def prefilled(self, row: Row) -> None:
        """The row's prompt keys are written by the step this admission joins: its pages are shared."""
        self.pages[row.group].publish(row.prompt, row.pages, row.salt, session=row.session)
        self._ended(row)

    def _ended(self, row: Row) -> None:
        """`row` prefills no more: no prompt waits for the pages it was to write, nor for a state it was to
        leave, which a piece that ran past its boundary (`piece_end`'s `spans`) left none of."""
        self.pages[row.group].written(row.writing)
        self.pages[row.group].left(row.leaving)
        row.writing = row.leaving = ()

    def finished(self, row: Row, history: np.ndarray) -> int | None:
        """A finished row's `history` (its prompt and every draw its cache holds) named for a later prompt
        that continues it, as a prompt's own prefix is (`prefilled`): its full pages by their prefix hashes
        (`Pages.publish`); and the `States` entry, global over the groups, that keeps its state at that end
        where rows hold state beside pages and the history ends at a page's end (`kept`'s), a page's prefix
        hash naming it; None where none does. A history
        gives way to every prompt's prefix (`Pages.publish`, `States.take`'s `transient`): it takes room
        no prefix holds, so a pool that serves no conversation keeps the prefixes it kept. A live session's
        next request goes on from it, so its pages are the session's own, as its prompt's are."""
        part = self.pages[row.group]
        # Named to give way first: a history keeps no page or state any prompt's prefix would.
        part.publish(history, row.pages, row.salt, history=True, session=row.session)
        pages = part.whole(len(history))
        if part.states is None or not pages or pages * part.size != len(history):
            return None
        entry = part.states.take(part.names(history, pages, row.salt)[-1], transient=True)
        return None if entry is None else row.group * self.states + entry

    def least(self, after_pages: bool) -> int:
        """The fewest tokens a piece runs: one, or straight `after_pages` a row shares, holding no state of
        its drafter's, those that drafter's first predecessors reach past them too (`Pages.lookahead`)."""
        return 1 + (self.pages[0].lookahead if after_pages else 0)

    def deferred(self, row: Row) -> None:
        """`row` writes the rest of its prompt's pages in later steps than the one it was seated in: a prompt
        seated from here on waits for them (`Pages.waits`) and names none now."""
        self.pages[row.group].deferred(row.writing)

    def unwritten(self, row: Row) -> set[tuple[int, int]]:
        """The pages, `(group, page)`, that `row` has not filled: a prompt seated with it may name one it was
        to write in the step that seated both (`Pages.reserve`'s `whole`)."""
        return {(row.group, page) for page in row.pages[row.prefilled // self.pages[row.group].size:]}

    def release(self, row: Row) -> None:
        """Take back the pages of `row`, which ended, was withdrawn or is to be seated again: its session had
        a request running until now."""
        self._ended(row)
        self.pages[row.group].release(row.pages)
        self.sessions.seen(row.session, time.perf_counter())

    def kept(self, row: Row) -> int | None:
        """The `States` entry, global over the groups, that keeps the row's state after its prompt's first
        `row.prefilled` tokens, a page boundary its piece ended at (`boundaries`); None where one is held
        already."""
        part = self.pages[row.group]
        if part.states is None:
            return None
        digest = part.names(row.prompt, row.prefilled // part.size, row.salt)[-1]
        entry = part.states.take(digest)
        # The next prompt that shares it starts from it, or computes it where no entry had room.
        part.left([digest])
        row.leaving = tuple(each for each in row.leaving if each != digest)
        return None if entry is None else row.group * self.states + entry

    def withdrawn(self) -> set[int]:
        """The `States` entries, global over the groups, whose finished row's owed capture a prompt's state
        took before it ran (`States.withdrawn`), each told once."""
        held = set()
        for group, part in enumerate(self.pages):
            if part.states is not None:
                held.update(group * self.states + entry for entry in part.states.withdrawn)
                part.states.withdrawn.clear()
        return held

    def reloaded(self) -> None:
        for part in self.pages:
            part.forget()

    def restarted(self) -> bool:
        """Begin each group's part again as the server opened it, no row seated: whether it had grown."""
        grown = self.pages[0].count != self.opened
        for part in self.pages:
            part.restart(self.opened)
        return grown


Rows = DenseRows | PagedRows

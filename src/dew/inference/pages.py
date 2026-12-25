"""The host's ledger of a paged KV cache: which rows hold which pages.

A paged cache (`dew.nn.kv_cache`) is one pool of fixed-size pages on the
device; the server decides which pages each row's page table names. `Pages`
keeps that ledger. A page is free, held by one or more rows, or cached: held
by none but still holding the keys of a prompt prefix another request may
share.

Prefix caching follows vLLM's automatic prefix caching: a full page of
prompt tokens is identified by a chained hash of every token up to its end,
so two prompts share a page exactly when they agree on everything before
and inside it. A prompt whose keys depend on more than its tokens (the
context a cross-attention decoder reads) names that as a salt, which seeds
the chain, as vLLM's `cache_salt` seeds its first block's hash. A request
that starts with cached pages takes them into its table and prefills only
the rest. Only full pages of prompt tokens are
shared; the page a prompt ends inside, and every page its draws fill, stay
private to the row, so a shared page is never written again. A cached page
is reclaimed, least recently released first, when the free list runs dry.

A host tier keeps prefix pages past the device's: a cached page the pool reclaims
is copied to one of `host` page slots in host memory first, still named by its
hash, and a later prompt that shares it takes a fresh device page that the host
copy is read back into, as vLLM's and SGLang's hierarchical prefix caches offload
and reload blocks. The copy stays there as it is read back, so the page is
reclaimed again without another, and the pages next to give way go along in the
call that copies one (`Pages._written_back`): a call moves as many pages as it is
padded to, however few were reclaimed. A prompt that waits for a slot has its
pages read back before it is seated (`Pages.prefetch`). The ledger names the
copies each step owes (`Transfers`); the server starts them before the step's
program writes any page.

A session (`Owners`) is a caller's name for requests that continue one another, a
conversation or an agent between its tools' calls. The pages its requests wrote or
read give way after every other's, on the device and on the host, until it is
closed; those no request outside it reads are then the first to go. One put to
sleep keeps its place on the host alone.

A decoder that keeps a row's own state beside its pages (a recurrent mixer's
memory, latent attention's index keys) reads a prefix with the state its
prompt left at the prefix's end as well, which `States` names as vLLM's
hybrid prefix caching does: a row reuses pages only as deep as a state is
held, and starts from that state. A prompt leaves one at its own last full
page, which only a prompt that agrees with it that far reads. So one that
parts sooner from what an earlier prompt computed, two questions after one
system prompt, leaves one where they part too (`Pages.parting`), and those
that share as much wait for it (`Pages.waits`): the first prompt pays for
the prefix, the second finds where it ends, every later one reads it.

Prompts seated in one step share a page a prompt seated before them writes in
that step, where it prefills its whole prompt there and no row state goes with
the page (`Pages.reserve`'s `whole`): the step writes every row's keys before
any attention reads them, so a later prompt names the page as it would a cached
one rather than waiting a step for it.


A prefix store (`dew.inference.prefix_store.PrefixStore`) keeps pages, and the states read with them, in files
past both: a page is written there the first time a later prompt reads it, and as its device page is
reclaimed, whether or not a host slot takes it; and a prompt whose pages the store read comes back from it as
from a host slot.
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter, OrderedDict, deque
from collections.abc import Container, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

from dew.inference.prefix_store import Entry, PrefixStore


def prefix_hashes(tokens: np.ndarray, page_size: int, pages: int, salt: bytes = b"",
                  lookahead: int = 0) -> list[bytes]:
    """The chained hash of each of the first `pages` full pages of `tokens`, the chain seeded by `salt`, each
    page's with the `lookahead` tokens after it (`Pages.lookahead`)."""
    hashes: list[bytes] = []
    previous = salt
    for index in range(pages):
        block = np.ascontiguousarray(tokens[index * page_size:(index + 1) * page_size + lookahead], np.int64)
        previous = hashlib.blake2b(previous + block.tobytes(), digest_size=16).digest()
        hashes.append(previous)
    return hashes


class Owners:
    """Which live sessions a prefix's entries belong to, by digest, on the device and the host alike: a page's
    hash, and the digest of the page a row state is kept after. A session owns what its requests wrote and
    what they read; an entry a request outside it reads too is `shared` from then on, whoever else goes."""

    def __init__(self) -> None:
        self._sessions: dict[bytes, set[str]] = {}
        """The live sessions that own each entry some session does."""
        self._digests: dict[str, dict[bytes, None]] = {}
        """What each live session owns, each prefix before what continues it."""
        self._shared: set[bytes] = set()

    def __contains__(self, digest: bytes) -> bool:
        """Whether a live session owns `digest`'s entry."""
        return digest in self._sessions

    def claimed(self, digest: bytes, session: str | None, *, found: bool) -> None:
        """A request of `session` (None for one of none) wrote `digest`'s entry, or `found` it there."""
        owners = self._sessions.get(digest, set())
        if found and owners != {session} and (owners or session is not None):
            self._shared.add(digest)
        if session is not None:
            self._sessions.setdefault(digest, set()).add(session)
            self._digests.setdefault(session, {})[digest] = None

    def alone(self, session: str) -> list[bytes]:
        """The entries `session` alone reads, each prefix before what continues it."""
        return [digest for digest in self._digests.get(session, ())
                if self._sessions[digest] == {session} and digest not in self._shared]

    def closed(self, session: str) -> tuple[list[bytes], list[bytes]]:
        """End `session`: the entries it alone read, and the shared ones no live session owns any more."""
        alone, left = self.alone(session), []
        for digest in self._digests.pop(session, {}):
            owners = self._sessions[digest]
            owners.discard(session)
            if not owners:
                del self._sessions[digest]
                if digest in self._shared:
                    left.append(digest)
        return alone, left

    def gone(self, digest: bytes) -> None:
        """`digest`'s entry is kept nowhere: nothing is said of it any more."""
        self._shared.discard(digest)
        for session in self._sessions.pop(digest, ()):
            owned = self._digests[session]
            del owned[digest]
            if not owned:
                del self._digests[session]

    def forget(self) -> None:
        """No entry is kept anywhere."""
        self._sessions.clear()
        self._digests.clear()
        self._shared.clear()


class Yielding[K]:
    """What a tier keeps and may give up, a value by its key, in the order it gives way: the entries no live
    session owns before those one does, each the least recently kept first."""

    def __init__(self) -> None:
        self._ordinary: OrderedDict[K, int] = OrderedDict()
        self._owned: OrderedDict[K, int] = OrderedDict()

    def __len__(self) -> int:
        return len(self._ordinary) + len(self._owned)

    def __contains__(self, key: K) -> bool:
        return key in self._ordinary or key in self._owned

    def __iter__(self) -> Iterator[K]:
        return itertools.chain(self._ordinary, self._owned)

    def __getitem__(self, key: K) -> int:
        return self._ordinary[key] if key in self._ordinary else self._owned[key]

    def giving(self, *, owned: bool) -> Iterator[K]:
        """Those that may give way to one `owned` by a live session, every one, or to one of none, those of no
        session as they were kept, in the order they do."""
        return iter(self) if owned else iter(self._ordinary)

    def keep(self, key: K, value: int, *, owned: bool) -> None:
        """Hold `value` by `key`, the last of its rank to give way."""
        self.pop(key)
        (self._owned if owned else self._ordinary)[key] = value

    def yields(self, key: K) -> None:
        """Have `key`'s give way before every other."""
        value = self[key]
        self.pop(key)
        self._ordinary[key] = value
        self._ordinary.move_to_end(key, last=False)

    def pop(self, key: K) -> int | None:
        """Hold `key`'s no more: its value, None where it held none."""
        return self._owned.pop(key) if key in self._owned else self._ordinary.pop(key, None)

    def clear(self) -> None:
        self._ordinary.clear()
        self._owned.clear()


class HostTier:
    """`slots` slots in host memory a device entry's copy goes to by its digest (a prefix page's hash, the
    digest of the page a row state is kept after): a free slot, else that of the first entry to give way
    (`Yielding`, a live session's by `owners` last), which is forgotten (`kept`). An entry read back stays,
    its slot no other's until the step's moves are made (`read`, `drained`). Pages' and row states' host
    tiers each hold one (`Pages`, `States`)."""

    def __init__(self, slots: int, owners: Owners | None = None) -> None:
        self.slots = slots
        self.owners = Owners() if owners is None else owners
        self.forgotten: list[bytes] = []
        """The entries forgotten for others since the step's last moves (`drained`)."""
        self._free: deque[int] = deque(range(slots))
        self._held: Yielding[bytes] = Yielding()
        """Each held entry's slot by its digest."""
        self._reading: set[bytes] = set()
        """The entries an owed upload still reads."""

    def __contains__(self, digest: bytes) -> bool:
        return digest in self._held

    def slot(self, digest: bytes) -> int:
        """The slot holding `digest`'s entry."""
        return self._held[digest]

    def kept(self, digest: bytes, *, sparing: Container[int] = ()) -> int | None:
        """A slot to hold `digest`'s entry in: the slot that holds it already, kept most recently (a digest
        names one entry: a prefix recomputed after its page left the device is the entry the tier holds,
        whose second slot would never be freed, the audit's row 12173), else a free one, or that of the first
        entry to give way that no owed upload reads and whose slot `sparing` does not hold, forgotten; None
        where there is none such. A live session's entry gives way to another session's alone."""
        owned = digest in self.owners
        if digest in self._held:
            slot = self._held[digest]
        elif self._free:
            slot = self._free.popleft()
        else:
            # One kept before a live session read it still ranks as it was kept.
            giving = next((held for held in self._held.giving(owned=owned)
                           if (owned or held not in self.owners) and held not in self._reading
                           and self._held[held] not in sparing), None)
            if giving is None:
                return None
            slot = self._held[giving]
            self._held.pop(giving)
            self.forgotten.append(giving)
        self._held.keep(digest, slot, owned=owned)
        return slot

    def read(self, digest: bytes) -> int:
        """The slot of `digest`'s entry for an owed upload, which reads it before any other entry takes it.
        The entry keeps its turn to give way: the device holds it too from here on."""
        self._reading.add(digest)
        return self._held[digest]

    def ranked(self, digest: bytes, *, first: bool = False) -> None:
        """Rank `digest`'s entry, where the tier holds it, as its owners are now: the last of its rank to give
        way, or the `first` of all."""
        if digest in self._held:
            if first:
                self._held.yields(digest)
            else:
                self._held.keep(digest, self._held[digest], owned=digest in self.owners)

    def drop(self, digest: bytes) -> None:
        """Forget `digest`'s entry, its slot free."""
        slot = self._held.pop(digest)
        if slot is not None:
            self._free.append(slot)

    def drained(self) -> None:
        """The step's moves are made: any entry's slot may be another's."""
        self._reading.clear()
        self.forgotten.clear()

    def forget(self) -> None:
        """Hold no entry."""
        self._free.extend(self._held[digest] for digest in self._held)
        self._held.clear()
        self._reading.clear()


class States:
    """The row states a prefix's pages are read with: `count` entries, each one slot's state after a
    prompt's first full pages, named by the chain digest of the last of them (`prefix_hashes`), and `host`
    slots in host memory. The least recently used entry gives way to a new state, one a live session owns
    (`owners`, its pages') after every other, going to a host slot first where the store keeps any (its own
    free one, or the first to give way's), from which a prompt sharing its prefix reads it back into an entry
    (`entry`); an entry whose page is reclaimed goes with it. A state goes to the server's prefix store
    `store` as its pages do, and comes back from it.
    The moves a step owes go out with its page copies (`Transfers`)."""

    def __init__(self, count: int, host: int = 0, store: PrefixStore | None = None,
                 owners: Owners | None = None) -> None:
        self.count = count
        self.store = store
        self.owners = Owners() if owners is None else owners
        self._free: deque[int] = deque(range(count))
        self._by_hash: OrderedDict[bytes, int] = OrderedDict()
        self.host = HostTier(host, self.owners)
        """States held in host slots, by their page's digest."""
        self._pinned: set[int] = set()
        """Entries a seated row restores from, an owed upload writes or an owed capture writes, kept from
        giving way until the step's moves are made (`drained`)."""
        self._transient: set[int] = set()
        """Entries holding a finished request's state at its history's end (`take`'s `transient`): such a
        state takes a free entry or another history's, never a prompt's, and goes to no host slot; a
        prompt that reads it makes it a prefix's."""
        self.withdrawn: set[int] = set()
        """History entries a prompt's state took before their owed capture ran (`_vacated`): their capture
        is not made, the entry the prompt's now (`Server`'s finished captures)."""
        self.transfers = Transfers()
        """The moves owed: an entry giving way, out to its host slot; then a host state back into an entry."""

    @property
    def offloads(self) -> bool:
        """Whether its states leave the device, to host slots or to the store."""
        return bool(self.host.slots) or self.store is not None

    def __contains__(self, digest: bytes) -> bool:
        """Whether a state after `digest`'s page is held: in an entry, or in a host slot or the store's
        memory (`PrefixStore.arrived`) where an entry can take it back."""
        return digest in self._by_hash or ((digest in self.host or self._arrived(digest) is not None)
                                           and self._vacant())

    def _arrived(self, digest: bytes) -> Entry | None:
        return None if self.store is None else self.store.arrived("state", digest)

    def _keep(self, entry: int, digest: bytes) -> None:
        """Owe the store the state in `entry`, where it keeps none of `digest`'s yet and no move owed this
        step is still to write the entry."""
        if self.store is not None and entry not in self._pinned and self.store.wants("state", digest):
            self.transfers.stores.append((entry, digest))

    def _vacant(self) -> bool:
        """Whether an entry can take a state: a free one, one not kept for the step, or a history's (whose
        owed capture it withdraws, `_vacated`)."""
        return bool(self._free) or any(entry not in self._pinned or entry in self._transient
                                       for entry in self._by_hash.values())

    def entry(self, digest: bytes) -> int:
        """The entry holding the state after `digest`'s page, now the most recently used, kept until the
        step's moves are made: a host state, or one the store read, comes back into one (`Transfers`)."""
        if digest in self._by_hash:
            self._by_hash.move_to_end(digest)
            entry = self._by_hash[digest]
            self._transient.discard(entry)
            self._keep(entry, digest)
        elif digest in self.host:
            slot = self.host.read(digest)
            entry = self._vacated()
            self.transfers.uploads.append((slot, entry))
            self._by_hash[digest] = entry
        else:
            arrived = self._arrived(digest)
            assert arrived is not None, "a state read is one held"
            entry = self._vacated()
            self.transfers.uploads.append((arrived, entry))
            self._by_hash[digest] = entry
        self._pinned.add(entry)
        return entry

    def take(self, digest: bytes, *, transient: bool = False) -> int | None:
        """An entry to write the state after `digest`'s page into: a free one, or the least recently used
        one's, which goes to the host first; None where a state after that page is held already, the store
        holds none, or every entry is kept for the step. A `transient` state (a finished request's,
        `_transient`) takes a free entry or the least recently used history's alone, and one a live session
        goes on from stays its own, no history's to give way."""
        if digest in self._by_hash or digest in self.host or not self.count or not self._vacant():
            return None
        if transient and not self._free and not any(
                entry in self._transient and entry not in self._pinned for entry in self._by_hash.values()):
            return None
        entry = self._vacated(transient)
        if transient and digest not in self.owners:
            self._transient.add(entry)
        self._by_hash[digest] = entry
        # Its capture is owed: no other state takes the entry, nor sends it to the host, before it.
        self._pinned.add(entry)
        return entry

    def _vacated(self, transient: bool = False) -> int:
        """A free entry, or the least recently used one not kept, a history's first (a history's alone, for
        a `transient` state) and a live session's last, its state out to a host slot where one can take it
        (`spills`) unless it is a history's."""
        if self._free:
            return self._free.popleft()
        # A history gives way first, even one whose capture is owed, which is then withdrawn.
        histories = [held for held, entry in self._by_hash.items() if entry in self._transient
                     and (entry not in self._pinned or not transient)]
        if histories:
            digest = histories[0]
        else:
            giving = [held for held, entry in self._by_hash.items() if entry not in self._pinned]
            digest = next((held for held in giving if held not in self.owners), giving[0])
        entry = self._by_hash.pop(digest)
        if entry in self._transient:
            self._transient.discard(entry)
            if entry in self._pinned:
                self.withdrawn.add(entry)
            return entry
        self._keep(entry, digest)
        copied = digest in self.host
        slot = self.host.kept(digest)
        if slot is not None and not copied:
            self.transfers.spills[slot] = entry
        return entry

    def yields(self, digest: bytes) -> None:
        """Have the state after `digest`'s page, one a session alone read that is closed now, give way first,
        as a history no session goes on from does (`take`'s `transient`), and its host copy."""
        entry = self._by_hash.get(digest)
        # One an owed move still reads or writes keeps its turn: its move is a prompt's.
        if entry is not None and entry not in self._pinned:
            self._transient.add(entry)
        self.host.ranked(digest, first=True)

    def drop(self, digest: bytes) -> None:
        """Forget the state after `digest`'s page, whose page is reclaimed: the store's alone from here on,
        but a history's, which no store keeps."""
        entry = self._by_hash.pop(digest, None)
        if entry is not None:
            if entry not in self._transient:
                self._keep(entry, digest)
            self._transient.discard(entry)
            self._free.append(entry)
        self.host.drop(digest)

    def drained(self) -> Transfers:
        """The moves owed before the next step's restores; the kept entries and the host slots the uploads
        read are free again after them."""
        owed, self.transfers = self.transfers, Transfers()
        self.host.drained()
        self._pinned.clear()
        return owed

    def forget(self) -> None:
        """Hold no state, and owe no copy of one: the weights that wrote them are replaced."""
        self.drained()
        self._free.extend(self._by_hash.values())
        self._by_hash.clear()
        self.host.forget()
        self._transient.clear()
        self.withdrawn.clear()


@dataclass
class Transfers:
    """The copies of a device store's places, a pool's pages or its row states' entries (`States`), a step
    owes before its program runs. Out first, as the step found them: `spills`, the place each host slot takes
    its entry from, the last it was given to, and `stores`, (place, digest) pairs the prefix store keeps.
    Then back: `uploads`, (source, place) pairs read into a fresh place, from a host slot or from the entry
    the prefix store read, in the order they were owed: a place owed twice holds the last."""

    spills: dict[int, int] = field(default_factory=dict)
    stores: list[tuple[int, bytes]] = field(default_factory=list)
    uploads: list[tuple[int | Entry, int]] = field(default_factory=list)


OFF_DEVICE = -1
"""A prefix page held off the device alone (`Pages._off_device`), in place of its index there."""

NULL_PAGE = 0
"""The page every table entry past its row's own pages names (vLLM's null block): a page of each part of a
pool no row ever takes (`Pages`), so a table's unassigned entries name no row's keys, and a read of one reads
keys its row's lengths mask."""


def laid(count: int) -> int:
    """The pages a pool's part of `count` pages lays: them and the null page (`NULL_PAGE`)."""
    return count + 1


class Pages:
    """Free, held and cached pages of one pool of `count` pages of `size` slots, with `host` page slots in
    host memory that a reclaimed prefix page goes to (`Transfers`), the server's prefix store `store` where
    it keeps one, and with `states` the row states a shared prefix is read with (`States`), a prefix on the
    host read as deep as one is kept. A call that copies pages to the host is padded to `batch` of them. Its
    pages are numbered from one: its part of the pool lays `pool` pages, the null page (`NULL_PAGE`) before
    them."""

    def __init__(self, count: int, size: int, *, prefix_cache: bool, states: States | None = None,
                 host: int = 0, lookahead: int = 0, store: PrefixStore | None = None, batch: int = 1) -> None:
        self.size = size
        self.lookahead = lookahead
        """The tokens past a page that its keys depend on, each page's hash naming them beside its own: a
        prediction depth's cache begins at the token its first predecessors reach, so the last slots of the
        page at depth `d` hold the `d + 1` tokens after it (`dew.sampling.strategies.reseed`), as many as the
        depths a server's rows draft with, 0 for none. As vLLM's cache drops the page its drafter's lookahead
        runs past, two prompts that part right after a page share up to the page before it."""
        self.count = count
        self.prefix_cache = prefix_cache
        self.states = states
        self.host = host
        self.store = store
        self.batch = batch
        """The pages a call that copies them moves, which a server knows once it opens its cache
        (`serving_moves.call_shapes`)."""
        self.owners = Owners()
        """The sessions its prefix pages belong to, on the device and the host."""
        self._leaving: dict[bytes, None] = {}
        """The pages sessions put to sleep leave to the host, in order, a call's a step (`_written_back`)."""
        self._on_host = HostTier(host, self.owners)
        """Prefix pages held in host slots, by their hash, the device's copy of one among them or not."""
        self.transfers = Transfers()
        """The copies owed before the next step's program (`drained`)."""
        self._landing: dict[int, tuple[int | Entry, bytes]] = {}
        """The device pages an owed copy back writes, each with the host slot or the store's entry it reads
        and its page's hash: reclaimed before the copy, such a page's keys are still the slot's or the
        store's."""
        self._free: deque[int] = deque(range(NULL_PAGE + 1, count + 1))
        self._holders = np.zeros(count + 1, np.int32)
        self._cached: Yielding[int] = Yielding()
        """Pages held by no row whose keys a prefix hash still names, in the order they give way: oldest
        release first, a live session's last; each one's digest is `_hash_of`'s."""
        self._by_hash: dict[bytes, int] = {}
        self._hash_of: dict[int, bytes] = {}
        self._this_step: dict[bytes, int] = {}
        """Full prompt pages a row seated this step writes in it, by their prefix hash (`reserve`'s
        `whole`): a prompt seated after it in the step names them as it would a cached page's."""
        self._writing: Counter[bytes] = Counter()
        """The prefix hashes of full prompt pages rows hold and have not yet published: a prompt that
        shares one waits for it (`waits`), so it reads those keys where it would write them again."""
        self._leaving_states: Counter[bytes] = Counter()
        """The pages, by hash, after which rows still prefilling will leave their state (`States`): a prompt
        that shares one waits for it as for a page's keys."""
        self._drawn: set[bytes] = set()
        """The pages finished requests' histories alone named (`publish`'s `history`): the prompt that goes on
        from such a history parts from no other where it ends (`parting`)."""
        self._transient: set[int] = set()
        """Pages a finished request's history named past what its prompt did (`publish`'s `history`), and
        those a session now closed alone read (`closed`): released, they are the first reclaimed, and
        reclaimed they are freed, never kept on the host, so a history gives way to every prompt's prefix; a
        later prompt that reads one makes it a prefix's."""

    @property
    def pool(self) -> int:
        """The pages its part of the pool lays (`laid`)."""
        return laid(self.count)

    @property
    def offloads(self) -> bool:
        """Whether its pages leave the device, to host slots or to the store."""
        return bool(self.host) or self.store is not None

    @property
    def available(self) -> int:
        """Pages a new request can take: free ones and cached ones no row holds."""
        return len(self._free) + len(self._cached)

    def whole(self, length: int) -> int:
        """The full pages of a row of `length` tokens whose every key those tokens name (`lookahead`)."""
        return max(0, length - self.lookahead) // self.size

    def names(self, tokens: np.ndarray, pages: int, salt: bytes = b"") -> list[bytes]:
        """The hashes naming the first `pages` full pages of `tokens` (`prefix_hashes`)."""
        return prefix_hashes(tokens, self.size, pages, salt, self.lookahead)

    def shared(self, prompt: np.ndarray, salt: bytes = b"") -> list[int]:
        """The cached pages that hold `prompt`'s leading full pages under `salt`, in order, as deep as a
        state after the last of them is held where the pool's rows keep states (`States`), and the pages a
        row seated this step writes in it (`reserve`'s `whole`).

        The last prompt token is never covered, since its logits score the
        first draw and have to be computed; nor are the `lookahead` tokens
        before it, whose states the drafter's next ones read.
        """
        return self._matched(prompt, salt)[0]

    def _located(self, digest: bytes) -> int | None:
        """The page `digest` names: on the device its index; off it (`_off_device`) the negated one past the
        device's; None for none."""
        page = self._by_hash.get(digest, self._this_step.get(digest))
        return OFF_DEVICE if page is None and self._off_device(digest) is not None else page

    def holds(self, digest: bytes) -> bool:
        """Whether the pool holds `digest`'s page, on the device or in a host slot."""
        return digest in self._by_hash or digest in self._on_host

    def _off_device(self, digest: bytes) -> int | Entry | None:
        """Where a copy of `digest`'s page comes back from: its host slot, or the entry the store read for a
        waiting prompt (`PrefixStore.arrived`); None for neither."""
        if digest in self._on_host:
            return self._on_host.slot(digest)
        return None if self.store is None else self.store.arrived("page", digest)

    def _matched(self, prompt: np.ndarray, salt: bytes) -> tuple[list[int], bytes | None, int]:
        """`shared`'s pages, the digest of the last of them (None for none) and the prompt tokens they
        hold."""
        names = self._shareable(prompt, salt)
        pages = self._read(names)
        return pages, names[len(pages) - 1] if pages else None, len(pages) * self.size

    def _shareable(self, prompt: np.ndarray, salt: bytes) -> list[bytes]:
        """The hashes of the full pages `prompt` may share under `salt`, every one but its last token's."""
        return self.names(prompt, self.whole(len(prompt) - 1), salt) if self.prefix_cache else []

    def _read(self, names: Sequence[bytes]) -> list[int]:
        """The pages of `names`, a prompt's in order, it can start from now (`shared`)."""
        pages: list[int] = []
        depth = 0
        for digest in names:
            page = self._located(digest)
            if page is None:
                break
            pages.append(page)
            if self.states is None or digest in self.states:
                depth = len(pages)
        return pages[:depth]

    def parting(self, prompt: np.ndarray, salt: bytes = b"") -> int:
        """The full pages `prompt` shares under `salt` with the prompts before it, a state kept after them or
        not, but its last token's: where it parts from them, past what it can start from where the pool's
        rows keep states. A page no prompt has read, a finished history's own, is none of them."""
        names = self._shareable(prompt, salt)
        return next((depth for depth, digest in enumerate(names)
                     if self._located(digest) is None or digest in self._drawn), len(names))

    def promised(self, prompt: np.ndarray, salt: bytes = b"") -> int:
        """The full pages `prompt` shares under `salt` once each row still writing some of them, or still to
        leave its state after one, has (`waits`)."""
        names = self._shareable(prompt, salt)
        if self.states is not None:
            return max(len(self._read(names)), *(
                depth for depth, digest in enumerate(names, 1) if digest in self._leaving_states), 0)
        return next((depth for depth, digest in enumerate(names)
                     if self._located(digest) is None and digest not in self._writing), len(names))

    def waits(self, prompt: np.ndarray, salt: bytes = b"") -> bool:
        """Whether `prompt`, under `salt`, shares its next full page past those it can name with a row that
        is writing it in a later step, so it reads that page once the row publishes it (`publish`) instead
        of writing its keys a second time: as vLLM's prefix caching shares a running prompt's blocks, the
        samples of one prompt prefill it once. A page a row seated this step writes in it is named now
        (`reserve`'s `whole`). So too a page past them after which a row will leave its state."""
        names = self._shareable(prompt, salt)
        past = names[len(self._read(names)):]
        return bool(past) and (past[0] in self._writing
                               or any(digest in self._leaving_states for digest in past))

    def leaving(self, digests: Sequence[bytes]) -> None:
        """A row seated now will leave its state after each page of `digests` (`Row.leaving`)."""
        self._leaving_states.update(digests)

    def left(self, digests: Sequence[bytes]) -> None:
        """Its states after the pages of `digests` are kept, or never will be: no prompt waits for them."""
        self._leaving_states.subtract(digests)
        self._leaving_states = +self._leaving_states

    def reserve(self, prompt: np.ndarray, total: int, salt: bytes = b"", *, whole: bool = False,
                session: str | None = None) -> tuple[list[int], int, int | None, tuple[bytes, ...]] | None:
        """Pages for a row that will hold `total` tokens of which `prompt`, under `salt`, comes first, of
        a request of `session`, which owns those it reads (`Owners`).

        Returns the row's pages, how many leading prompt tokens they
        already hold, the `States` entry holding the state the row starts
        from after them (None where it starts afresh), and the hashes of the
        full prompt pages it writes that no page names yet, which other
        prompts wait for (`waits`) until it publishes them or gives its pages
        back (`written`); or None when the pool cannot cover the row; then
        nothing changes. With `whole` (the row prefills the rest of its
        prompt in the step it is seated in, and the pool keeps no row
        states), a prompt seated after it in this step names those pages now.
        """
        needed = -(-total // self.size)
        shared, last, held = self._matched(prompt, salt)
        resident = [page for page in shared if page >= 0]
        reclaimable = self.available - sum(page in self._cached for page in resident)
        if needed - len(resident) > reclaimable:
            return None
        for page in resident:
            self._hold(page)
        entry = None if self.states is None or last is None else self.states.entry(last)
        hashes = self.names(prompt, self.whole(len(prompt)), salt) if self.prefix_cache else []
        for digest, page in zip(hashes, shared, strict=False):
            self.owners.claimed(digest, session, found=True)
            if self._by_hash.get(digest) == page and page not in self._landing:
                # Read by a second prompt, its keys are ones to keep past the device and the server.
                self._keep(page, digest)
        # A page off the device comes back into a fresh device page, named by its hash there again; every
        # host copy the row reads is held to its slot first, so no spill the fresh pages cause takes it.
        landing = {digest: self._off_device(digest)
                   for digest, page in zip(hashes, shared, strict=False) if page == OFF_DEVICE}
        for digest, source in landing.items():
            if isinstance(source, int):
                self._on_host.read(digest)
        pages = [self._landed(landing[digest], digest) if page == OFF_DEVICE else page
                 for digest, page in zip(hashes, shared, strict=False)]
        fresh = [self._take() for _ in range(needed - len(pages))]
        writing = tuple(digest for digest in hashes[len(shared):]
                        if digest not in self._by_hash and digest not in self._this_step)
        self._writing.update(writing)
        for digest in writing:
            self.owners.claimed(digest, session, found=self.holds(digest))
        if whole and self.states is None:
            # The step writes these pages' keys before any attention reads them.
            written = zip(hashes[len(shared):], fresh, strict=False)
            self._this_step.update((digest, page) for digest, page in written if digest in writing)
        return pages + fresh, held, entry, writing

    def prefetch(self, prompt: np.ndarray, salt: bytes = b"") -> None:
        """Owe the host's copies of the pages `prompt` shares under `salt` back into fresh device pages, for
        a request that waits for its slot: held by no row till then, and the last of their rank to give way
        with the pages it shares on the device already, they are there as it is seated, so the step that
        seats it copies nothing. Where the pool lacks the room nothing changes."""
        shared = self._matched(prompt, salt)[0]
        digests = self.names(prompt, len(shared), salt)
        back = [digest for digest, page in zip(digests, shared, strict=True)
                if page == OFF_DEVICE and digest in self._on_host]
        resident = [page for page in shared if page >= 0]
        if not back or len(back) > self.available - sum(page in self._cached for page in resident):
            return
        for page in resident:
            self._hold(page)
        sources = {digest: self._on_host.read(digest) for digest in back}
        self.release([*resident, *(self._landed(source, digest) for digest, source in sources.items())])

    def closed(self, session: str) -> None:
        """End `session`: the pages and row states its requests alone read are the next to give way, before
        any other's, its idle device pages at once and one a row still holds as it is released, reclaimed
        without a copy; its host copies are the next forgotten. An entry requests outside it read too, a
        system prompt's, ranks as any prefix's once no live session owns it."""
        alone, left = self.owners.closed(session)
        # The end of each prefix goes first, as `release` has it.
        for digest in alone:
            if (page := self._by_hash.get(digest)) is not None:
                self._transient.add(page)
                if page in self._cached:
                    self._cached.yields(page)
            self._on_host.ranked(digest, first=True)
            if self.states is not None:
                self.states.yields(digest)
        for digest in reversed(left):
            page = self._by_hash.get(digest)
            if page is not None and page in self._cached:
                self._cached.keep(page, page, owned=False)
            self._on_host.ranked(digest)
            if self.states is not None:
                self.states.host.ranked(digest)

    def asleep(self, session: str) -> None:
        """Have `session`, whose next request is some while off, leave the device to others: the idle pages
        its requests alone read are the next to give way, before a request seated after takes any other's,
        and are copied to the host behind the steps, a call's a step (`_written_back`), or as they give way
        sooner (`_take`), their copies kept there as a live session's are."""
        for digest in self.owners.alone(session):
            page = self._by_hash.get(digest)
            # A request of the session's holds one, or a copy back is under way.
            if page is None or page not in self._cached or page in self._landing:
                continue
            self._cached.yields(page)
            if self.host:
                self._leaving[digest] = None

    def _written_back(self) -> None:
        """Owe the copies to the host that go along with the step's own: a call's worth of the pages sleeping
        sessions leave (`asleep`), and beside a reclaimed page's the pages next to give way that have none, so
        the call is as full as it is padded to and their own reclaiming copies nothing. They take slots of
        the tier no page of this step took, and at most half of it, so a small tier is not filled with what
        the device holds still."""
        spills = self.transfers.spills
        while self._leaving and len(spills) < self.batch:
            digest = next(iter(self._leaving))
            del self._leaving[digest]
            page = self._by_hash.get(digest)
            # A request holds it again, it left already, or its session closed since.
            if page is not None and page in self._cached and not (
                    page in self._landing or page in self._transient):
                self._copied(page, digest)
        along = min(self.batch, self.host // 2) - len(spills) if spills else 0
        for page in list(itertools.islice(self._cached, self.batch)) if along > 0 else ():
            digest = self._hash_of[page]
            if page in self._transient or page in self._landing or digest in self._on_host:
                continue
            if not self._copied(page, digest):
                break
            along -= 1
            if not along:
                break

    def _copied(self, page: int, digest: bytes) -> bool:
        """Owe idle `page`'s keys, `digest`'s, a copy on the host where it has none, in a slot no copy of
        this step takes; whether it has one."""
        if digest in self._on_host:
            return True
        slot = self._on_host.kept(digest, sparing=self.transfers.spills)
        if slot is None:
            return False
        self.transfers.spills[slot] = page
        return True

    def grow(self, pages: list[int], needed: int) -> bool:
        """A drawing row's `pages` taken on to `needed` pages, fresh ones (a cached page no row holds given
        way, `_take`), as its draws reach them; whether the pool had them: where not, nothing changes."""
        extra = needed - len(pages)
        if extra > self.available:
            return False
        pages.extend(self._take() for _ in range(extra))
        return True

    def extend(self, count: int) -> None:
        """The pool grown to `count` pages, the new ones free past the old: every page a table names keeps its
        index, as its keys keep their place (`dew.inference.serving_kernel.grown_program`)."""
        self._free.extend(range(self.pool, count + 1))
        self._holders = np.concatenate([self._holders, np.zeros(count - self.count, np.int32)])
        self.count = count

    def restart(self, count: int) -> None:
        """Begin again as a ledger of `count` pages none of which is held, each free in order, whatever was
        read and written before."""
        self.forget()
        assert not self._holders.any(), "a pool is restarted with no row holding a page of it"
        self.count = count
        self._free = deque(range(NULL_PAGE + 1, count + 1))
        self._holders = np.zeros(count + 1, np.int32)

    def _keep(self, page: int, digest: bytes) -> None:
        """Owe the prefix store the keys of `digest`'s `page`, where it keeps none of them yet."""
        if self.store is not None and self.store.wants("page", digest):
            self.transfers.stores.append((page, digest))

    def _landed(self, source: int | Entry | None, digest: bytes) -> int:
        """A fresh device page that the copy of `digest`'s page in `source` (`_off_device`) is read back into,
        held."""
        assert source is not None, "a page off the device is held somewhere"
        page = self._take()
        self.transfers.uploads.append((source, page))
        self._landing[page] = (source, digest)
        self._by_hash[digest] = page
        self._hash_of[page] = digest
        return page

    def drained(self) -> Transfers:
        """The copies owed before the next step's program, which its caller makes, spills first, with those
        that go along (`_written_back`); the host slots the uploads read may be another page's after them."""
        self._written_back()
        owed, self.transfers = self.transfers, Transfers()
        for digest in self._on_host.forgotten:
            self._disowned(digest)
        self._on_host.drained()
        self._landing.clear()
        # The step's seating is over: a page a row writes now is named once it publishes it.
        self._this_step.clear()
        return owed

    def deferred(self, writing: Sequence[bytes]) -> None:
        """A row writes its pages of `writing` past the step it was seated in after all (`reserve`'s
        `whole`): no later prompt names them until it publishes them."""
        for digest in writing:
            self._this_step.pop(digest, None)

    def written(self, writing: Sequence[bytes]) -> None:
        """A row's pages of `writing` (`reserve`'s) are written no more: it published them (`publish`) or
        gave its pages back first."""
        self._writing.subtract(writing)
        self._writing = +self._writing
        for digest in writing:
            # Published, or never to be written: a later prompt names it once published alone.
            self._this_step.pop(digest, None)
            self._disowned(digest)

    def _disowned(self, digest: bytes) -> None:
        """Forget whose `digest`'s page was, once the pool holds it nowhere and no row writes it."""
        if not self.holds(digest) and digest not in self._writing:
            self.owners.gone(digest)
            self._drawn.discard(digest)

    def publish(self, prompt: np.ndarray, pages: Sequence[int], salt: bytes = b"", *,
                history: bool = False, session: str | None = None) -> None:
        """Name the row's full prompt pages by their prefix hash under `salt`, once their keys are written,
        its request's `session` owning them (`Owners`). Those a finished request's `history` alone names
        (`_drawn`) give way first where no session goes on from it (`_transient`)."""
        if not self.prefix_cache:
            return
        for digest, page in zip(self.names(prompt, self.whole(len(prompt)), salt), pages, strict=False):
            found = self.holds(digest)
            if digest not in self._by_hash and page not in self._hash_of:
                self._by_hash[digest] = page
                self._hash_of[page] = digest
                if history and session is None:
                    self._transient.add(page)
            if digest in self._by_hash:
                self.owners.claimed(digest, session, found=found)
            if not history:
                self._drawn.discard(digest)
            elif not found:
                self._drawn.add(digest)

    def release(self, pages: Sequence[int]) -> None:
        """A row gives its pages back; a page nobody holds is cached or freed.

        The last page goes first, so the reclaim order, oldest release
        first, takes a prefix chain from its tail and the head that later
        prompts share stays reachable longest.
        """
        for page in reversed(pages):
            self._holders[page] -= 1
            if self._holders[page]:
                continue
            if (digest := self._hash_of.get(page)) is not None:
                self._cached.keep(page, page, owned=digest in self.owners)
                if page in self._transient:
                    # A history's page is the first reclaimed.
                    self._cached.yields(page)
            else:
                self._free.append(page)

    def forget(self) -> None:
        """Share no page written so far: the keys it holds came from other weights, and a copy owed of one,
        to the store that would name it by the next weights or to the host, is made no more.

        Cached pages return to the free list; held pages stay with their
        rows, unnamed, and are freed when those rows release them.
        """
        self.drained()
        self._free.extend(self._cached)
        self._cached.clear()
        self._by_hash.clear()
        self._hash_of.clear()
        self._transient.clear()
        self._drawn.clear()
        self._leaving.clear()
        self._on_host.forget()
        self.owners.forget()
        if self.states is not None:
            self.states.forget()

    def _hold(self, page: int) -> None:
        self._cached.pop(page)
        # A prompt reads it: a prefix's page now, whose session is awake.
        self._transient.discard(page)
        if (digest := self._hash_of.get(page)) is not None:
            self._leaving.pop(digest, None)
        self._holders[page] += 1

    def _take(self) -> int:
        if self._free:
            page = self._free.popleft()
        else:
            page = next(iter(self._cached))
            self._cached.pop(page)
            digest = self._hash_of.pop(page)
            del self._by_hash[digest]
            landing = self._landing.pop(page, None)
            if landing is not None:
                # Its copy back has not run: the host slot, or the store, keeps the page as it was.
                source, _ = landing
                self.transfers.uploads.remove((source, page))
            elif (page in self._transient or not self._spilled(page, digest)) and self.states is not None:
                self.states.drop(digest)
            self._transient.discard(page)
            self._disowned(digest)
        self._holders[page] += 1
        return page

    def _spilled(self, page: int, digest: bytes) -> bool:
        """Keep reclaimed `page`'s keys in a host slot under `digest`, the one that holds them already (copied
        there while the page was idle, or read back from it), else a free slot or the first to give way's,
        whose page is forgotten, and in the prefix store; whether a slot took it (none where every slot is
        read by an owed upload or a live session's, or the pool keeps no host tier). A state kept after the
        page (`States`) stays with it."""
        self._keep(page, digest)
        copied = digest in self._on_host
        slot = self._on_host.kept(digest)
        if slot is None:
            return False
        if not copied:
            self.transfers.spills[slot] = page
        return True

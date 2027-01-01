"""The test cache's records on the dew-xla-cache Worker (ci.py's): where each lives, read and written, and the
record that decides which green run of a row a lookup may reuse: its epoch, which a red run begins anew so no
green run recorded before it stands again (`epoch`). What a record holds and when a row is reused are ci.py's
(`record`, `green_record`, `reused`)."""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from r2 import Store

HERE = Path(__file__).resolve().parent


def _loaded(name: str):
    """The neighbour module `name` here, loaded by its path, as ci.py loads its own: this one's r2 is the one
    ci.py uses (`ci.r2`), so a test that patches the Worker's client patches every caller's."""
    spec = importlib.util.spec_from_file_location(f"armada_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r2 = _loaded("r2")
row_place = _loaded("rows").row_place


RECORD_FORMAT = 4
"""A generation of row evidence. Before format 3, child Python could import the editable install's
builder checkout or run outside the recorded source root. A successful row could omit code it used;
never reuse that row as proof for a different revision. Format 4 keys a module's top level by what importing it
does beyond binding names, and each name it binds apart, by the runs that read it (digests.py's `bindings`):
a format 3 record names no such part. Compiler and derivation caches are separate."""


CACHE_PREFIX = f"testcache/format-{RECORD_FORMAT}"
"""Where records live: one namespace per `RECORD_FORMAT`."""


SEND = r2.KeptSend()
"""How every request to the Worker is sent: on a connection its thread keeps (`r2.KeptSend`)."""


def store(token: str) -> Store:
    """The store that holds the records: the R2 Worker, or the shared filesystem its URL names
    (`r2.opened`)."""
    return r2.opened(os.environ["DEW_XLA_CACHE_URL"], token, "dew-ci-test-cache", timeout=10, send=SEND)




def record_key(python: str, row_name: str, held: str, inputs: str | None = None) -> str:
    """Where the record of `row_name` on class `held` (`device_class`) lives: the last run's, or with
    `inputs`, the last of the runs on those shared inputs (`shared`), apart from the last runs' list
    (`listed`). Any run of another commit replaces the last record, so a commit's retry reads its own
    under its inputs first (`reused`), its class last, so one listing names each the row ran on (`ran_on`).
    The Worker's key alphabet has no colon or hash."""
    at = row_place(row_name, held)
    return (f"{CACHE_PREFIX}/{python}/{at}" if inputs is None else
            f"{CACHE_PREFIX}-inputs/{inputs[:16]}/{python}/{at.removeprefix(f'{held}/')}/{held}")


def ran_on(python: str, row_name: str, inputs: str, token: str, *, until: float | None = None) -> set[str]:
    """The classes with a run of `row_name` on shared inputs `inputs` (`record_key`); `Unread` where the
    Worker did not list them."""
    try:
        return set(store(token).keys(record_key(python, row_name, "", inputs), until=until))
    except (r2.R2Error, ValueError) as error:
        raise Unread(f"the runs of {row_name} were not listed: {error}") from error


def last_green_key(python: str, row_name: str, held: str, inputs: str) -> str:
    """Where the key of the last green run of `row_name` on class `held` on shared inputs `inputs` is
    kept, the run itself kept at its key alone (`green_key`): what a lookup keys these inputs by where the
    last run, a red, executed another set (planning.py's `green_record`), so a green a red of another
    tree's change outlasts is found (`outlasts`). The last is the one that ended last (`newest`)."""
    return f"{CACHE_PREFIX}-last-green/{inputs[:16]}/{python}/{row_place(row_name, held)}"


def green_key(python: str, row_name: str, held: str, key: str) -> str:
    """Where row `row_name`'s green run on class `held` whose inputs hash to `key` (`cache_key`) is kept,
    apart from the last run's record (`record_key`): every green run of a row on any inputs stays found by
    its own key, so a run of another commit, which replaces the last record, loses none of them
    (`green_record`; a lane's one-line change over a green verdict reran half its suite,
    its records replaced). The row's own place holds it, as the files one process ran share what it executed
    before them and so their keys (`executed.py`): kept by the key alone, one file's run stood for each of
    them (2026-10-30: a kept task reported one file's row for six files)."""
    return f"{CACHE_PREFIX}-green/{python}/{row_place(row_name, held)}/{key}"


def main_key(commit: str, python: str, row_name: str, held: str) -> str:
    """Where commit `commit`'s own run of row `row_name` on class `held` names its green run (its key, which
    `green_key` keeps it by): written by every task that ran the row green or reused it at `commit`, so main's
    commit, a train's tip that published, names each of its rows whatever later runs of other trees re-record
    them (a lane's, on its branch)."""
    return f"{CACHE_PREFIX}-main/{commit}/{python}/{row_place(row_name, held)}"


MAINLINE = "DEW_MAINLINE"
"""Where a task finds main's commit, its plan's (`mainline`, the task's --main): a task's checkout on armada
holds no origin/main, so its own merge-base names none."""


def mainline() -> str | None:
    """The commit of main this checkout descends from (its merge-base with origin/main: a train's base, a
    lane's branch point), whose own runs' records a lookup finds behind a later run of another tree
    (`green_record`): a task's, its plan's (`MAINLINE`), a full commit id or none; else the checkout's
    merge-base, None where it has no origin/main."""
    if given := os.environ.get(MAINLINE):
        return given if re.fullmatch(r"[0-9a-f]{40}", given) else None
    return merge_base()


@functools.cache
def merge_base() -> str | None:
    """This checkout's merge-base with origin/main (`mainline`), None where it has none, read once."""
    found = subprocess.run(["git", "merge-base", "HEAD", "origin/main"], capture_output=True, text=True)
    return (found.stdout.strip() or None) if found.returncode == 0 else None


@contextlib.contextmanager
def given_mainline(commit: str | None) -> Iterator[None]:
    """Main's commit a task's plan gave it (`--main`; "" for none, which leaves its checkout's own), as
    `mainline` reads it while the task runs, and as it was again after; None, as its caller's environment
    gave it (the land queue's regrades, DEW_MAINLINE)."""
    if commit is None:
        yield
        return
    before = os.environ.get(MAINLINE)
    os.environ[MAINLINE] = commit
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(MAINLINE, None)
        else:
            os.environ[MAINLINE] = before


def need_key(python: str, row_name: str, held: str) -> str:
    """Where a GPU lane files what its unit `row_name` on class `held` needs by its prepared programs while no
    lane of its part could hold it (ci.py's `filed_needs`), which a GPU tier sizes the unit's next part by
    (gpu_holds.py): a unit never admitted is never measured, so its need is read nowhere else (rows 12893,
    13042, 13112, 13148, 13272, 13316: one part sized short again each run). Filed again by each lane that
    runs the unit, at its need then, while it is filed."""
    return f"{CACHE_PREFIX}-need/{python}/{row_place(row_name, held)}"


NEED_DAYS = 7
"""How long a filed need (`need_key`) sizes a part: one older is of a unit no lane has run since, whose file
may since have been cut otherwise or shrunk."""


def epoch_key(python: str, row_name: str, held: str, common: str) -> str:
    """Where row `row_name`'s epoch on class `held` on shared inputs `common` is named (`epoch`)."""
    return f"{CACHE_PREFIX}-epochs/{python}/{common[:16]}/{row_place(row_name, held)}"


class Unread(Exception):
    """The Worker gave no answer for a row's runs or epoch: no green run of it stands, none is recorded as
    one."""


UNREAD = "unread"
"""What a green run records as its epoch where none could be read or begun: no epoch's name, so it never
stands (`standing`)."""


class Epoch(str):
    """A row's epoch as read (`epoch`): its name, and the reds that began it and the epochs before it back to
    `base` (`begun`, at most `RED_CHAIN`), whose evidence a lookup weighs (planning.py's `outlasts`)."""

    base: str | None = None
    reds: tuple[str, ...] = ()
    outbox_gens: tuple[int, ...] = ()
    at: float = 0.0
    """When it began, by its writer's clock: before every other where it does not say, as the oldest do."""


RED_CHAIN = 16
"""How many of the reds that began a row's latest epochs its epoch names (`Epoch.reds`): a green
recorded before the earliest of them stands no more, whatever they ran on."""


def red_key(python: str, row_name: str, held: str, epoch_name: str) -> str:
    """Where the red run that began row `row_name`'s epoch `epoch_name` on class `held` keeps what it
    ran on: its executed set and its parts' digests on its own tree (run_keys.py's `record`)."""
    return f"{CACHE_PREFIX}-reds/{python}/{row_place(row_name, held)}/{epoch_name}"


def epoch(python: str, row_name: str, held: str, common: str, token: str,
          until: float | None = None) -> tuple[Epoch | None, str | None]:
    """The name of row `row_name`'s epoch on class `held` on these shared inputs (`epoch_key`) and its ETag,
    the Worker's version of it; (None, None) where it has none; `Unread` where the Worker did not answer. A
    red run begins a new epoch, a fresh name each, and a green run records the epoch it ran in, beginning one
    where there is none (`begun`); a green run is reused only within its epoch (`standing`). So a red run,
    whatever set it executed and whatever tree it ran on, revokes every green run recorded before it: no
    lookup by another executed set, no plan's kept token and no set published again brings one back (review,
    2026-11-12: a flaky red's set differs from its green's, so its own key revoked nothing). A name is never
    reused, and no green run stands where a row has no epoch, so neither a green written after a red it read
    nothing of nor an epoch the bucket's expiry took lets an earlier green run stand again: each costs a miss.
    A red's epoch names it among the reds since its chain's base (`Epoch`), so a lookup may still let
    an earlier green stand where each of those reds executed some input that differs here: it ran on
    another tree's change (a train's breaking head), never on these inputs (planning.py's `outlasts`).
    Read whole within `until` (a `time.monotonic` instant) where one is given, or `Unread`.
    """
    try:
        with store(token).request("GET", epoch_key(python, row_name, held, common), until=until) as reply:
            if reply.body is None:
                return None, None
            tag = {name.lower(): value for name, value in reply.headers.items()}.get("etag")
            found = json.loads(reply.body.whole())
    except (r2.R2Error, ValueError) as error:
        raise Unread(f"the epoch of {row_name} on {held} was not read: {error}") from error
    # A record that is no object of an epoch's name (null, a list, a name no string) is none read.
    if not isinstance(found, dict) or not isinstance(found.get("epoch"), str):
        raise Unread(f"the epoch of {row_name} on {held} is no epoch: {found!r:.80}")
    current = Epoch(found["epoch"])
    reds = found.get("reds")
    if isinstance(reds, list) and reds and all(isinstance(red, str) for red in reds) and (
            found.get("base") is None or isinstance(found.get("base"), str)):
        current.base, current.reds = found.get("base"), tuple(reds)
    if isinstance(at := found.get("at"), int | float):
        current.at = at
    outbox_gens = found.get("outbox_gens")
    if isinstance(outbox_gens, list) and all(isinstance(g, int) and not isinstance(g, bool) for g in outbox_gens):
        current.outbox_gens = tuple(outbox_gens)
    return current, tag


EPOCH_SECONDS = 30.0
"""The longest a recording run reads its rows' epochs before its pytest (`epochs_of`): what is left past it is
read as `UNREAD`, its rows published green by no run."""


def epochs_of(python: str, names: list[str], common: str, held: str, until: float) -> dict[str, str | None]:
    """Each row of `names`' epoch on class `held` as read now (`epoch`), all within `until` (a
    `time.monotonic` instant); `UNREAD` where the Worker gave no answer in time, which publishes the row green
    under no epoch; none where no record is written."""
    token = os.environ.get("DEW_XLA_CACHE_TOKEN")
    if not token or "DEW_XLA_CACHE_URL" not in os.environ:
        return {}
    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = epoch(python, name, held, common, token, until)[0]
        except Unread:
            found[name] = UNREAD
    return found


def begun(python: str, row_name: str, held: str, common: str, token: str, after: str | None = None,
          fresh_only: bool = False, until: float | None = None, prior: Epoch | None = None,
          name: str | None = None) -> str:
    """A new epoch of row `row_name` on class `held` on these shared inputs, its name (`name`, else a fresh
    one) written over the epoch of ETag `after` (`epoch`; none: only where the row has none), and its name;
    `UNREAD` where the Worker did not take it. Written only on that condition (If-Match, If-None-Match), so a
    write sent again later, by a retry or by a connection that replays its request, never puts back an epoch a
    later one replaced (review, 2026-11-12). A red run (`fresh_only` false) whose condition another write beat
    reads the epoch again and begins the next after it, as it must revoke whatever stands, unless that write
    was its own, its answer lost; a green one gives up (`UNREAD`): an epoch it did not read may be a red's.
    All within `until` where one is given. A red's epoch names it after the reds of the epoch it replaces
    (`prior`, as read with `after`), back to their base (`Epoch`).
    """
    name = name or uuid.uuid4().hex
    for attempt in range(RECORD_TRIES * 2):
        if attempt:
            if until is not None and time.monotonic() + min(2 ** attempt, 8) / 4 >= until:
                return UNREAD
            time.sleep(min(2 ** attempt, 8) / 4)
        condition = {"If-Match": after} if after is not None else {"If-None-Match": "*"}
        body: dict[str, object] = {"epoch": name, "at": time.time()}
        if not fresh_only and prior is not None:
            reds = [*prior.reds, name]
            base = prior.base if prior.reds else str(prior)
            if len(reds) > RED_CHAIN:
                base, reds = reds[-RED_CHAIN - 1], reds[-RED_CHAIN:]
            body.update(base=base, reds=reds)
        if prior is not None and prior.outbox_gens:
            body["outbox_gens"] = list(prior.outbox_gens)
        try:
            with store(token).request("PUT", epoch_key(python, row_name, held, common), headers=condition,
                                      body=json.dumps(body).encode(), until=until):
                return name
        except r2.Conflict:
            if fresh_only:
                return UNREAD
            try:
                prior, after = epoch(python, row_name, held, common, token, until)
            except Unread:
                return UNREAD
            if prior is not None and name in (prior, *prior.reds):
                return name
        except (r2.R2Error, ValueError) as error:
            print(f"the test cache did not take a new epoch of {row_name}: {error}", file=sys.stderr)
            if not isinstance(error, r2.Unavailable):
                return UNREAD
    return UNREAD


def revoked(python: str, row_name: str, held: str, common: str, token: str, name: str) -> str:
    """A red run's revocation of row `row_name` on class `held` (`begun`): its next epoch, `name`, begun over
    the one read, whatever the time, or, where that read went unanswered, as where none stands, whose conflict
    with the one that does reads it again (`begun`), so one dropped read never leaves an earlier green
    standing. The new epoch's name; `UNREAD` where the Worker took none."""
    try:
        prior, tag = epoch(python, row_name, held, common, token)
    except Unread:
        prior, tag = None, None
    return begun(python, row_name, held, common, token, after=tag, prior=prior, name=name)


MISSED = {"unread": "its records were not read", "shared": "no green run on these shared inputs",
          "none": "no record of its last run", "blind": "its last run recorded no inputs",
          "red": "a red run since its green one", "inputs": "an executed input changed",
          "kept": "its green run was not kept"}
"""Why a lookup did not reuse a row (ci.py's `green_record`, `reusable`), in the words a plan states it."""


def missed(found: dict | None, key: str | None, current: str | None) -> str:
    """Why the last run `found` of a row whose inputs hash to `key` now (None where it recorded none) was not
    reused in epoch `current`, in `MISSED`'s words: no record, none of its inputs, a red run since its green
    one (a red record, or an epoch a red run began after it), a changed executed input, or its green run not
    kept."""
    if found is None or found["depends"] is None:
        return MISSED["none" if found is None else "blind"]
    if found["key"] is None or (key == found["key"] and not standing(found, current)):
        return MISSED["red"]
    return MISSED["inputs"] if key != found["key"] else MISSED["kept"]


def standing(found: dict, current: str | None) -> bool:
    """Whether green record `found` was recorded in `current`, its row's epoch (`epoch`), which exists."""
    return current is not None and found.get("epoch") == current


def recorded(key: str, token: str, *, until: float | None = None) -> dict | None:
    """The record at `key`, read (`record_of`), or None where there is none or the Worker did not give it."""
    found = record_of(key, token, until=until)
    return None if found is None else json.loads(found)


RECORD_TRIES = 4
"""How many times a record's write is tried, two, four and eight seconds apart."""


def written(key: str, token: str, body: bytes, tries: int = RECORD_TRIES, until: float | None = None) -> bool:
    """Whether `body` was PUT at `key` (`_taken`)."""
    return _taken(key, lambda: store(token).put(key, body, until=until), tries, until)


def newest(key: str, token: str, body: bytes, at: float, until: float | None = None) -> bool:
    """Whether the store took `body` at `key` (`_taken`), the last of whose runs it keeps, as that of the run
    that ended `at`, or holds a later one's. A run is recorded when its task or another (`keep`) comes to it,
    not in the order runs end: one kept late took the place of a judge's that ended after it, whose stop no
    plan then found (`stopped_sites`). Put on the condition that the record read, an earlier run's or none,
    is still there, and read again where another run's came between."""
    def put() -> None:
        held = store(token)
        while True:
            with held.request("GET", key, until=until) as reply:
                found = None if reply.body is None else json.loads(reply.body.whole())
                tags = {name.lower(): value for name, value in reply.headers.items()}
            if found is not None and found.get("at", 0.0) > at:
                return
            condition = {"If-None-Match": "*"} if found is None else {"If-Match": tags["etag"]}
            try:
                with held.request("PUT", key, headers=condition, body=body, until=until):
                    return
            except r2.Conflict:
                continue

    return _taken(key, put, RECORD_TRIES, until)


def _taken(key: str, put: Callable[[], None], tries: int, until: float | None) -> bool:
    """Whether the store took what `put` puts at `key`, tried `tries` times while the Worker is unavailable,
    all within `until` (a `time.monotonic` instant) where one is given, no try begun past it: a record not
    written leaves the one before it, such as an older green row a red run should have replaced."""
    for attempt in range(tries):
        if attempt:
            if until is not None and time.monotonic() + 2 ** attempt >= until:
                return False
            time.sleep(2 ** attempt)
        try:
            put()
            return True
        except r2.Unavailable as error:
            print(f"the test cache did not take {key}: {error}", file=sys.stderr)
        except (r2.R2Error, ValueError) as error:
            print(f"the test cache refused {key}: {error}", file=sys.stderr)
            return False
    return False


def spooled(key: str) -> Path | None:
    """Where this task leaves record `key` for its node's agent, which publishes what it finds there once the
    task has ended, however it ended, and never over one already kept (dew-ops' compile_spool.py); None where
    no agent publishes to the store this process writes, as outside a train's task: a GPU session has
    artifacts of its own and no such agent."""
    artifacts, published = os.environ.get("ARMADA_ARTIFACTS"), os.environ.get("DEW_COMPILE_OUTBOX_STORE")
    if not artifacts or not published or published != os.environ.get("DEW_XLA_CACHE_URL"):
        return None
    return Path(artifacts, "compile-cache-outbox", key)


def left(key: str, body: bytes) -> bool:
    """Leave record `key`, whose content is `body`, for the agent (`spooled`), whether one publishes it: whole
    or not at all, and the first writer's where the name is taken. An OSError where it cannot be written."""
    path = spooled(key)
    if path is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".new-{uuid.uuid4().hex}")
    try:
        with part.open("xb") as written_:
            written_.write(body)
            written_.flush()
            os.fsync(written_.fileno())
        with contextlib.suppress(FileExistsError):
            os.link(part, path)
    finally:
        part.unlink(missing_ok=True)
    return True


def listed(prefix: str, token: str) -> list[str]:
    """The names of the Worker's records under `prefix`, without it, a page of a thousand at a time; an
    `r2.R2Error` where the Worker did not list them, its caller's to answer."""
    return list(store(token).keys(prefix))


def strict_record(key: str, token: str) -> dict | None:
    """A measured record, or a confirmed absence. An unavailable attachment is never a measurement."""
    with store(token).request("GET", key, headers={"X-Dew-Strict-Read": "1"}) as reply:
        return None if reply.body is None else json.loads(reply.body.whole())


def record_of(key: str, token: str, *, until: float | None = None) -> bytes | None:
    """The record at `key`, or None where there is none and where the Worker did not give it, which it
    reports and which costs only a rerun."""
    try:
        return store(token).get(key, until=until)
    except (r2.R2Error, ValueError) as error:
        print(f"the test cache did not give {key}: {error}", file=sys.stderr)
        return None

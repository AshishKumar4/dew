"""XLA's flags read as XLA reads XLA_FLAGS (xla/parse_flags_from_env.cc's `SetArgvFromEnv` and
`ParseArgvFromString`): the one lexer Dew's flag readers (`dew._devices`) and the test suite's lane
(tests/lane_environment.py, which loads this file before anything imports Dew or JAX) take. Standard library
alone, so importing it opens nothing.

An XLA_FLAGS value states flags itself, or, where it states none (its first character past XLA's spaces no
`-`), names a file of them, which XLA reads once, in its place (`spans`). What this module returns is always
flags as stated (`inline`), never a file's name."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable

SPACE = " \t\r\n"
"""What XLA reads as space between flags (parse_flags_from_env.cc's `kWS`): these four alone, never another
character Python counts as whitespace."""
DUMP_FLAGS = ("--xla_dump", "--xla_gpu_dump")
"""XLA_FLAGS that decide whether and what XLA dumps, which `dew.telemetry.compiles.dumps` sets for a run
alone."""
PHASE_FLAGS = (*DUMP_FLAGS, "--xla_gpu_load_autotune_results",
               "--xla_gpu_require_complete_aot_autotune_results", "--xla_gpu_per_fusion_autotune_cache_dir")
"""XLA_FLAGS of one phase's own (where a run dumps, what a build loads), which compute nothing a program
does."""
HOST_FLAGS = ("--xla_force_host_platform_device_count",)
"""XLA_FLAGS of a process's own host, which size its CPU client and compute nothing a program compiled in it
does, its own devices compared apart (`dew.training.ahead.BuildTarget`): JAX's compilation cache leaves them
out of its key too (jax/_src/cache_key.py, `xla_flags_to_exclude_from_cache_key`). A GPU tier part's prepare
sees no GPU and its run the GPUs it holds, each its host devices (tests/lane_environment.py)."""


def spans(flags: str) -> list[tuple[str, str]]:
    """`flags` (an XLA_FLAGS value, a file of them read for its flags, `_stated`) as XLA splits it: each flag
    its name (`--xla_...`) and its span (`_lexed`)."""
    return list(_lexed(_stated(flags)))


def computation_flags(flags: str | None = None, *, gpu: bool = True) -> tuple[str, ...]:
    """The XLA flags, `XLA_FLAGS` by default, that decide what a program of a GPU (`gpu`) or of another
    device computes (Dew's rounding and division, dew/__init__.py, among them): every one but a phase's own
    (`PHASE_FLAGS`), its host's (`HOST_FLAGS`) and for another device's XLA's GPU compiler's (`--xla_gpu_`, so
    what it states holds alike on a host with JAX's CUDA plugin and one without; row 21720), in their order,
    as XLA reads a flag given twice by its last value; text XLA reads past them (a flags file's comment) none.
    Which a destination's are: `dew.nn.kernels.generation.target_flags`."""
    given = os.environ.get("XLA_FLAGS", "") if flags is None else flags
    apart = (*PHASE_FLAGS, *HOST_FLAGS) if gpu else (*PHASE_FLAGS, *HOST_FLAGS, "--xla_gpu_")
    # Each flag read whole as XLA reads it: a quoted dump path naming a flag is no flag.
    return tuple(span for name, span in spans(given) if name and not name.startswith(apart))


def inline(flags: str) -> str:
    """`flags` (an XLA_FLAGS value) as the flags XLA reads from it, stated: a file's read once, in its place;
    text past them, which XLA reads none of (a flags file's comment), left out; empty where XLA reads none. A
    value made of them is never read as a file's name."""
    return _joined([(name, span) for name, span in spans(flags) if name])


def located(flags: str, directory: str | os.PathLike[str]) -> str:
    """`flags` (an XLA_FLAGS value) as a process running in `directory` reads it: a file of flags named by a
    relative path named from `directory`; any other value as it is."""
    return os.path.join(directory, flags) if names_file(flags) and not os.path.isabs(flags) else flags


def value(name: str, span: str) -> str:
    """The value flag `name`'s `span` (`spans`') carries as XLA hands it on: a bare flag `true`, a quoted
    value without its quotes, a backslash within double quotes taking the character after it."""
    if not span.startswith(f"{name}="):
        return "true"
    written = span[len(name) + 1:]
    if written[:1] not in ("'", '"'):
        return written
    # A quoted span closes its quote (`_lexed`).
    return _unquoted(written[1:-1], written[0])


def flag(flags: str, name: str) -> str | None:
    """The value `--<name>` carries in `flags` as XLA reads it, its last occurrence winning, or None where it
    is absent: a quoted value naming another flag is no flag of its own."""
    found = None
    for spanned, span in spans(flags):
        if spanned == f"--{name}":
            found = value(spanned, span)
    return found


def without(flags: str, *names: str) -> str:
    """`flags` without each flag of `names` (`--xla_...`), whatever value it carries, each read whole."""
    return _joined([(name, span) for name, span in spans(flags) if name not in names])


def without_first(flags: str, name: str, expected: str) -> tuple[str, bool]:
    """`flags` with the first occurrence of `--<name>` removed iff its value equals `expected` (leaving any
    later caller-appended occurrences in order), plus whether an occurrence was removed."""
    spanned = spans(flags)
    flag_name = f"--{name}"
    first = next((i for i, (fn, _) in enumerate(spanned) if fn == flag_name), None)
    if first is None or value(flag_name, spanned[first][1]) != expected:
        return flags, False
    spanned.pop(first)
    return _joined(spanned), True


def appended(inherited: str, added: str, dropping: Callable[[str], bool] | None = None) -> str:
    """`inherited` flags with `added` after them, every flag of both kept in its order, as XLA reads a flag
    given twice (its last value; a list flag's occurrences amending one another in turn), so XLA reads them;
    but an inherited flag whose name `dropping` holds of, left out. Every flag Dew adds to XLA_FLAGS is added
    here: text joined after a file's name names another file, and after a span that is no flag is never
    read (`_composed`)."""
    kept = spans(inherited)
    if dropping is not None:
        kept = [(name, span) for name, span in kept if not (name and dropping(name))]
    return _composed(kept, spans(added))


def overridden(inherited: str, owned: str) -> str:
    """`inherited` flags with `owned` set over them: every inherited flag in its order, repeats kept (a list
    flag's occurrences amend one another in turn, `--xla_gpu_enable_command_buffer=FUSION` then `=-FUSION`),
    but those of a name `owned` states, which it replaces; then each owned flag once, its last value
    (`_composed`). A process configured again states each flag it owns once, not again beside the inherited
    one."""
    mine: dict[str, tuple[str, str]] = {}
    for name, span in spans(owned):
        mine.pop(name or span, None)
        mine[name or span] = (name, span)
    kept = [(name, span) for name, span in spans(inherited) if name not in mine]
    return _composed(kept, list(mine.values()))


def names_file(flags: str) -> bool:
    """Whether XLA reads the XLA_FLAGS value `flags` as the name of a file of flags: one stating no flag, its
    first character past XLA's spaces no `-`."""
    return bool(flags) and not flags.lstrip(SPACE).startswith("-")


def _stated(flags: str) -> str:
    """The flags an XLA_FLAGS value `flags` states (`names_file`): the value itself, else the contents of the
    file the whole value names, its bytes as they are (no line ending translated, a quoted value's own among
    them), from the directory the process runs in (`located`). Refused (OSError) where that file cannot be
    read, as XLA ends the process there."""
    if not names_file(flags):
        return flags
    try:
        with open(flags, encoding="utf-8", errors="surrogateescape", newline="") as file:
            return file.read()
    except OSError as error:
        raise OSError(error.errno, f"XLA_FLAGS states no flag, so XLA reads it as the name of a file of "
                                   f"flags, which cannot be read ({error.strerror})", flags) from error


@functools.lru_cache(maxsize=64)
def _lexed(flags: str) -> tuple[tuple[str, str], ...]:
    """Flags as stated (`_stated`'s) as XLA splits them: each flag its name (`--xla_...`) and its whole span
    as written, a quoted value (`--name="a b"` or `'a b'`, a backslash escaping within double quotes) whole
    with its quotes, an unquoted one to the next of XLA's spaces (`SPACE`); read up to the first span that
    is no flag, as XLA gives up there, the rest kept as one span of no name. A quoted value the text ends
    before its closing quote, which XLA takes as ended there, is closed (`_quoted`), so text joined after it
    is never read as more of its value. Lexed once a text: a trace's context reads one flag of the process's
    XLA_FLAGS at every call (`dew._devices.deterministic_ops_requested`)."""
    found, at, end = [], 0, len(flags)
    while at < end and flags[at] in SPACE:
        at += 1
    while at < end and flags[at] == "-":
        start = at
        while at < end and flags[at].isascii() and (flags[at] in "-_" or flags[at].isalnum()):
            at += 1
        name = flags[start:at]
        if at + 1 < end and flags[at] == "=" and flags[at + 1] in "'\"":
            quote, at = flags[at + 1], at + 2
            opened = at
            while at < end and flags[at] != quote:
                at += 2 if quote == '"' and flags[at] == "\\" and at + 1 < end else 1
            if at >= end:
                found.append((name, _quoted(name, _unquoted(flags[opened:end], quote), quote)))
                at = end
                break
            at += 1
        else:
            while at < end and flags[at] not in SPACE:
                at += 1
        found.append((name, flags[start:at]))
        while at < end and flags[at] in SPACE:
            at += 1
    if at < end:
        found.append(("", flags[at:]))
    return tuple(found)


def _unquoted(body: str, quote: str) -> str:
    """A quoted value's `body` (between its quotes) as XLA reads it: within double quotes a backslash taking
    the character after it, a last one alone kept; within single quotes, which escape nothing, as it is."""
    if quote == "'":
        return body
    out, at = [], 0
    while at < len(body):
        at += body[at] == "\\" and at + 1 < len(body)
        out.append(body[at])
        at += 1
    return "".join(out)


def _quoted(name: str, value: str, quote: str) -> str:
    """Flag `name`'s span holding `value` in `quote`s, as XLA reads it back (`_unquoted`): within double
    quotes a backslash and a double quote escaped by a backslash; within single quotes, which escape nothing,
    the value as it is (one the text ended before its closing quote holds none)."""
    if quote == '"':
        value = value.replace("\\", "\\\\").replace('"', '\\"')
    return f"{name}={quote}{value}{quote}"


def _composed(inherited: list[tuple[str, str]], added: list[tuple[str, str]]) -> str:
    """`inherited` spans (`spans`') with `added` after their flags and before every span that is no flag, past
    the first of which XLA reads nothing (`_joined`): each read once, no part of either opened again as a
    file's name."""
    return _joined([*((name, span) for name, span in inherited if name),
                    *((name, span) for name, span in added if name),
                    *((name, span) for name, span in [*inherited, *added] if not name)])


def _joined(spanned: list[tuple[str, str]]) -> str:
    """`spanned` (`spans`') as the XLA_FLAGS value XLA reads them from: none where no flag is among them, as
    text alone that is no flag would be read as the name of a file of flags (`names_file`)."""
    return " ".join(span for _, span in spanned) if any(name for name, _ in spanned) else ""

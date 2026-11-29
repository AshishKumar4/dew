"""XLA's flags read as XLA reads XLA_FLAGS (xla/parse_flags_from_env.cc's `ParseArgvFromString`): the one
lexer Dew's flag readers (`dew._devices`) and the test suite's lane (tests/lane_environment.py, which loads
this file before anything imports Dew or JAX) take. Standard library alone, so importing it opens nothing."""

from __future__ import annotations

SPACE = " \t\r\n"
"""What XLA reads as space between flags (parse_flags_from_env.cc's `kWS`): these four alone, never another
character Python counts as whitespace."""


def stated(flags: str) -> str:
    """The flags an XLA_FLAGS value `flags` states, as XLA reads the variable (parse_flags_from_env.cc's
    `SetArgvFromEnv`): the value itself where it is empty or its first character past XLA's spaces (`SPACE`)
    is `-`; else the contents of the file the whole value names, which XLA reads in its place. Refused
    (OSError) where that file cannot be read, as XLA ends the process there."""
    if not flags or flags.lstrip(SPACE).startswith("-"):
        return flags
    try:
        with open(flags, encoding="utf-8", errors="surrogateescape") as file:
            return file.read()
    except OSError as error:
        raise OSError(error.errno, f"XLA_FLAGS states no flag, so XLA reads it as the name of a file of "
                                   f"flags, which cannot be read ({error.strerror})", flags) from error


def spans(flags: str) -> list[tuple[str, str]]:
    """`flags` (an XLA_FLAGS value, a file of them read for its flags, `stated`) as XLA splits it: each flag
    its name (`--xla_...`) and its whole span as written, a quoted value (`--name="a b"` or `'a b'`, a
    backslash escaping within double quotes) whole with its quotes, an unquoted one to the next of XLA's
    spaces (`SPACE`); read up to the first span that is no flag, as XLA gives up there, the rest kept as one
    span of no name."""
    flags = stated(flags)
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
            while at < end and flags[at] != quote:
                at += 2 if quote == '"' and flags[at] == "\\" and at + 1 < end else 1
            at = min(at + 1, end)
        else:
            while at < end and flags[at] not in SPACE:
                at += 1
        found.append((name, flags[start:at]))
        while at < end and flags[at] in SPACE:
            at += 1
    if at < end:
        found.append(("", flags[at:]))
    return found


def value(name: str, span: str) -> str:
    """The value flag `name`'s `span` (`spans`') carries as XLA hands it on: a bare flag `true`, a quoted
    value without its quotes, a backslash within double quotes taking the character after it."""
    if not span.startswith(f"{name}="):
        return "true"
    written = span[len(name) + 1:]
    if written[:1] not in ("'", '"'):
        return written
    quote, body = written[0], written[1:]
    if body.endswith(quote):
        body = body[:-1]
    if quote == "'":
        return body
    out, at = [], 0
    while at < len(body):
        at += body[at] == "\\" and at + 1 < len(body)
        out.append(body[at])
        at += 1
    return "".join(out)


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


def appended(inherited: str, added: str) -> str:
    """`inherited` flags with `added` after them, every flag of both kept in its order, as XLA reads a flag
    given twice (its last value; a list flag's occurrences amending one another in turn), before what of
    `inherited` XLA reads no more (its first span that is no flag, `spans`), so XLA reads them; a value
    naming a file of flags is read for them (`stated`). Every flag Dew adds to XLA_FLAGS is added here: text
    joined after a file's name names another file, and after a span that is no flag is never read."""
    kept = spans(inherited)
    return _joined([*((name, span) for name, span in kept if name), *spans(added),
                    *((name, span) for name, span in kept if not name)])


def overridden(inherited: str, owned: str) -> str:
    """`inherited` flags with `owned` set over them: every inherited flag in its order, repeats kept (a list
    flag's occurrences amend one another in turn, `--xla_gpu_enable_command_buffer=FUSION` then `=-FUSION`),
    but those of a name `owned` states, which it replaces; then each owned flag once, its last value
    (`appended`). A process configured again states each flag it owns once, not again beside the inherited
    one."""
    mine: dict[str, str] = {}
    for name, span in spans(owned):
        mine.pop(name or span, None)
        mine[name or span] = span
    return appended(without(inherited, *mine), " ".join(mine.values()))


def _joined(spanned: list[tuple[str, str]]) -> str:
    """`spanned` (`spans`') as the XLA_FLAGS value XLA reads them from: none where no flag is among them, as
    text alone that is no flag would be read as the name of a file of flags (`stated`)."""
    return " ".join(span for _, span in spanned) if any(name for name, _ in spanned) else ""

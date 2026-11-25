"""Write `dew.kernels.Kernels`' fields from the kernels Dew's dispatches serve, the one place they are
declared: each kernel choice (`dew.nn.kernels.generation.Choice`) a field, a choice among exactly the kernels
its op's selectors hold (every `selection.Op` the production modules under `dew.nn` define) or a site decides
by name (`generation.SITE_KERNELS`), so a kernel added to an op, or a choice added, reaches a run's command
line and a block's names with no list kept by hand (row 12776).

    python -m tools.gen_kernel_choices [--check]    # from the checkout's root

`--check` writes nothing and exits 1 where src/dew/kernels.py's fields differ from what it would write."""

import argparse
import importlib
import pkgutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KERNELS = REPO / "src" / "dew" / "kernels.py"
BEGIN = "    # The choices' fields, written from their kernels (python -m tools.gen_kernel_choices)."
END = "    # The written fields end."
WIDTH = 110


def ops() -> dict[str, list]:
    """Every kernel op Dew's dispatches serve (`selection.Op`), by its choice, read from the production
    modules under `dew.nn` as they define them, a module's own or held in a module's mapping or sequence (a
    layer's selectors by choice, `joined.JOINS`): none is listed here."""
    import dew.nn
    from dew.nn.kernels import selection

    def held(value):
        if isinstance(value, selection.Op):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from held(item)
        elif isinstance(value, list | tuple):
            for item in value:
                yield from held(item)

    found: dict[str, list] = {}
    for module in pkgutil.walk_packages(dew.nn.__path__, "dew.nn."):
        for value in vars(importlib.import_module(module.name)).values():
            for op in held(value):
                if all(op is not seen for seen in found.get(op.choice, [])):
                    found.setdefault(op.choice, []).append(op)
    return found


def served() -> dict[str, list[str]]:
    """Each kernel choice's kernels, sorted: its ops' (`ops`) and a site's own (`SITE_KERNELS`); a choice
    neither serves is refused, as a field offering no kernel."""
    from dew.nn.kernels import generation

    kernels: dict[str, set[str]] = {str(choice): set() for choice in generation.Choice}
    for choice, found in ops().items():
        kernels[str(choice)].update(kernel.name for op in found for kernel in op.kernels)
    for choice, named in generation.SITE_KERNELS.items():
        kernels[str(choice)].update(named)
    empty = sorted(choice for choice, names in kernels.items() if not names)
    if empty:
        raise SystemExit(f"no op or site serves the kernel choices {empty}: a choice names kernels to run")
    return {choice: sorted(names) for choice, names in sorted(kernels.items())}


def field(choice: str, kernels: list[str]) -> list[str]:
    """`choice`'s field, `name: Literal[...] | None = None`, its kernels wrapped under its bracket within
    WIDTH."""
    opening = f"    {choice}: Literal["
    names = [repr(kernel) for kernel in kernels]
    lines, line = [], opening
    for index, name in enumerate(names):
        tail = "] | None = None" if index == len(names) - 1 else ","
        piece = name + tail
        if line != opening and len(line) + 1 + len(piece) > WIDTH:
            lines.append(line)
            line = " " * len(opening) + piece
        else:
            line = line + ("" if line == opening else " ") + piece
    lines.append(line)
    return lines


def written(text: str, choices: dict[str, list[str]]) -> str:
    """`text`, src/dew/kernels.py, its lines between BEGIN and END the choices' fields."""
    lines = text.splitlines()
    begin, end = lines.index(BEGIN), lines.index(END)
    fields = [line for choice, kernels in choices.items() for line in field(choice, kernels)]
    return "\n".join([*lines[:begin + 1], *fields, *lines[end:]]) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Write dew.kernels.Kernels' fields from the kernels Dew's "
                                     "dispatches serve.")
    parser.add_argument("--check", action="store_true", help="exit 1 where the written fields are stale")
    check = parser.parse_args(argv).check
    text = KERNELS.read_text()
    wanted = written(text, served())
    if wanted == text:
        return 0
    if check:
        sys.stderr.write(f"{KERNELS.relative_to(REPO)}'s kernel choices are stale: run "
                         "python -m tools.gen_kernel_choices\n")
        return 1
    KERNELS.write_text(wanted)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

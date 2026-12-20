"""Makes a kept directory hold what a source directory does, rewriting only the files whose bytes differ:
    python3 tools/sync_tree.py SOURCE KEPT [--except NAME]...
A file the same in both is left as it is, its time kept, so a build that fingerprints by times (cargo's)
sees only what changed; a file, link or directory the source lacks is deleted; modes follow the source's;
a link is copied as a link. A kept directory is writable while it is synced and a changed file replaced
whole, so modes kept read-only (a 0444 file, a 0555 directory) take the next change. A top-level NAME it
is told to except (a build's own target directory) is neither copied nor deleted. The standard library
alone: it runs where the machine has Python and no rsync (a Modal image, a minimal container)."""

import argparse
import filecmp
import os
import shutil
import stat
import tempfile


def writable(directory: str) -> None:
    """`directory` its owner may change, whatever mode it was kept at."""
    mode = os.stat(directory).st_mode
    if mode & stat.S_IRWXU != stat.S_IRWXU:
        os.chmod(directory, mode | stat.S_IRWXU)


def removed(path: str) -> None:
    """`path` gone, whatever it is: a directory's whole tree (each of its directories made writable first),
    else the file or link."""
    if os.path.isdir(path) and not os.path.islink(path):
        for root, _, _ in os.walk(path):
            writable(root)
        shutil.rmtree(path)
    else:
        os.unlink(path)


def synced(
    source: str,
    kept: str,
    excepted: frozenset[str] = frozenset(),
    *,
    excluded_dirs: frozenset[str] = frozenset(),
    excluded_suffixes: tuple[str, ...] = (),
) -> None:
    """`kept` made to hold what `source` does (the module's docstring), `excepted` names at its top left
    alone and `excluded_dirs`/`excluded_suffixes` omitted at every depth."""
    if os.path.lexists(kept) and (os.path.islink(kept) or not os.path.isdir(kept)):
        removed(kept)
    os.makedirs(kept, exist_ok=True)
    writable(kept)
    names = set()
    for name in os.listdir(source):
        if name in excepted:
            continue
        here = os.path.join(source, name)
        if not os.path.islink(here) and os.path.isdir(here):
            if name in excluded_dirs:
                continue
        elif excluded_suffixes and name.endswith(excluded_suffixes):
            continue
        names.add(name)
    for name in os.listdir(kept):
        if name not in names and name not in excepted:
            removed(os.path.join(kept, name))
    for name in sorted(names):
        here, there = os.path.join(source, name), os.path.join(kept, name)
        if os.path.islink(here):
            link = os.readlink(here)
            if not (os.path.islink(there) and os.readlink(there) == link):
                if os.path.lexists(there):
                    removed(there)
                os.symlink(link, there)
        elif os.path.isdir(here):
            synced(here, there, excluded_dirs=excluded_dirs, excluded_suffixes=excluded_suffixes)
        else:
            if os.path.lexists(there) and (os.path.islink(there) or not os.path.isfile(there)):
                removed(there)
            if not (os.path.exists(there) and filecmp.cmp(here, there, shallow=False)):
                handle, part = tempfile.mkstemp(dir=kept, prefix=".sync.")
                os.close(handle)
                shutil.copyfile(here, part)
                os.replace(part, there)
            shutil.copymode(here, there)
    shutil.copymode(source, kept)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("kept")
    parser.add_argument("--except", dest="excepted", action="append", default=[])
    parser.add_argument("--exclude-dir", dest="excluded_dirs", action="append", default=[])
    parser.add_argument("--exclude-suffix", dest="excluded_suffixes", action="append", default=[])
    arguments = parser.parse_args()
    synced(
        arguments.source,
        arguments.kept,
        frozenset(arguments.excepted),
        excluded_dirs=frozenset(arguments.excluded_dirs),
        excluded_suffixes=tuple(arguments.excluded_suffixes),
    )

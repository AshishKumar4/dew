"""dewml's native module, Rime's `_rime` (rust/'s rime-py), built as a checkout builds it: into the wheel,
and for an editable install beside the package (src/), where a checkout's own build puts it. The rest of
the package is pyproject.toml's; a tree without rust/ builds a pure wheel.

On Linux, tools/build_rust.sh builds it, by the toolchain rust-toolchain.toml pins, which it installs, its
build kept by what it is made of; the extension links against the glibc that built it, unless
DEW_RUST_GLIBC names an older one: CI's package gate builds it for glibc 2.28 (tools/ci/package.sh).
On macOS and Windows, cargo on the path builds it (rustup's honours the same pin)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent


class Rime(build_ext):
    """`_rime` built for this host (the module's docstring), not from sources setuptools compiles."""

    def build_extension(self, ext):
        built = Path(self.build_temp).resolve()
        built.mkdir(parents=True, exist_ok=True)
        if sys.platform == "linux":
            subprocess.run(["sh", "tools/build_rust.sh"], cwd=ROOT, check=True,
                           env={**os.environ, "DEW_RUST_DESTINATION": str(built)})
            module = built / "_rime.abi3.so"
        else:
            # macOS links an extension's Python symbols to the interpreter that loads it.
            looked_up = ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
            cargo = ["cargo", "rustc", "--release", "--locked", "--lib", "--manifest-path", "rust/Cargo.toml",
                     "-p", "rime-py", *(looked_up if sys.platform == "darwin" else [])]
            target = built / "target"
            env = {
                **os.environ,
                "CARGO_TARGET_DIR": str(target),
                "PYO3_PYTHON": os.environ.get("PYO3_PYTHON") or sys.executable,
            }
            subprocess.run(cargo, cwd=ROOT, check=True, env=env)
            module = target / "release" / ("_rime.dll" if sys.platform == "win32" else "lib_rime.dylib")
        installed = Path(self.get_ext_fullpath(ext.name))
        installed.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(module, installed)


if (ROOT / "rust").is_dir():
    setup(ext_modules=[Extension("_rime", sources=[], py_limited_api=True)], cmdclass={"build_ext": Rime},
          options={"bdist_wheel": {"py_limited_api": "cp312"}})
else:
    setup()

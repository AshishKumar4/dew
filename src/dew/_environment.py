"""Dew's own environment variables (DEW_), each read through `read` or `required`, which refuse any other
DEW_ name: every one of them a process's environment can change Dew by is one `VARIABLES` declares, so a
trace's key and a price kept across processes key these and no other (`dew.nn.kernels.options.trace_context`,
`price_context`), but those naming where a store is (`LOCATIONS`); a DEW_ variable no code of Dew's reads (a
probe's, a process's own) keys none (row 15720). The variables
of other software Dew reads (XLA's, JAX's, a store's credentials a user names) are not Dew's to declare."""

import os
from collections.abc import Mapping

VARIABLES = frozenset({
    "DEW_CONFIG_DIR",  # dew._cache.dew_config_dir
    "DEW_HUB_ANSWERS",  # dew._cache's hub answers
    "DEW_XLA_CACHE_ROOT",  # dew._cache's own compilation cache
    "DEW_CODE_DIR",  # dew._code's kept closures (dew._cache.kept_beside)
    "DEW_CODE_ID",  # dew._code.whole_digest
    "DEW_RUNG_RECORDS",  # dew.training.rungs (dew._cache.kept_beside)
    "DEW_XLA_POLICY_APPLIED",  # dew._devices.APPLIED
    "DEW_XLA_POLICY_FLAGS",  # dew._devices.POLICY_FLAGS
    "DEW_POOL_WRITTEN",  # dew._devices.WRITTEN
    "DEW_DERIVED_DIR",  # tools.algebra.generate's kept text (dew._cache.kept_beside)
    "DEW_PROCESS_COUNT",  # dew.clusters.PROCESS_COUNT
    "DEW_PROCESS_ID",  # dew.clusters.PROCESS_ID
    "DEW_STALL_SOCKET",  # dew._pool.STALLS
    "DEW_DATA_CACHE",  # dew.data.cache.AUTOMATIC
    "DEW_STORAGE_CONFIG",  # dew.data.storage's stores
    "DEW_WIDE_CPU_ARITHMETIC",  # dew.nn.precision.WIDE_CPU_ARITHMETIC
    "DEW_WINDOW",  # dew.telemetry.benchmark's window
    "DEW_LINEAGE",  # dew._lineage.FILE
    "DEW_AGREEMENT_WARN_SECONDS",  # dew._coordination.watched_seconds
})
"""Dew's own environment variables, each beside the reader it serves."""

LOCATIONS = frozenset({
    "DEW_HUB_ANSWERS", "DEW_XLA_CACHE_ROOT", "DEW_CODE_DIR", "DEW_CODE_ID", "DEW_RUNG_RECORDS",
    "DEW_DERIVED_DIR", "DEW_DATA_CACHE"})
"""Of `VARIABLES`, those naming where Dew keeps records: stores whose entries are keyed by their own inputs
(compiled programs, closures, generated text, rung records, a data chain's fills), and the Hub's answers,
which data loading alone reads; and what a run calls Dew's code in its records (`dew._code.whole_digest`). A
store's location changes no value a trace or a price computes, so their keys hold none of these (`KEYED`):
the suite gives each test its own, and every trace, kernel identity and stored rewrite keyed by them was
each test's alone, written and never read."""

PLACE = frozenset({"DEW_PROCESS_COUNT", "DEW_PROCESS_ID", "DEW_POOL_WRITTEN", "DEW_STALL_SOCKET"})
"""Of `VARIABLES`, those a process learns its place in its run by, reaches its launcher by, or tells of its
memory pool (its share and what named it, which a report states): no trace or price reads them, and each
process of a run holds its own, so a key that held them named one program apart on each."""

KEYED = VARIABLES - LOCATIONS - PLACE
"""Dew's variables that may change what a trace or a price computes, by value: what a trace's key and a
price's context hold of the environment (`dew.nn.kernels.options.trace_context`, `price_context`)."""


def read(name: str, environ: Mapping[str, str] | None = None) -> str | None:
    """`name`'s value in `environ` (this process's environment where None), None where it is unset: one of
    Dew's own variables (`VARIABLES`), any other refused."""
    return _of(name, environ).get(name)


def required(name: str, environ: Mapping[str, str] | None = None) -> str:
    """`name`'s value in `environ` as `read` reads it, a KeyError where it is unset."""
    return _of(name, environ)[name]


def _of(name: str, environ: Mapping[str, str] | None) -> Mapping[str, str]:
    """The environment `name` is read from (`environ`, else this process's): one of Dew's own variables."""
    if name not in VARIABLES:
        raise KeyError(f"{name} is no environment variable of Dew's (dew._environment.VARIABLES)")
    return os.environ if environ is None else environ

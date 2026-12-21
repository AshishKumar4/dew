"""Task-scoped cgroup peak sampling kept outside `invocation.WHOLE_HARNESS` so peak-provenance policy
changes never invalidate pass/fail result-cache keys (rows 19076, 19077).

Requires affirmative isolation proof from the worker launcher (`DEW_TASK_CGROUP=1`, attested only when
the task runs inside a dedicated per-task cgroup/scope — never on shared GitHub Actions runners, shared
Colab VMs, or non-cgroup session fallbacks)."""

import os
import types


def task_scoped() -> bool:
    """Whether the launching worker affirmatively attested a dedicated per-task cgroup."""
    return os.environ.get("DEW_TASK_CGROUP") == "1"


def task_peak(host: types.ModuleType) -> int | None:
    """This task's isolated cgroup resident peak in bytes, or None when no dedicated task cgroup is
    attested (`task_scoped`) or the cgroup exposes no peak."""
    if not task_scoped():
        return None
    reader = host.cgroups()
    return reader.memory_peak(reader.own(host.cgroup_root()))

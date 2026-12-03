"""The host's CPU class, the one key the shared XLA bundles and the CI's records take a host by
(tools/armada/host.py's `cpu_class`), and the execution limits a run that read one keys (its `limit`)."""

from tool_support import load

host = load("host", "tools/armada")
cpu_class = host.cpu_class


def test_a_v1_memory_controllers_limit_is_the_memory_limit_a_run_keys(tmp_path, monkeypatch):
    """A run that read its memory limit keys the limit binding it (`limit`), cgroup v1's memory controller's
    (`memory.limit_in_bytes`, at that controller's own mount) as v2's: Dew's one walk of them
    (`_cgroups.memory_limits`), where CI read v2's alone and keyed a v1 container's limit 'max' (row
    13035)."""
    reader = host.cgroups()
    membership = tmp_path / "cgroup"
    membership.write_text("4:cpu,cpuacct:/job\n5:memory:/job\n")
    (tmp_path / "memory/job").mkdir(parents=True)
    (tmp_path / "memory/job/memory.limit_in_bytes").write_text("1073741824\n")
    real_limits = reader.memory_limits
    monkeypatch.setattr(reader, "memory_limits", lambda root: real_limits(root, membership))
    monkeypatch.setenv("DEW_CGROUP_ROOT", str(tmp_path))
    assert host.limit("limit:memory") == "1073741824"

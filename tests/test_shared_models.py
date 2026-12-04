"""Shared model requests keep untrusted inputs away from model memory."""
import contextlib
import dataclasses
import tempfile
import threading
from pathlib import Path

import pytest
from model_support import attending
from tool_support import load, run_from


@pytest.fixture(scope="module")
def service():
    with run_from("model_service", "site/live/container") as module:
        yield module


@pytest.fixture
def socket_path():
    """The service's socket at a path within AF_UNIX's 108 bytes, which a CI node's `tmp_path` passes."""
    with tempfile.TemporaryDirectory(prefix="dew-", dir="/tmp") as directory:
        yield Path(directory) / "model.sock"


def live_kernel(service, tmp_path, served=None):
    """The live page's two sides over a tiny run: the guest's client (its contract read from Dew), the tiny
    run's pipeline, and the shared process's native models serving it through an engine, as "model" at
    "pinned", with the guidance record and solvers it takes from Dew. `served` makes the engine's image
    kind of the pipeline's (`TextToImage.scoring`), a double of it where a test hands one."""
    import numpy as np
    from test_inference import make_run

    from dew import sampling
    from dew.inference import Engine, ScoringServer, TextToImage

    progress = load("progress", "site/live/container")
    client = load("model_client", "site/live/container")
    client.TERMS = load("contract", "site/live/container").written()
    make_run(tmp_path)
    pipe = TextToImage.from_run(str(tmp_path))
    native = service.NativeModels.__new__(service.NativeModels)
    native.np, native.progress, native.pipe = np, progress, pipe
    scoring, variables = pipe.scoring(images=1)
    native.images = ScoringServer.from_task(scoring if served is None else served(scoring), variables)
    native.engine = Engine(native.images)
    native.engine.start()
    native.cfg = sampling.CFG
    native.solvers = {name: getattr(sampling, name)
                      for name in ("DPMSolverMultistep", "EulerAncestral", "Heun")}
    native.repo, native.revision = "model", "pinned"
    return client, pipe, native


SLOW = {"op": "sample", "repo": "model", "revision": "pinned", "prompt": "a lake", "negative": None,
        "prepare_key": 3, "prepare_steps": 40, "key": 5, "steps": 40, "solver": None}
"""An image request whose 40-step walk compiles past a shortened wait."""
DESCRIBE = {"op": "describe", "repo": "model", "revision": "pinned"}


def connected(path, payload):
    """A guest's connection to the service at `path` carrying `payload`, and its lines."""
    import socket

    client = socket.socket(socket.AF_UNIX)
    client.connect(str(path))
    return sent(client, payload)


def sent(client, payload):
    """`payload` sent on a guest's connected `client` by the site's own client (`model_client.sent`), and its
    lines."""
    load("model_client", "site/live/container").sent(client, payload)
    return client, client.makefile()


def reply(lines):
    """A connection's reply, after the progress before it."""
    import json

    return next(message for message in map(json.loads, lines) if "result" in message or "error" in message)


@contextlib.contextmanager
def serving(service, native, path):
    """The service over `native`, admitting this process's uid as a guest's."""
    import os

    shared = service.ModelService(path, native, uids=(os.getuid(),))
    try:
        yield shared
    finally:
        shared.server_close()


@dataclasses.dataclass
class Holding:
    """A double of the pipeline's image kind (`TextToImage.scoring`) whose passes wait for `release` once
    they start, so a test knows a request runs, not by a clock: `entered` is set as a pass starts, and
    `passed` holds each pass's request keys."""

    entered: threading.Event = dataclasses.field(default_factory=threading.Event)
    release: threading.Event = dataclasses.field(default_factory=threading.Event)
    passed: list = dataclasses.field(default_factory=list)

    def __call__(self, scoring):
        import jax

        from dew.inference.images import ImageScoring

        holding = self

        class Held(ImageScoring):
            def forward(self, variables, rows):
                holding.passed.append([int(jax.random.key_data(row.key)[-1]) for row in rows])
                holding.entered.set()
                assert holding.release.wait(timeout=600)
                return super().forward(variables, rows)

        return Held(**{field.name: getattr(scoring, field.name) for field in dataclasses.fields(scoring)})


def test_a_guest_refused_before_it_sends_hears_why(service, socket_path):
    """The service refuses a guest as it accepts its connection, writing why and closing it before reading
    its request: a guest's client that sends after that close still reads the refusal, as the site's own
    client (model_client.request) does (row 5334: a refusal written and closed before the test's guest sent
    its request broke its send, the run's one red, at train 758)."""
    import socket

    path = socket_path
    shared = service.ModelService(path, None, uids=())
    try:
        refused, later = socket.socket(socket.AF_UNIX), socket.socket(socket.AF_UNIX)
        with refused, later:
            refused.connect(str(path))
            later.connect(str(path))
            # The service accepts one connection at a time: once the later one's refusal has ended, the
            # first's was written and its connection closed, and its guest has sent nothing yet.
            assert later.makefile().read().count("\n") == 1
            _, lines = sent(refused, DESCRIBE)
            assert reply(lines)["error"]["name"] == "PermissionError"
    finally:
        shared.server_close()


@attending("reference")
def test_a_guest_whose_request_outlasts_its_connection_stays_admitted_until_the_engine_settles_it(
        service, tmp_path, socket_path, monkeypatch):
    """A guest's image request the engine runs when its connection's wait runs out keeps the guest's one
    admission: its connection hears the timeout and nothing after it, its request runs on (its cancel
    fails), a second request of the guest's is refused while it runs, and the guest is admitted again once
    the engine has settled it, so a slow pass never lets one guest queue a second job past the service's
    bounds. The service's real models run it through the socket, their pass held (`Holding`)."""
    holding = Holding()
    _, _, native = live_kernel(service, tmp_path, served=holding)
    monkeypatch.setattr(service, "REQUEST_SECONDS", 5)
    path = socket_path
    with serving(service, native, path):
        try:
            first, lines = connected(path, SLOW)
            with first:
                assert reply(lines)["error"]["name"] == "TimeoutError"
                assert holding.entered.is_set()
                second, refused = connected(path, SLOW)
                with second:
                    assert reply(refused)["error"]["name"] == "ValueError"
                assert len(holding.passed) == 1
        finally:
            holding.release.set()
        # The engine answers in order: once a later request is answered, the first has been settled.
        native.sample(service.validate({**SLOW, "key": 6}), lambda _: None)
        assert lines.read() == ""
        third, lines = connected(path, DESCRIBE)
        with third:
            assert "result" in reply(lines)




def test_a_service_whose_socket_does_not_bind_closes_without_waiting_for_a_loop(service):
    """A socket path the kernel refuses (past AF_UNIX's 108 bytes) fails the service's construction, which
    closes it at once: no serving loop ran, so its close waits for none (it hung the whole file on a CI node
    whose `tmp_path` passed the bound)."""
    with tempfile.TemporaryDirectory(prefix="dew-", dir="/tmp") as directory:
        path = Path(directory) / ("x" * 120) / "model.sock"
        path.parent.mkdir()
        with pytest.raises(OSError):
            service.ModelService(path, None, uids=())

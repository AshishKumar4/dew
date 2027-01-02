"""Publish a policy to vLLM-compatible replicas, then draw and replay an action.
Exercise the same update order on host collectives and a GPU worker."""


import base64
import ctypes
import dataclasses
import itertools
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.inference.nccl import _DTYPES, NCCLPush
from dew.interop import Pretrained

FIXTURE = Path(__file__).parent / "fixtures/hf/qwen2-tiny"
FP8 = FIXTURE.with_name("minimax-m2-fp8-tiny")
"""An FP8 source, whose export requantizes its E4M3 weights."""
QUANTIZED = {"fp8": FP8, "nvfp4": FIXTURE.with_name("inkling2-tiny-nvfp4")}
"""The sources a trainer holds dense of a release stored quantized: FP8 weights of a tensor each, or a bank's
experts stacked in one, NVFP4's and MXFP8's."""


ORDER = itertools.count()
"""One clock for the engines' requests and the recorded collectives, so their order can be compared."""


class UniqueId(ctypes.Structure):
    """`ncclUniqueId` (nccl.h)."""

    _fields_: ClassVar = [("internal", ctypes.c_byte * 128)]


class _JSONEngine(BaseHTTPRequestHandler):
    def answer(self, status, body):
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class NCCLReplica(_JSONEngine):
    """A one-worker vLLM replica's weight-transfer endpoints over `server.worker`, logging each
    request's `ORDER` tick as it arrives and as it is answered, its path, query and body. A replica
    whose `server.refuses` names a path answers it 500 without acting on it."""

    def handle_one(self, body):
        path, _, query = self.path.partition("?")
        arrived = next(ORDER)
        if path in self.server.refuses:
            status, answer = 500, {}
        elif path == "/inference/v1/generate":
            token, = body["sampling_params"]["stop_token_ids"]
            status, answer = 200, {"choices": [{
                "token_ids": [body["token_ids"][-1], token], "finish_reason": "stop",
                "logprobs": {"content": [{"logprob": -0.125}, {"logprob": -0.75}]},
                "sampling_mask": [[8, 9], [2, 3]]}]}
        elif path == "/get_world_size":
            status, answer = 200, {"world_size": 1}
        else:
            if path == "/init_weight_transfer_engine":
                self.server.worker.join(body["init_info"])
            elif path == "/update_weights":
                self.server.worker.update(body["update_info"])
            status = 200
            answer = ({"status": "paused" if path == "/pause" else "resumed"} if path in ("/pause", "/resume")
                      else {"success": True})
        self.server.seen.append((arrived, next(ORDER), path, query, body))
        self.answer(status, answer)

    def do_GET(self):
        self.handle_one(None)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.handle_one(json.loads(raw) if raw else None)

    def log_message(self, *args):
        pass


def nccl_replicas(worker, ordinal, count, refuses=()):
    """`count` replicas, each with a worker of its own on device `ordinal`, `worker(ordinal)`."""
    started = []
    for _ in range(count):
        server = ThreadingHTTPServer(("127.0.0.1", 0), NCCLReplica)
        server.seen, server.refuses = [], refuses
        server.worker = worker(ordinal)
        server.url = f"http://127.0.0.1:{server.server_port}"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
    return started


def served(source: Pretrained, variables) -> dict[str, np.ndarray]:
    """What a push of `variables` in bfloat16 sends: their float32 release's tensors, each rounded once, but a
    weight `source` stores quantized as the release encodes it."""
    return {name: np.asarray(tensor) if name in source.quantized_specs else np.asarray(tensor).astype(
        jnp.bfloat16) for name, tensor in source.export(variables).items()}


def trained(held: str) -> tuple[Pretrained, dict]:
    """The fixture and variables a trainer holds of it: its layers apart, stacked for their scan or banked by
    run, or low-rank factors trained beside its base (`adapted`); or a quantized release's, trained
    (`QUANTIZED`)."""
    from dew.inference.banks import bank_sites, banked
    from dew.lora import LoRA
    from dew.nn.backbones.decoder_stages import decoding
    from dew.nn.backbones.layer_names import scanned_store
    from dew.nn.kernels import generation

    source = Pretrained.load(QUANTIZED.get(held, FIXTURE), dtype="float32", param_dtype="float32")
    if held == "adapted" or held in QUANTIZED:
        rng = np.random.default_rng(0)
        if held == "adapted":
            source = source.adapt(LoRA(rank=2, modules=("q_proj", "v_proj")), key=0)
        moved = "lora_" if held == "adapted" else "kernel"

        def trains(path, leaf) -> bool:
            # Of the stacked banks' source, the banks alone: it stores no value of some other leaves.
            return leaf.ndim > 2 if held == "nvfp4" else moved in jax.tree_util.keystr(path)

        return source, jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf + jnp.asarray(rng.normal(scale=0.02, size=leaf.shape), leaf.dtype)
            if trains(path, leaf) else leaf, source.variables)
    if held == "apart":
        return source, source.variables
    with generation.chosen(layer_scan="scanned"), decoding(source.model):
        stacked = scanned_store(source.model, source.variables)
        banks = banked(source.variables["params"], bank_sites(source.model, source.variables),
                       lambda rows, path: jnp.stack(rows))
    assert "layers_1_2" in stacked["params"]["stages"] and "layers_1_2" in banks
    return source, stacked if held == "stacked" else {**source.variables, "params": banks}


@pytest.mark.parametrize("held", ["apart", "stacked", "banked", "adapted", *QUANTIZED])
def test_a_push_rounds_each_tensor_once_and_copies_no_model_to_its_devices(held):
    """A push in the dtype served sends its release's tensors, each rounded once from the float32 the trainer
    holds, however it holds them (`trained`), and leaves none of them in that dtype on the trainer's devices
    before a tensor is read. It cast every weight there first: half a float32 model more for the length of
    each push, and an adapted model's base and factors each rounded before their merge, itself rounded. A
    weight its source stores quantized is encoded from the float32 too, not from its bfloat16, one of a
    stacked bank's experts as one of its own, by the one plan of the release's tensors (row 20334: a second
    read them uncast)."""
    from dew.inference.rollouts import _published
    from dew.interop.decoder_parts import bound_tensors

    source, variables = trained(held)
    released, plans = served(source, variables), []
    written = source.export_adapter or (
        lambda _, values, __: bound_tensors(source.weight_layouts, values, source.retained_tensors))

    def planned(model, values, config):
        plans.append(config)
        return written(model, values, config)

    before = jax.live_arrays()
    pushed = _published(dataclasses.replace(source, export_adapter=planned), variables,
                        jnp.dtype("bfloat16")).export()
    others = set(map(id, before))
    made = [each for each in jax.live_arrays() if id(each) not in others]
    assert not [each.shape for each in made if each.dtype == jnp.bfloat16]
    assert set(pushed) == set(released) and len(plans) == 1
    assert bool(source.quantized_specs) == (held in QUANTIZED)
    for name, want in released.items():
        sent = np.asarray(pushed[name])
        assert sent.dtype == want.dtype, name
        np.testing.assert_array_equal(sent.view(np.uint8), want.view(np.uint8), err_msg=name)


def a_push_whose_replica_refusal_aborts_its_group(library, worker):
    """The sender opens its NCCL group while the replica's HTTP join runs. A replica that refuses
    the join never enters the rendezvous, so the push aborts the group and raises the refusal
    within seconds, where a blocking open waited on that peer for ever. The aborted group is not
    kept: a second push asks the replica to join a new one."""
    from dew.inference.rollouts import InfrastructureError

    [server] = nccl_replicas(worker, jax.devices()[0].local_hardware_id, 1,
                             refuses=("/init_weight_transfer_engine",))
    source = Pretrained.load(FIXTURE, dtype="float32")
    push = NCCLPush(source, (server.url,), library, timeout=30)
    raised = []

    def attempts():
        for _ in range(2):
            try:
                push(source.variables, 1)
            except RuntimeError as error:
                raised.append(error)

    pushing = threading.Thread(target=attempts, daemon=True)
    pushing.start()
    pushing.join(120)
    server.shutdown()
    assert not pushing.is_alive() and len(raised) == 2

    def causes(error):
        while error is not None:
            yield error
            error = error.__cause__

    assert all(any(isinstance(cause, InfrastructureError) for cause in causes(error)) for error in raised)
    assert [path for _, _, path, _, _ in server.seen] == [
        "/get_world_size", "/init_weight_transfer_engine"] * 2


class Worker:
    """A vLLM worker's side of the weight-transfer group on CUDA device `ordinal`, as vLLM's NCCL
    engine runs it (checked against v0.30.0): a blocking communicator at the rank its join names,
    which matches the sender's one-float32 all-reduce as it opens and receives each listed tensor
    by broadcast from rank 0 into device memory of its own, kept by name."""

    def __init__(self, library, ordinal):
        from dew._devices import primary_context

        self.nccl = ctypes.CDLL(str(library))
        self.cuda, self.context, _ = primary_context(ordinal)
        collective = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_void_p, ctypes.c_void_p]
        self.nccl.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, UniqueId,
                                               ctypes.c_int]
        self.nccl.ncclAllReduce.argtypes = collective
        self.nccl.ncclBroadcast.argtypes = collective
        self.nccl.ncclCommAbort.argtypes = [ctypes.c_void_p]
        self.cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.comm = ctypes.c_void_p()
        self.received = {}

    @staticmethod
    def checked(status):
        if status != 0:
            raise RuntimeError(f"NCCL or CUDA error {status}")

    def receive(self, shape, dtype, collective):
        """A tensor of `shape` and `dtype` that `collective` writes into device memory, on the host."""
        dtype = np.dtype(jnp.dtype(dtype))
        size, pointer = math.prod(shape) * dtype.itemsize, ctypes.c_uint64()
        self.checked(self.cuda.cuCtxSetCurrent(self.context))
        self.checked(self.cuda.cuMemAlloc_v2(ctypes.byref(pointer), max(size, 1)))
        try:
            self.checked(collective(pointer.value, math.prod(shape), _DTYPES[dtype.name]))
            self.checked(self.cuda.cuStreamSynchronize(None))
            host = np.empty(shape, dtype)
            self.checked(self.cuda.cuMemcpyDtoH_v2(host.ctypes.data, pointer.value, size))
        finally:
            self.checked(self.cuda.cuMemFree_v2(pointer.value))
        return host

    def join(self, init):
        uid = UniqueId.from_buffer_copy(base64.b64decode(init["nccl_unique_id_b64"]))
        self.checked(self.cuda.cuCtxSetCurrent(self.context))
        self.checked(self.nccl.ncclCommInitRank(ctypes.byref(self.comm), init["world_size"], uid,
                                                init["rank_offset"]))
        self.receive((1,), "float32", lambda pointer, count, dtype: self.nccl.ncclAllReduce(
            pointer, pointer, count, dtype, 0, self.comm, None))

    def update(self, info):
        for name, dtype, shape in zip(info["names"], info["dtype_names"], info["shapes"], strict=True):
            self.received[name] = self.receive(tuple(shape), dtype, lambda pointer, count, code:
                                               self.nccl.ncclBroadcast(pointer, pointer, count, code, 0,
                                                                       self.comm, None))

    def close(self):
        if self.comm.value is not None:
            self.checked(self.nccl.ncclCommAbort(self.comm))


def nccl_library():
    """The NCCL library JAX's CUDA wheels ship, which the push and a worker both load."""
    import importlib.util

    locations = importlib.util.find_spec("nvidia.nccl").submodule_search_locations
    return Path(next(iter(locations))) / "lib" / "libnccl.so.2"


def a_push_whose_replica_refuses_its_join_aborts_its_group_rather_than_waiting():
    """`a_push_whose_replica_refusal_aborts_its_group` over a real NCCL group on the trainer's GPU."""
    a_push_whose_replica_refusal_aborts_its_group(str(nccl_library()),
                                                   lambda ordinal: Worker(nccl_library(), ordinal))


@pytest.fixture
def token_route():
    """vLLM's token route, each draw waiting until `answers` has it answered, or held until its client hangs
    up (`"hold"`): its `url`, what `arrived`, what each client held `left` it, and the version it `serves`,
    which each draw is of as it arrives, its first id 10 past it."""
    import queue

    held = SimpleNamespace(arrived=queue.Queue(), answers=queue.Queue(), left=queue.Queue(), serves=1)

    class Engine(_JSONEngine):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/update_weight_version":
                held.serves = int(request["new_version"])
                self.answer(200, {"success": True})
                return
            if self.path == "/close_session":
                # A token-only service serves none of vLLM's RL routes.
                self.answer(404, {})
                return
            first = 10 + held.serves
            held.arrived.put(self.path)
            if held.answers.get(timeout=60) == "hold":
                # What its client sends next: nothing, once it has hung up.
                held.left.put(self.rfile.read(1))
                return
            self.answer(200, {"choices": [{
                "token_ids": [first, 2], "logprobs": {"content": [{"logprob": -0.5}, {"logprob": -0.25}]},
                "finish_reason": "stop", "stop_reason": 2, "sampling_mask": [[6, first], [2, 3]]}]})

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    held.url = f"http://127.0.0.1:{httpd.server_port}"
    yield held
    httpd.shutdown()
    httpd.server_close()


def token_server(route, pushes=None, kind=None):
    """A server of one request thread over `route`, whose weights `pushes`, by default at once."""
    from dew.inference.rollouts import VLLMGenerateServer
    from dew.sampling.text import Sampling

    def served(variables, version):
        route.serves = version

    return (kind or VLLMGenerateServer)(
        route.url, Sampling(temperature=1.0, top_k=20, eos_token_ids=(2,)), pushes or served, version=1,
        workers=1, timeout=60.0)


def test_a_token_route_is_refused_a_policy_that_records_a_head(token_route):
    """vLLM's token route returns no head of likeliest tokens, so a policy that records one is refused, where
    its draws came back without one."""
    import dataclasses

    from dew.inference.rollouts import VLLMGenerateServer
    from dew.sampling.text import Sampling

    def over(sampling):
        return VLLMGenerateServer(token_route.url, sampling, lambda variables, version: None, version=1)

    plain = Sampling(temperature=1.0, top_k=20, eos_token_ids=(2,))
    over(plain).close()
    with pytest.raises(ValueError):
        over(dataclasses.replace(plain, head=4))


def begun(run):
    """`run` on a thread of its own, and what it raised once it ended."""
    raised = []

    def running():
        try:
            run()
        except Exception as error:
            raised.append(error)

    thread = threading.Thread(target=running, daemon=True)
    thread.start()
    return thread, raised


def test_no_push_overtakes_a_draw_and_one_that_fails_sends_none(token_route):
    """A draw stamped with its version as a load begins, its request not sent yet, reaches the engine before
    the new weights do (row 19884). One that waits while they are pushed ends as it is cancelled, the push
    still running (row 19885), and another thread's load pushes nothing until that one has ended (row 19921).
    After a push that failed partway, draws fail as their infrastructure's, none sent, until a push succeeds
    (row 19886)."""
    import time
    from concurrent.futures import wait

    from dew.inference.rollouts import InfrastructureError, VLLMGenerateServer

    stamped, pushing, pushed = threading.Event(), threading.Event(), threading.Event()

    class Late(VLLMGenerateServer):
        """A server whose first draw is sent a second after it is stamped, or once a push has overtaken it."""

        def _draw(self, *given):
            if not stamped.is_set():
                stamped.set()
                pushing.wait(1)
            return super()._draw(*given)

    def pushes(variables, version):
        token_route.serves = version
        pushing.set()
        if version == 2:
            assert pushed.wait(30)
        if version == 4:
            raise RuntimeError("one of two replicas took it")

    server = token_server(token_route, pushes, Late)
    token_route.answers.put("answer")
    try:
        first = server.submit((1, 3), 4, key=1)
        assert stamped.wait(30)
        loading, raised = begun(lambda: server.load({}, 2))
        assert (first.result(timeout=30).version, first.result().tokens[0]) == (1, 11)

        assert pushing.wait(30)
        waiting = server.submit((1, 3), 4, key=2)
        time.sleep(0.5)  # Its thread takes it, and waits for the push.
        assert waiting.cancel() and not wait([waiting], timeout=10).not_done
        following, late = begun(lambda: server.load({}, 3))
        following.join(0.5)
        assert loading.is_alive() and following.is_alive() and token_route.serves == 2
        pushed.set()
        for each in (loading, following):
            each.join(30)
        assert not following.is_alive() and not raised + late and server.version == 3

        with pytest.raises(RuntimeError):
            server.load({}, 4)
        token_route.arrived.get(timeout=30)
        assert isinstance(server.submit((1, 3), 4, key=3).exception(timeout=30), InfrastructureError)
        assert token_route.arrived.empty()
        server.load({}, 5)
        token_route.answers.put("answer")
        last = server.submit((1, 3), 4, key=4).result(timeout=30)
        assert (last.version, last.tokens[0]) == (5, 15)
    finally:
        pushed.set()
        server.close()


@pytest.mark.distributed
def test_a_pool_whose_processes_load_two_versions_at_once_pushes_neither(tmp_path, fleet):
    """Two processes that load their remote rollout server at one version, as two threads of each may meet in
    opposite orders, at two: neither is pushed, every process is told (`PoolDiffers`), and the version served
    before goes on until they load one again. Process 0 pushed its own, and the other stamped draws with
    the version it had asked for."""
    from process_support import run_pool

    fleet[0].state["passes"] = 1
    pool = run_pool("crossed_loads", tmp_path, 2, script=Path(__file__).with_name("serving_worker.py"),
                    devices=1, timeout=150, replica=fleet[0].url)
    crossed = {"pushed": [1, 4], "raised": "PoolDiffers", "served": [1, 4]}
    assert pool == [{"launch": 0, "server": crossed, "publication": crossed}] * 2


class _Fleet(_JSONEngine):
    """vLLM's token route and its fleet control routes, each request recorded as its path, body and
    session (`calls`) and each draw answered as the engine's `state` says: the passes it runs, the version
    it serves, a draw drawn by two versions, at another count of passes, or with a lost log-probability,
    and once its `gate` opens where it holds one. A session's release is answered `slow` seconds late, and
    `calls` holds `released` as it is."""

    calls: ClassVar[list] = []
    state: ClassVar[dict] = {}

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = json.loads(raw) if raw else None
        self.calls.append((self.path, body, self.headers.get("X-Session-Id")))
        state = self.state
        if self.path == "/close_session":
            time.sleep(state.get("slow", 0.0))
            self.calls.append(("released", body, None))
        if state.get("generation_only") and self.path != "/inference/v1/generate":
            self.answer(404, {})
            return
        if self.path == "/update_weight_version":
            state["version"] = int(body["new_version"])
            answer = {"success": True}
        elif self.path == "/set_loop_passes":
            if not state.get("refuse"):
                state["passes"] = body["num_passes"]
            answer = {"success": not state.get("refuse")}
        elif self.path == "/close_session":
            answer = {"success": True}
        elif self.path == "/inference/v1/generate":
            if "gate" in state:
                state["gate"].wait(30)
            served = state["version"]
            versions = [served, served + 1] if state.get("mixed") else [served, served]
            answer = {"choices": [{
                "token_ids": [5, 2], "finish_reason": "stop", "stop_reason": 2,
                "logprobs": {"content": [{"token_id": 5, "logprob": -9999.0 if state.get("lost") else -0.5},
                                         {"token_id": 2, "logprob": -0.25}]},
                "sampling_mask": [[5, 6], [2, 3]], "loop_passes": state["passes"] + state.get("off", 0),
                "weight_versions": [{"start": 0, "end": 1, "version": str(versions[0])},
                                    {"start": 1, "end": 2, "version": str(versions[1])}]}]}
        else:
            answer = {"status": "ok"}
        self.answer(200, answer)

    def log_message(self, *args):
        pass


@pytest.fixture
def fleet():
    """Two engines, each with its own listener, state and request log."""
    listeners, replicas = [], []
    try:
        for _ in range(2):
            class Replica(_Fleet):
                calls: ClassVar[list] = []
                state: ClassVar[dict] = {"version": "default", "passes": 0}

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), Replica)
            listeners.append(httpd)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            replicas.append(SimpleNamespace(url=f"http://127.0.0.1:{httpd.server_port}",
                                            calls=Replica.calls, state=Replica.state))
        yield replicas
    finally:
        for listener in listeners:
            listener.shutdown()
            listener.server_close()


def test_a_vllm_fleet_draws_a_session_on_one_replica_at_its_cohorts_passes_and_sleeps_between_rollouts(fleet):
    """A `VLLMGenerateServer` over two replicas sends a session's draws (`submit`'s `session_id`) to one of
    them, named in `X-Session-Id`, and releases it on both (`close_session`); switches both to a cohort's
    count of passes before its first draw, each draw reporting it; puts both to sleep once a rollout is
    admitted (`after_rollout`) and wakes their weights before the next push and their cache after it. A draw
    an engine says two versions drew, at another count of passes than it was sent for, or with a lost
    log-probability (-9999) is refused. A draw at another count of passes waits for the sessions ended before
    it to be let go, as it does for their draws."""
    from dew.inference.rollouts import VLLMGenerateServer
    from dew.sampling.text import Sampling

    def pushed(_variables, version):
        for engine in fleet:
            engine.state["version"] = version

    sampling = Sampling(temperature=1.0, top_k=20, eos_token_ids=(2,))
    server = VLLMGenerateServer(tuple(engine.url for engine in fleet), sampling, pushed,
                                version=1, workers=2, timeout=30.0, require_version=True, loop_passes=True,
                                colocated_sleep=True)
    try:
        drawn = [server.submit((1, 3, 4), 8, key=key, loop_passes=2, session_id="session-7"
                               ).result(timeout=30) for key in (1, 2)]
        assert [(draw.version, draw.loop_passes, draw.tokens) for draw in drawn] == [(1, 2, (5, 2))] * 2
        for engine in fleet:
            engine.state["slow"] = 0.2
        server.close_session("session-7")
        fleet[1].state["refuse"] = True
        with pytest.raises(RuntimeError):
            server.submit((1, 3), 8, key=1, loop_passes=3).result(timeout=30)
        server.load({}, 1)
        with pytest.raises(ValueError):
            server.submit((1, 3), 8, key=1)
        fleet[1].state["refuse"] = False
        server.after_rollout()
        server.load({}, 2)
        assert server.version == 2
        # An uncounted draw of the full policy must leave the previous
        # two-pass cohort before its first turn.
        server.cohort(4, server.drain)
        assert server.submit((1, 3, 4), 8, key=3).result(timeout=30).loop_passes == 4
        for wrong in ({"mixed": True}, {"off": 1}, {"lost": True}):
            for engine in fleet:
                engine.state.update(wrong)
            with pytest.raises(ValueError):
                server.submit((1, 3, 4), 8, key=3).result(timeout=30)
            for engine in fleet:
                for name in wrong:
                    del engine.state[name]
    finally:
        server.close()
    draws = [sum(session == "session-7" and path == "/inference/v1/generate"
                 for path, _, session in engine.calls) for engine in fleet]
    assert sorted(draws) == [0, 2]
    for engine in fleet:
        paths = [path for path, _, _ in engine.calls]
        assert engine.state["passes"] == 4
        assert paths.count("/close_session") == paths.count("/sleep?level=1&mode=wait") == 1
        # No engine turns to the next draw's passes before it has let the session go.
        assert [path for path in paths if path in ("/set_loop_passes", "released")][:3] == [
            "/set_loop_passes", "released", "/set_loop_passes"]
        assert (paths.index("/sleep?level=1&mode=wait") < paths.index("/wake_up?tags=weights")
                < paths.index("/wake_up?tags=kv_cache"))

"""Publish a policy to vLLM-compatible replicas, then draw and replay an action.
Exercise the same update order on host collectives and a GPU worker."""


import base64
import contextlib
import ctypes
import dataclasses
import itertools
import json
import math
import threading
import time
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import CodeType, SimpleNamespace
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew._waits import SignalWake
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


def doubled(source):
    return jax.tree.map(
        lambda leaf: leaf * 2 if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, source.variables
    )


class UniqueId(ctypes.Structure):
    """`ncclUniqueId` (nccl.h)."""

    _fields_: ClassVar = [("internal", ctypes.c_byte * 128)]


class Fabric:
    """NCCL's rendezvous and collectives over host memory, for the push and the workers on CPU
    devices: a group opens once its every rank has joined it under its unique id, and its k-th
    collective runs once every rank has issued its k-th, a broadcast copying rank 0's buffer into
    the others' and an all-reduce summing float32 buffers into each. An aborted group fails every
    call its ranks wait on. Device buffers on the CPU are host memory, so a collective reads and
    writes them where `unsafe_buffer_pointer` places them."""

    def __init__(self):
        self.lock = threading.Condition()
        self.groups = {}

    def join(self, uid, rank, world):
        with self.lock:
            group = self.groups.setdefault(bytes(uid.internal), {"world": world, "ranks": set(),
                                                                 "issued": {}, "done": 0, "aborted": False})
            assert group["world"] == world and rank not in group["ranks"]
            group["ranks"].add(rank)
            self.lock.notify_all()
            return group

    def opened(self, group):
        return group["aborted"] or len(group["ranks"]) == group["world"]

    def issue(self, group, rank, kind, pointer, count, dtype):
        """Rank `rank`'s next collective of `group`; it runs once every rank has issued it."""
        with self.lock:
            if group["aborted"]:
                raise RuntimeError("the group was aborted")
            index = group["issued"].setdefault(rank, [])
            index.append((kind, pointer, count, dtype))
            ready = len(index) - 1
            if all(len(group["issued"].get(peer, ())) > ready for peer in range(group["world"])):
                calls = [group["issued"][peer][ready] for peer in range(group["world"])]
                assert len({(kind, count, dtype) for kind, _, count, dtype in calls}) == 1, calls
                size = count * np.dtype(jnp.dtype(dtype)).itemsize
                if kind == "broadcast":
                    for _, target, _, _ in calls[1:]:
                        ctypes.memmove(target, calls[0][1], size)
                else:
                    total = sum(np.ctypeslib.as_array(ctypes.cast(pointer, ctypes.POINTER(ctypes.c_float)),
                                                      (count,)).copy() for _, pointer, _, _ in calls)
                    for _, pointer, _, _ in calls:
                        ctypes.memmove(pointer, total.ctypes.data, size)
                group["done"] = ready + 1
                self.lock.notify_all()
            return ready + 1

    def finished(self, group, issued):
        return group["aborted"] or group["done"] >= issued

    def wait(self, group, test, timeout=60):
        with self.lock:
            if not self.lock.wait_for(lambda: test(group), timeout):
                raise TimeoutError("the emulated group's peers never came")
            if group["aborted"]:
                raise RuntimeError("the group was aborted")

    def abort(self, group):
        with self.lock:
            group["aborted"] = True
            self.lock.notify_all()


class EmulatedLibrary:
    """A push's collectives (`dew.inference.nccl.Collectives`) over a `Fabric`: the push's nonblocking
    communicators, whose waits watch the replicas' HTTP calls as NCCL's polls do, a failed call raising."""

    def __init__(self, fabric):
        self.fabric, self.comms = fabric, {}

    def unique_id(self):
        uid = UniqueId()
        ctypes.memmove(uid.internal, np.random.default_rng().bytes(128), 128)
        return uid

    def open(self, uid, rank, world):
        comm = ctypes.c_void_p(len(self.comms) + 1)
        self.comms[comm.value] = {"group": self.fabric.join(uid, rank, world), "rank": rank, "issued": 0}
        return comm

    def all_reduce(self, comm, pointer, count, dtype):
        self._issue(comm, "all_reduce", pointer, count, dtype)

    def broadcast(self, comm, pointer, count, dtype):
        self._issue(comm, "broadcast", pointer, count, dtype)

    def _issue(self, comm, kind, pointer, count, dtype):
        held = self.comms[comm.value]
        held["issued"] = self.fabric.issue(held["group"], held["rank"], kind, pointer, count, dtype)

    def ready(self, comms, peers):
        """A call is issued as it is made, so no communicator is ever still issuing one."""

    def settled(self, comms, peers):
        from concurrent.futures import FIRST_EXCEPTION, wait

        while True:
            held = [self.comms[comm.value] for comm in comms]
            if any(each["group"]["aborted"] for each in held):
                raise RuntimeError("the group was aborted")
            if all(self.fabric.opened(each["group"]) and self.fabric.finished(each["group"], each["issued"])
                   for each in held):
                return
            answered, _ = wait(peers, timeout=0.001, return_when=FIRST_EXCEPTION)
            failure = next((peer.exception() for peer in answered if peer.exception() is not None), None)
            if failure is not None:
                raise RuntimeError("a replica's HTTP call failed while its NCCL group waited") from failure

    def abort(self, comm):
        self.fabric.abort(self.comms.pop(comm.value)["group"])


class EmulatedWorker:
    """`Worker` over a `Fabric`: a blocking communicator at its join's rank that matches the sender's
    warm-up all-reduce and receives each listed tensor into a buffer of its own."""

    def __init__(self, fabric):
        self.fabric, self.group, self.issued, self.received = fabric, None, 0, {}

    def receive(self, shape, dtype, kind):
        host = np.zeros(shape, np.dtype(jnp.dtype(dtype)))
        issued = self.fabric.issue(self.group, self.rank, kind, host.ctypes.data, host.size, str(host.dtype))
        self.fabric.wait(self.group, lambda group: self.fabric.finished(group, issued))
        return host

    def join(self, init):
        uid = UniqueId.from_buffer_copy(base64.b64decode(init["nccl_unique_id_b64"]))
        self.rank = init["rank_offset"]
        self.group = self.fabric.join(uid, self.rank, init["world_size"])
        self.fabric.wait(self.group, self.fabric.opened)
        self.receive((1,), "float32", "all_reduce")

    def update(self, info):
        for name, dtype, shape in zip(info["names"], info["dtype_names"], info["shapes"], strict=True):
            self.received[name] = self.receive(tuple(shape), dtype, "broadcast")

    def close(self):
        if self.group is not None:
            self.fabric.abort(self.group)


def emulated():
    """A push's collectives and the maker of a replica's worker, both over one `Fabric` emulating NCCL on
    the host's devices: the maker of the push's library (`NCCLPush.library`) and of each worker."""
    fabric = Fabric()
    return (lambda ordinal: EmulatedLibrary(fabric)), (lambda ordinal: EmulatedWorker(fabric))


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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("fixture", [FIXTURE, FP8], ids=["bfloat16", "fp8"])
def test_an_emulated_push_delivers_every_tensor_to_each_replica_on_another_device(fixture):
    """`a_push_delivers_every_tensor_to_each_replica_on_another_device` on the host's devices over NCCL's
    rendezvous and collectives emulated in host memory (`Fabric`), the protocol, ordering and delivery
    every CPU run holds, beside the GPU flow's NCCL."""
    a_push_delivers_every_tensor_to_each_replica_on_another_device(fixture, *emulated())


def a_push_delivers_every_tensor_to_each_replica_on_another_device(fixture, library, worker):
    """Publish the trainer's export, including packed weights. Every worker must receive each
    tensor before the first replica resumes. A draw then reports the version it sampled."""
    from dew.inference.rollouts import VLLMGenerateServer
    from dew.sampling import Sampling

    engines = nccl_replicas(worker, jax.devices()[1].local_hardware_id, 2)
    source = Pretrained.load(fixture, dtype="float32")
    changed = doubled(source)
    push = NCCLPush(source, tuple(server.url for server in engines), library, chunk=2048, timeout=120)
    policy = Sampling(temperature=1, top_k=2, eos_token_ids=3)
    sampler = VLLMGenerateServer(engines[0].url, policy, push)
    try:
        sampler.load(changed, 3)
        draw = sampler.submit([7, 8], 4, key=0).result()
        assert draw.version == 3 and draw.tokens == (8, 3) and draw.response(policy) == (8,)
        assert draw.behavior_log_probs == (-0.125, -0.75) and draw.support == ((8, 9), (2, 3))
    finally:
        sampler.close()
        push.close()
        for server in engines:
            server.shutdown()
            server.worker.close()
    exported = served(source, changed)
    assert len(exported) > 1 and max(tensor.nbytes for tensor in exported.values()) > 2048
    listings = []
    for index, server in enumerate(engines):
        assert [path for _, _, path, _, _ in server.seen] == [
            "/get_world_size", "/init_weight_transfer_engine", "/pause", "/start_weight_update",
            "/update_weights", "/finish_weight_update", "/reset_prefix_cache", "/resume",
            *(["/inference/v1/generate"] if index == 0 else [])]
        world, joined, paused, _, update, finished, *_ = server.seen
        assert world[3] == "include_dp=true" and paused[3] == "mode=wait"
        assert joined[4]["init_info"]["rank_offset"] == 1 and joined[4]["init_info"]["world_size"] == 2
        assert finished[4] == {"weight_version": "3"}
        listings.append(update[4]["update_info"])
        assert sorted(server.worker.received) == sorted(exported)
        for name, tensor in exported.items():
            np.testing.assert_array_equal(server.worker.received[name], tensor)
    assert listings[1] == listings[0] and listings[0]["names"] == sorted(listings[0]["names"])
    started = max(server.seen[3][1] for server in engines)
    received = [(server.seen[4][0], server.seen[4][1]) for server in engines]
    assert all(started < arrived and answered < min(server.seen[5][0] for server in engines)
               for arrived, answered in received)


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


@pytest.mark.mesh(devices=3)
@pytest.mark.parametrize("coded", [False, True])
def test_a_push_publishes_the_model_rows_of_a_host_table(tmp_path, coded):
    """The trainer shards 256 rows as three shards of 86. Neither padding nor a code plane
    belongs to the engine's embedding, and the final rounded values agree on disk and on the wire."""
    import optax

    from dew.inference.rollouts import SafetensorsReload, _published
    from dew.interop.safetensors_io import read_weights
    from dew.objectives.lm import LMObjective
    from dew.quantization import coded_tables
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training.rollout import on_devices

    source = Pretrained.load(FIXTURE.with_name("qwen3-tiny"), dtype="float32", param_dtype="float32")
    tree = coded_tables(source.variables, sites=("embed_tokens",)) if coded else source.variables
    collection = "quantization" if coded else "params"
    table = f"{collection}/embed_tokens/embedding"
    layout = Layout(min_shard=1, tolerance=1.0, stage_local=False, host_parameters=(table,))
    trainer = Trainer(LMObjective(source.model, 7, variables=tree, ema_decay=None), optax.sgd(0.1), key=3,
                      mesh=MeshSpec(fsdp=3).build(jax.devices()[:3]), advanced=TrainerAdvanced(layout=layout))
    state = trainer.place()[0]
    placed = on_devices(state, state.key, trainer.device_mesh, reference=False)[0].variables
    live = placed[collection]["embed_tokens"]["embedding"]
    assert live.shape == (258, 64)
    name = "model.embed_tokens.weight"
    expected = np.asarray(source.export(tree)[name]).astype(jnp.bfloat16)
    exported = _published(source, state.variables, jnp.dtype("bfloat16")).export()
    SafetensorsReload(source, tmp_path / "live", (), "vllm").write(placed)
    for wrote in (exported, read_weights(tmp_path / "live")):
        sent = np.asarray(wrote[name])
        assert sent.dtype == expected.dtype
        np.testing.assert_array_equal(sent, expected)
    # A nonzero tail could be real vocabulary data. Never publish a silently cropped model.
    leaf = live.scales if coded else live
    bad = np.array(leaf, copy=True)
    bad[-1] = 1
    changed = jax.tree.map(lambda x: jax.device_put(bad, leaf.sharding) if x is leaf else x, placed)
    with pytest.raises(ValueError):
        _published(source, changed, jnp.dtype("bfloat16")).export()


@pytest.mark.mesh(devices=3)
def test_an_engine_reads_a_single_shard_of_a_padded_coded_table():
    """A four-part lookup spread over three devices exports exactly the part requested."""
    from dew.inference.rollouts import _published
    from dew.quantization import coded_tables
    from dew.training import MeshSpec

    source = Pretrained.load(FIXTURE.with_name("qwen4-exp-tiny"), dtype="float32")
    site = "layers_1/engram/shards/embed"
    tree = coded_tables(source.variables, sites=(site,))
    table = tree["quantization"]["layers_1"]["engram"]["shards"]["embed"]
    held = table["embedding"]
    mesh = MeshSpec(fsdp=3).build(jax.devices()[:3])
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp"), memory_kind="pinned_host")
    table["embedding"] = jax.tree.map(
        lambda leaf: jax.device_put(np.pad(np.asarray(leaf), ((0, 2), (0, 0), (0, 0))), sharding), held)
    sent = _published(source, tree, jnp.dtype("bfloat16")).export()
    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    for part in (0, len(held.codes) - 1):
        shard = np.asarray(sent[f"{prefix}{part}.weight"])
        np.testing.assert_array_equal(shard, np.asarray(held.decoded()[part], jnp.bfloat16))


def test_a_push_reads_its_export_a_chunk_ahead_of_what_it_sends():
    """A push's publication is a table read as it is sent (row 4370): its listing and its chunks come
    from the tensors' specs before any tensor is read, the first chunk read before the broadcast and
    released once it has sent, as each chunk is (none of an earlier one alive as the next settles), and
    the broadcast reads each next chunk on its reader thread while the one before it sends (a read
    overlapping a send, row 4439: the second chunk's read waits for the first chunk's send to begin, and
    that send for the read to begin, which a push reading the chunk before or after the send leaves to
    run out),
    never a chunk further ahead, so no more than two chunks are resident, and every tensor goes out once,
    in the listing's order. The publication casts on its devices and gathers nothing whole
    (`_published`)."""
    from collections.abc import Mapping

    from jax.sharding import make_single_device_sharding

    from dew._coordination import byte_groups
    from dew.inference.nccl import _read_along
    from dew.inference.rollouts import _published
    from dew.interop.safetensors_io import tensor_specs

    source = Pretrained.load(FIXTURE, dtype="float32")
    published = _published(source, source.variables, jnp.dtype("bfloat16"))
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(published.variables))
    exported = published.export()
    names = sorted(exported)
    events: list[tuple[str, int]] = []
    sizes = {name: int(np.prod(spec.shape)) * np.dtype(spec.dtype).itemsize
             for name, spec in tensor_specs(exported).items()}
    chunk = max(sizes.values())
    # The push's own chunking, from the specs alone.
    chunks = [[names[at] for at in group] for group in byte_groups(names, chunk, nbytes=sizes.__getitem__)]
    index = {name: number for number, members in enumerate(chunks) for name in members}

    read_began, send_began = threading.Event(), threading.Event()
    overlapped = []

    class Reading(Mapping):
        def __getitem__(self, name):
            if index[name] == 1 and not read_began.is_set():
                read_began.set()
                overlapped.append(send_began.wait(timeout=30))
            events.append(("read", index[name]))
            return exported[name]

        def __iter__(self):
            return iter(exported)

        def __len__(self):
            return len(exported)

    class Recording:
        def broadcast(self, comm, pointer, size, dtype):
            sending = len([event for event in events if event[0] == "send"])
            if sending == 0:
                send_began.set()
                overlapped.append(read_began.wait(timeout=30))
            events.append(("send", sending))
            # The array at the pointer sent, none that was there before the push.
            sent_from[index[order[sending]]].extend(
                weakref.ref(array) for array in jax.live_arrays()
                if all(array is not each for each in standing) and array.unsafe_buffer_pointer() == pointer)

        def ready(self, groups, receives):
            pass

        def settled(self, groups, receives):
            earlier = sent_from[:len([event for event in events if event[0] == "settled"])]
            events.append(("settled", 0))
            released.extend(bool(chunk) and all(array() is None for array in chunk) for chunk in earlier)

    push = NCCLPush(source, ("http://replica",), lambda ordinal: Recording(), chunk=chunk)
    push._groups["http://replica"] = 0
    target = make_single_device_sharding(jax.devices()[0])
    standing, order = jax.live_arrays(), [name for members in chunks for name in members]
    sent_from, released = [[] for _ in chunks], []
    first = [jax.device_put([Reading()[name] for name in chunks[0]], target)]
    push._broadcast(Recording(), target, Reading(), chunks, first, [])
    assert released and all(released) and first == [], released
    sent = [event for event in events if event[0] == "send"]
    assert len(sent) == len(names) and len(chunks) > 2
    assert overlapped == [True, True]
    settles = [position for position, event in enumerate(events) if event[0] == "settled"]
    for number in range(len(chunks) - 2):
        # Chunk number + 2 is read only once chunk number has settled.
        first = next(position for position, event in enumerate(events) if event == ("read", number + 2))
        assert first > settles[number], (number, events)
    events.clear()
    _read_along(Reading(), chunks)
    assert [event[1] for event in events] == [index[name] for members in chunks for name in members]


@pytest.mark.parametrize("asked", ["a replica twice", "no library"])
def test_a_push_naming_a_replica_twice_or_no_library_is_refused_as_it_is_made(tmp_path, asked):
    """A push that names one replica twice, whose second /update_weights would wait for a broadcast
    that never comes, or a library path that holds no file, is refused as the push is made, before
    any group opens or any replica is asked."""
    library = tmp_path / "libnccl.so.2"
    library.write_bytes(b"")
    engines = ("http://127.0.0.1:9",) * (2 if asked == "a replica twice" else 1)
    with pytest.raises(ValueError):
        NCCLPush(None, engines, str(library if asked == "a replica twice" else tmp_path / "absent.so.2"))


def test_an_interrupt_at_each_point_of_an_emulated_push_waits_on_no_replica_its_groups_would_end():
    """An interrupt landing at each point of a push as it opens its groups and as it delivers, one past the
    first of two replicas' receives among them, ends the push at once or lets it finish, its groups aborted
    before the replicas' calls are waited for (the review of row 20864's head: one between the two was waited
    out to the calls' timeout, the groups kept for the next push). The next push opens them again, and the
    last, uninterrupted, delivers every tensor to both."""
    from process_support import an_interrupt_at

    library, worker = emulated()
    engines = nccl_replicas(worker, jax.devices()[0].local_hardware_id, 2)
    source = Pretrained.load(FIXTURE, dtype="float32")
    push = NCCLPush(source, tuple(server.url for server in engines), library, timeout=60)
    landing, landed = 0, True
    try:
        while landed:
            for server in engines:
                server.worker.received.clear()
            began = time.monotonic()
            with an_interrupt_at(landing, NCCLPush._opened, NCCLPush._deliver, once=True) as events, (
                    contextlib.suppress(KeyboardInterrupt)):
                push(source.variables, landing)
            landed = events[0] > landing
            assert time.monotonic() - began < 30, landing
            landing += 1
        names = sorted(served(source, source.variables))
        assert landing > 2 and all(sorted(server.worker.received) == names for server in engines)
    finally:
        push.close()
        for server in engines:
            server.shutdown()
            server.worker.close()


def test_an_emulated_push_whose_replica_refuses_its_join_aborts_its_group():
    """`a_push_whose_replica_refusal_aborts_its_group` over NCCL emulated in host memory (`Fabric`)."""
    a_push_whose_replica_refusal_aborts_its_group(*emulated())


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


def test_a_cancelled_draw_hangs_up_on_its_engine_and_a_queued_one_reports_the_weights_it_meets(token_route):
    """A draw cancelled in flight, by its caller or with the episode it serves (`EnvironmentSource.cancel`),
    hangs up on the engine and leaves the thread to the next, its episode cancelled, no failure of its engine.
    Of two rollouts of a prompt, new weights loaded while the first draws, the first finishes before they are
    pushed, and the second, queued behind it, is sent once they serve and reports their version, and its
    prompt source takes it."""
    import contextlib
    from concurrent.futures import wait

    from dew.data.prompts import PromptRecord
    from dew.objectives.rl import EnvironmentSource, Task
    from dew.objectives.rl.episodes import Observation
    from dew.objectives.rl.sessions import Status
    from dew.objectives.rl.sources import PromptSource

    arrived, answers, left = token_route.arrived, token_route.answers, token_route.left

    class Asking:
        def reset(self):
            return Observation((1, 3))

    server = token_server(token_route)
    episodes = EnvironmentSource(server, lambda task, identity: contextlib.nullcontext(Asking()),
                                 lambda task, episode: 0.0, max_prompt_tokens=8, max_new_tokens=4,
                                 max_turns=1)
    prompts = PromptSource(server, lambda text, record: 0.0, decode=str, max_new_tokens=4)
    try:
        answers.put("hold")
        draw = server.submit((1, 3), 4, key=1)
        arrived.get(timeout=30)
        assert draw.cancel() and left.get(timeout=30) == b""
        assert not wait([draw], timeout=30).not_done

        answers.put("hold")
        (episode,) = episodes.submit(Task("episode"), 1, version=1, key=jax.random.key(0))
        arrived.get(timeout=30)
        assert episodes.oldest_version(episode) == 1
        episodes.cancel([episode])
        assert left.get(timeout=30) == b"" and episode.result(timeout=30).status is Status.CANCELLED

        rollouts = prompts.submit(Task("prompt", {"prompt": (1, 3), "record": PromptRecord()}), 2, version=1,
                                  key=jax.random.key(1))
        arrived.get(timeout=30)
        assert [prompts.oldest_version(rollout) for rollout in rollouts] == [1, None]
        loading, raised = begun(lambda: server.load({}, 2))
        loading.join(0.5)
        assert loading.is_alive() and token_route.serves == 1
        answers.put("answer")
        answers.put("answer")
        sessions = [rollout.result(timeout=30) for rollout in rollouts]
        loading.join(30)
        assert not raised
    finally:
        episodes.close()
        prompts.close()
        server.close()
    assert [session.status for session in sessions] == [Status.COMPLETED] * 2
    assert [(call.version, call.tokens[0]) for session in sessions for call in session.calls] == [
        (1, 11), (2, 12)]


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


def test_a_server_that_closes_as_another_thread_submits_cancels_every_draw_it_took(token_route):
    """A server closed with a draw in flight and three queued, another thread submitting one more just as the
    first of those is cancelled: it hangs up on the one in flight, both threads end, the late draw is refused,
    and every draw it took is cancelled, its waiters told."""
    import time
    from concurrent.futures import wait

    server, cancelling = token_server(token_route), threading.Event()

    def cancelled(_):
        # Within the pool's shutdown, which the late draw meets.
        cancelling.set()
        time.sleep(0.5)

    def late():
        assert cancelling.wait(30)
        with pytest.raises(RuntimeError):
            server.submit((1, 3), 4, key=1)

    token_route.answers.put("hold")
    taken = [server.submit((1, 3), 4, key=key) for key in range(4)]
    token_route.arrived.get(timeout=30)
    taken[1].add_done_callback(cancelled)
    runs = [begun(run) for run in (late, server.close)]
    for thread, _ in runs:
        thread.join(30)
    assert not any(thread.is_alive() or raised for thread, raised in runs), runs
    assert token_route.left.get(timeout=30) == b""
    assert not wait(taken, timeout=30).not_done and all(draw.cancelled() for draw in taken)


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
    and once its `gate` opens where it holds one."""

    calls: ClassVar[list] = []
    state: ClassVar[dict] = {}

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = json.loads(raw) if raw else None
        self.calls.append((self.path, body, self.headers.get("X-Session-Id")))
        state = self.state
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


def test_a_generation_only_replica_names_the_launch_weights_only_until_the_first_push(fleet):
    """A token service without RL control routes starts at vLLM's default
    stamp. A load at that same trainer version still ends the launch.
    """
    from dew.inference.rollouts import VLLMGenerateServer
    from dew.sampling import Sampling

    engine = fleet[0]
    engine.state["passes"] = 1
    engine.state["generation_only"] = True
    server = VLLMGenerateServer(engine.url, Sampling(top_k=2, eos_token_ids=(2,)),
                                lambda variables, version: None, version=7)
    try:
        server.launched()
        assert server.submit((1, 3), 2, key=1).result(timeout=30).version == 7
        server.load({}, 7)
        for stale in ("default", 8):
            engine.state["version"] = stale
            with pytest.raises(ValueError):
                server.submit((1, 3), 2, key=2).result(timeout=30)
        engine.state["version"] = 7
        assert server.submit((1, 3), 2, key=3).result(timeout=30).version == 7
    finally:
        server.close()


def test_a_vllm_fleet_draws_a_session_on_one_replica_at_its_cohorts_passes_and_sleeps_between_rollouts(fleet):
    """A `VLLMGenerateServer` over two replicas sends a session's draws (`session_scope`) to one of them,
    named in `X-Session-Id`, and releases it on both (`close_session`); switches both to a cohort's count of
    passes before its first draw, each draw reporting it; puts both to sleep once a rollout is admitted
    (`after_rollout`) and wakes their weights before the next push and their cache after it. A draw an
    engine says two versions drew, at another count of passes than it was sent for, or with a lost
    log-probability (-9999) is refused."""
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
        with server.session_scope("session-7"):
            drawn = [server.submit((1, 3, 4), 8, key=key, loop_passes=2).result(timeout=30) for key in (1, 2)]
        assert [(draw.version, draw.loop_passes, draw.tokens) for draw in drawn] == [(1, 2, (5, 2))] * 2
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
        assert (paths.index("/sleep?level=1&mode=wait") < paths.index("/wake_up?tags=weights")
                < paths.index("/wake_up?tags=kv_cache"))


def swept(*functions) -> list:
    """`functions` and the functions written inside them, as `an_interrupt_at` takes what it lands in."""
    return [*functions, *(SimpleNamespace(__code__=held) for function in functions
                          for held in function.__code__.co_consts if isinstance(held, CodeType))]


@pytest.mark.parametrize("operation", ["load", "cohort", "sleep"])
def test_an_interrupt_at_each_point_of_a_wait_for_an_engines_draws_leaves_its_locks_whole(fleet, operation):
    """An interrupt landing on the main thread at each point of a call that waits for the draws the engines
    have, a load's push, a cohort's switch or their sleep, ends the call or lets it finish and leaves the
    server's locks whole: the draw it waited for ends, and another thread's load and draw go on (row 20864's
    review: from Python 3.14 one landing past a lock's taking, before its block armed its release, left
    it taken, and the request workers waited on it for ever; on any Python, one landing as `Condition.wait`
    gave its lock back left the caller's block to give back a lock it did not hold)."""
    from process_support import an_interrupt_at

    from dew.inference.rollouts import VLLMGenerateServer, _RequestServer
    from dew.sampling.text import Sampling

    def pushed(_variables, version):
        for engine in fleet:
            engine.state["version"] = version

    calls = {"load": lambda server: server.load({}, 2), "cohort": lambda server: server.cohort(4, list),
             "sleep": lambda server: server.after_rollout()}
    frames = swept(_RequestServer.load, _RequestServer._load, _RequestServer.drain, VLLMGenerateServer.cohort,
                   VLLMGenerateServer._asleep, threading.Condition.wait, SignalWake.wait)
    landing, landed = 0, True
    while landed:
        gate = threading.Event()
        for engine in fleet:
            engine.state.update(version=1, passes=1, gate=gate)
            engine.calls.clear()
        server = VLLMGenerateServer(tuple(engine.url for engine in fleet),
                                    Sampling(temperature=1.0, top_k=20, eos_token_ids=(2,)), pushed,
                                    version=1, workers=1, timeout=30.0, require_version=True,
                                    loop_passes=True, colocated_sleep=True)
        try:
            draw = server.submit((1, 3), 4, key=1)
            while not any(engine.calls for engine in fleet):
                threading.Event().wait(0.005)
            threading.Timer(0.05, gate.set).start()
            with an_interrupt_at(landing, *frames) as events, contextlib.suppress(KeyboardInterrupt):
                calls[operation](server)
            landed = events[0] > landing
            assert draw.result(timeout=30).version == 1, landing
            loading, raised = begun(lambda server=server: server.load({}, 3))
            loading.join(30)
            assert not loading.is_alive() and not raised, (landing, raised)
            assert server.submit((1, 3), 4, key=2, loop_passes=4).result(timeout=30).version == 3, landing
        finally:
            gate.set()
            server.close()
        landing += 1
    assert landing > 2


def test_an_interrupt_at_each_point_of_a_draws_submission_or_its_servers_close_leaves_no_draw_unsettled():
    """An interrupt landing on the main thread at each point of a native server's submission, or of the
    callback that settles its draw as its request ends there, leaves no draw outstanding that nothing settles:
    every request the server took has what settles its draw. One landing at each point of the server's close
    leaves it open, its draws waiting and a new one taken, or closed with every draw settled, no request of
    theirs ended since (row 21033's review: one landing as a request was queued left its draw with no
    callback, and one past the close's mark, or as it had cleared its draws, left them pending for ever)."""
    from process_support import an_interrupt_at

    from dew.inference.rollouts import NativeRolloutServer
    from dew.inference.serving_rows import Ticket
    from dew.sampling.text import Sampling

    class Queue:
        """A server the run steps (`pooled`): the requests it took, each ended by the test."""

        pooled, model, sampling = True, None, Sampling(eos_token_ids=(2,))
        programs = SimpleNamespace(stopping=SimpleNamespace(ending=sampling.criteria()))

        def __init__(self):
            self.taken: list[Ticket] = []

        def submit(self, *_, **__) -> Ticket:
            self.taken.append(Ticket())
            return self.taken[-1]

    frames = swept(NativeRolloutServer.submit, NativeRolloutServer._claimed)
    landing, landed = 0, True
    while landed:
        queue = Queue()
        server = NativeRolloutServer(queue)
        drawn = [server.submit((1, 3), 4, key=key) for key in (1, 2)]
        with an_interrupt_at(landing, *frames) as events, contextlib.suppress(KeyboardInterrupt):
            drawn.append(server.submit((1, 3), 4, key=3))
            queue.taken[0].set_exception(InterruptedError("the request ended"))
        landed = events[0] > landing
        for ticket in queue.taken:
            if not ticket.done():
                ticket.set_exception(InterruptedError("the request ended"))
        assert all(draw.done() for draw in drawn) and not server._outstanding, landing
        landing += 1
    assert landing > 2
    landing, landed, ended = 0, True, set()
    while landed:
        server = NativeRolloutServer(Queue())
        drawn = [server.submit((1, 3), 4, key=key) for key in (1, 2)]
        with an_interrupt_at(landing, *swept(NativeRolloutServer.close)) as events, contextlib.suppress(
                KeyboardInterrupt):
            server.close()
        landed = events[0] > landing
        ended.add(tuple(draw.done() for draw in drawn))
        if not drawn[0].done():
            server.submit((1, 3), 4, key=3)
        landing += 1
    assert landing > 2 and ended <= {(True, True), (False, False)}, ended


def test_an_interrupt_at_each_point_of_a_rollouts_wait_on_its_draws_leaves_the_thread_that_ends_them_going():
    """An interrupt landing on the main thread at each point of a rollout's wait on the draws of a server of
    one process (`NativeRolloutServer.waited`) ends the wait or lets it finish, and the thread that settles
    the draw settles it: no lock of the draw's or of the wait's is left taken, which would hold that thread
    for ever."""
    from concurrent.futures import Future

    from process_support import an_interrupt_at

    from dew._waits import futures_waited
    from dew.inference.rollouts import NativeRolloutServer
    from dew.sampling.text import Sampling

    server = NativeRolloutServer.deferred(lambda *_: pytest.fail("no version is loaded"), Sampling(top_k=2))
    frames = swept(NativeRolloutServer.waited, futures_waited, threading.Condition.wait, SignalWake.wait)
    landing, landed = 0, True
    while landed:
        draw: Future = Future()
        settling = threading.Timer(0.02, draw.set_result, (None,))
        settling.start()
        with an_interrupt_at(landing, *frames) as events, contextlib.suppress(KeyboardInterrupt):
            server.waited(lambda draw=draw: [] if draw.done() else [draw])
        landed = events[0] > landing
        settling.join(30)
        assert not settling.is_alive() and draw.done(), landing
        landing += 1
    assert landing > 2


def test_a_scheduler_keeps_lookahead_within_the_engines_active_cohort(fleet):
    """A draw queued ahead must not switch the shared engines during the current call.
    A subsequent full-depth call restores all passes and can open its same-depth neighbor.
    """
    from model_support import TINY_DECODER
    from test_grpo import trainer_of
    from test_rl_methods import VOCAB, Served, varying

    from dew.batch import LOOP_PASSES
    from dew.data.dataset import DataPartition, Loader, replayed
    from dew.inference.rollouts import VLLMGenerateServer
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.objectives.rl import RolloutScheduler
    from dew.objectives.rl.grpo import GRPOObjective
    from dew.objectives.rl.scheduler import Asynchronous
    from dew.sampling import Sampling

    model = CausalTransformer(vocab_size=VOCAB, **TINY_DECODER, dtype="float32",
                              loop=Loop(3, step_norm=False))
    objective = GRPOObjective(model, 15, behavior_importance=2.)
    sampling = Sampling(temperature=1., top_k=20)
    server = VLLMGenerateServer(tuple(engine.url for engine in fleet), sampling,
                                lambda _variables, _version: None, version=0, loop_passes=True)
    source = Served({str(task): varying(task) for task in range(3)})
    acquisition = Asynchronous(source, server, objective, width=16, rows=2, ahead=1)
    completed = {}
    scheduler = RolloutScheduler(acquisition, groups=2, scorer=objective,
                                 on_group_complete=lambda task, _, depth: completed.update({task.id: depth}))
    state = trainer_of(objective).initial_state()
    loader = Loader(train=replayed(lambda _: ({"task_id": np.array([i])} for i in range(3))),
                    val=None, records=None, batch=1)
    try:
        first, second, third = scheduler.tasks(loader).train(DataPartition())
        scheduler.draws_passes(lambda step: 2 if step == 0 else 3)
        sampled = scheduler(state, first, jax.random.key(0), objective=objective)
        np.testing.assert_array_equal(sampled[LOOP_PASSES], np.full(2, 2))
        assert source.submitted == [("0", 2)]
        assert all(engine.state["passes"] == 2 for engine in fleet)
        scheduler.draws_passes(None)
        full = scheduler(state, second, jax.random.key(1), objective=objective)
        assert LOOP_PASSES not in full
        assert {task for task, _ in source.submitted} == {"0", "1", "2"}
        assert all(engine.state["passes"] == 3 for engine in fleet)

        def phase(actor):
            return trainer_of(actor, phase_passes=(2, 3)).phase_passes.objective_for(2)

        with pytest.raises(ValueError):
            scheduler(state, third, jax.random.key(2), objective=phase(GRPOObjective(model, 15)))
        variant = phase(objective)
        with pytest.raises(ValueError):
            scheduler(state, third, jax.random.key(2),
                      objective=variant.substituted([model.clone(tie_embeddings=False)]))
        fixed = scheduler(state, third, jax.random.key(2), objective=variant)
        assert LOOP_PASSES not in fixed
        assert all((engine.state["passes"], engine.state["version"]) == (2, 0) for engine in fleet)
        assert completed == {"0": 2, "1": 3, "2": 2}
    finally:
        scheduler.close()
        server.close()


def test_a_cancelled_queued_draw_holds_up_no_cohort_switch_nor_sleep(fleet):
    """A draw cancelled while it waits for the server's one request thread is never sent and counts out at
    once: the rollout's sleep (`after_rollout`, which waits until no draw is outstanding) and the next
    cohort's switch of passes go on, and a draw of another count waits for the one in flight alone."""
    from dew.inference.rollouts import VLLMGenerateServer
    from dew.sampling.text import Sampling

    engine = fleet[0]
    server = VLLMGenerateServer(engine.url, Sampling(temperature=1.0, top_k=20, eos_token_ids=(2,)),
                                lambda _variables, _version: None, version=1, workers=1, timeout=30.0,
                                loop_passes=True, colocated_sleep=True)
    engine.state["gate"] = threading.Event()
    try:
        running = server.submit((1, 3), 4, key=1, loop_passes=4)
        # A later depth returns a cancellable future even with its
        # predecessor unable to finish until this caller releases the gate.
        future = []
        submitting, raised = begun(
            lambda: future.append(server.submit((1, 3), 4, key=2, loop_passes=2)))
        try:
            submitting.join(timeout=5)
            assert not submitting.is_alive() and not raised
            assert future[0].cancel()
        finally:
            engine.state["gate"].set()
        assert running.result(timeout=30).loop_passes == 4
        server.after_rollout()
        assert server.version < 0
        server.load({}, 1)
        assert server.submit((1, 3), 4, key=3, loop_passes=3).result(timeout=30).loop_passes == 3
    finally:
        server.close()
    paths = [path for path, _, _ in engine.calls]
    assert paths.count("/inference/v1/generate") == 2, paths
    assert engine.state["passes"] == 3

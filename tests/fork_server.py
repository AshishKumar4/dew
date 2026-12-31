"""A Python interpreter that has imported what the suite's workers import and forks each worker its client
requests (`process_support.ForkServer`), so a worker starts without importing them again.

It opens no JAX backend and reads no compilation cache: it is a fresh interpreter as far as its first
computation, and a worker it forks is that interpreter from there on, under the command line, the directory,
the environment and the output its client gives it. The client passes the descriptor of their channel
(`sys.argv[1]`, a sequenced-packet socket) and the modules it imports (the rest). Each message is one JSON
object, a request carrying its descriptors beside it. Asked to fork, it answers `{"started": pid}` once the
child leads a session of its own and dies with it; it tells `{"exited": pid, "code": code}` as a child ends,
which it keeps unreaped, so its pid and its group's id stay the child's, until a `{"reap": pid}` request
(`{"reaped": pid}`). It ends as its client closes the channel, and its children die with it (their
parent-death signal), their groups with their lifelines (`dew._cleanup.adopt`)."""

import ctypes
import json
import os
import select
import signal
import socket
import sys
import threading
import time

import rare_collection

PR_SET_PDEATHSIG = 1
"""prctl(2)'s option that signals a process as its parent ends."""


def main() -> str | None:
    """Serve the channel; in a forked child, the path of the script it then runs as `__main__`, set up as a
    fresh interpreter running it would be; None in the server, once its client has gone."""
    channel = socket.socket(fileno=int(sys.argv[1]))
    before = dict(os.environ)
    for name in sys.argv[2:]:
        __import__(name)
    from dew._devices import backend_open

    threads = threading.active_count()
    refused = ("a JAX backend opened" if backend_open()
               else f"{threads} Python threads run" if threads > 1 else None)
    channel.send(json.dumps({"ready": refused is None, "refused": refused}).encode())
    if refused is not None:
        return None
    # What the imports set in the environment (`import dew`'s XLA flags among them), as each child's own
    # imports would have in its environment.
    imported = {name: os.environ.get(name) for name in {*before, *os.environ}
                if os.environ.get(name) != before.get(name)}
    import jax

    cache = jax.config.jax_compilation_cache_dir
    rare_collection.freeze_imports()
    asked = serve(channel)
    if asked is None:
        return None
    request, (output, release) = asked
    return became(request, output, release, imported, cache)


def serve(channel: socket.socket) -> tuple[dict, list[int]] | None:
    """Fork a child for each request on `channel`, tell each child's exit, and reap a child on request: the
    request and the descriptors it carried in a child, which returns here; None once the client is gone."""
    woken, wake = os.pipe()
    os.set_blocking(wake, False)
    signal.set_wakeup_fd(wake)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    told: dict[int, bool] = {}
    while True:
        ready = select.select([channel, woken], [], [])[0]
        if woken in ready:
            os.read(woken, 4096)
            for pid in [pid for pid, said in told.items() if not said]:
                exited = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if exited is not None:
                    killed = exited.si_code in (os.CLD_KILLED, os.CLD_DUMPED)
                    told[pid] = True
                    channel.send(json.dumps({"exited": pid, "code": -exited.si_status if killed
                                             else exited.si_status}).encode())
        if channel not in ready:
            continue
        message, descriptors, _, _ = socket.recv_fds(channel, 1 << 20, 4)
        if not message:
            return None
        request = json.loads(message)
        if "reap" in request:
            os.waitpid(request["reap"], 0)
            told.pop(request["reap"], None)
            channel.send(json.dumps({"reaped": request["reap"]}).encode())
            continue
        settled, settles = os.pipe()
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            os.close(settled)
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            for end in (woken, wake):
                os.close(end)
            channel.close()
            parent = os.getppid()
            # A session and group of its own, as a started group's leader (`dew._cleanup.start`), dying with
            # its server, its group with its lifeline.
            os.setsid()
            ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
            if os.getppid() != parent:
                os._exit(1)
            os.write(settles, b"1")
            os.close(settles)
            return request, descriptors
        os.close(settles)
        os.read(settled, 1)
        os.close(settled)
        for end in descriptors:
            os.close(end)
        told[pid] = False
        channel.send(json.dumps({"started": pid}).encode())


def became(request: dict, output: int, release: int, imported: dict[str, str | None],
           cache: str | None) -> str | None:
    """This child as a fresh interpreter running `request`'s command: its output on `output`, stdout and
    stderr alike, stdin empty, its directory the request's, its environment the request's with what the
    server's imports set in theirs (`imported`, None where they unset a name), what JAX and the C library
    read of the environment as they load read again where it differs from the server's (JAX's compilation
    cache directory, which the server's JAX holds as `cache`; the time zone), NumPy's global generator
    drawn afresh, its command line and the script's directory leading `sys.path`; held until its client
    writes `release`, once its lifeline watches it. The script's path; the child exits where its client
    closes `release` unwritten."""
    import jax

    blank = os.open(os.devnull, os.O_RDONLY)
    os.dup2(blank, 0)
    os.dup2(output, 1)
    os.dup2(output, 2)
    for end in (blank, output):
        os.close(end)
    os.chdir(request["cwd"])
    environment = {**request["env"], **imported}
    os.environ.clear()
    os.environ.update({name: value for name, value in environment.items() if value is not None})
    time.tzset()
    if os.environ.get("JAX_COMPILATION_CACHE_DIR") != cache:
        jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_COMPILATION_CACHE_DIR"))
    if "numpy" in sys.modules:
        sys.modules["numpy"].random.seed()
    argv = request["argv"]
    sys.argv = list(argv)
    sys.orig_argv = [sys.executable, *argv]
    sys.path[0] = os.path.dirname(os.path.abspath(argv[0]))
    released = os.read(release, 1)
    os.close(release)
    if released != b"1":
        os._exit(127)
    return argv[0]


if __name__ == "__main__":
    script = main()
    if script is not None:
        import runpy

        runpy.run_path(script, run_name="__main__")

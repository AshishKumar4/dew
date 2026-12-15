"""A process of its own, a fresh interpreter running this module, which calls the module-level functions it
is sent and replies with their values, both pickled over pipes of their own: nothing the functions or the
libraries they load print (a C library's debug log on the process's stdout, a warning) reaches a reply. Dew
runs here what must not share its caller's process: tier 2's float64 twin of a source (`dew.interop.verify`),
whose build sets torch's defaults process-wide, and a host's measurement of NCCL's communicators
(`dew.communicators`), whose GPUs' memory the caller has not yet opened.

The process imports what the caller imports (that process's `sys.path`), so a class a module defines, sent
by reference, is found there. It imports the caller's script itself only where it is asked to
(`prepared_script`): a class the script defines is found there as `multiprocessing`'s spawn finds it, the
script run as `__mp_main__`, its `if __name__ == "__main__":` block skipped, which any other load leaves
unrun; and a call inside a daemon process (a pool's worker) starts it, which a `multiprocessing` child of a
daemon may not.
"""

import atexit
import logging
import os
import pickle
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from multiprocessing.connection import Connection

_log = logging.getLogger(__name__)


class Isolated:
    """A process of its own (this module's): `call` runs a module-level function there. It ends with the
    context. Its environment is the caller's with `environment`'s settings over it, its PYTHONPATH always
    the caller's `sys.path`, which its loads need."""

    def __init__(self, environment: Mapping[str, str] | None = None):
        asked, asks = os.pipe()
        replies, replied = os.pipe()
        environment = {**os.environ, **(environment or {}),
                       'PYTHONPATH': os.pathsep.join(path for path in sys.path if path)}
        self._process = subprocess.Popen([sys.executable, '-m', __name__, str(asked), str(replied)],
                                         pass_fds=(asked, replied), env=environment)
        os.close(asked)
        os.close(replied)
        self._sent = Connection(asks, readable=False)
        self._read = Connection(replies, writable=False)

    def __enter__(self) -> 'Isolated':
        return self

    def __exit__(self, failed: type[BaseException] | None, *_) -> None:
        try:
            if failed is None:
                # An empty message ends the process's loop (`_serve`); a process already ended (killed, or
                # crashed, while `reused` kept it idle) reads none, its pipe closed, and is reaped below.
                with suppress(BrokenPipeError):
                    self._sent.send_bytes(b'')
            else:
                # An exchange broken off (an interrupt, a failed call): the process may be mid-reply, and
                # its reply is not read.
                self._process.kill()
        finally:
            self._sent.close()
            self._read.close()
            self._process.wait()

    def kill(self) -> None:
        """End the process at once, its use broken off: a call it is busy with replies none, its caller
        reading `IsolatedFailure`; its pipes closed and the process reaped as its use ends (`__exit__`)."""
        self._process.kill()

    @property
    def status(self) -> int | None:
        """The process's exit status once it has ended (killed, crashed or returned; a signal's negative
        number where one killed it), None while it runs."""
        return self._process.poll()

    def call(self, function: Callable, *arguments):
        """`function(*arguments)` in the process, its value: `function` a module-level function, which the
        process imports by its module and name, and `arguments` and the value pickled. Raises
        `IsolatedFailure` naming its error where it raised, or where the process ended before taking the call
        (killed or crashed while idle: its pipe has no reader) or before replying."""
        asked = pickle.dumps((function, arguments))
        try:
            self._sent.send_bytes(asked)
        except BrokenPipeError as ended:
            raise IsolatedFailure(f"its process ended with code {self._process.wait()} before taking "
                                  f"{function.__qualname__}") from ended
        try:
            failed, value = pickle.loads(self._read.recv_bytes())
        except EOFError as ended:
            raise IsolatedFailure(f"its process ended with code {self._process.wait()} before replying "
                                  f"to {function.__qualname__}") from ended
        if failed:
            raise IsolatedFailure(value)
        return value


_IDLE: dict[tuple[str, int], tuple[tuple, Isolated]] = {}
"""The one process `reused` keeps idle under each name, by the name and the process that started it (a
forked child keeps its own and never ends its parent's), with what it was started under (`_launched`); a
process in use is held by its use alone."""

_LEASES = threading.Lock()
"""Held while a use takes the idle process from `_IDLE` or gives one back; a process is ended outside it."""


def _launched(reads: tuple[str, ...]) -> tuple:
    """What a process `reused` starts reads as it starts, which a use reads it under again: its `sys.path`
    and working directory, and each environment variable it inherits whose name begins with one of
    `reads`."""
    environment = tuple(sorted((key, value) for key, value in os.environ.items() if key.startswith(reads)))
    return tuple(sys.path), os.getcwd(), environment


@contextmanager
def reused(name: str, reset: Callable[[], None], reads: tuple[str, ...]) -> Iterator[Isolated]:
    """A process of this module's (`Isolated`) kept for the session under `name`, held by one use at a time,
    one kept idle: a use takes the idle one where it still runs, started under what a process would start
    under now (`_launched`: `reads` the prefixes of the environment variables its calls' results read as it
    starts, its threads' counts among them), ends it where not, and else starts one, an idle one found dead
    (killed, or crashed) reported as a warning naming `name` and its exit status; `reset` (a module-level
    function) is called in it as the use begins, so the use reads it as a fresh process would. A use while
    another holds the process starts its own; given back, a process is kept idle unless one started alike
    is already, and evicts one started otherwise. A use that raises, or whose `reset` raises, ends its
    process, so a later one starts fresh; the idle one ends as the interpreter exits. For callers whose calls
    `reset` returns to a fresh process's state (a tier 2 twin of a type transformers ships,
    `dew.interop.verify`); one that needs a process none ran in before (`dew.communicators`) takes an
    `Isolated` of its own."""
    launched, slot = _launched(reads), (name, os.getpid())
    with _LEASES:
        idle = _IDLE.pop(slot, None)
    process = None
    if idle is not None:
        status = idle[1].status
        if status is None and idle[0] == launched:
            process = idle[1]
        else:
            if status is not None:
                # Dead while kept idle (killed, or crashed): no eviction but a start this use pays again,
                # reported as it is found.
                _log.warning("the %s process kept idle had exited, status %s: this use starts a fresh one",
                             name, status)
            # Dead, or started otherwise (evicted): reaped, its pipes closed.
            idle[1].__exit__(None, None, None)
    process = Isolated() if process is None else process
    try:
        process.call(reset)
        yield process
    except BaseException:
        process.__exit__(RuntimeError, None, None)
        raise
    with _LEASES:
        held = _IDLE.get(slot)
        kept = held is None or held[0] != launched
        if kept:
            _IDLE[slot] = (launched, process)
    ended = process if not kept else None if held is None else held[1]
    if ended is not None:
        ended.__exit__(None, None, None)


@atexit.register
def _ended() -> None:
    """End the idle processes `reused` keeps that this process started."""
    with _LEASES:
        mine = [process for (_, started), (_, process) in _IDLE.items() if started == os.getpid()]
        _IDLE.clear()
    for process in mine:
        process.__exit__(None, None, None)


def prepared_script() -> dict:
    """The load's script as `multiprocessing`'s spawn reads it to import it in another process, which
    `Isolated.call(multiprocessing.spawn.prepare, prepared_script())` imports there: all but the process's
    authentication key, which no process but spawn's own child may be sent (an `AuthenticationString`
    refuses to pickle elsewhere) and which this process, connecting to none, has no use for."""
    import multiprocessing.spawn

    prepared = multiprocessing.spawn.get_preparation_data('isolated')
    return {key: value for key, value in prepared.items() if key != 'authkey'}


class IsolatedFailure(RuntimeError):
    """A function `Isolated.call` ran raised in its process: its error's type and message."""


def _serve(requests: Connection, replies: Connection) -> None:
    """The process's loop: each function sent read and called and its value, or its error's type and
    message, replied, until the load's process sends an empty message. A request that does not unpickle
    here (a class an interactive session defined, which no file holds) is an error replied like any
    other."""
    while message := requests.recv_bytes():
        try:
            function, arguments = pickle.loads(message)
            reply = (False, function(*arguments))
        except Exception as error:
            # The process boundary: any error a request raises is relayed whole to the caller.
            reply = (True, f"{type(error).__name__}: {error}")
        replies.send_bytes(pickle.dumps(reply))


if __name__ == '__main__':
    _serve(Connection(int(sys.argv[1]), writable=False), Connection(int(sys.argv[2]), readable=False))

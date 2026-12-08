"""Warnings of a run -> warning.log: warn, info, block, abort; submit() relays worker warnings."""
import os
import threading
import traceback
import warnings
from concurrent.futures import Future
try:
    from . import display
except ImportError:
    import display

LOG_NAME = "warning.log"

_lock = threading.Lock()
_pending = []
_started = False
_console = True
_saved = None


def _indented(message):
    return message.replace("\n", "\n    ") + "\n"


def warn(message):
    message = str(message).rstrip()
    with _lock:
        _pending.append((_indented(message), 1, message))
    if _console:
        display.message(f"WARNING {message}")


def info(message):
    with _lock:
        _pending.append((_indented(str(message).rstrip()), 0, None))


def block(text, count=0):
    text = str(text)
    with _lock:
        _pending.append((text if text.endswith("\n") else text + "\n", int(count), None))


def _fromPython(message, category, filename, lineno, file=None, line=None):
    warn(f"{category.__name__} ({os.path.basename(filename)}:{lineno}) : {message}")


def begin(console=True):
    global _started, _console, _saved
    with _lock:
        _pending.clear()
        _started = False
    _console = console
    if _saved is None:
        _saved = warnings.catch_warnings()
        _saved.__enter__()
    warnings.showwarning = _fromPython
    warnings.simplefilter("always")


def _write(mode, header, centralDict):
    with _lock:
        messages = _pending[:]
        _pending.clear()
    if mode == "a" and not messages:
        return
    with open(LOG_NAME, mode, encoding="utf-8") as log:
        log.write(header + "".join(text for text, _, _ in messages))
    if centralDict is not None:
        centralDict['warningNbr'] = centralDict.get('warningNbr', 0) + sum(count for _, count, _ in messages)


def appendOutsideRun(text):
    with open(LOG_NAME, "a", encoding="utf-8") as log:
        log.write(text if text.endswith("\n") else text + "\n")


def start(header, centralDict=None):
    global _started
    _started = True
    _write("w", header, centralDict)


def flush(centralDict=None):
    if _started:
        _write("a", "", centralDict)


def abort(error):
    text = "".join(traceback.format_exception(error)).rstrip()
    block(f"pycte : run aborted : {type(error).__name__} : {error}\n    " + text.replace("\n", "\n    ") + "\n\n", 1)
    if not _started:
        start("pycte : run aborted before the coupling started\n")


def end():
    global _saved
    flush()
    if _saved is not None:
        _saved.__exit__(None, None, None)
        _saved = None


def _inWorker(fn, args, kwargs):
    begin(console=False)
    try:
        result = fn(*args, **kwargs)
    finally:
        end()
    return result, list(_pending)


def _serve(connection):
    from concurrent.futures.process import _ExceptionWithTraceback
    while True:
        try:
            task = connection.recv()
        except (EOFError, OSError):
            return
        except BaseException as error:
            connection.send((False, _ExceptionWithTraceback(error, error.__traceback__)))
            continue
        if task is None:
            return
        fn, args, kwargs = task
        try:
            reply = (True, fn(*args, **kwargs))
        except BaseException as error:
            reply = (False, _ExceptionWithTraceback(error, error.__traceback__))
        try:
            connection.send(reply)
        except Exception as error:
            problem = RuntimeError(f"pycte : the reply of a worker process could not be sent back : {error!r}")
            connection.send((False, _ExceptionWithTraceback(problem, error.__traceback__)))


class _Reply(Future):
    def __init__(self, worker):
        super().__init__()
        self._worker = worker

    def result(self, timeout=None):
        self._worker.wait(self)
        return super().result(timeout)

    def exception(self, timeout=None):
        self._worker.wait(self)
        return super().exception(timeout)


class _Worker:
    def __init__(self):
        import collections
        import multiprocessing
        parent, child = multiprocessing.Pipe()
        self._process = multiprocessing.Process(target=_serve, args=(child,), daemon=True)
        self._process.start()
        child.close()
        self._connection = parent
        self._waiting = collections.deque()
        self._broken = False

    def _stopped(self):
        from concurrent.futures.process import BrokenProcessPool
        self._broken = True
        error = BrokenProcessPool("pycte : a worker process stopped (its task was not completed)")
        while self._waiting:
            self._waiting.popleft().set_exception(error)

    def submit(self, fn, *args, **kwargs):
        reply = _Reply(self)
        if self._broken:
            from concurrent.futures.process import BrokenProcessPool
            reply.set_exception(BrokenProcessPool("pycte : a worker process stopped"))
            return reply
        try:
            self._connection.send((fn, args, kwargs))
        except (EOFError, OSError):
            self._waiting.append(reply)
            self._stopped()
            return reply
        except Exception as error:
            reply.set_exception(error)
            return reply
        self._waiting.append(reply)
        return reply

    def pending(self):
        return len(self._waiting)

    def wait(self, reply):
        while not reply.done() and self._waiting:
            first = self._waiting[0]
            try:
                ok, value = self._connection.recv()
            except (EOFError, OSError):
                self._stopped()
                break
            except Exception as error:
                self._waiting.popleft()
                first.set_exception(error)
                continue
            self._waiting.popleft()
            if ok:
                first.set_result(value)
            else:
                first.set_exception(value)

    def shutdown(self, wait=True, cancel_futures=False):
        while self._waiting:
            self._waiting.popleft().cancel()
        try:
            self._connection.send(None)
        except (EOFError, OSError, ValueError):
            pass
        self._process.join(timeout=5 if wait else 0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
        self._connection.close()


class _Pool:
    def __init__(self, workers):
        self._workers = [_Worker() for _ in range(workers)]

    @property
    def _broken(self):
        return any(w._broken for w in self._workers)

    def submit(self, fn, *args, **kwargs):
        worker = min(self._workers, key=lambda w: w.pending())
        return worker.submit(fn, *args, **kwargs)

    def shutdown(self, wait=True, cancel_futures=False):
        for worker in self._workers:
            worker.shutdown(wait=wait, cancel_futures=cancel_futures)


class _Driver:
    def __init__(self, inner):
        self._inner = inner

    def wait(self, reply):
        if not reply.done():
            self._inner.exception()


_executors = {}


def executor(workers):
    pool = _executors.get(workers)
    if pool is None or getattr(pool, '_broken', False):
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        pool = _executors[workers] = _Pool(workers)
    return pool


_pinned = {}


def pinnedExecutors(workers, group=None):
    key = workers if group is None else (group, workers)
    pools = _pinned.get(key)
    if pools is None or any(getattr(pool, '_broken', False) for pool in pools):
        for pool in pools or []:
            pool.shutdown(wait=False, cancel_futures=True)
        pools = _pinned[key] = [_Worker() for _ in range(workers)]
    return pools


def _ready():
    return os.getpid()


def warm(workers, pinned=False, group=None):
    pools = pinnedExecutors(workers, group) if pinned else [executor(workers)] * workers
    for pool in pools:
        pool.submit(_ready)


def shutdown():
    while _executors:
        _executors.popitem()[1].shutdown(wait=True, cancel_futures=True)
    while _pinned:
        for pool in _pinned.popitem()[1]:
            pool.shutdown(wait=True, cancel_futures=True)


def submit(executor, fn, *args, **kwargs):
    inner = executor.submit(_inWorker, fn, args, kwargs)

    outer = _Reply(_Driver(inner)) if isinstance(inner, _Reply) else Future()

    def relay(done):
        try:
            result, messages = done.result()
        except BaseException as error:
            outer.set_exception(error)
            return
        with _lock:
            _pending.extend(messages)
        if _console:
            for _, _, shown in messages:
                if shown is not None:
                    display.message(f"WARNING {shown}")
        outer.set_result(result)

    inner.add_done_callback(relay)
    return outer

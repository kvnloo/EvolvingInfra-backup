"""Symmetric disaggregation mode: one aggregated scheduler, per-request export/import marks."""

from decoupled_engine.srt.environ import envs as _envs

if _envs.SGLANG_FAULTHANDLER_SIGUSR2.get():
    # Diagnostics, in each process that loads symmetric mode (the schedulers among them). On
    # SIGUSR2 the signal handler writes the stack of the thread the signal interrupts (normally the
    # main thread, also while it waits inside C code) to stderr. The main thread then writes the
    # stacks of all Python threads as soon as it runs Python again; it holds the GIL while it does,
    # so no other thread changes its frames meanwhile. The signal handler reads no other thread: a
    # thread that runs Python frees and reuses its frames at any time, and reading such a frame
    # from a signal handler crashes the process.
    import faulthandler as _faulthandler
    import signal as _signal
    import sys as _sys
    import threading as _threading

    # The dump goes to the descriptor of stderr at import: a library may replace sys.stderr for a
    # while with an object that has no descriptor (the CUTLASS DSL compiler captures its output).
    try:
        _stderr_fd = _sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        _stderr_fd = 2

    def _dump_all_threads(_signum, _frame):
        # The main thread runs this inside the code it was executing; an exception raised here
        # would be raised in that code.
        try:
            _faulthandler.dump_traceback(file=_stderr_fd, all_threads=True)
        except Exception:
            pass

    if _threading.current_thread() is _threading.main_thread():
        _signal.signal(_signal.SIGUSR2, _dump_all_threads)
        _faulthandler.register(_signal.SIGUSR2, all_threads=False, chain=True)
    else:
        # signal.signal works only in the main thread: the dump has the interrupted thread only.
        _faulthandler.register(_signal.SIGUSR2, all_threads=False)

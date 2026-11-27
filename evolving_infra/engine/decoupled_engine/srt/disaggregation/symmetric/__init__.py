"""Symmetric disaggregation mode: one aggregated scheduler, per-request export/import marks."""

from decoupled_engine.srt.environ import envs as _envs

if _envs.SGLANG_FAULTHANDLER_SIGUSR2.get():
    # Diagnostics: SIGUSR2 writes every Python thread's stack to stderr (the worker log) in each
    # process that loads symmetric mode, the schedulers among them.
    import faulthandler as _faulthandler
    import signal as _signal

    _faulthandler.register(_signal.SIGUSR2, all_threads=True)

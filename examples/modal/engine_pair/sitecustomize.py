"""Attach a monotonic time to the two engines' existing decode/prefill log records."""
import logging
import os
import runpy
import time

if os.environ.get("PAIR_CLOCK") == "1":
    previous = logging.getLogRecordFactory()

    def clocked_record(*args, **kwargs):
        record = previous(*args, **kwargs)
        if isinstance(record.msg, str) and record.msg.startswith(("Decode batch", "Prefill batch")):
            record.msg += f" pair_mono_ns={time.monotonic_ns()}"
        return record

    logging.setLogRecordFactory(clocked_record)
    if os.environ.get("PEAR_STUDY_CALIBRATION") == "OfficialFit":
        runpy.run_path("/opt/pear-dev/examples/modal/official_audit/sitecustomize.py")

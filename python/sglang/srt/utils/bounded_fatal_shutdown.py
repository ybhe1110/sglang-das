"""Bound the legacy server's fatal diagnostics and kill all local workers.

Unlike graceful shutdown this must not wait for requests or resource cleanup to
converge. The interpreter must remain runnable; the container supervisor handles
an uninterruptible process. No allocator/tree operation is attempted here.
"""

import logging
import os
import threading
import time

import psutil

logger = logging.getLogger(__name__)
CRASH_DIAGNOSTICS_SECONDS = 20.0
FATAL_EXIT_SECONDS = 30.0
CHILD_CLEANUP_SECONDS = 5.0


def _emergency_exit():
    # No logging, user callbacks, GPU synchronization, or process reap waits.
    try:
        for child in psutil.Process().children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
    finally:
        os._exit(1)


def run_fatal_exit(diagnostics, cleanup):
    started = time.monotonic()
    timer = threading.Timer(FATAL_EXIT_SECONDS, _emergency_exit)
    timer.daemon = True
    timer.start()  # Arm before logging, stopping watchdogs, or dumping requests.
    cancelled = threading.Event()
    finished = threading.Event()
    deadline = started + CRASH_DIAGNOSTICS_SECONDS

    def diagnose():
        try:
            diagnostics(deadline, cancelled)
        except BaseException:
            logger.exception("Fatal diagnostics failed")
        finally:
            finished.set()

    worker = threading.Thread(target=diagnose, name="fatal-diagnostics", daemon=True)
    try:
        worker.start()
        finished.wait(max(0.0, deadline - time.monotonic()))
    finally:
        cancelled.set()
        try:
            cleanup()
        finally:
            _emergency_exit()

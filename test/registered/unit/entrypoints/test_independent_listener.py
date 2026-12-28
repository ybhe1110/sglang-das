import importlib
import pickle
import socket
import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from sglang.srt.entrypoints.independent_listener import run_with_independent_listeners
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(socket, "SO_REUSEPORT"),
    reason="requires Linux SO_REUSEPORT",
)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_independent_worker_sockets(host):
    if host == "::1":
        try:
            with socket.socket(socket.AF_INET6) as probe:
                probe.bind((host, 0))
        except OSError:
            pytest.skip("IPv6 loopback unavailable")

    def check_workers(config, sockets):
        # Simulate Uvicorn spawning two workers and a replacement.
        with ExitStack() as stack:
            workers = []
            for _ in range(3):
                (sock,) = pickle.loads(pickle.dumps(sockets))
                stack.enter_context(sock)
                sock.listen()
                assert sock.getsockname() == sockets[0].getsockname()
                assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT)
                workers.append(sock)
            workers[0].close()
            assert workers[1].getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            assert not sockets[0].getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)

    main = importlib.import_module("uvicorn.main")
    with patch.object(main, "Multiprocess") as supervisor:
        supervisor.return_value.run.side_effect = lambda: check_workers(
            *supervisor.call_args.args, **supervisor.call_args.kwargs
        )
        run_with_independent_listeners(
            "example:app", host=host, port=0, workers=2, log_config=None
        )
        supervisor.return_value.run.assert_called_once()
        assert supervisor.call_args.kwargs["sockets"][0].fileno() == -1


def test_reject_single_worker():
    with pytest.raises(ValueError, match="multiple TCP workers"):
        run_with_independent_listeners("example:app", workers=1, log_config=None)

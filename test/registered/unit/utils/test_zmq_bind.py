"""Regression coverage for transient Pod address failures during ZMQ startup."""

import errno
import socket
import unittest
from unittest.mock import patch

import zmq

from sglang.srt.utils import network
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestZmqBind(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.context = zmq.Context()
        self.addCleanup(self.context.destroy, linger=0)

    def assert_delivery(self, sender, port, host="127.0.0.1"):
        receiver = self.context.socket(zmq.PULL)
        self.addCleanup(receiver.close, linger=0)
        receiver.setsockopt(zmq.RCVTIMEO, 2000)
        sender.setsockopt(zmq.SNDTIMEO, 2000)
        if ":" in host:
            receiver.setsockopt(zmq.IPV6, 1)
            host = f"[{host}]"
        receiver.connect(f"tcp://{host}:{port}")
        sender.send(b"worker-ready")
        self.assertEqual(receiver.recv(), b"worker-ready")

    def test_loopback_and_hostname_delivery(self):
        for host in (None, "127.0.0.1", "localhost"):
            with self.subTest(host=host):
                port, sender = network.get_zmq_socket_on_host(
                    self.context, zmq.PUSH, host
                )
                self.addCleanup(sender.close, linger=0)
                self.assertEqual(
                    sender.getsockopt(zmq.LAST_ENDPOINT),
                    f"tcp://127.0.0.1:{port}".encode(),
                )
                self.assert_delivery(sender, port)

    def test_transient_address_failure_recovers_and_delivers(self):
        original = zmq.Socket.bind_to_random_port
        for error in (errno.ENODEV, zmq.EADDRNOTAVAIL):
            with self.subTest(errno=error):
                failures = iter([True, False])

                def bind(sock, addr):
                    if next(failures):
                        raise zmq.ZMQError(error)
                    return original(sock, addr)

                with (
                    patch.object(zmq.Socket, "bind_to_random_port", bind),
                    patch.object(network.time, "sleep"),
                ):
                    port, sender = network.get_zmq_socket_on_host(
                        self.context, zmq.PUSH, "localhost"
                    )
                self.addCleanup(sender.close, linger=0)
                self.assert_delivery(sender, port)

    def test_persistent_address_failure_is_bounded_and_closes_socket(self):
        sender = self.context.socket(zmq.PUSH)
        with (
            patch.object(self.context, "socket", return_value=sender),
            patch.object(
                zmq.Socket,
                "bind_to_random_port",
                side_effect=zmq.ZMQError(errno.ENODEV),
            ),
            patch.object(network.time, "monotonic", side_effect=[0, 0, 30]),
            patch.object(network.time, "sleep"),
            self.assertRaises(zmq.ZMQError) as raised,
        ):
            network.get_zmq_socket_on_host(self.context, zmq.PUSH, "pod.example")
        self.assertEqual(raised.exception.errno, errno.ENODEV)
        self.assertTrue(sender.closed)

    def test_non_retryable_error_and_disabled_retry_close_socket(self):
        for error, timeout in ((errno.EACCES, 30), (errno.ENODEV, 0)):
            with self.subTest(errno=error, timeout=timeout):
                sender = self.context.socket(zmq.PUSH)
                with (
                    patch.object(self.context, "socket", return_value=sender),
                    patch.object(
                        zmq.Socket,
                        "bind_to_random_port",
                        side_effect=zmq.ZMQError(error),
                    ),
                    patch.object(
                        network.time,
                        "sleep",
                        side_effect=AssertionError("must not retry"),
                    ),
                    self.assertRaises(zmq.ZMQError) as raised,
                ):
                    network.get_zmq_socket_on_host(
                        self.context, zmq.PUSH, "127.0.0.1", bind_timeout=timeout
                    )
                self.assertEqual(raised.exception.errno, error)
                self.assertTrue(sender.closed)

    def test_configuration_failure_closes_socket(self):
        sender = self.context.socket(zmq.PUSH)
        with (
            patch.object(self.context, "socket", return_value=sender),
            self.assertRaisesRegex(ValueError, "Unsupported socket type"),
        ):
            network.get_zmq_socket_on_host(self.context, -1)
        self.assertTrue(sender.closed)

    def test_ipv6_delivery(self):
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
                probe.bind(("::1", 0))
        except OSError:
            self.skipTest("IPv6 loopback is unavailable on this host")
        port, sender = network.get_zmq_socket_on_host(self.context, zmq.PUSH, "::1")
        self.addCleanup(sender.close, linger=0)
        self.assertEqual(
            sender.getsockopt(zmq.LAST_ENDPOINT), f"tcp://[::1]:{port}".encode()
        )
        self.assert_delivery(sender, port, "::1")


if __name__ == "__main__":
    unittest.main()

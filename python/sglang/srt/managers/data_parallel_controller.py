# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A controller that dispatches requests to multiple data parallel workers."""

import faulthandler
import logging
import multiprocessing as mp
import pickle
import signal
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait

import msgspec
import psutil
import setproctitle
import zmq

from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_rank_to_dp_rank,
    physical_ep_size_to_dp_size,
    validate_matching_attention_topology,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
from sglang.srt.managers import io_struct
from sglang.srt.managers.adaptive_dp import AdaptiveDispatcher, DispatchNotSent
from sglang.srt.managers.adaptive_pd import PrefillCancelSender
from sglang.srt.managers.dp_budget import DPBudget, LoadBalanceMethod
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BlockReqInput,
    ElasticScaleUpdateReq,
    ProfileReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    encode_ipc_message,
    sock_recv,
    sock_send,
    unwrap_from_pickle,
    wrap_as_pickle,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_reader
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats
from sglang.srt.observability.startup_time import aggregate_scheduler_startup_times
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.plugins import load_plugins
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import (
    DP_ATTENTION_HANDSHAKE_PORT_DELTA,
    PortArgs,
    ServerArgs,
)
from sglang.srt.utils import numa_utils
from sglang.srt.utils.common import (
    configure_logger,
    kill_itself_when_parent_died,
    maybe_reindex_device_id,
)
from sglang.srt.utils.network import (
    NetworkAddress,
    bind_port,
    get_zmq_socket,
    get_zmq_socket_on_host,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import Watchdog
from sglang.utils import TypeBasedDispatcher, get_exception_traceback

logger = logging.getLogger(__name__)

SCHEDULER_PIDS_ARG = "scheduler_pids"
LOAD_SNAPSHOT_DRAIN_INTERVAL_S = 0.02


@dataclass(frozen=True)
class WorkerPortHandshake:
    worker_ports: list[int]
    attn_tp_size: int
    attn_cp_size: int


class DataParallelController:
    """A controller that dispatches requests to multiple data parallel workers."""

    adaptive: AdaptiveDispatcher | None = None
    prefill_cancel: PrefillCancelSender | None = None

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable | None,
        prelaunched_schedulers: (
            dict[tuple[int, int], tuple[int, Connection]] | None
        ) = None,
    ) -> None:
        # Parse args
        self.server_args = server_args
        self.port_args = port_args
        self.load_balance_method = LoadBalanceMethod.from_str(
            get_parallel().load_balance_method
        )
        self.run_scheduler_process_func = run_scheduler_process_func
        self.prelaunched_schedulers = prelaunched_schedulers

        # Init inter-process communication
        self.context = zmq.Context(1 + get_parallel().num_dp_ranks)
        if get_parallel().node_rank == 0:
            self.recv_from_tokenizer = get_zmq_socket(
                self.context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )

        # Dispatch method
        self.round_robin_counter = 0
        self.health_round_robin_counter = 0
        dispatch_lookup = {
            LoadBalanceMethod.ROUND_ROBIN: self.round_robin_scheduler,
            LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM: self.follow_bootstrap_room_scheduler,
            LoadBalanceMethod.TOTAL_REQUESTS: self.total_requests_scheduler,
            LoadBalanceMethod.TOTAL_TOKENS: self.total_tokens_scheduler,
            LoadBalanceMethod.ADAPTIVE: self.adaptive_scheduler,
        }
        self.dispatching = dispatch_lookup[self.load_balance_method]
        self.refresh_load_budget_on_dispatch = self.load_balance_method in (
            LoadBalanceMethod.TOTAL_REQUESTS,
            LoadBalanceMethod.TOTAL_TOKENS,
        )

        parallel = get_parallel()
        self.launch_dp_size: int = parallel.num_dp_ranks
        self.attn_replica_size = attn_replica_size()
        if (
            get_exec().moe.elastic_ep_backend is not None
            and parallel.max_ep_size is not None
            and parallel.max_ep_size > parallel.tp_size
        ):
            self.max_dp_size = physical_ep_size_to_dp_size(
                parallel.max_ep_size,
                self.attn_replica_size,
            )
        else:
            self.max_dp_size = parallel.num_dp_ranks
        assert self.max_dp_size >= self.launch_dp_size, (
            f"maximum DP size ({self.max_dp_size}) must be >= "
            f"--dp ({self.launch_dp_size})."
        )

        self.dp_active: list[bool] = [True] * self.launch_dp_size + [False] * (
            self.max_dp_size - self.launch_dp_size
        )

        self.dp_budget = DPBudget(get_parallel().num_dp_ranks)
        self.load_snapshot_reader = create_load_snapshot_reader(
            port_args,
            caller="DataParallelController",
        )
        self._last_refresh_time = 0.0
        self._last_load_snapshot_drain_time = 0.0
        if self.load_balance_method == LoadBalanceMethod.ADAPTIVE:
            if parallel.node_rank == 0:
                self.adaptive_replies = get_zmq_socket(
                    self.context, zmq.PUSH, port_args.tokenizer_ipc_name, False
                )
                disagg = get_disagg()
                if (
                    disagg.disaggregation_mode == "decode"
                    and disagg.disaggregation_transfer_backend == "mooncake"
                ):
                    self.prefill_cancel = PrefillCancelSender(
                        disagg.disaggregation_bootstrap_port
                    )
            self.adaptive = AdaptiveDispatcher(
                self.dp_budget,
                self.load_snapshot_reader,
                lambda: [
                    i
                    for i in self._active_workers
                    if self.status[i] and self.workers[i] is not None
                ],
                self._send_adaptive,
                reconcile=self._send_reconciliation,
                cancel_missing=self._cancel_unbound_prefill,
                reject=self._reject_adaptive,
                wait_ms=parallel.adaptive_dp_wait_ms,
                queue_size=parallel.adaptive_dp_queue_size,
                stale_ms=parallel.adaptive_dp_stale_ms,
                pd_mode=get_disagg().disaggregation_mode != "null",
                paired_cancel=self.prefill_cancel is not None,
                cancel_stats=(
                    self.prefill_cancel.take_stats if self.prefill_cancel else None
                ),
            )

        # To protect changing env vars to set CUDA_VISIBLE_DEVICES.
        self.env_lock = threading.Lock()

        # Launch data parallel workers
        self.scheduler_procs = []
        self.local_kv_event_sources = []
        self.workers: list[zmq.Socket | None] = [None] * self.max_dp_size
        self.status: list[bool] = list(self.dp_active)
        self._active_workers: list[int] = list(range(self.launch_dp_size))
        self._active_count_cache: int = self.launch_dp_size

        if get_parallel().attn_dp_enabled:
            self.launch_dp_attention_schedulers(server_args, port_args)
            # When local control broadcast is enabled, send control messages to
            # every DP group leader (attn_tp_rank=0) so each leader broadcasts
            # within its own attn_tp_group instead of the full tp_group.
            # Otherwise fall back to the original behaviour: send to only the
            # first leader, which then broadcasts over the full tp_group.
            # HCU keeps the env override ahead of the config bag so the knob can
            # be flipped without a CLI change.
            local_ctrl = (
                envs.SGLANG_ENABLE_DP_ATTENTION_LOCAL_CONTROL_BROADCAST.get()
                or get_parallel().enable_dp_attention_local_control_broadcast
            )
            self.control_message_step = 1 if local_ctrl else get_parallel().tp_size
        else:
            self.launch_dp_schedulers(server_args, port_args)
            self.control_message_step = 1

        self.init_dispatcher()

        self.soft_watchdog = Watchdog.create(
            debug_name="DataParallelController",
            watchdog_timeout=get_device().soft_watchdog_timeout,
            soft=True,
            test_stuck_time=envs.SGLANG_TEST_STUCK_DP_CONTROLLER.get(),
        )

        if get_observability().enable_metrics:
            start_cpu_monitor_thread("data_parallel_controller")

    def send_to_all_workers(self, obj):
        for i, worker in enumerate(self.workers):
            if worker is not None and self.status[i]:
                sock_send(worker, obj)

    def send_control_message(self, obj):
        for i in self._active_workers[:: self.control_message_step]:
            worker = self.workers[i]
            if worker is not None:
                sock_send(worker, obj)

    def update_active_ranks(self, ranks: ActiveRanksOutput):
        if get_exec().moe.elastic_ep_backend is not None:
            if len(ranks.status) != self.max_dp_size:
                logger.warning(
                    "[Elastic EP][DPC] active rank status len=%d != max_dp_size=%d; "
                    "ignoring update",
                    len(ranks.status),
                    self.max_dp_size,
                )
                return
            self.status = [
                self.dp_active[i] and bool(ranks.status[i])
                for i in range(self.max_dp_size)
            ]
            self._refresh_active_workers()
            return
        if len(ranks.status) != self.max_dp_size:
            logger.warning(
                "[DPC] update_active_ranks: status len=%d != max_dp_size=%d; "
                "ignoring update",
                len(ranks.status),
                self.max_dp_size,
            )
            return
        self.status = list(ranks.status)

    def add_elastic_workers(self, slot_offset: int, slot_count: int):
        """Activate a range of pre-bound worker slots."""
        end = slot_offset + slot_count
        if end > self.max_dp_size:
            raise ValueError(
                f"[Elastic EP] add_elastic_workers: slot_offset={slot_offset} + "
                f"slot_count={slot_count} exceeds max_dp_size={self.max_dp_size}. "
                f"Restart with a larger --max-ep-size."
            )

        for slot in range(slot_offset, end):
            if self.dp_active[slot]:
                logger.debug(
                    "[Elastic EP] add_elastic_workers: slot %d already active; "
                    "skipping",
                    slot,
                )
                continue
            assert self.workers[slot] is not None, (
                f"[Elastic EP] add_elastic_workers: slot {slot} was not "
                f"pre-bound at launch; expected a primary-bound PUSH socket."
            )
            self.dp_active[slot] = True
            self.status[slot] = True

        self._refresh_active_workers()
        logger.debug(
            "[Elastic EP] DataParallelController activated slots %s "
            "(active=%d / max=%d)",
            list(range(slot_offset, end)),
            self._active_count_cache,
            self.max_dp_size,
        )

    def _refresh_active_workers(self) -> None:
        self._active_workers = [
            i for i, active in enumerate(self.dp_active) if active and self.status[i]
        ]
        self._active_count_cache = len(self._active_workers)

    def refresh_load_budget(self):
        """Refresh source loads at most every 20 ms, preserving unconfirmed work.

        Returns:
            None. Updates the controller's per-rank dispatch budget.
        """
        now = time.perf_counter()
        if now - self._last_refresh_time < 0.02:
            return
        self._last_refresh_time = now
        self.dp_budget.update_budget(self.load_snapshot_reader.read_all())

    def _drain_load_snapshot_if_due(self):
        """Drain the owner socket periodically, even when no request is dispatched.

        In ZMQ mode the DPC owns the PULL socket for load-aware methods.  The
        reader's ``poll`` method is deliberately called from this event-loop
        thread because ZMQ sockets are not thread-safe.  SHM readers do not
        expose ``poll`` and are therefore left untouched.
        """
        poll = getattr(self.load_snapshot_reader, "poll", None)
        if poll is None:
            return

        now = time.perf_counter()
        if now - self._last_load_snapshot_drain_time < LOAD_SNAPSHOT_DRAIN_INTERVAL_S:
            return
        self._last_load_snapshot_drain_time = now
        poll()

    def dispatching_with_trace(self, req: Req, refresh_load_budget: bool = True):
        is_health_check = is_health_check_generate_req(req)
        if (
            not is_health_check
            and refresh_load_budget
            and self.refresh_load_budget_on_dispatch
        ):
            self.refresh_load_budget()

        time_stats = DPControllerReqTimeStats.new_from_obj(
            unwrap_from_pickle(req.time_stats)
        )

        time_stats.set_dp_dispatch_time()
        if not is_health_check and self.adaptive is not None:
            # Keep the trace local until binding. Only the wire copy is pickled.
            req.time_stats = time_stats
            self.dispatching(req)
            return
        req.time_stats = wrap_as_pickle(time_stats)
        if is_health_check:
            self.dispatch_health_check(req)
        else:
            self.dispatching(req)
        req.time_stats = time_stats
        req.time_stats.set_dp_dispatch_finish_time()

    def dispatch_batch_generate(self, batch_req: BatchTokenizedGenerateReqInput):
        has_user_request = any(
            not is_health_check_generate_req(req) for req in batch_req
        )
        if has_user_request and self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        for req in batch_req:
            self.dispatching_with_trace(req, refresh_load_budget=False)

    def dispatch_batch_embedding(self, batch_req: BatchTokenizedEmbeddingReqInput):
        if self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        for req in batch_req:
            self.dispatching_with_trace(req, refresh_load_budget=False)

    def init_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.dispatching_with_trace),
                (TokenizedEmbeddingReqInput, self.dispatching_with_trace),
                (BatchTokenizedGenerateReqInput, self.dispatch_batch_generate),
                (BatchTokenizedEmbeddingReqInput, self.dispatch_batch_embedding),
                (BlockReqInput, self.send_to_all_workers),
                (ProfileReq, self.send_to_all_workers),
                (ActiveRanksOutput, self.update_active_ranks),
                (
                    ElasticScaleUpdateReq,
                    lambda msg: self.add_elastic_workers(
                        msg.slot_offset, msg.slot_count
                    ),
                ),
            ]
        )
        self._request_dispatcher.add_fallback_fn(self.send_control_message)

    def launch_dp_schedulers(self, server_args, port_args):
        base_gpu_id = 0

        threads = []
        sockets = []
        ready_events = []
        for dp_rank in range(get_parallel().num_dp_ranks):
            tmp_port_args = PortArgs.init_new(server_args)
            tmp_port_args.tokenizer_ipc_name = port_args.tokenizer_ipc_name
            tmp_port_args.detokenizer_ipc_name = port_args.detokenizer_ipc_name
            tmp_port_args.instance_id = port_args.instance_id

            # This port is checked free in PortArgs.init_new.
            # We hold it first so that the next dp worker gets a different port
            sockets.append(bind_port(tmp_port_args.nccl_port))

            ready_event = threading.Event()
            ready_events.append(ready_event)

            # Create a thread for each worker
            thread = threading.Thread(
                target=self.launch_tensor_parallel_group_thread,
                args=(server_args, tmp_port_args, base_gpu_id, dp_rank, ready_event),
            )
            threads.append(thread)
            base_gpu_id += (
                get_parallel().tp_size
                * get_parallel().pp_size
                * get_device().gpu_id_step
            )

            if get_parallel().node_rank == 0:
                self.workers[dp_rank] = get_zmq_socket(
                    self.context,
                    zmq.PUSH,
                    tmp_port_args.scheduler_input_ipc_name,
                    True,
                )

        # Free all sockets before starting the threads to launch TP workers
        for sock in sockets:
            sock.close()

        # Start all threads
        for thread in threads:
            thread.start()
        for event in ready_events:
            event.wait()

    def launch_tensor_parallel_group_thread(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int,
        ready_event: threading.Event,
    ):
        self.launch_tensor_parallel_group(server_args, port_args, base_gpu_id, dp_rank)
        ready_event.set()

        # This thread cannot be closed because otherwise the `kill_itself_when_parent_died`
        # function in scheduler.py will kill the scheduler.
        while True:
            time.sleep(30 * 24 * 3600)

    def _broadcast_worker_ports(
        self, server_args: ServerArgs, worker_ports: list[int] | None = None
    ) -> list[int]:
        """Broadcast worker ports from node 0 to all other nodes.

        Node 0 acts as the server, waiting for all other nodes to connect and
        sending them the pre-allocated worker ports. Other nodes act as clients,
        connecting to node 0 to receive their copy of the worker ports.

        Args:
            server_args: Server arguments containing node configuration.
            worker_ports: Pre-allocated worker ports to broadcast.

        Returns:
            List of worker ports (same on all nodes after broadcast).
        """
        is_joiner = get_exec().moe.is_ep_scale_joiner
        if get_parallel().dist_init_addr is None or is_joiner:
            na = NetworkAddress(
                get_serving().host or "127.0.0.1",
                get_serving().port + DP_ATTENTION_HANDSHAKE_PORT_DELTA,
            )
        else:
            na = NetworkAddress.parse(get_parallel().dist_init_addr)
            na = NetworkAddress(na.host, na.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA)
        endpoint = na.to_tcp()

        if get_parallel().node_rank == 0:
            # Node 0: Broadcast worker ports to all other nodes
            return self._broadcast_ports_as_server(
                endpoint, get_parallel().nnodes - 1, worker_ports
            )
        else:
            # Other nodes: Receive worker ports from node 0
            return self._receive_ports_as_client(endpoint).worker_ports

    @staticmethod
    def _make_worker_port_handshake(worker_ports: list[int]) -> WorkerPortHandshake:
        parallel = get_parallel()
        return WorkerPortHandshake(
            worker_ports=worker_ports,
            attn_tp_size=parallel.attn_tp_size,
            attn_cp_size=parallel.attn_cp_size,
        )

    def _broadcast_ports_as_server(
        self, endpoint: str, expected_clients: int, worker_ports: list[int]
    ) -> list[int]:
        """Broadcast worker ports to all client nodes."""
        logger.debug(f"Broadcasting worker ports to {expected_clients} client nodes")
        logger.debug(f"Worker ports: {worker_ports}")
        handshake = self._make_worker_port_handshake(worker_ports)

        rep_socket = get_zmq_socket(self.context, zmq.REP, endpoint, True)

        try:
            connected_clients = 0
            while connected_clients < expected_clients:
                # Wait for client handshake
                client_rank = sock_recv(rep_socket)
                logger.debug(f"Received handshake from node {client_rank}")

                # Send worker ports to client
                sock_send(rep_socket, wrap_as_pickle(handshake))
                connected_clients += 1
                logger.debug(
                    f"Sent worker ports to {connected_clients}/{expected_clients} nodes"
                )

            logger.debug("Worker port broadcast completed")
            return worker_ports
        finally:
            if get_exec().moe.elastic_ep_backend is None:
                rep_socket.close()
            else:
                threading.Thread(
                    target=self._reply_ports_as_server,
                    args=(rep_socket, handshake),
                    daemon=True,
                ).start()

    def _reply_ports_as_server(
        self, rep_socket: zmq.Socket, handshake: WorkerPortHandshake
    ):
        """Serve pre-bound worker ports and topology to elastic joiners."""
        while True:
            try:
                client_rank = sock_recv(rep_socket)
            except Exception:
                logger.exception(
                    "Failed to recv/decode handshake in reply thread; continue"
                )
                continue
            logger.debug(f"Received handshake from node {client_rank}")

            # Send worker ports to client
            sock_send(rep_socket, wrap_as_pickle(handshake))
            logger.debug(f"Sent worker ports to node {client_rank}")

    def _receive_ports_as_client(self, endpoint: str) -> WorkerPortHandshake:
        """Receive worker ports from the server node."""
        logger.debug("Connecting to node 0 to receive worker ports")
        node_rank = get_parallel().node_rank

        req_socket = get_zmq_socket(self.context, zmq.REQ, endpoint, False)
        req_socket.setsockopt(zmq.RCVTIMEO, 600 * 1000)  # 10 minute timeout
        req_socket.setsockopt(zmq.SNDTIMEO, 600 * 1000)

        try:
            # Send handshake with our node rank
            sock_send(req_socket, wrap_as_pickle(str(node_rank)))

            # Receive worker ports
            handshake = sock_recv(req_socket)
            if not isinstance(handshake, WorkerPortHandshake):
                raise RuntimeError("Invalid worker-port handshake from node 0")
            logger.debug(
                f"Received {len(handshake.worker_ports)} worker ports from node 0"
            )
            return handshake
        except zmq.Again:
            logger.error("Timeout waiting for worker ports from node 0")
            raise RuntimeError(
                "Failed to receive worker ports from node 0 within timeout"
            )
        finally:
            req_socket.close()

    def launch_dp_attention_schedulers(
        self, server_args: ServerArgs, port_args: PortArgs
    ):
        if get_parallel().dist_init_addr is None:
            bind_host = "127.0.0.1"
        else:
            bind_host = NetworkAddress.parse(get_parallel().dist_init_addr).host

        worker_ports = []
        if get_exec().moe.is_ep_scale_joiner:
            # Scale joiners connect to their pre-bound primary worker sockets.
            primary = NetworkAddress.parse(get_parallel().dist_init_addr)
            primary_endpoint = NetworkAddress(
                primary.host, primary.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA
            ).to_tcp()
            handshake = self._receive_ports_as_client(primary_endpoint)
            parallel = get_parallel()
            validate_matching_attention_topology(
                primary_attn_tp_size=handshake.attn_tp_size,
                primary_attn_cp_size=handshake.attn_cp_size,
                joining_attn_tp_size=parallel.attn_tp_size,
                joining_attn_cp_size=parallel.attn_cp_size,
            )
            primary_replica_size = handshake.attn_tp_size * handshake.attn_cp_size
            offset = physical_ep_rank_to_dp_rank(
                parallel.ep_join_rank_offset,
                primary_replica_size,
            )
            broadcasted_ports = handshake.worker_ports[
                offset : offset + parallel.num_dp_ranks
            ]
            if len(broadcasted_ports) != parallel.num_dp_ranks:
                raise ValueError(
                    "Primary has insufficient reserved attention-DP worker ports "
                    f"for join offset {parallel.ep_join_rank_offset} "
                    f"(requested {parallel.num_dp_ranks}, got "
                    f"{len(broadcasted_ports)})."
                )
        elif get_parallel().node_rank == 0:
            # Elastic primaries reserve sockets for the maximum DP size.
            bind_count = (
                self.max_dp_size
                if get_exec().moe.elastic_ep_backend is not None
                else get_parallel().num_dp_ranks
            )
            for slot in range(bind_count):
                worker_port, worker_socket = get_zmq_socket_on_host(
                    self.context, zmq.PUSH, host=bind_host
                )
                worker_ports.append(worker_port)
                self.workers[slot] = worker_socket
                logger.debug(
                    "Assigned port %s to worker slot %s on host %s",
                    worker_port,
                    slot,
                    bind_host,
                )
            broadcasted_ports = self._broadcast_worker_ports(server_args, worker_ports)
        else:
            broadcasted_ports = self._broadcast_worker_ports(server_args, None)

        self.launch_tensor_parallel_group(
            server_args, port_args, 0, None, broadcasted_ports
        )

    def launch_tensor_parallel_group(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int | None,
        worker_ports: list[int] | None = None,
    ):
        if not get_parallel().attn_dp_enabled:
            logger.info(f"Launch DP{dp_rank} starting at GPU #{base_gpu_id}.")

        prelaunched = self.prelaunched_schedulers
        if prelaunched is None:
            memory_saver_adapter = TorchMemorySaverAdapter.create(
                enable=get_exec().features.enable_memory_saver
            )

        scheduler_pipe_readers = []

        pp_size_per_node = max(get_parallel().pp_size // get_parallel().nnodes, 1)
        nnodes_per_pp_rank = max(get_parallel().nnodes // get_parallel().pp_size, 1)
        pp_rank_range = range(
            pp_size_per_node * (get_parallel().node_rank // nnodes_per_pp_rank),
            pp_size_per_node * (get_parallel().node_rank // nnodes_per_pp_rank + 1),
        )

        nnodes_per_tp_group = nnodes_per_pp_rank
        tp_size_per_node = get_parallel().tp_size // nnodes_per_tp_group
        if get_exec().moe.is_ep_scale_joiner:
            # Scale joiners enumerate their full local TP span.
            tp_rank_range = range(get_parallel().tp_size)
            tp_size_per_node = get_parallel().tp_size
        else:
            tp_rank_range = range(
                tp_size_per_node * (get_parallel().node_rank % nnodes_per_tp_group),
                tp_size_per_node * (get_parallel().node_rank % nnodes_per_tp_group + 1),
            )

        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                rank_port_args = port_args

                if get_parallel().attn_dp_enabled:
                    # dp attention has different sharding logic
                    _, _, dp_rank, _ = compute_dp_attention_world_info(
                        tp_rank,
                        get_parallel().tp_size,
                        get_parallel().attn_dp_size,
                        get_parallel().attn_cp_size,
                    )
                    # compute zmq ports for this dp rank
                    rank_port_args = PortArgs.init_new(
                        server_args, dp_rank, worker_ports
                    )
                    if get_exec().moe.is_ep_scale_joiner:
                        # Scale-joiner outputs return through the primary tokenizer.
                        primary_addr = NetworkAddress.parse(
                            get_parallel().dist_init_addr
                        )
                        primary_port_base = primary_addr.port + 1
                        rank_port_args.tokenizer_ipc_name = NetworkAddress(
                            primary_addr.host, primary_port_base
                        ).to_tcp()
                        rank_port_args.detokenizer_ipc_name = NetworkAddress(
                            primary_addr.host, primary_port_base + 1
                        ).to_tcp()
                    # Data parallelism reuses the tensor parallelism group,
                    # so all dp ranks should use the same nccl port.
                    rank_port_args.nccl_port = port_args.nccl_port
                    rank_port_args.instance_id = port_args.instance_id

                # Derive the child's EP rank for its display label.
                moe_ep_rank = (
                    tp_rank
                    % (get_parallel().tp_size // get_parallel().moe_dp_size)
                    // (
                        get_parallel().tp_size
                        // get_parallel().moe_dp_size
                        // get_parallel().ep_size
                    )
                )

                # Scheduler internals use local ranks; logs use global ranks.
                offset = get_parallel().ep_join_rank_offset
                dp_offset = physical_ep_rank_to_dp_rank(offset, self.attn_replica_size)
                display_tp_rank = tp_rank + offset
                display_moe_ep_rank = moe_ep_rank + offset
                display_dp_rank = dp_rank + dp_offset if dp_rank is not None else None

                display_ranks = (display_tp_rank, display_dp_rank, display_moe_ep_rank)
                ranks = (tp_rank, pp_rank, dp_rank)
                if prelaunched is not None:
                    _, reader = prelaunched[pp_rank, tp_rank]
                    reader.send((server_args, rank_port_args, ranks, display_ranks))
                else:
                    gpu_id = (
                        get_device().base_gpu_id
                        + base_gpu_id
                        + ((pp_rank % pp_size_per_node) * tp_size_per_node)
                        + (tp_rank % tp_size_per_node) * get_device().gpu_id_step
                    )
                    with self.env_lock, maybe_reindex_device_id(gpu_id) as gpu_id:
                        reader, writer = mp.Pipe(duplex=False)
                        proc = mp.Process(
                            target=self.run_scheduler_process_func,
                            args=(
                                server_args,
                                rank_port_args,
                                gpu_id,
                                *ranks,
                                writer,
                                *display_ranks,
                            ),
                        )
                        with (
                            memory_saver_adapter.configure_subprocess(),
                            numa_utils.configure_subprocess(server_args, gpu_id),
                        ):
                            proc.start()
                        self.scheduler_procs.append(proc)
                scheduler_pipe_readers.append(reader)

        # Wait for model to finish loading
        scheduler_info = []
        for i in range(len(scheduler_pipe_readers)):
            scheduler_info.append(scheduler_pipe_readers[i].recv())

        # Pure-DP TP groups launch concurrently. Their ready replies contain
        # only publishers owned by schedulers on this node.
        with self.env_lock:
            self.local_kv_event_sources.extend(
                source
                for info in scheduler_info
                for source in info.get("kv_event_sources", [])
            )

        self.max_total_num_tokens = scheduler_info[0]["max_total_num_tokens"]
        self.max_req_input_len = scheduler_info[0]["max_req_input_len"]
        self.supports_encoder_swa_replay_images = scheduler_info[0].get(
            "supports_encoder_swa_replay_images"
        )
        self.startup_time = aggregate_scheduler_startup_times(
            info.get("startup_time") for info in scheduler_info
        )

    def dispatch_health_check(self, req: Req) -> None:
        # This policy routes by request metadata, not shared load-balancing state.
        if self.load_balance_method == LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM:
            self.follow_bootstrap_room_scheduler(req)
            return

        if self.maybe_external_dp_rank_routing(req):
            return

        active = self._active_workers
        if not active:
            raise RuntimeError("No active DP workers are available for health checks.")

        slot = active[self.health_round_robin_counter % len(active)]
        self.health_round_robin_counter = (self.health_round_robin_counter + 1) % len(
            active
        )
        logger.debug(f"Choose worker {slot} for health check")
        sock_send(self.workers[slot], req)

    def maybe_external_dp_rank_routing(self, req: Req):
        if req.routed_dp_rank is not None:
            rank = req.routed_dp_rank
            if (
                rank < 0
                or rank >= len(self.workers)
                or rank not in self._active_workers
                or self.workers[rank] is None
            ):
                raise ValueError(f"DP rank {rank} is not active.")
            logger.debug(f"Direct routing to DP rank {rank}")
            sock_send(self.workers[rank], req)
            return True
        return False

    def round_robin_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        active = self._active_workers
        if not active:
            raise RuntimeError("No active DP workers are available for routing.")
        attempts = 0
        while attempts < len(active):
            slot = active[self.round_robin_counter % len(active)]
            self.round_robin_counter = (self.round_robin_counter + 1) % len(active)
            if self.status[slot]:
                logger.debug(f"Choose worker {slot}")
                sock_send(self.workers[slot], req)
                return
            attempts += 1
        raise RuntimeError(
            f"Cannot route request: all {len(active)} active DP workers "
            "are unavailable."
        )

    def follow_bootstrap_room_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        assert req.bootstrap_room is not None, (
            "req.bootstrap_room should not be None. Do not send requests directly to "
            "prefill or decode instances; send to the router instead."
        )
        target_rank = req.bootstrap_room % len(self.workers)
        sock_send(self.workers[target_rank], req)

    def total_requests_scheduler(self, req: Req):
        """Reserve and send req to the rank with the fewest requests.

        Args:
            req: Tokenized request to dispatch.
        Returns:
            None.
        """
        if self.maybe_external_dp_rank_routing(req):
            return
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS)
        req.dp_budget_ticket = self.dp_budget.ticket(target_worker)
        sock_send(self.workers[target_worker], req)

    def total_tokens_scheduler(self, req: Req):
        """Reserve and send req to the rank with the fewest tokens.

        Args:
            req: Tokenized request whose input length estimates its token load.
        Returns:
            None.
        """
        if self.maybe_external_dp_rank_routing(req):
            return
        estimated_tokens = len(req.input_ids)
        target_worker = self.dp_budget.dispatch(
            LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=estimated_tokens
        )
        req.dp_budget_ticket = self.dp_budget.ticket(target_worker)
        sock_send(self.workers[target_worker], req)

    def adaptive_scheduler(self, req: Req):
        self.adaptive.submit(req)

    def _send_reconciliation(self, rank, pending):
        # Must follow the original frame on the same per-rank FIFO. Never
        # resend the payload or broadcast a RID prefix to other ranks.
        marker = AbortReq(
            rid=pending.rid,
            abort_message="DP delivery uncertain",
            reconcile_ticket=pending.ticket,
            reconcile_previous_tokens=pending.previous_tokens,
        )
        sock_send(self.workers[rank], marker, flags=zmq.NOBLOCK)

    def _cancel_unbound_prefill(self, req):
        if (
            self.prefill_cancel is not None
            and getattr(req, "bootstrap_room", None) is not None
        ):
            from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST

            try:
                queued = (
                    req.bootstrap_host != FAKE_BOOTSTRAP_HOST
                    and self.prefill_cancel.submit(req)
                )
            except Exception:
                logger.exception("Unable to queue unbound prefill cancellation")
                queued = False
            if queued:
                self.adaptive.stats["prefill_cancel_enqueued"] += 1
            else:
                self.adaptive.stats["prefill_cancel_unavailable"] += 1
                self.adaptive.stats["prefill_cancel_dropped"] += 1

    def _send_rejection(self, reply, attempt=0):
        try:
            sock_send(self.adaptive_replies, reply, flags=zmq.NOBLOCK)
            return
        except (OSError, zmq.ZMQError) as exc:
            if getattr(exc, "errno", None) in (zmq.ETERM, zmq.ENOTSOCK):
                raise
            self.adaptive.stats["rejection_reply_failed"] += 1
            if not hasattr(self, "_pending_replies"):
                self._pending_replies = deque()
            if attempt < 6 and len(self._pending_replies) < 256:
                due = time.monotonic() + 0.01 * (2**attempt)
                self._pending_replies.append((due, reply, attempt + 1))
                self.adaptive.stats["rejection_reply_pending"] = len(
                    self._pending_replies
                )
                return
            logger.exception(
                "Exhausted adaptive reply retries or backlog for %s", reply.rid
            )
        except (
            ValueError,
            TypeError,
            OverflowError,
            pickle.PicklingError,
            msgspec.EncodeError,
        ):
            logger.exception("Cannot encode adaptive reply for %s", reply.rid)
        self.adaptive.stats["rejection_reply_dropped"] += 1

    def _retry_replies(self):
        pending = getattr(self, "_pending_replies", None)
        if not pending:
            return
        now = time.monotonic()
        for _ in range(len(pending)):
            due, reply, attempt = pending.popleft()
            if now < due:
                pending.append((due, reply, attempt))
            else:
                self._send_rejection(reply, attempt)
        self.adaptive.stats["rejection_reply_pending"] = len(pending)

    def _reject_adaptive(self, req, message, status):
        # P notification happens once. Retrying the HTTP worker response
        # must never re-run cancellation or keep the request body alive.
        if getattr(req, "dp_budget_ticket", None) is None:
            self._cancel_unbound_prefill(req)
        self._send_rejection(
            AbortReq(
                rid=req.rid,
                http_worker_ipc=req.http_worker_ipc,
                abort_message=message,
                finished_reason={
                    "type": "abort",
                    "message": message,
                    "status_code": status,
                },
            ),
        )
        try:
            req.time_stats.set_dp_dispatch_finish_time()
        except Exception:
            logger.exception("Could not finish adaptive rejection trace")

    def _send_adaptive(self, rank, req):
        stats = req.time_stats
        try:
            req.time_stats = wrap_as_pickle(stats)
            frame = encode_ipc_message(req)
        except (MemoryError, RecursionError):
            raise
        except Exception as exc:
            logger.exception("Could not encode adaptive request for rank %d", rank)
            raise DispatchNotSent from exc
        finally:
            req.time_stats = stats
        try:
            self.workers[rank].send(frame, flags=zmq.NOBLOCK)
        except zmq.Again as exc:
            raise DispatchNotSent from exc
        # The send committed the ticket. A tracing error must never rewind it.
        try:
            stats.set_dp_dispatch_finish_time()
        except Exception:
            logger.exception("Could not finish adaptive dispatch trace")

    def _adaptive_event_loop(self):
        # A wakeup without tokenizer traffic must still dispatch queued work.
        # Bound the receive burst so an always-readable socket cannot starve it.
        adaptive = self.adaptive
        while True:
            self.soft_watchdog.feed()
            # read_all also drains the owning ZMQ socket in multi-node mode.
            self._retry_replies()
            adaptive.drain()
            if not self.recv_from_tokenizer.poll(
                1 if adaptive.queue else 10, zmq.POLLIN
            ):
                continue
            for _ in range(32):
                try:
                    req = sock_recv(self.recv_from_tokenizer, flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                # Cancel unbound RIDs locally. The normal control broadcast
                # remains necessary for any siblings already owned by a rank.
                if isinstance(req, AbortReq):
                    adaptive.cancel(req)
                elif adaptive.queue and isinstance(
                    req,
                    (
                        io_struct.BlockReqInput,
                        io_struct.FlushCacheReqInput,
                        io_struct.ClearHiCacheReqInput,
                        io_struct.AttachHiCacheStorageReqInput,
                        io_struct.DetachHiCacheStorageReqInput,
                        io_struct.PauseGenerationReqInput,
                        io_struct.PauseContinueBroadcastReq,
                        io_struct.BeginWeightUpdateReqInput,
                        io_struct.EndWeightUpdateReqInput,
                        io_struct.UpdateWeightFromDiskReqInput,
                        io_struct.UpdateWeightsFromTensorReqInput,
                        io_struct.UpdateWeightsFromDistributedReqInput,
                        io_struct.UpdateWeightsFromIPCReqInput,
                        io_struct.UpdateWeightVersionReqInput,
                        io_struct.ReleaseMemoryOccupationReqInput,
                        io_struct.UnloadLoRAAdapterReqInput,
                        io_struct.CloseSessionReqInput,
                        io_struct.PdRoleSwitchReqInput,
                        io_struct.ShutdownReq,
                    ),
                ):
                    # Only state transitions require a FIFO barrier. Queries,
                    # profiling and unknown controls must not expire requests.
                    adaptive.drain(force=True, control=True)
                self._request_dispatcher(req)

    def event_loop(self):
        if self.adaptive is not None:
            return self._adaptive_event_loop()
        while True:
            self.soft_watchdog.feed()
            self._drain_load_snapshot_if_due()
            while True:
                self.soft_watchdog.feed()
                try:
                    recv_req = sock_recv(self.recv_from_tokenizer, flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                self._request_dispatcher(recv_req)


def run_scheduler_process_with_init_pipe(
    run_scheduler_process_func: Callable, pipe: Connection, gpu_id: int
):
    # Unpickling the callable imports the scheduler before waiting for DP setup.
    kill_itself_when_parent_died()
    try:
        server_args, port_args, ranks, display_ranks = pipe.recv()
        run_scheduler_process_func(
            server_args, port_args, gpu_id, *ranks, pipe, *display_ranks
        )
    finally:
        pipe.close()


def run_data_parallel_controller_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
    run_scheduler_process_func: Callable | None = None,
    prelaunched_schedulers: dict[tuple[int, int], tuple[int, Connection]] | None = None,
):
    setproctitle.setproctitle("sglang::data_parallel_controller")
    faulthandler.enable()
    kill_itself_when_parent_died()
    parent_process = psutil.Process().parent()

    if prelaunched_schedulers is None and run_scheduler_process_func is None:
        from sglang.srt.managers.scheduler import run_scheduler_process

        run_scheduler_process_func = run_scheduler_process

    load_plugins()
    # This process reads the config namespaces before spawning schedulers.
    publish(server_args, role="dp_controller")
    configure_logger(server_args)
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        thread_label = "DP Controller"
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill DP Controller"
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode DP Controller"
        trace_set_thread_info(thread_label)

    try:
        controller = DataParallelController(
            server_args, port_args, run_scheduler_process_func, prelaunched_schedulers
        )
        scheduler_pids = (
            [pid for pid, _ in prelaunched_schedulers.values()]
            if prelaunched_schedulers is not None
            else [proc.pid for proc in controller.scheduler_procs if proc is not None]
        )
        init_info = {
            "status": "ready",
            "max_total_num_tokens": controller.max_total_num_tokens,
            "max_req_input_len": controller.max_req_input_len,
            "startup_time": controller.startup_time,
            "supports_encoder_swa_replay_images": (
                controller.supports_encoder_swa_replay_images
            ),
            SCHEDULER_PIDS_ARG: scheduler_pids,
        }
        if get_serving().grpc_port is not None and not (
            get_serving().smg_grpc_mode or get_serving().grpc_mode
        ):
            init_info["kv_event_sources"] = sorted(
                controller.local_kv_event_sources, key=lambda source: source["dp_rank"]
            )
        pipe_writer.send(init_info)
        # The primary owns routing for the expanded scheduler set.
        if get_parallel().node_rank == 0 and not get_exec().moe.is_ep_scale_joiner:
            controller.event_loop()
        if prelaunched_schedulers is not None:
            # The launcher owns these processes. Their pipes close when they exit.
            wait([pipe for _, pipe in prelaunched_schedulers.values()])
        for proc in controller.scheduler_procs:
            proc.join()
            logger.error(
                f"Scheduler or DataParallelController {proc.pid} terminated with {proc.exitcode}"
            )
    except Exception:
        traceback = get_exception_traceback()
        logger.error(f"DataParallelController hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)

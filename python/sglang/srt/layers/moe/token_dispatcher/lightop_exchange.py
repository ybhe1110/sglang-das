# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Single-host, paired LightOp exchange for Humming W4A8 Decode.

The eight ranks agree on the wire format in eager warm-up. Keep one workspace
per coordinator until graph teardown. A rank with no local tokens still owns
experts, so it must participate in both operations on every step.
"""

import inspect
import logging
import socket

logger = logging.getLogger(__name__)

_HIDDEN = 5120
_DEFAULT_CAPACITY = 128
_BS32_CAPACITY = 192


def _probe(device):
    import torch
    from lightop import op
    from lightop.communication import MoeInt8Exchange

    # Check both the Python API and the compiled ABI: older wheels expose the
    # same symbol names but their IPC layout supports only 4096-wide rows.
    for name in (
        "moe_int8_dispatch_workspace_bytes",
        "moe_int8_dispatch",
        "moe_int8_combine_compact",
    ):
        if not callable(getattr(op, name, None)):
            raise TypeError(f"Missing LightOp binding: {name}")
    inspect.signature(MoeInt8Exchange).bind(
        None, _DEFAULT_CAPACITY, device, control_group=None, hidden_size=_HIDDEN
    )
    for name, nargs in (("dispatch", 4), ("combine", 2), ("close", 1)):
        inspect.signature(getattr(MoeInt8Exchange, name)).bind(*([None] * nargs))
    page_bytes = op.moe_int8_dispatch_workspace_bytes(_HIDDEN)
    if type(page_bytes) is not int or page_bytes <= 0:
        raise ValueError("Missing LightOp 5120-wide workspace")
    if torch.cuda.get_device_properties(device).warp_size != 64:
        raise ValueError("The paired exchange requires wave64")
    return MoeInt8Exchange, (socket.gethostname(), _HIDDEN, page_bytes)


class ExchangePool:
    """One IPC allocation shared by sequential target layers, never by draft."""

    def __init__(self, owner, device, gather, probe=_probe):
        self.group = owner.device_group
        self.control = owner.cpu_group
        self.device = device
        self.gather = gather
        self.exchange = None
        self.capacity = None
        self.pending = None
        self.closed = False
        try:
            self.factory, capability = probe(device)
        except (
            ImportError,
            AttributeError,
            RuntimeError,
            TypeError,
            ValueError,
            OSError,
        ) as exc:
            logger.warning("LightOp MoE exchange unavailable: %s", exc)
            self.factory = capability = None
        votes = self._votes((self.group.rank(), capability))
        if capability is None or votes != [(i, capability) for i in range(8)]:
            logger.warning("Keeping DeepEP: incompatible LightOp ranks or IPC layout")
            self.factory = None
        # Older wheels expose the same API but can only reserve 128 rows.
        self.max_capacity = getattr(
            inspect.getmodule(self.factory), "_MAX_CAPACITY", _DEFAULT_CAPACITY
        )

    def _votes(self, local):
        votes = [None] * self.group.size()
        self.gather(votes, local, group=self.control)
        return votes

    def select(self, layer_id, capacity, eligible):
        """Once per dispatcher, before any rank enters a device collective."""
        if self.factory is None:
            return None
        if self.closed or self.pending is not None:
            raise RuntimeError("Closed or busy LightOp MoE exchange")
        # BS32 needs 32 * 6 verify rows per rank. All layers sharing this
        # workspace must agree on its stride, including during graph replay.
        eligible = (
            eligible
            and capacity in (_DEFAULT_CAPACITY, _BS32_CAPACITY)
            and capacity <= self.max_capacity
            and (self.capacity is None or capacity == self.capacity)
        )
        proposal = (layer_id, capacity, bool(eligible))
        votes = self._votes(proposal)
        if any(v[0] != layer_id for v in votes):
            raise RuntimeError("Ranks disagree on MoE layer order")
        if not eligible or any(v != proposal for v in votes):
            logger.warning("Keeping DeepEP for incompatible MoE layer %s", layer_id)
            return None
        if self.exchange is None:
            # Once IPC construction starts there can be no rank-local fallback.
            self.exchange = self.factory(
                self.group,
                capacity,
                self.device,
                control_group=self.control,
                hidden_size=_HIDDEN,
            )
            self.capacity = capacity
            logger.info(
                "Using paired LightOp INT8 exchange for Humming W4A8 "
                "(EP8, local experts=48, topk=6, hidden=%d, capacity=%d)",
                _HIDDEN,
                capacity,
            )
        return self

    def dispatch(self, layer, stream, x, ids, weights):
        if self.closed or self.pending is not None:
            raise RuntimeError("Closed or busy LightOp MoE exchange")
        # Keep the original routes alive and verify their identity at combine.
        # LightOp also retains any contiguous copies until its matching combine.
        self.pending = (layer, stream, ids, weights)
        return self.exchange.dispatch(
            x.contiguous(), ids.contiguous(), weights.float().contiguous()
        )

    def combine(self, layer, stream, down, ids, weights):
        if self.pending is None:
            raise RuntimeError("LightOp MoE combine without dispatch")
        owner, dispatch_stream, dispatch_ids, dispatch_weights = self.pending
        if (
            layer is not owner
            or stream != dispatch_stream
            or ids is not dispatch_ids
            or weights is not dispatch_weights
        ):
            raise RuntimeError("LightOp MoE combine changed layer, stream or routes")
        # No repack: the masked Humming down projection writes the exact BF16
        # [48, 8 * capacity, 5120] layout expected by the compact combine.
        result = self.exchange.combine(down)
        self.pending = None
        return result

    def close(self):
        if self.pending is not None:
            raise RuntimeError("Cannot close an outstanding LightOp exchange")
        if self.exchange is not None:
            self.exchange.close()
            self.exchange = None
        self.closed = True


class StreamCompletion:
    """DeepEP hook interface for work enqueued entirely on the caller stream."""

    def __init__(self, device_module):
        self.device_module = device_module
        self.stream = device_module.current_stream().cuda_stream

    @classmethod
    def after_producer(cls, device_module, ready_event):
        if ready_event is None:
            raise RuntimeError("LightOp combine requires the W4A8 producer event")
        device_module.current_stream().wait_event(ready_event)
        return cls(device_module)

    def current_stream_wait(self):
        if self.stream != self.device_module.current_stream().cuda_stream:
            raise RuntimeError("LightOp MoE completion changed streams")

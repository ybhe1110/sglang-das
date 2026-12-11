"""Take one scheduler-owned sample and isolate failures of independent sinks."""

import logging
import time

logger = logging.getLogger(__name__)


def publish_load_snapshot(
    *, writer, collector, sample, attach_budget, force=False, runtime_state=None
):
    write_due = writer is not None
    if writer is not None and not force:
        writer.publish_counter += 1
        write_due = writer.publish_counter >= writer.publish_interval
    collect_due = collector is not None and collector.dp_load_due()
    if not write_due and not collect_due:
        return None
    if write_due:
        writer.publish_counter = 0
    try:
        sampled_at = time.monotonic()
        load = sample()
        attach_budget(load)
    except Exception as error:
        logger.warning("load snapshot sampling failed: %s", error)
        return None
    if write_due:
        try:
            writer.write(load)
        except Exception as error:
            logger.warning("load snapshot writer failed: %s", error)
    if collect_due:
        try:
            collector.publish_dp_load(load, sampled_at=sampled_at)
        except Exception as error:
            logger.warning("DP state sample publication failed: %s", error)
    if collect_due and runtime_state is not None:
        try:
            collector.publish_runtime_state(runtime_state(), sampled_at=sampled_at)
        except Exception as error:
            logger.warning("runtime state publication failed: %s", error)
    return load

"""
watchdog.py

Pure‑function implementation of a checkpoint‑cadence‑aware watchdog for long
machine‑learning training jobs.  All functions are deterministic, side‑effect
free and use only the Python standard library.

The design mirrors a real‑world scenario where a 50‑epoch voice‑synthesis
training run writes a checkpoint only on even epochs (≈ every 65 minutes).
A naïve watchdog that fires after 30 minutes of “no new checkpoint” would
raise false alarms, while the watchdog process itself can die without the
training job stopping.  The functions below let a caller reason about the
expected schedule, parse progress logs and produce a human‑readable verdict.

Typical usage:


```python
from watchdog import (
    expected_checkpoint_times,
    next_expected_checkpoint,
    parse_log_progress,
    assess,
    summarize_schedule,
)

# 1️⃣  Build the schedule.
schedule = expected_checkpoint_times(
    total_epochs=50,
    checkpoint_every=2,
    seconds_per_epoch=32.5 * 60,
    started_ts=1_700_000_000.0,
)

# 2️⃣  Parse a (partial) log file.
last_epoch, last_ts = parse_log_progress(log_lines)

# 3️⃣  Ask the watchdog for a verdict.
verdict = assess(
    total_epochs=50,
    checkpoint_every=2,
    seconds_per_epoch=32.5 * 60,
    started_ts=1_700_000_000.0,
    last_checkpoint_epoch=last_epoch,
    last_checkpoint_ts=last_ts,
    job_alive=True,
    monitor_last_heartbeat_ts=1_700_003_600.0,
    now_ts=time.time(),
)
print(verdict["message"])

```
"""

from __future__ import annotations

import re
import math
from typing import List, Tuple, Optional, Dict, Iterable

# --------------------------------------------------------------------------- #
# 1. Expected checkpoint schedule
# --------------------------------------------------------------------------- #
def expected_checkpoint_times(
    total_epochs: int,
    checkpoint_every: int,
    seconds_per_epoch: float,
    started_ts: float,
) -> List[Tuple[int, float]]:
    """
    Return a list ``[(epoch, expected_ts), …]`` for every epoch at which a
    checkpoint *should* be written.

    * ``epoch`` – the epoch number (1‑based) that is a multiple of
      ``checkpoint_every`` and does not exceed ``total_epochs``.
    * ``expected_ts`` – wall‑clock time when the checkpoint is expected,
      calculated as ``started_ts + epoch * seconds_per_epoch``.

    Parameters
    ----------
    total_epochs:
        Total number of epochs the job will run (≥ 1).
    checkpoint_every:
        Interval between checkpoints (≥ 1).  A value of ``2`` means “only on
        even epochs”.
    seconds_per_epoch:
        Approximate duration of a single epoch; must be > 0.
    started_ts:
        Unix timestamp (seconds) when the training started.

    Raises
    ------
    ValueError
        If any of the validation rules are violated.
    """
    if total_epochs < 1:
        raise ValueError("total_epochs must be >= 1")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")
    if seconds_per_epoch <= 0:
        raise ValueError("seconds_per_epoch must be > 0")

    checkpoints: List[Tuple[int, float]] = []
    for epoch in range(checkpoint_every, total_epochs + 1, checkpoint_every):
        expected_ts = started_ts + epoch * seconds_per_epoch
        checkpoints.append((epoch, expected_ts))
    return checkpoints


# --------------------------------------------------------------------------- #
# 2. Next expected checkpoint after a given epoch
# --------------------------------------------------------------------------- #
def next_expected_checkpoint(
    total_epochs: int,
    checkpoint_every: int,
    seconds_per_epoch: float,
    started_ts: float,
    last_checkpoint_epoch: int,
    now_ts: float,
) -> Optional[Tuple[int, float]]:
    """
    Return the *earliest* checkpoint (epoch, expected_ts) that is strictly
    greater than ``last_checkpoint_epoch``.  If the training is already
    finished (``last_checkpoint_epoch`` ≥ ``total_epochs``) or there is no
    later checkpoint, ``None`` is returned.

    The ``now_ts`` argument is accepted for API symmetry – it is not used
    for the calculation itself.
    """
    if last_checkpoint_epoch >= total_epochs:
        return None

    # The first candidate epoch after the last known checkpoint.
    # Round up to the next multiple of ``checkpoint_every``.
    # NOTE: ``last_checkpoint_epoch`` is -1 when no checkpoint has been seen
    # yet (see parse_log_progress); floor division would then yield epoch 0,
    # which does not exist (epochs are 1-based), so clamp to the first real
    # checkpoint epoch.
    next_multiple = (
        ((last_checkpoint_epoch // checkpoint_every) + 1) * checkpoint_every
    )
    if next_multiple < checkpoint_every:
        next_multiple = checkpoint_every
    if next_multiple > total_epochs:
        return None

    expected_ts = started_ts + next_multiple * seconds_per_epoch
    return (next_multiple, expected_ts)


# --------------------------------------------------------------------------- #
# 3. Log parsing
# --------------------------------------------------------------------------- #
_EPOCH_PATTERNS = [
    re.compile(r"epoch\s+(\d+)\s*/\s*\d+", re.IGNORECASE),
    re.compile(r"epoch\s*=\s*(\d+)", re.IGNORECASE),
    re.compile(r"\[epoch\s+(\d+)\]", re.IGNORECASE),
    re.compile(r"epoch\s+(\d+)", re.IGNORECASE),  # plain 'epoch 12 ...' fallback
]

_TIMESTAMP_PATTERN = re.compile(r"at\s+(\d+(?:\.\d*)?)", re.IGNORECASE)


def parse_log_progress(log_lines: Iterable[str]) -> Tuple[int, Optional[float]]:
    """
    Scan an iterable of log lines and return the highest epoch number that
    appears together with an optional timestamp.

    Supported epoch formats:

    * ``epoch 12/50 …``
    * ``epoch=12 …``
    * ``[epoch 12] …``

    If a line contains a timestamp in the form ``at 1730000000`` (or a
    floating‑point variant), that timestamp is associated with the epoch
    found on the same line.

    Returns
    -------
    (last_epoch, last_ts)
        * ``last_epoch`` – the greatest epoch number seen, or ``-1`` if none.
        * ``last_ts`` – the timestamp associated with that epoch, or ``None``
          when no timestamp could be extracted.
    """
    last_epoch = -1
    last_ts: Optional[float] = None

    for line in log_lines:
        epoch_match = None
        for pat in _EPOCH_PATTERNS:
            epoch_match = pat.search(line)
            if epoch_match:
                break
        if not epoch_match:
            continue

        epoch = int(epoch_match.group(1))
        # Update only if this epoch is newer (or equal but later in the file).
        if epoch >= last_epoch:
            last_epoch = epoch
            ts_match = _TIMESTAMP_PATTERN.search(line)
            if ts_match:
                try:
                    last_ts = float(ts_match.group(1))
                except ValueError:
                    # ignore malformed timestamps
                    pass

    return (last_epoch, last_ts)


# --------------------------------------------------------------------------- #
# 4. Verdict assessment
# --------------------------------------------------------------------------- #
def assess(
    *,
    total_epochs: int,
    checkpoint_every: int,
    seconds_per_epoch: float,
    started_ts: float,
    last_checkpoint_epoch: int,
    last_checkpoint_ts: Optional[float],
    job_alive: bool,
    monitor_last_heartbeat_ts: Optional[float],
    now_ts: float,
    grace_seconds: float = 600.0,
) -> Dict[str, object]:
    """
    Produce a human‑readable verdict about the health of a training job.

    The decision tree (simplified) is:

    1. **Job dead** – ``job_alive`` is ``False`` and the training has not yet
       finished.
    2. **Monitor dead** – the watchdog's own heartbeat is older than
       ``3 * grace_seconds`` *and* the last checkpoint landed within
       ``grace_seconds`` (the job is provably progressing right now, so
       only the monitor can be dead – not the job).
    3. **Stale** – the next expected checkpoint time has passed *plus* the
       grace period.
    4. **Watch** – we are inside the grace window *after* the expected time,
       but the checkpoint has not arrived yet.
    5. **OK** – everything looks fine.

    When training is already complete (``last_checkpoint_epoch`` ≥ ``total_epochs``)
    the verdict is ``ok`` with ``next_epoch`` set to ``None``.
    """
    # Helper values ---------------------------------------------------------
    cadence_interval = checkpoint_every * seconds_per_epoch

    # 0️⃣  Training complete?
    if last_checkpoint_epoch >= total_epochs:
        return {
            "verdict": "ok",
            "next_epoch": None,
            "next_expected_ts": None,
            "seconds_overdue": 0.0,
            "message": "Training finished – all checkpoints received.",
        }

    # 1️⃣  Job dead?
    if not job_alive:
        return {
            "verdict": "job_dead",
            "next_epoch": None,
            "next_expected_ts": None,
            "seconds_overdue": 0.0,
            "message": "Training process appears dead before completion.",
        }

    # 2️⃣  Next checkpoint info
    nxt = next_expected_checkpoint(
        total_epochs,
        checkpoint_every,
        seconds_per_epoch,
        started_ts,
        last_checkpoint_epoch,
        now_ts,
    )
    next_epoch: Optional[int] = nxt[0] if nxt else None
    next_expected_ts: Optional[float] = nxt[1] if nxt else None

    # 3️⃣  Monitor dead?
    monitor_dead = False
    if monitor_last_heartbeat_ts is not None:
        heartbeat_age = now_ts - monitor_last_heartbeat_ts
        if heartbeat_age > 3 * grace_seconds:
            # Determine freshness of the last checkpoint.
            checkpoint_fresh = (
                last_checkpoint_ts is not None
                and (now_ts - last_checkpoint_ts) <= grace_seconds
            )
            if checkpoint_fresh:
                monitor_dead = True

    if monitor_dead:
        return {
            "verdict": "monitor_dead",
            "next_epoch": next_epoch,
            "next_expected_ts": next_expected_ts,
            "seconds_overdue": 0.0,
            "message": "Watchdog heartbeat stale – monitor likely died.",
        }

    # 4️⃣  Stale / Watch / OK
    if next_expected_ts is None:
        # Should not happen because we handled training‑complete earlier,
        # but keep it safe.
        verdict = "ok"
        seconds_overdue = 0.0
        message = "No further checkpoints expected."
    else:
        overdue_seconds = now_ts - (next_expected_ts + grace_seconds)
        if overdue_seconds >= 0:  # boundary inclusive: exactly at expected+grace is stale
            verdict = "stale"
            seconds_overdue = overdue_seconds
            message = (
                f"Checkpoint for epoch {next_epoch} overdue by "
                f"{seconds_overdue:.1f}s."
            )
        elif now_ts >= next_expected_ts:
            # Inside grace window after expected time.
            verdict = "watch"
            seconds_overdue = 0.0
            remaining = (next_expected_ts + grace_seconds) - now_ts
            message = (
                f"Waiting for checkpoint epoch {next_epoch}; "
                f"{remaining:.1f}s left before reporting stale."
            )
        else:
            verdict = "ok"
            seconds_overdue = 0.0
            remaining = next_expected_ts - now_ts
            message = (
                f"All good – next checkpoint (epoch {next_epoch}) expected in "
                f"{remaining:.1f}s."
            )

    return {
        "verdict": verdict,
        "next_epoch": next_epoch,
        "next_expected_ts": next_expected_ts,
        "seconds_overdue": seconds_overdue,
        "message": message,
    }


# --------------------------------------------------------------------------- #
# 5. Schedule summary
# --------------------------------------------------------------------------- #
def summarize_schedule(
    total_epochs: int,
    checkpoint_every: int,
    seconds_per_epoch: float,
    started_ts: float,
) -> Dict[str, object]:
    """
    Return a compact description of the whole checkpoint schedule.

    Keys
    ----
    * ``total_checkpoints`` – number of checkpoints that will be written.
    * ``first_checkpoint_ts`` – expected timestamp of the first checkpoint.
    * ``last_checkpoint_ts`` – expected timestamp of the final checkpoint.
    * ``estimated_finish_ts`` – when the training run should finish.
    """
    if total_epochs < 1:
        raise ValueError("total_epochs must be >= 1")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")
    if seconds_per_epoch <= 0:
        raise ValueError("seconds_per_epoch must be > 0")

    total_checkpoints = total_epochs // checkpoint_every
    # If the last epoch is exactly a checkpoint epoch we count it; otherwise,
    # the floor division already reflects the count.
    first_checkpoint_ts = (
        started_ts + checkpoint_every * seconds_per_epoch
        if total_checkpoints > 0
        else None
    )
    last_checkpoint_epoch = total_checkpoints * checkpoint_every
    last_checkpoint_ts = (
        started_ts + last_checkpoint_epoch * seconds_per_epoch
        if total_checkpoints > 0
        else None
    )
    estimated_finish_ts = started_ts + total_epochs * seconds_per_epoch

    return {
        "total_checkpoints": total_checkpoints,
        "first_checkpoint_ts": first_checkpoint_ts,
        "last_checkpoint_ts": last_checkpoint_ts,
        "estimated_finish_ts": estimated_finish_ts,
    }

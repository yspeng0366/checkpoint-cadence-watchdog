# checkpoint-cadence-watchdog

A checkpoint-cadence-aware watchdog for long ML training jobs — pure functions, stdlib only.

## The problem

A long training run (example: 50 epochs, ~32.5 minutes per epoch) may save a
checkpoint **only on even epochs**, so a new checkpoint lands roughly every
~65 minutes. A naive watchdog that pages after 30 minutes of "no new
checkpoint" fires false alarms all night. Worse, the monitor process itself
can die while the job keeps running — "monitor heartbeat stale" must never be
reported as "job dead".

This shell judges job health against the **expected checkpoint schedule**,
not against a fixed silence timeout.

## What it does

`src/watchdog.py` (pure functions, no I/O, no network, no subprocess):

- `expected_checkpoint_times(total_epochs, checkpoint_every, seconds_per_epoch, started_ts)` — every epoch that is a multiple of `checkpoint_every`, with its expected wall-clock time.
- `next_expected_checkpoint(...)` — the earliest expected checkpoint after the last one received, or `None` when training is complete.
- `parse_log_progress(log_lines)` — latest epoch + timestamp from log lines (`epoch 12/50`, `epoch=12`, `[epoch 12]`, plain `epoch 12`).
- `assess(...)` — verdict, one of:
  - `ok` — next checkpoint not due yet, or training complete.
  - `watch` — inside the grace window after the expected time.
  - `stale` — past expected time + grace (boundary inclusive).
  - `monitor_dead` — monitor heartbeat older than 3× grace **and** a checkpoint landed within grace (the job is provably progressing, so only the monitor is dead).
  - `job_dead` — process gone before training finished.
- `summarize_schedule(...)` — total checkpoints, first/last checkpoint time, estimated finish.

## How it differs from existing training watchdogs

- `vast-watchdog` and `training-watch` detect dead training from **log stalls,
  NaN, OOM, or idle GPU**. This shell detects it from the **expected
  checkpoint cadence** computed from the training config — a different signal,
  and the only one that stays quiet during the long, legitimate gaps between
  sparse checkpoints.
- `savepoint` optimises the checkpoint *interval*; this shell does not touch
  the interval, it only watches the schedule.
- `training-skeleton` is a training harness; this is a watchdog, not a harness.

## Scope (shell)

Pure functions only. No process management, no SSH, no job submission, no
alert delivery — the caller wires `assess()` to its own notifier. See
`config.example.yaml` for the knobs (all numbers in it are examples).

## Usage

```python
from src.watchdog import expected_checkpoint_times, parse_log_progress, assess

schedule = expected_checkpoint_times(
    total_epochs=50, checkpoint_every=2,
    seconds_per_epoch=1950.0, started_ts=1_700_000_000.0,
)
last_epoch, last_ts = parse_log_progress(open("train.log"))
verdict = assess(
    total_epochs=50, checkpoint_every=2, seconds_per_epoch=1950.0,
    started_ts=1_700_000_000.0, last_checkpoint_epoch=last_epoch,
    last_checkpoint_ts=last_ts, job_alive=True,
    monitor_last_heartbeat_ts=1_700_003_600.0, now_ts=1_700_004_000.0,
)
print(verdict["verdict"], verdict["message"])
```

## Tests

```bash
python3 -m unittest discover -s test -v   # 25 tests, stdlib only
```

## License

MIT — see `LICENSE`.

"""
Unittest suite for watchdog.py

All tests rely only on the standard library and run in a deterministic
fashion (no network, no subprocess, no file I/O).  The suite contains more
than eighteen test cases covering validation, schedule computation,
log parsing and the full decision matrix of ``assess``.
"""

import unittest
import math
import os
import sys
import time
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Import the module under test.
import watchdog


class TestExpectedCheckpointTimes(unittest.TestCase):
    def test_even_epoch_checkpoints(self):
        res = watchdog.expected_checkpoint_times(
            total_epochs=5,
            checkpoint_every=2,
            seconds_per_epoch=10.0,
            started_ts=1000.0,
        )
        self.assertEqual(res, [(2, 1020.0), (4, 1040.0)])

    def test_invalid_total_epochs(self):
        with self.assertRaises(ValueError):
            watchdog.expected_checkpoint_times(
                total_epochs=0,
                checkpoint_every=1,
                seconds_per_epoch=1.0,
                started_ts=0.0,
            )

    def test_invalid_checkpoint_every(self):
        with self.assertRaises(ValueError):
            watchdog.expected_checkpoint_times(
                total_epochs=10,
                checkpoint_every=0,
                seconds_per_epoch=1.0,
                started_ts=0.0,
            )

    def test_invalid_seconds_per_epoch(self):
        with self.assertRaises(ValueError):
            watchdog.expected_checkpoint_times(
                total_epochs=10,
                checkpoint_every=1,
                seconds_per_epoch=-5.0,
                started_ts=0.0,
            )


class TestNextExpectedCheckpoint(unittest.TestCase):
    def test_start_of_training(self):
        nxt = watchdog.next_expected_checkpoint(
            total_epochs=10,
            checkpoint_every=2,
            seconds_per_epoch=10.0,
            started_ts=0.0,
            last_checkpoint_epoch=0,
            now_ts=0.0,
        )
        self.assertEqual(nxt, (2, 20.0))

    def test_mid_training(self):
        nxt = watchdog.next_expected_checkpoint(
            total_epochs=10,
            checkpoint_every=3,
            seconds_per_epoch=5.0,
            started_ts=0.0,
            last_checkpoint_epoch=3,
            now_ts=0.0,
        )
        self.assertEqual(nxt, (6, 30.0))

    def test_no_more_checkpoints(self):
        nxt = watchdog.next_expected_checkpoint(
            total_epochs=8,
            checkpoint_every=4,
            seconds_per_epoch=1.0,
            started_ts=0.0,
            last_checkpoint_epoch=8,
            now_ts=0.0,
        )
        self.assertIsNone(nxt)

    def test_last_checkpoint_before_total_but_no_next_multiple(self):
        # total 9, checkpoint_every 5 => checkpoints at 5 only.
        nxt = watchdog.next_expected_checkpoint(
            total_epochs=9,
            checkpoint_every=5,
            seconds_per_epoch=2.0,
            started_ts=0.0,
            last_checkpoint_epoch=5,
            now_ts=0.0,
        )
        self.assertIsNone(nxt)

    def test_no_checkpoint_yet_epoch_minus_one(self):
        # parse_log_progress returns -1 when no checkpoint seen yet;
        # the next expected checkpoint must be the first real one (epoch 2),
        # never the nonexistent epoch 0.
        nxt = watchdog.next_expected_checkpoint(
            total_epochs=10,
            checkpoint_every=2,
            seconds_per_epoch=10.0,
            started_ts=0.0,
            last_checkpoint_epoch=-1,
            now_ts=0.0,
        )
        self.assertEqual(nxt, (2, 20.0))


class TestParseLogProgress(unittest.TestCase):
    def test_basic_parsing(self):
        lines = [
            "some noise",
            "epoch 3/10 started",
            "epoch 3 done at 1700000300",
            "epoch=4 completed at 1700000400",
        ]
        epoch, ts = watchdog.parse_log_progress(lines)
        self.assertEqual(epoch, 4)
        self.assertAlmostEqual(ts, 1700000400.0)

    def test_multiple_matches_same_epoch(self):
        lines = [
            "epoch 2/5 ... at 1000",
            "epoch 2 finished at 1005",  # later line, same epoch
        ]
        epoch, ts = watchdog.parse_log_progress(lines)
        self.assertEqual(epoch, 2)
        self.assertAlmostEqual(ts, 1005.0)

    def test_no_epoch_info(self):
        lines = ["nothing useful here", "still nothing"]
        epoch, ts = watchdog.parse_log_progress(lines)
        self.assertEqual(epoch, -1)
        self.assertIsNone(ts)

    def test_bracket_style(self):
        lines = ["[epoch 7] checkpoint saved at 2000"]
        epoch, ts = watchdog.parse_log_progress(lines)
        self.assertEqual(epoch, 7)
        self.assertAlmostEqual(ts, 2000.0)


class TestAssess(unittest.TestCase):
    # Helper values used across many tests
    TOTAL_EPOCHS = 50
    CHECKPOINT_EVERY = 2
    SECONDS_PER_EPOCH = 32.5 * 60  # 1950 seconds ≈ 32.5 min
    STARTED_TS = 1_700_000_000.0
    GRACE = 600.0  # 10 minutes

    def _baseline_kwargs(self):
        return {
            "total_epochs": self.TOTAL_EPOCHS,
            "checkpoint_every": self.CHECKPOINT_EVERY,
            "seconds_per_epoch": self.SECONDS_PER_EPOCH,
            "started_ts": self.STARTED_TS,
            "last_checkpoint_epoch": 0,
            "last_checkpoint_ts": None,
            "job_alive": True,
            "monitor_last_heartbeat_ts": self.STARTED_TS + 10,
            "now_ts": self.STARTED_TS + 10,
            "grace_seconds": self.GRACE,
        }

    def test_job_dead(self):
        kw = self._baseline_kwargs()
        kw.update({"job_alive": False, "last_checkpoint_epoch": 10})
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "job_dead")

    def test_monitor_dead_fresh_checkpoint(self):
        # Heartbeat is very old, but last checkpoint just happened.
        kw = self._baseline_kwargs()
        kw.update(
            {
                "monitor_last_heartbeat_ts": self.STARTED_TS - 4000,  # stale
                "last_checkpoint_epoch": 2,
                "last_checkpoint_ts": self.STARTED_TS + 2 * self.SECONDS_PER_EPOCH,
                "now_ts": self.STARTED_TS + 2 * self.SECONDS_PER_EPOCH + 100,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "monitor_dead")

    def test_monitor_dead_not_fresh(self):
        # Checkpoint is overdue, so we should get 'stale' instead of monitor_dead.
        kw = self._baseline_kwargs()
        kw.update(
            {
                "monitor_last_heartbeat_ts": self.STARTED_TS - 4000,
                "last_checkpoint_epoch": 2,
                "last_checkpoint_ts": self.STARTED_TS + 1 * self.SECONDS_PER_EPOCH,
                "now_ts": self.STARTED_TS + 5 * self.SECONDS_PER_EPOCH,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "stale")

    def test_stale_verdict(self):
        # Expected checkpoint epoch 4 at t = start + 4*sec_per_epoch.
        # Now we are past that + grace.
        kw = self._baseline_kwargs()
        next_ts = self.STARTED_TS + 4 * self.SECONDS_PER_EPOCH
        kw.update(
            {
                "last_checkpoint_epoch": 2,
                "last_checkpoint_ts": self.STARTED_TS + 2 * self.SECONDS_PER_EPOCH,
                "now_ts": next_ts + self.GRACE + 5,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "stale")
        self.assertGreater(verdict["seconds_overdue"], 0)

    def test_watch_verdict(self):
        # We are after the expected checkpoint but within the grace window.
        kw = self._baseline_kwargs()
        next_ts = self.STARTED_TS + 4 * self.SECONDS_PER_EPOCH
        kw.update(
            {
                "last_checkpoint_epoch": 2,
                "last_checkpoint_ts": self.STARTED_TS + 2 * self.SECONDS_PER_EPOCH,
                "now_ts": next_ts + self.GRACE / 2,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "watch")
        self.assertEqual(verdict["next_epoch"], 4)

    def test_ok_fresh_checkpoint(self):
        # The next checkpoint is still in the future.
        kw = self._baseline_kwargs()
        kw.update(
            {
                "last_checkpoint_epoch": 2,
                "last_checkpoint_ts": self.STARTED_TS + 2 * self.SECONDS_PER_EPOCH,
                "now_ts": self.STARTED_TS + 3 * self.SECONDS_PER_EPOCH,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "ok")
        self.assertEqual(verdict["next_epoch"], 4)

    def test_training_complete_ok(self):
        kw = self._baseline_kwargs()
        kw.update(
            {
                "last_checkpoint_epoch": self.TOTAL_EPOCHS,
                "last_checkpoint_ts": self.STARTED_TS + self.TOTAL_EPOCHS * self.SECONDS_PER_EPOCH,
                "now_ts": self.STARTED_TS + self.TOTAL_EPOCHS * self.SECONDS_PER_EPOCH + 1000,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "ok")
        self.assertIsNone(verdict["next_epoch"])

    def test_grace_boundary_stale(self):
        # Exactly at expected_ts + grace should be considered stale.
        kw = self._baseline_kwargs()
        next_ts = self.STARTED_TS + 4 * self.SECONDS_PER_EPOCH
        kw.update(
            {
                "last_checkpoint_epoch": 2,
                "now_ts": next_ts + self.GRACE,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "stale")

    def test_no_checkpoint_yet_watch(self):
        # No checkpoint at all yet, but we are already past first expected time.
        kw = self._baseline_kwargs()
        first_expected = self.STARTED_TS + self.CHECKPOINT_EVERY * self.SECONDS_PER_EPOCH
        kw.update(
            {
                "last_checkpoint_epoch": 0,
                "last_checkpoint_ts": None,
                "now_ts": first_expected + self.GRACE / 2,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "watch")
        self.assertEqual(verdict["next_epoch"], 2)

    def test_no_checkpoint_yet_minus_one_not_stale(self):
        # parse_log_progress returns -1 when the log shows no checkpoint yet;
        # a job that just started must not be called stale with next_epoch 0.
        kw = self._baseline_kwargs()
        kw.update(
            {
                "last_checkpoint_epoch": -1,
                "last_checkpoint_ts": None,
                "now_ts": self.STARTED_TS + 60,
            }
        )
        verdict = watchdog.assess(**kw)
        self.assertEqual(verdict["verdict"], "ok")
        self.assertEqual(verdict["next_epoch"], 2)


class TestSummarizeSchedule(unittest.TestCase):
    def test_basic_summary(self):
        total = 50
        every = 2
        sec = 1950.0
        start = 1_600_000_000.0
        summary = watchdog.summarize_schedule(
            total_epochs=total,
            checkpoint_every=every,
            seconds_per_epoch=sec,
            started_ts=start,
        )
        self.assertEqual(summary["total_checkpoints"], 25)
        self.assertAlmostEqual(
            summary["first_checkpoint_ts"], start + every * sec
        )
        self.assertAlmostEqual(
            summary["last_checkpoint_ts"], start + 50 * sec
        )
        self.assertAlmostEqual(
            summary["estimated_finish_ts"], start + total * sec
        )

    def test_no_checkpoints(self):
        # checkpoint_every larger than total_epochs yields zero checkpoints.
        summary = watchdog.summarize_schedule(
            total_epochs=3,
            checkpoint_every=5,
            seconds_per_epoch=10.0,
            started_ts=0.0,
        )
        self.assertEqual(summary["total_checkpoints"], 0)
        self.assertIsNone(summary["first_checkpoint_ts"])
        self.assertIsNone(summary["last_checkpoint_ts"])
        self.assertAlmostEqual(summary["estimated_finish_ts"], 30.0)


if __name__ == "__main__":
    unittest.main()

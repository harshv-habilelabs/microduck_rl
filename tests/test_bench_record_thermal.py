"""The bench recorder must never pretend to have a thermal cutout it lacks.

Both families expose temperature (ST and SC memory tables, address 63), so a
silent register means a FAULT -- wrong firmware, bad wiring, a clone -- not an
expected condition. Either way `read_state` writes 0.0 into the log's `temp` field, and a guard of the
form `entry["temp"] > 65` can never fire. On a bench that deliberately holds a
servo near stall for minutes, a silently-dead cutout is the expensive failure,
so the recorder refuses the run instead of recording one unprotected.

CPU-only, no hardware: the serial IO is faked.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "bench_record", REPO / "scripts" / "bench_record.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


br = _load()


class FakeIO:
    """Minimal rustypot stand-in. `temp` of None raises, as a missing register does."""

    def __init__(self, temp):
        self._temp = temp

    def read_present_position(self, sid):
        return 0.0

    def read_present_speed(self, sid):
        return 0.0

    def read_present_voltage(self, sid):
        return 11.1

    def read_present_load(self, sid):
        return 0.0

    def read_present_temperature(self, sid):
        if self._temp is None:
            raise RuntimeError("no such register")
        return self._temp


@pytest.mark.parametrize("raw", [None, 0, 0.0, 125, 255])
def test_unusable_temperature_reads_as_absent(raw):
    """Missing register, a constant 0, and non-Celsius units must all read None.

    0 is what a Feetech bus answers for a register it does not have; >100 means
    the units are not Celsius. Either one passed through as a number would arm a
    guard that is really measuring nothing.
    """
    assert br._temp_reading(FakeIO(raw), 1) is None


@pytest.mark.parametrize("raw", [1, 24, 37.5, 64, 99])
def test_plausible_temperature_is_kept(raw):
    assert br._temp_reading(FakeIO(raw), 1) == pytest.approx(float(raw))


def test_read_state_still_emits_a_float_for_bam():
    """BAM's log schema wants a number; the ABSENCE must not reach the guard."""
    entry = br.read_state(FakeIO(None), 1, "st3215hs")
    assert entry["temp"] == 0.0
    # The exact value the broken guard compared against, proving why the
    # decision cannot be made from the log entry.
    assert not entry["temp"] > br.TEMP_ABORT_C


def test_abort_threshold_is_below_feetech_rating():
    """Feetech rates these at 70 C; aborting at the limit is aborting too late."""
    assert 50.0 <= br.TEMP_ABORT_C <= 65.0


def test_recording_without_temperature_needs_an_explicit_flag(monkeypatch, tmp_path):
    """Without --no-temp-sensor the run must fail loudly, not record unguarded."""
    monkeypatch.setattr(br, "connect", lambda *a, **k: FakeIO(None))
    argv = ["bench_record.py", "--servo", "st3215hs", "--port", "/dev/null",
            "--mass", "0.25", "--length", "0.15", "--vin", "11.1",
            "--logdir", str(tmp_path)]
    monkeypatch.setattr(br.sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        br.main()
    assert e.value.code == 2  # argparse.error, not a silent fall-through

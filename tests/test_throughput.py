import asyncio
import os

os.environ.setdefault("SCRIPTED_STEP_DELAY", "0")

from scripts.run_rack import run  # noqa: E402
from scripts.throughput import PortTimes, makespan, port_times, racks_per_day, scale  # noqa: E402


def _clean():
    rec, _, _ = asyncio.run(run(seed=7, faults={}, verbose=False))
    return rec


def test_one_channel_reproduces_the_records_serial_clock():
    rec = _clean()
    ports = port_times(rec)
    assert len(ports) == 4
    assert abs(makespan(ports) - rec["result"]["simulated_duration_s"]) < 0.5


def test_more_channels_help_but_never_beat_the_bounds():
    ports = port_times(_clean())
    serial = makespan(ports, channels=1)
    operator = sum(p.couple_s + p.uncouple_s for p in ports)
    for c in (2, 3, 4):
        m = makespan(ports, channels=c)
        assert m < serial
        assert m >= max(p.total_s for p in ports) and m >= operator
    assert makespan(ports, channels=8) == makespan(ports, channels=4)   # one rack has 4 ports
    assert serial / makespan(ports, channels=4) <= serial / operator


def test_hand_checked_two_ports_two_channels():
    ps = [PortTimes(10, 100, 5), PortTimes(10, 100, 5)]
    # couple A 0-10, couple B 10-20, A ready 110 uncouple to 115, B ready 120 uncouple to 125
    assert makespan(ps, channels=2) == 125
    assert makespan(ps, channels=1) == 230
    assert makespan(ps, racks=3, channels=2, move_s=60) == 3 * 125 + 2 * 60


def test_simple_model_same_channels_same_couple_time_edge_is_hours_worked():
    ports = scale(port_times(_clean()), dwell_x=10)
    r = racks_per_day(ports, 20, 2, 600) / racks_per_day(ports, 7.5, 2, 600)
    assert abs(r - 20 / 7.5) < 1e-9


def test_shift_aware_schedule_matches_the_simple_one_with_a_24_hour_shift():
    from scripts.throughput import schedule
    ports = port_times(_clean())
    for c in (1, 2, 4):
        assert abs(schedule(ports, 3, c, 600, 24) - makespan(ports, 3, c, 600)) < 1e-6


def test_shift_aware_hand_checked_single_port():
    from scripts.throughput import schedule
    p = [PortTimes(60, 10 * 3600, 60)]
    # couple 0-60 s, dwell ends 10:01; the 8 h shift is over, so uncouple at 00:00 next day, done at 00:01
    assert schedule(p, shift_h=8, dwell_off_shift=True) == 86400 + 60
    # dwell only in shift: 28740 s on day 0, the remaining 7260 s on day 1, then uncouple
    assert schedule(p, shift_h=8, dwell_off_shift=False) == 86400 + 7260 + 60


def test_robot_and_technician_converge_when_dwell_runs_unattended_and_lasts_days():
    ports = [PortTimes(60, 3 * 86400, 60)] * 4
    robot = racks_per_day(ports, 20, 4, 600, dwell_off_shift=True)
    tech = racks_per_day(ports, 7.5, 4, 600, dwell_off_shift=True)
    assert abs(robot / tech - 1) < 0.05
    # and with no unattended dwell, hours worked decide it again
    robot = racks_per_day(ports, 20, 4, 600, dwell_off_shift=False)
    tech = racks_per_day(ports, 7.5, 4, 600, dwell_off_shift=False)
    assert robot / tech > 2

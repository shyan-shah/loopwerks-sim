import asyncio

from scripts.run_rack import run
from scripts.throughput import PortTimes, makespan, port_times, racks_per_day, scale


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


def test_same_channels_same_couple_time_means_the_only_edge_is_hours_worked():
    ports = scale(port_times(_clean()), dwell_x=10)
    r = racks_per_day(ports, 20, 2, 600) / racks_per_day(ports, 7.5, 2, 600)
    assert abs(r - 20 / 7.5) < 1e-9

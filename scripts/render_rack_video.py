"""Render the rack commissioning scenario to demo/rack_commissioning.mp4, a GIF and a results summary. SIMULATION.

Usage:  python -m scripts.render_rack_video [--size 1280x720] [--seed 7] [--out demo]
Needs:  requirements-sim.txt and ffmpeg on PATH.

Arm motion plays in real time: every frame is rendered from the MuJoCo state of the same run that wrote the record.
The fluid steps come from the lumped model in rig/fluid.py and take minutes of simulated time; on screen each is
shown for one to three seconds while the arm holds the coupling, and the overlay says so.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("SCRIPTED_STEP_DELAY", "0")

import mujoco  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from agents.core import run_scripted  # noqa: E402
from rig import agent as A  # noqa: E402
from rig.record import dumps, validate  # noqa: E402
from scripts.render_util import CYAN, LINE, STEEL, WHITE, font, make_gif, wrap  # noqa: E402
from scripts.run_rack import summary_md  # noqa: E402
from sim.rack import RackArm  # noqa: E402

FPS = 30
RED, AMBER, GREEN = (255, 107, 94), (255, 196, 77), (110, 220, 140)
HOLD_S = {"fill": 1.2, "flush": 1.2, "purge": 1.4, "pressure_hold": 3.0, "leak_check": 1.2}
ROOT = Path(__file__).resolve().parent.parent


class RackFilm:
    def __init__(self, out: Path, size: tuple[int, int]):
        self.size, self.renderer, self.frames, self.cam = size, None, 0, "wide"
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        s = size[1] / 720
        self.f_big, self.f_med, self.f_sm, self.f_xs = font(int(26 * s), True), font(int(18 * s), True), \
            font(int(15 * s)), font(int(13 * s))
        self.scale = s
        self.step_text, self.step_colour, self.detail = "Moving to port 1", WHITE, ""
        self.ports = {p: "waiting" for p in A.RACK["ports"]}
        self.trace, self.fluid_clock, self.ctx = None, 0.0, None
        self.note = ""
        self.problems: list[str] = []

    def on_frame(self, sim) -> None:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(sim.model, self.size[1], self.size[0])
        self.cam = "port" if sim.skill in ("connect", "docked", "disconnect") else "wide"
        self.renderer.update_scene(sim.data, camera=self.cam)
        img = Image.fromarray(self.renderer.render())
        self.draw(img, sim)
        self.ff.stdin.write(img.tobytes())
        self.frames += 1

    def P(self, *v):
        return [int(x * self.scale) for x in v]

    def draw(self, img: Image.Image, sim) -> None:
        d = ImageDraw.Draw(img, "RGBA")
        P = self.P
        d.rectangle(P(24, 20, 500, 76), fill=(5, 6, 8, 220), outline=LINE)
        d.ellipse(P(38, 34, 50, 46), fill=CYAN)
        d.text(P(60, 26), "SIMULATION", font=self.f_big, fill=WHITE)
        d.text(P(40, 56), "MuJoCo arm. Lumped fluid model. No rig or rack exists.", font=self.f_xs, fill=STEEL)
        d.rectangle(P(24, 84, 500, 112), fill=(5, 6, 8, 220), outline=LINE)
        d.text(P(40, 90), f"ARM TIME {sim.t:5.1f} s   FLUID MODEL TIME {self.fluid_clock / 60:5.1f} min   "
                          f"CAM {self.cam.upper()}", font=self.f_xs, fill=CYAN)
        d.rectangle(P(24, 120, 500, 200), fill=(5, 6, 8, 220), outline=LINE)
        d.text(P(40, 128), self.step_text, font=self.f_med, fill=self.step_colour)
        for i, line in enumerate(wrap(self.detail, 62)[:3]):
            d.text(P(40, 154 + i * 15), line, font=self.f_xs, fill=WHITE)
        # port status
        x0, y0 = 24, 208
        d.rectangle(P(x0, y0, 500, y0 + 34), fill=(5, 6, 8, 220), outline=LINE)
        for i, (p, st) in enumerate(self.ports.items()):
            col = {"pass": GREEN, "fail": RED, "not run": STEEL, "running": CYAN}.get(st, STEEL)
            d.text(P(x0 + 16 + i * 118, y0 + 9), f"PORT {p} {st.upper()}", font=self.f_xs, fill=col)
        if self.trace:
            self.plot(d)
        if self.note:
            d.rectangle(P(24, 640, 1256, 700), fill=(5, 6, 8, 230), outline=CYAN)
            for i, line in enumerate(wrap(self.note, 150)[:2]):
                d.text(P(40, 648 + i * 22), line, font=self.f_sm, fill=WHITE)

    def plot(self, d) -> None:
        P = self.P
        x0, y0, x1, y1 = 860, 20, 1256, 220
        d.rectangle(P(x0, y0, x1, y1), fill=(21, 23, 28, 235), outline=LINE)
        tr, title, colour = self.trace
        d.text(P(x0 + 12, y0 + 8), title, font=self.f_xs, fill=WHITE)
        lo, hi = min(tr), max(tr)
        if hi - lo < 0.02:
            lo, hi = lo - 0.01, hi + 0.01
        pts = [(x0 + 14 + (x1 - x0 - 28) * i / (len(tr) - 1), y1 - 16 - (y1 - y0 - 50) * (v - lo) / (hi - lo))
               for i, v in enumerate(tr)]
        d.line([tuple(int(c * self.scale) for c in p) for p in pts], fill=colour, width=max(2, int(2 * self.scale)))
        d.text(P(x0 + 12, y1 - 14), f"{lo:.3f} to {hi:.3f} bar(g) over 150 s", font=self.f_xs, fill=STEEL)

    def on_event(self, sim, type_: str, payload: dict) -> None:
        if type_ == "agent_message":
            self.note = payload["text"]
            return
        if type_ != "tool_result" or payload["tool"] not in ("run_step", "repeat_purge", "stop_rack"):
            return
        o = payload["output"]
        if payload["tool"] == "stop_rack":
            self.step_text, self.step_colour = "RACK STOPPED", RED
            self.detail = "Pump off, valves closed, loop depressurised, coupling disconnected, arm parked, human called."
            for p, st in self.ports.items():
                if st == "waiting":
                    self.ports[p] = "not run"
            sim.settle(2.0)
            return
        if not isinstance(o, dict) or "step" not in o:
            return
        port, step = o["port"], o["step"]
        st = self.ctx.data["rig"]
        self.fluid_clock = st["clock"]
        self.ports[port] = "running"
        label = "PURGE (EXTENDED)" if payload["tool"] == "repeat_purge" else step.replace("_", " ").upper()
        self.step_text = f"PORT {port}  {label}  {'OK' if o['ok'] else 'FAIL'}"
        self.step_colour = GREEN if o["ok"] else (AMBER if o["repeat_purge_allowed"] else RED)
        m = o["measured"]
        self.detail = o["reason"] or {
            "connect": f"Aligned {m.get('align_mm')} mm, {m.get('align_deg')} deg (limits 4 mm, 3 deg). "
                       f"Dry check dropped {m.get('dry_drop_mbar')} mbar at 0.3 bar (limit 5).",
            "fill": f"Filled {m.get('volume_in_l')} l (nominal 0.25 l).",
            "flush": f"Flush flow {m.get('flow_lpm')} l/min (minimum 0.9).",
            "purge": f"Ripple {m.get('final_ripple_pct')} % after {m.get('purge_s')} s (limit 0.1 %).",
            "pressure_hold": f"Corrected drop {m.get('compensated_drop_mbar')} mbar (limit 10). "
                             f"Compliance {m.get('compliance_ml_per_bar')} ml/bar (limit 1.0).",
            "leak_check": f"Leak sensors dry. Leak rate {m.get('leak_rate_ml_min')} ml/min (limit 0.05).",
            "record": "Port record written. Drained and disconnected.",
        }.get(step, "")
        last = st["events"][-1]["measured"]
        if step == "pressure_hold":
            self.trace = (last["pressure_trace_bar"], f"PORT {port} RAW PRESSURE, HOLD (model)",
                          GREEN if o["ok"] else (AMBER if o["repeat_purge_allowed"] else RED))
        if step == "record" and o["ok"]:
            self.ports[port] = "pass"
        if not o["ok"] and not o["repeat_purge_allowed"]:
            self.ports[port] = "fail"
        sim.settle(HOLD_S.get(step, 0.6))

    def close(self) -> None:
        self.ff.stdin.close()
        self.ff.wait()


async def main(seed: int, out_dir: Path, size: tuple[int, int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / "rack_commissioning.mp4"
    film = RackFilm(mp4, size)
    arm = RackArm(seed=seed, on_frame=film.on_frame)
    sim = arm.sim
    film.note = ("Rack commissioning, simulated. A Flexiv Rizon 4 couples a service head to each manifold port; "
                 "the Commissioning Agent runs seven steps per port and writes the record.")
    sim.settle(2.5)

    async def emit(type_, agent, payload, persist=True):
        if persist:
            film.on_event(sim, type_, payload)

    ctx = A.new_context(emit, seed=seed, arm=arm)
    film.ctx = ctx
    t0 = time.time()
    await run_scripted(A.AGENT, ctx)
    sim.settle(4.0)
    film.close()
    rec = ctx.outputs["record"]
    errs = validate(rec)
    (out_dir / "rack_commissioning_record.json").write_text(dumps(rec))
    md = summary_md(rec, time.time() - t0, "MuJoCo, Flexiv Rizon 4 (Menagerie, Apache 2.0)")
    md += (f"\nVideo: rack_commissioning.mp4, {film.frames / FPS:.1f} s at {FPS} fps, {size[0]}x{size[1]}. "
           "Arm motion is real time; each fluid step is shown for 1 to 3 s although the model simulates minutes.\n"
           f"\nArm skills (from the physics):\n\n```\n{json.dumps(arm.summary()['skills'], indent=1)}\n```\n")
    (out_dir / "rack_commissioning_summary.md").write_text(md, encoding="utf-8")
    hold3 = next((s["t1"] for s in arm.skills if s["skill"] == "connect" and s["port"] == 3), 0)
    make_gif(mp4, out_dir / "rack_commissioning.gif", start_s=max(0.0, film.frames / FPS - 16), seconds=12)
    print(f"video {film.frames / FPS:.1f} s, record valid {not errs} {errs or ''}, port 3 docked at arm t={hold3}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "demo"))
    ap.add_argument("--size", default="1280x720")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    asyncio.run(main(a.seed, Path(a.out), (w, h)))

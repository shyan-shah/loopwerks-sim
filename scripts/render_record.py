"""Commissioning record JSON -> one page HTML report an engineer can review and sign.

    python -m scripts.render_record demo/rack_commissioning_record.json            # writes ..._record.html beside it
    python -m scripts.render_record demo/so101/rack_commissioning_record.json --out report.html

Self-contained HTML (inline CSS, no scripts, no web fonts), laid out for one A4 page when printed. Every measured
value is shown against its limit; the agent's decisions are shown with their reasons; the sign-off box is left
empty because the rig never signs off a rack. A simulated record carries a SIMULATION banner on the page.
The SHA-256 of the record JSON is printed in the footer so a printed copy can be matched to its file.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

from rig.record import time_breakdown

E = html.escape

# (step, label, unit, measured value, judge against the limits, limit text, the record's check ids for this column)
CHECKS = [
    ("connect", "Alignment", "mm / deg",
     lambda m, L: None if m.get("align_mm") is None else (m["align_mm"], m["align_deg"]),
     lambda v, L: v[0] <= L["align_mm_max"] and v[1] <= L["align_deg_max"],
     lambda L: f"&le; {L['align_mm_max']:g} / {L['align_deg_max']:g}", {"connect:align"}),
    ("connect", "Dry check drop", "mbar", lambda m, L: m.get("dry_drop_mbar"),
     lambda v, L: v <= L["dry_drop_mbar_max"], lambda L: f"&le; {L['dry_drop_mbar_max']:g}", {"connect:dry_check"}),
    ("fill", "Fill volume", "% nominal",
     lambda m, L: None if m.get("volume_in_l") is None else 100 * m["volume_in_l"] / L["nominal_volume_l"],
     lambda v, L: 100 * L["volume_ratio_min"] <= v <= 100 * L["volume_ratio_max"],
     lambda L: f"{100 * L['volume_ratio_min']:g} to {100 * L['volume_ratio_max']:g}",
     {"fill:volume_high", "fill:volume_low"}),
    ("flush", "Flush flow", "l/min", lambda m, L: m.get("flow_lpm"),
     lambda v, L: v >= L["flow_lpm_min"], lambda L: f"&ge; {L['flow_lpm_min']:g}", {"flush:flow_low"}),
    ("purge", "Flow ripple", "%", lambda m, L: m.get("final_ripple_pct"),
     lambda v, L: v <= L["ripple_pct_max"], lambda L: f"&le; {L['ripple_pct_max']:g}", {"purge:not_converged"}),
    ("pressure_hold", "Loop compliance", "ml/bar", lambda m, L: m.get("compliance_ml_per_bar"),
     lambda v, L: v <= L["compliance_ml_per_bar_max"], lambda L: f"&le; {L['compliance_ml_per_bar_max']:g}",
     {"pressure_hold:compliance_high"}),
    ("pressure_hold", "Hold drop, temp. corrected", "mbar", lambda m, L: m.get("compensated_drop_mbar"),
     lambda v, L: v <= L["compensated_drop_mbar_max"], lambda L: f"&le; {L['compensated_drop_mbar_max']:g}",
     {"pressure_hold:compensated_drop"}),
    ("leak_check", "Leak rate", "ml/min", lambda m, L: m.get("leak_rate_ml_min"),
     lambda v, L: v <= L["leak_rate_ml_min_max"], lambda L: f"&le; {L['leak_rate_ml_min_max']:g}",
     {"leak_check:leak_rate"}),
    ("leak_check", "Leak sensor", "", lambda m, L: m.get("leak_sensor_wet"),
     lambda v, L: v is False, lambda L: "dry", {"leak_check:leak_sensor"}),
]

CSS = """
@page { size: A4; margin: 12mm; }
* { box-sizing: border-box; }
body { font: 9.5pt/1.35 "Segoe UI", Helvetica, Arial, sans-serif; color: #1b1f24; margin: 0; background: #fff; }
.page { max-width: 186mm; margin: 0 auto; padding: 6mm 0; }
.sim { background: #b3261e; color: #fff; font-weight: 600; padding: 2.2mm 3mm; border-radius: 1.5mm; margin-bottom: 4mm;
       font-size: 8.5pt; letter-spacing: .02em; }
header { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #1b1f24;
         padding-bottom: 3mm; margin-bottom: 3.5mm; }
.brand { font-size: 8pt; letter-spacing: .18em; text-transform: uppercase; color: #5b6573; }
h1 { font-size: 15pt; margin: 1mm 0 0; font-weight: 650; }
.rid { color: #5b6573; font-size: 8.5pt; margin-top: .8mm; }
.status { text-align: right; }
.badge { display: inline-block; font-weight: 700; font-size: 11pt; padding: 1.5mm 4mm; border-radius: 1.5mm;
         letter-spacing: .06em; }
.badge.pass { background: #e3f4e8; color: #136c2e; border: 1px solid #136c2e; }
.badge.fail, .badge.stopped { background: #fbe9e7; color: #b3261e; border: 1px solid #b3261e; }
.counts { font-size: 8.5pt; color: #3d4652; margin-top: 1.2mm; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: .6mm 8mm; font-size: 8.5pt; margin-bottom: 3mm; }
.grid div { display: flex; gap: 2mm; border-bottom: 1px dotted #d5d9de; padding: .6mm 0; }
.grid b { color: #5b6573; font-weight: 500; min-width: 26mm; }
.stop { background: #fbe9e7; border-left: 3px solid #b3261e; padding: 2mm 3mm; margin: 0 0 3mm; font-size: 9pt; }
h2 { font-size: 9pt; text-transform: uppercase; letter-spacing: .12em; color: #5b6573; margin: 4mm 0 1.5mm;
     font-weight: 600; }
table { width: 100%; border-collapse: collapse; font-size: 8.5pt; }
th, td { border: 1px solid #d5d9de; padding: 1.1mm 1.6mm; text-align: center; }
th { background: #f3f5f7; font-weight: 600; }
td.l, th.l { text-align: left; }
td.ok { color: #136c2e; }
td.bad { color: #b3261e; font-weight: 700; background: #fdf1ef; }
td.na { color: #9aa3ad; }
.res { font-weight: 700; text-transform: uppercase; font-size: 8pt; }
.res.pass { color: #136c2e; } .res.fail { color: #b3261e; } .res.not_run { color: #9aa3ad; }
.lim { color: #5b6573; font-weight: 400; font-size: 7.5pt; display: block; }
ol.dec { margin: 0; padding-left: 5mm; font-size: 8.8pt; }
ol.dec li { margin-bottom: 1.2mm; }
.t { color: #5b6573; font-variant-numeric: tabular-nums; }
.sign { border: 1.5px solid #1b1f24; border-radius: 1.5mm; padding: 3mm 4mm; margin-top: 4mm; break-inside: avoid; }
table.time, .tnote { break-inside: avoid; }
.sign p { margin: 0 0 2.5mm; font-size: 8.5pt; }
.fields { display: grid; grid-template-columns: 1fr 1fr; gap: 4mm 8mm; }
.field { border-bottom: 1px solid #1b1f24; height: 8mm; font-size: 7.5pt; color: #5b6573; padding-top: 5.5mm; }
.choices { font-size: 8.8pt; margin: 3mm 0 0; }
.box { display: inline-block; width: 3.4mm; height: 3.4mm; border: 1px solid #1b1f24; vertical-align: -0.6mm;
       margin: 0 1.5mm 0 5mm; }
.box:first-child { margin-left: 0; }
footer { margin-top: 3mm; font-size: 7pt; color: #7a8491; display: flex; justify-content: space-between; gap: 4mm; }
table.time { margin-top: 1mm; }
table.time td.barc { width: 42%; }
.bar { display: flex; height: 2.6mm; background: #f3f5f7; }
.bar i { display: block; height: 100%; }
.key { display: inline-block; width: 2.4mm; height: 2.4mm; margin-right: 1.2mm; vertical-align: -0.2mm; }
tr.tot td { border-top: 1.5px solid #1b1f24; }
.tnote { font-size: 7.6pt; color: #5b6573; margin: 1mm 0 0; }
code { font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 6.8pt; }
"""


def _fmt(v) -> str:
    if isinstance(v, tuple):
        return " / ".join(_fmt(x) for x in v)
    if v is True:
        return "wet"
    if v is False:
        return "dry"
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1 else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
    return E(str(v))


def _when(iso: str | None) -> str:
    from datetime import datetime
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M UTC")
    except (TypeError, ValueError):
        return iso or ""


def final_steps(port: dict) -> dict[str, dict]:
    """Last attempt of each step (a repeated purge and hold replace the earlier ones; those go in the notes)."""
    out = {}
    for s in port.get("steps", []):
        out[s["step"]] = s
    return out


def port_rows(rec: dict) -> tuple[str, list[str]]:
    limits = rec["procedure"]["limits"]
    head = "".join(f"<th>{E(c[1])}<span class='lim'>{c[5](limits[c[0]])} {E(c[2])}</span></th>" for c in CHECKS)
    rows, notes = [], []
    for p in rec["ports"]:
        last = final_steps(p)
        cells = []
        for step, _label, _u, get, judge, _lt, checks in CHECKS:
            s = last.get(step)
            v = get(s["measured"], limits[step]) if s else None
            failed_here = bool(s) and not s["ok"] and s["check"] in checks     # the record's own verdict
            if v is None:
                cls = "bad" if failed_here else "na"
                cells.append(f"<td class='{cls}'>{'n/a' if s else '&ndash;'}</td>")
                continue
            ok = judge(v, limits[step]) and not failed_here
            cells.append(f"<td class='{'ok' if ok else 'bad'}'>{_fmt(v)}</td>")
        for s in p.get("steps", []):
            if s["ok"]:
                continue
            what = s["step"].replace("_", " ")
            if s is not last.get(s["step"]):
                notes.append(f"Port {p['port']}: first {what} did not pass ({E(s['reason'].rstrip('.'))}). "
                             "Repeated after an extended purge; the table shows the repeat.")
            else:
                notes.append(f"<b>Port {p['port']} failed at {what}</b> ({E(s['check'])}): {E(s['reason'])}")
        if p["result"] == "fail" and not any(not s["ok"] for s in p.get("steps", [])) and p.get("failure"):
            f = p["failure"]
            notes.append(f"<b>Port {p['port']} failed at {E(str(f.get('step')))}</b>: {E(str(f.get('reason')))}")
        if p["result"] == "not_run" and p.get("note"):
            notes.append(f"Port {p['port']}: {E(p['note'])}")
        mins = sum(s["measured"].get("duration_s", 0) for s in p.get("steps", [])) / 60
        res = p["result"]
        rows.append(f"<tr><td class='l'><b>{p['port']}</b></td><td><span class='res {E(res)}'>{E(res.replace('_', ' '))}"
                    f"</span></td><td>{p.get('purges', 0)}</td>{''.join(cells)}"
                    f"<td>{f'{mins:.1f}' if p.get('steps') else '&ndash;'}</td></tr>")
    timeouts = ", ".join(f"{s.replace('_', ' ')} {limits[s]['timeout_s']} s" for s in rec["procedure"]["steps"])
    notes.append(f"Every step also has a timeout, checked by the rig: {timeouts}.")
    table = ("<table><thead><tr><th class='l'>Port</th><th>Result</th><th>Purges</th>" + head +
             "<th>Port time<span class='lim'>min</span></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    return table, notes


TIME_COLS = [("arm_s", "Arm motion", "#3b6ea8"), ("checks_s", "Rig checks", "#8a96a3"),
             ("fluid_s", "Fluid dwell", "#2f8f6b"), ("other_s", "Other", "#d9a441")]


def time_table(rec: dict) -> str:
    """Where the rack's time went, per port and in total, with a bar per row. Older records are computed here."""
    res = rec["result"]
    tb = res.get("time_breakdown") or time_breakdown(rec["ports"], res.get("simulated_duration_s", 0))
    rows = [(f"Port {k}", v) for k, v in sorted(tb["per_port"].items(), key=lambda kv: int(kv[0]))]
    rows.append(("Rack", tb["total"]))
    scale = max((v["total_s"] for _, v in rows), default=0) or 1
    body = []
    for name, v in rows:
        bar = "".join(f"<i style='width:{100 * v.get(k, 0) / scale:.2f}%;background:{c}'></i>"
                      for k, _l, c in TIME_COLS if v.get(k, 0) > 0)
        cells = "".join(f"<td>{v[k] / 60:.1f}</td>" if k in v else "<td class='na'>&ndash;</td>"
                        for k, _l, _c in TIME_COLS)
        tr = " class='tot'" if name == "Rack" else ""
        body.append(f"<tr{tr}><td class='l'><b>{name}</b></td>{cells}<td><b>{v['total_s'] / 60:.1f}</b></td>"
                    f"<td class='l barc'><span class='bar'>{bar}</span></td></tr>")
    head = "".join(f"<th><span class='key' style='background:{c}'></span>{l}<span class='lim'>min</span></th>"
                   for _k, l, c in TIME_COLS)
    arm_share = 100 * tb["total"]["arm_s"] / (tb["total"]["total_s"] or 1)
    sim = " (simulated)" if tb.get("simulated", rec.get("simulated")) else ""
    return (f"<table class='time'><thead><tr><th class='l'>Where the time went{sim}</th>{head}"
            f"<th>Total<span class='lim'>min</span></th><th class='l'>Share</th></tr></thead><tbody>"
            + "".join(body) + "</tbody></table>"
            f"<p class='tnote'>Arm motion is {arm_share:.0f}% of the rack time. Rig checks: dry check and drain. Fluid dwell: fill to leak check. Other: clock time "
            "outside port steps. Full definitions in the record file.</p>")


def decisions(rec: dict) -> str:
    items = []
    for d in rec.get("agent_decisions", []):
        t = f"<span class='t'>t = {d['t_s']:.0f} s</span> &middot; " if "t_s" in d else ""
        text = d.get("note") or d.get("summary") or ""
        tag = f"<b>Decision: {E(d['decision'])}.</b> " if d.get("decision") else ""
        items.append(f"<li>{t}{tag}{E(text)}</li>")
    return "<ol class='dec'>" + "".join(items) + "</ol>" if items else "<p>No agent decisions recorded.</p>"


def render(rec: dict, raw: bytes | None = None) -> str:
    raw = raw if raw is not None else json.dumps(rec, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    r, rig, res = rec["rack"], rec["rig"], rec["result"]
    ex = rig.get("executor", {})
    status = res["status"]
    table, notes = port_rows(rec)
    sim = f"<div class='sim'>{E(rec.get('banner') or 'SIMULATION')}</div>" if rec.get("simulated") else ""
    stop = (f"<div class='stop'><b>Rack stopped.</b> {E(res['stop_reason'])}</div>" if res.get("stop_reason") else "")
    info = [("Rack", r.get("rack_id")), ("Site", r.get("site")), ("Manifold", r.get("manifold")),
            ("Fluid", r.get("fluid")), ("Rig", f"{rig.get('rig_id')} ({rig.get('software', '')})"),
            ("Arm", ex.get("arm") or ex.get("name")), ("Agent", rec.get("agent_mode", "not stated")), ("Sensor calibration", rig.get("sensor_calibration")),
            ("Procedure", " &rarr; ".join(E(s.replace('_', ' ')) for s in rec["procedure"]["steps"])),
            ("Record created", _when(rec.get("created_at"))), ("Duration", f"{res.get('simulated_duration_s', 0) / 60:.1f} min"
                                                  + (" (simulated)" if rec.get("simulated") else ""))]
    grid = "".join(f"<div><b>{k}</b><span>{v if k == 'Procedure' else E(str(v))}</span></div>" for k, v in info)
    note_html = "".join(f"<li>{n}</li>" for n in notes)
    so = rec.get("sign_off", {})
    return f"""<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8"><title>Commissioning record {E(r.get('rack_id', ''))}</title>
<style>{CSS}</style></head><body><div class="page">
{sim}
<header><div><div class="brand">Loopwerks &middot; liquid cooling commissioning</div>
<h1>Commissioning record: {E(r.get('rack_id', ''))}</h1>
<div class="rid">Schema {E(rec.get('schema', ''))} &middot; seed {E(str(rec['procedure'].get('seed', '')))}</div></div>
<div class="status"><span class="badge {E(status)}">{E(status.upper())}</span>
<div class="counts">{res['ports_passed']} passed &middot; {res['ports_failed']} failed &middot; {res['ports_not_run']} not run</div></div>
</header>
<div class="grid">{grid}</div>
{stop}
<h2>Measured against limits</h2>
{table}
{'<ul style="font-size:8.3pt;margin:1.5mm 0 0;padding-left:5mm">' + note_html + '</ul>' if notes else ''}
<h2>Time per rack</h2>
{time_table(rec)}
<h2>Agent decisions and reasons</h2>
{decisions(rec)}
<div class="sign"><p><b>Engineer sign-off.</b> {E(so.get('note', 'A commissioning engineer must review and sign.'))}
Limits are those in the procedure above; check them against the project specification before signing.</p>
<div class="fields"><div class="field">Name</div><div class="field">Company and role</div>
<div class="field">Signature</div><div class="field">Date and time</div></div>
<p class="choices"><span class="box"></span>Accept <span class="box"></span>Accept with conditions
<span class="box"></span>Reject, retest ports: ________</p></div>
<footer><span>Generated from the record file by scripts/render_record.py. Values red where outside the limit.</span>
<span>Record SHA-256 <code>{digest}</code></span></footer>
</div></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record", nargs="?", default="demo/rack_commissioning_record.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    src = Path(a.record)
    raw = src.read_bytes()
    out = Path(a.out) if a.out else src.with_suffix(".html")
    out.write_text(render(json.loads(raw), raw), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

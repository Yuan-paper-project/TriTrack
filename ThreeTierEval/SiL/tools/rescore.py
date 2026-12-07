#!/usr/bin/env python3
"""Re-score Bench2Drive results with the red-light miscount corrected.

    python tools/rescore.py results/a2e_run7_bench100_ct_c*.json
    python tools/rescore.py --compare results/simlingo_bench100_cs3v2_c*.json

WHY. `RunningRedLightTest` debounces with a SINGLE slot:

    if self._last_red_light_id and self._last_red_light_id == traffic_light.id:
        continue

so one crossing is meant to score once. The digital twin has junctions with
SEVERAL traffic-light actors at the SAME position, and the loop visits each in
turn, so the slot never holds its value and the event re-fires every tick the
car straddles the stop line. Measured 2026-10-31 on a2e_run7_bench100_ct:

    route  raw  actors  positions
      1      1     1        1       <- single actor: debounce works, 1 == 1
      6      1     1        1       <- ditto
      3     24     3        1       <- 3 co-located actors
      7    184     2        1       <- 2 co-located actors, ~92 ticks on the line

Routes 1 and 6 are the control: where a junction has one actor the count is
exactly right. The penalty is multiplicative (0.7 per event), so 184 events take
an otherwise complete route to DS 0.00. The raw scores understate the agent.

CORRECTION. Events are collapsed per light POSITION, rounded to `--grid` metres.
How many crossings that position really saw is then counted from the ego's own
trajectory in `metric_info.json`: one crossing per approach episode, entering
within `--enter` m of the light and leaving beyond `--exit` m (hysteresis, so
hovering near the boundary is not double counted). With no metric_info the
fallback is one crossing per position, a lower bound.

Only the red-light term is touched. The corrected penalty is
`penalty_raw * 0.7 ** (corrected - raw)`, which rescales that factor alone and
leaves every other term (collisions, stop, outside-lane percentage) exactly as
the leaderboard computed it -- no re-derivation, nothing else silently changed.

Both numbers are always printed. The correction is a stated, auditable rule;
it is not a substitute for reporting the raw score.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

RED_PENALTY = 0.7
# leaderboard/utils/statistics_manager.py: PENALTY_VALUE_DICT + PENALTY_NAME_DICT
PENALTY = {
    "collisions_pedestrian": 0.5,
    "collisions_vehicle": 0.6,
    "collisions_layout": 0.65,
    "red_light": 0.7,
    "stop_infraction": 0.8,
    "scenario_timeouts": 0.7,
    "yield_emergency_vehicle_infractions": 0.7,
}
# min_speed_infractions is PENALTY_PERC_DICT with type 'unused' -> no effect.
# outside_route_lanes is 'increases' with penalty_value 0 -> *= (1 - pct/100).
OUTSIDE_PCT_RE = re.compile(r"([\d.]+)% of the completed route")


def penalty_from(infractions, red_override=None) -> float:
    """Recompute score_penalty exactly as the leaderboard does.

    Needed because the stored value UNDERFLOWS: 0.7**184 is ~1e-28 and is
    written to the json as 0.0, so rescaling the stored penalty cannot recover
    a miscounted route. Recomputing also double-checks the stored number.
    """
    pen = 1.0
    for name, value in PENALTY.items():
        n = len(infractions.get(name, []) or [])
        if name == "red_light" and red_override is not None:
            n = red_override
        pen *= value ** n
    for m in infractions.get("outside_route_lanes", []) or []:
        g = OUTSIDE_PCT_RE.search(m)
        if g:
            pen *= max(0.0, 1.0 - float(g.group(1)) / 100.0)
    return pen
EVENT_RE = re.compile(r"light (\d+) at \(x=([-\d.]+), y=([-\d.]+)")
STOP_RE = re.compile(r"id=(\d+) at \(x=([-\d.]+), y=([-\d.]+)")


def _viz_metric_info(route_id: str, roots) -> dict | None:
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*", ""))):
            if os.path.basename(os.path.dirname(d)).startswith(route_id + "_"):
                p = os.path.join(d, "metric_info.json")
                if os.path.isfile(p):
                    try:
                        return json.load(open(p))
                    except Exception:
                        return None
    return None


def _episodes(metric, pos, enter_r, exit_r) -> int:
    """Approach episodes to `pos`: ego comes within enter_r, later leaves exit_r."""
    if not metric:
        return 1
    px, py = pos
    inside = False
    n = 0
    for k in sorted(metric, key=int):
        loc = metric[k].get("location")
        if not loc:
            continue
        d = math.hypot(loc[0] - px, loc[1] - py)
        if not inside and d <= enter_r:
            inside = True
            n += 1
        elif inside and d >= exit_r:
            inside = False
    return max(n, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="checkpoint json file(s)")
    ap.add_argument("--viz-root", action="append", default=[],
                    help="a2e_viz run dir(s) holding metric_info.json (repeatable)")
    ap.add_argument("--grid", type=float, default=2.0, help="m; positions rounded to this")
    ap.add_argument("--enter", type=float, default=12.0, help="m; episode entry radius")
    ap.add_argument("--exit", dest="exit_r", type=float, default=20.0, help="m; episode exit radius")
    ap.add_argument("--quiet", action="store_true", help="aggregate only")
    a = ap.parse_args()

    files = []
    for pat in a.results:
        files.extend(sorted(glob.glob(pat)) or [pat])
    roots = a.viz_root or sorted(glob.glob("results/a2e_viz/*"))

    rows, n_touched = [], 0
    for f in files:
        try:
            cp = json.load(open(f))["_checkpoint"]
        except Exception as exc:
            print(f"skip {f}: {exc}", file=sys.stderr)
            continue
        for r in cp.get("records", []):
            rid = r.get("route_id", "?")
            sc = r.get("scores", {})
            rc = float(sc.get("score_route", 0.0))
            pen_raw = float(sc.get("score_penalty", 0.0))
            ds_raw = float(sc.get("score_composed", 0.0))
            red = r.get("infractions", {}).get("red_light", []) or []
            raw_n = len(red)

            by_pos = defaultdict(list)
            for m in red:
                g = EVENT_RE.search(m)
                if not g:
                    by_pos[("?", len(by_pos))].append(m)
                    continue
                key = (round(float(g.group(2)) / a.grid) * a.grid,
                       round(float(g.group(3)) / a.grid) * a.grid)
                by_pos[key].append(m)

            metric = _viz_metric_info(rid, roots) if raw_n else None
            corrected = 0
            detail = []
            for pos, evs in by_pos.items():
                if isinstance(pos[0], str):
                    corrected += len(evs); continue
                k = _episodes(metric, pos, a.enter, a.exit_r)
                corrected += k
                detail.append(f"({pos[0]:.0f},{pos[1]:.0f}):{len(evs)}->{k}")

            pen_chk = penalty_from(r.get("infractions", {}))
            pen_new = penalty_from(r.get("infractions", {}), red_override=corrected)
            ds_new = rc * pen_new
            # sanity: our recomputation must reproduce the leaderboard's own
            # penalty wherever that value did not underflow to 0.
            if pen_raw > 1e-6 and abs(pen_chk - pen_raw) > 0.02 * max(pen_raw, 1e-9):
                print(f"  ! {rid}: recomputed penalty {pen_chk:.4f} != stored {pen_raw:.4f}",
                      file=sys.stderr)
            if corrected != raw_n:
                n_touched += 1
            rows.append((rid, rc, ds_raw, ds_new, raw_n, corrected,
                         str(r.get("status"))[:30], " ".join(detail),
                         "metric_info" if metric else ("fallback" if raw_n else "")))

    if not rows:
        print("no records found"); return 1

    if not a.quiet:
        print(f"{'route':22} {'RC':>6} {'DS raw':>7} {'DS corr':>8} {'red raw':>8} "
              f"{'red corr':>9}  {'status':30} source / detail")
        print("-" * 128)
        for rid, rc, dsr, dsn, nr, nc, st, det, src in rows:
            flag = "  <-- corrected" if nc != nr else ""
            print(f"{rid:22} {rc:6.2f} {dsr:7.2f} {dsn:8.2f} {nr:8d} {nc:9d}  {st:30} "
                  f"{src}{(' ' + det) if det else ''}{flag}")
        print("-" * 128)

    n = len(rows)
    ds_raw_m = sum(r[2] for r in rows) / n
    ds_new_m = sum(r[3] for r in rows) / n
    rc_m = sum(r[1] for r in rows) / n
    comp = sum(1 for r in rows if r[6].startswith("Completed"))
    print(f"routes {n}   completed {comp} ({100*comp/n:.0f}%)   mean RC {rc_m:.2f}")
    print(f"mean DS  raw {ds_raw_m:7.2f}   corrected {ds_new_m:7.2f}   "
          f"({n_touched} route(s) affected by the red-light miscount)")

    # does stop_infraction share the pattern?
    dup = Counter()
    for f in files:
        try: cp = json.load(open(f))["_checkpoint"]
        except Exception: continue
        for r in cp.get("records", []):
            st = r.get("infractions", {}).get("stop_infraction", []) or []
            pos = Counter()
            for m in st:
                g = STOP_RE.search(m)
                if g: pos[(round(float(g.group(2))), round(float(g.group(3))))] += 1
            for p, c in pos.items():
                if c > 1: dup[p] += c
    if dup:
        print(f"NOTE: stop_infraction shows repeats at {len(dup)} position(s) "
              f"- may share the same debounce flaw: {dict(list(dup.items())[:3])}")
    else:
        print("stop_infraction: no repeated positions - unaffected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

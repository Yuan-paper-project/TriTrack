#!/usr/bin/env python3
"""Rescore a leaderboard results json with red lights counted once per crossing.

Applies patch 20 (``patch_red_light_duplicates``) after the fact, to runs scored
before it existed.  ``RunningRedLightTest`` re-charges a signal every tick while
the ego's tail straddles its stop line if the signal is several traffic-light
actors at one pole: the guard only remembers the last actor, so they alternate.
Patch 20 makes the guard skip the whole pole; the equivalent on a finished run
is to collapse consecutive red-light events at the same location into one
(events are stored in the order they fired, and the guard is released by a
charge at a different light, never by time).

Every other infraction is kept as recorded.  The infraction score is rebuilt
from the infraction lists with the leaderboard's own penalty table, and the
rebuilt value is checked against the official score on every run the change
does not touch -- the script refuses to write if any of them disagree.

    python tools/dedup_red_lights.py results/<run>.json
        -> results/<run>.redlight_dedup.json   (original is left untouched)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path

# statistics_manager.PENALTY_VALUE_DICT, by infraction key
PENALTY = {
    "collisions_pedestrian": 0.5,
    "collisions_vehicle": 0.6,
    "collisions_layout": 0.65,
    "red_light": 0.7,
    "stop_infraction": 0.8,
    "scenario_timeouts": 0.7,
    "yield_emergency_vehicle_infractions": 0.7,
}
_LOC = re.compile(r"at \(x=([-\d.]+), y=([-\d.]+)")
_PCT = re.compile(r"\(([\d.]+)% of the completed route\)")


def collapse(events: list[str]) -> list[str]:
    """Keep the first of each run of consecutive red-light events at one pole."""
    out, last = [], None
    for msg in events:
        m = _LOC.search(msg)
        pole = (round(float(m.group(1)), 1), round(float(m.group(2)), 1)) if m else msg
        if pole != last:
            out.append(msg)
        last = pole
    return out


def penalty(infractions: dict) -> float:
    p = 1.0
    for key, factor in PENALTY.items():
        p *= factor ** len(infractions.get(key, []))
    for msg in infractions.get("outside_route_lanes", []):
        m = _PCT.search(msg)
        if m:
            p *= 1 - float(m.group(1)) / 100
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, help="default: <results>.redlight_dedup.json")
    args = ap.parse_args()

    data = json.loads(args.results.read_text())
    out = copy.deepcopy(data)
    records = out["_checkpoint"]["records"]

    mismatches, changed = [], []
    for rec in records:
        sc = rec["scores"]
        if abs(sc["score_route"] * penalty(rec["infractions"]) - sc["score_composed"]) > 0.2:
            mismatches.append(rec["route_id"])
        before = rec["infractions"].get("red_light", [])
        after = collapse(before)
        if len(after) == len(before):
            continue
        rec["infractions"]["red_light"] = after
        rec["num_infractions"] = sum(len(v) for v in rec["infractions"].values())
        p = penalty(rec["infractions"])
        changed.append((rec["route_id"], len(before), len(after), sc["score_composed"],
                        round(sc["score_route"] * p, 2)))
        sc["score_penalty"] = round(p, 4)
        sc["score_composed"] = round(sc["score_route"] * p, 2)

    # A run the change did not touch must reproduce its official score exactly,
    # or the penalty table here is not the one the leaderboard used.
    untouched_bad = [r for r in mismatches if r not in {c[0] for c in changed}]
    if untouched_bad:
        print(f"refusing: rebuilt score disagrees with the official one on {len(untouched_bad)} "
              f"untouched run(s): {untouched_bad[:10]}", file=sys.stderr)
        return 1

    # Global record, as statistics_manager.compute_global_statistics does it.
    n = len(records)
    g = out["_checkpoint"].setdefault("global_record", {}) or {}
    means = {k: round(sum(r["scores"][k] for r in records) / n, 3)
             for k in ("score_route", "score_penalty", "score_composed")}
    std = {k: round(math.sqrt(sum((r["scores"][k] - means[k]) ** 2 for r in records) / max(n - 1, 1)), 3)
           for k in means}
    km = max(sum(r["meta"]["route_length"] / 1000 * r["scores"]["score_route"] / 100 for r in records), 0.001)
    per_km = {}
    for key in records[0]["infractions"]:
        if key == "outside_route_lanes":
            per_km[key] = round(sum(float(r["infractions"][key][0].split(" ")[8]) / 1000
                                    for r in records if r["infractions"][key]), 3)
        else:
            per_km[key] = round(sum(len(r["infractions"][key]) for r in records) / km, 3)
    g.update({"scores_mean": means, "scores_std_dev": std, "infractions": per_km})
    out["_checkpoint"]["global_record"] = g
    out["tritrack_red_light_dedup"] = {
        "source": str(args.results),
        "rule": "consecutive red-light events at one pole collapsed to one (patch 20)",
        "runs_changed": len(changed),
    }

    dst = args.out or args.results.with_name(args.results.stem + ".redlight_dedup.json")
    dst.write_text(json.dumps(out, indent=2))

    off = sum(r["scores"]["score_composed"] for r in data["_checkpoint"]["records"]) / n
    print(f"{n} runs, {len(changed)} changed, official DS {off:.2f} -> {means['score_composed']:.2f}, "
          f"IS {sum(r['scores']['score_penalty'] for r in data['_checkpoint']['records']) / n:.3f} -> "
          f"{means['score_penalty']:.3f}")
    for rid, b, a, d0, d1 in changed:
        print(f"  {rid:24s} red_light {b:5d} -> {a}   DS {d0:6.2f} -> {d1:6.2f}")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

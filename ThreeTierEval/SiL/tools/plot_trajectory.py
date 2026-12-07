#!/usr/bin/env python3
"""Plot a driven trajectory against the route it was supposed to follow.

The in-simulator alternative — drawing the plan with ``world.debug.draw_*`` —
is **not** usable while an agent is running: on this setup those shapes are
captured by the RGB camera sensor rather than staying in the spectator
viewport, so they end up in the model's input and void the run. This does the
same job after the fact, from files, and cannot perturb anything.

Inputs:
  --plan    JSON written by SIMLINGO_ROUTE_DUMP: {"plan": [[x, y, z], ...]}
  --metric  SimLingo's metric_info.json (per-step 'location' and 'rotation')
  --xodr    optional map OpenDRIVE, drawn underneath as context

    python tools/plot_trajectory.py \
        --plan plan_r3.json --metric .../metric/metric_info.json \
        --out results/r3_trajectory.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_plan(path):
    return [(p[0], p[1]) for p in json.load(open(path))["plan"]]


def load_driven(path):
    d = json.load(open(path))
    steps = sorted(d, key=int)
    return steps, [(d[s]["location"][0], d[s]["location"][1]) for s in steps]


def load_map_lines(xodr, step=1.0):
    """Road centrelines, purely as visual context."""
    import carla
    cmap = carla.Map("plot", Path(xodr).read_text())
    return [[(w.transform.location.x, w.transform.location.y)
             for w in [wp] + wp.next_until_lane_end(step)]
            for wp in cmap.generate_waypoints(step)[::40]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--xodr", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    plan = load_plan(a.plan)
    steps, driven = load_driven(a.metric)

    fig, ax = plt.subplots(figsize=(11, 8))

    if a.xodr:
        try:
            for seg in load_map_lines(a.xodr):
                xs, ys = zip(*seg)
                ax.plot(xs, ys, color="0.85", lw=0.8, zorder=0)
        except Exception as exc:                      # context only, never fatal
            print(f"[plot] skipping map underlay: {exc}")

    px, py = zip(*plan)
    ax.plot(px, py, "-", color="tab:green", lw=2.5, label="planned route", zorder=2)
    ax.plot(px[0], py[0], "o", color="tab:cyan", ms=13, label="start", zorder=4)
    ax.plot(px[-1], py[-1], "*", color="magenta", ms=20, label="goal", zorder=4)

    dx, dy = zip(*driven)
    ax.plot(dx, dy, "-", color="tab:red", lw=2.0, label="driven", zorder=3)
    ax.plot(dx[-1], dy[-1], "X", color="darkred", ms=13, label="ended here", zorder=5)

    # Straight-line progress along the plan, and worst lateral error.
    def nearest(p):
        return min(math.dist(p, q) for q in plan)

    lat = [nearest(p) for p in driven]
    travelled = sum(math.dist(driven[i], driven[i + 1]) for i in range(len(driven) - 1))
    plan_len = sum(math.dist(plan[i], plan[i + 1]) for i in range(len(plan) - 1))

    ax.set_aspect("equal")
    ax.invert_yaxis()          # CARLA y grows "down" relative to the usual plot
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="best")
    ax.set_title(a.title or Path(a.metric).parts[-4])

    txt = (f"steps: {len(steps)}\n"
           f"path driven: {travelled:.1f} m\n"
           f"plan length: {plan_len:.1f} m\n"
           f"max lateral offset: {max(lat):.2f} m\n"
           f"final offset from plan: {lat[-1]:.2f} m")
    ax.text(0.02, 0.02, txt, transform=ax.transAxes, va="bottom", ha="left",
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"[plot] {a.out}")
    print(txt)


if __name__ == "__main__":
    main()

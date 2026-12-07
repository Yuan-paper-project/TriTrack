#!/usr/bin/env python3
"""Generate a leaderboard route XML for a TriTrack map — offline, no simulator.

Examples
--------
    # 6 coverage-maximising routes on the digital twin
    python tools/make_routes.py --count 6 --out routes/tritrack_routes.xml

    # one short smoke-test route
    python tools/make_routes.py --count 1 --min-length 60 --max-length 150 \
        --out routes/tritrack_devtest.xml

    # cycle a set of weathers across the generated routes
    python tools/make_routes.py --count 8 --weathers ClearNoon,HardRainNight,ClearSunset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

from tritrack import routegen  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default=None, help=f"default: {config.DEFAULT_MAP}")
    p.add_argument("--out", default=None, help="output XML path")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--min-length", type=float, default=80.0)
    p.add_argument("--max-length", type=float, default=400.0)
    p.add_argument("--max-gap", type=float, default=routegen.DEFAULT_MAX_GAP,
                   help="max spacing between route keypoints (m)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weathers", default="ClearNoon",
                   help="comma-separated presets cycled over the routes; "
                        f"available: {','.join(routegen.WEATHER_PRESETS)}")
    args = p.parse_args()

    map_spec = config.get_map(args.map)
    out = Path(args.out) if args.out else config.ROUTES_DIR / f"{map_spec.name}_routes.xml"

    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]
    unknown = [w for w in weathers if w not in routegen.WEATHER_PRESETS]
    if unknown:
        p.error(f"unknown weather preset(s): {unknown}")

    print(f"map    : {map_spec.name}  ({map_spec.ue_path})")
    print(f"xodr   : {map_spec.xodr}")
    cmap = map_spec.offline_map()

    summary = routegen.map_summary(cmap)
    print(f"roads  : {len(summary['roads'])}   junctions: {summary['junctions']}")
    print(f"extent : x{summary['extent_x']}  y{summary['extent_y']}  "
          f"(lane width mean {summary['lane_width_mean']} m)")
    print(f"generating up to {args.count} routes "
          f"({args.min_length:.0f}-{args.max_length:.0f} m)...")

    routes = routegen.generate_routes(
        cmap, count=args.count, min_length=args.min_length,
        max_length=args.max_length, seed=args.seed, town=map_spec.name,
        max_gap=args.max_gap, weathers=weathers)

    if not routes:
        print("no routes could be generated — loosen --min-length/--max-length")
        return 1

    covered_roads = {r for route in routes for r in route.road_ids}
    covered_junctions = {j for route in routes for j in route.junction_ids}
    header = (f"TriTrack generated routes | map={map_spec.name} seed={args.seed} "
              f"count={len(routes)} | road coverage "
              f"{len(covered_roads)}/{len(summary['roads'])}, junction coverage "
              f"{len(covered_junctions)}/{len(summary['junctions'])} | "
              "<scenarios> blocks are intentionally empty — add yours there")

    routegen.write_routes_xml(routes, out, header_comment=header)
    print(f"\nwrote {len(routes)} routes -> {out}")
    print(f"road coverage     {len(covered_roads)}/{len(summary['roads'])}")
    print(f"junction coverage {len(covered_junctions)}/{len(summary['junctions'])}")
    print("\nNext: add <scenario> entries to those routes "
          "(see scenarios/README.md), then run run_eval.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())

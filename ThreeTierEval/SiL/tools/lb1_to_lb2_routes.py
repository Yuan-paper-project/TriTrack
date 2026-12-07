#!/usr/bin/env python3
"""Convert a leaderboard-1.0 route XML to the leaderboard-2.0 shape, in place.

Bench2Drive's RouteParser wants

    <route id town><waypoints><position x y z/></waypoints><scenarios/></route>

Route generators that predate leaderboard 2 emit

    <route id town><waypoint x y z pitch roll yaw/></route>

which dies at route_parser.py:119 with
``AttributeError: 'NoneType' object has no attribute 'iter'`` — *after* CARLA has
already booted, so it reads like a simulator fault.

    python3 tools/lb1_to_lb2_routes.py routes/complete_scene_3_route.xml

Idempotent: a file already in leaderboard-2.0 form is left untouched. The
original is kept alongside as ``<name>.lb1-orig`` unless --no-backup.
pitch/roll/yaw are dropped — leaderboard 2 keypoints carry position only, and
the heading comes from the map.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Matches routes/cs3_*.xml, which tools/make_routes.py already writes.
WEATHER = dict(cloudiness="5.0", precipitation="0.0", precipitation_deposits="0.0",
               wind_intensity="10.0", sun_azimuth_angle="250.0",
               sun_altitude_angle="70.0", fog_density="2.0", wetness="0.0")


def convert(path: Path, backup: bool = True) -> bool:
    root = ET.parse(path).getroot()
    routes = list(root.iter("route"))
    if not routes:
        sys.exit(f"{path}: no <route> elements")
    if all(r.find("waypoints") is not None for r in routes):
        print(f"{path}: already leaderboard-2.0, unchanged")
        return False

    out = ET.Element("routes")
    for route in routes:
        r = ET.SubElement(out, "route", id=route.attrib["id"], town=route.attrib["town"])
        wps = ET.SubElement(r, "waypoints")
        src = (route.find("waypoints") or route).iter(
            "position" if route.find("waypoints") is not None else "waypoint")
        n = 0
        for wp in src:
            ET.SubElement(wps, "position", x=wp.attrib["x"], y=wp.attrib["y"],
                          z=wp.attrib.get("z", "0.0"))
            n += 1
        # patches.py would insert an empty <scenarios/> anyway; being explicit
        # keeps the file valid without TriTrack's patches.
        existing = route.find("scenarios")
        r.append(existing if existing is not None else ET.Element("scenarios"))
        existing_w = route.find("weathers")
        if existing_w is not None:
            r.append(existing_w)
        else:
            ws = ET.SubElement(r, "weathers")
            for pct in ("0", "100"):
                ET.SubElement(ws, "weather", route_percentage=pct, **WEATHER)
        print(f"  route {route.attrib['id']} ({route.attrib['town']}): {n} keypoints")

    if backup:
        shutil.copy2(path, path.with_suffix(path.suffix + ".lb1-orig"))
    ET.indent(out, space="   ")
    with open(path, "wb") as fh:
        fh.write(b'<?xml version="1.0" ?>\n')
        fh.write(b'<!-- converted to leaderboard-2.0 by tools/lb1_to_lb2_routes.py -->\n')
        ET.ElementTree(out).write(fh, encoding="utf-8")
    print(f"{path}: converted")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("routes", nargs="+", type=Path)
    p.add_argument("--no-backup", action="store_true")
    args = p.parse_args()
    for path in args.routes:
        convert(path, backup=not args.no_backup)


if __name__ == "__main__":
    main()

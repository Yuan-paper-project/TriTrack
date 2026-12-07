"""Turn a leaderboard ``results.json`` into the numbers a thesis needs.

    python -m tritrack.report results/my_agent_0816_142530.json
    python -m tritrack.report results/*.json --markdown results/summary.md --csv results/summary.csv

Reported, per the CARLA-leaderboard / Bench2Drive definitions:

* **Driving Score** — route completion x infraction penalty, per route and mean.
* **Route Completion** — % of the route driven.
* **Infraction Score** — the multiplicative penalty factor.
* **Success Rate** — fraction of routes completed with no infraction, which is
  the metric Bench2Drive reports per scenario type.
* **Per-scenario** success, and **per-ability** success over the Bench2Drive
  ability taxonomy (extend :data:`ABILITY_MAP` or ``configs/abilities.json``
  with your own scenario classes).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from tritrack import config

#: Infractions that do not disqualify a route from counting as a success.
#: Bench2Drive ignores the min-speed infraction here; the leaderboard scores it
#: at weight 0 as well.
IGNORED_INFRACTIONS = {"min_speed_infractions"}

#: Scenario class -> ability bucket. Add your own scenario classes here (or in
#: configs/abilities.json, which is merged on top of this).
ABILITY_MAP: dict[str, list[str]] = {
    "Overtaking": [
        "Accident", "AccidentTwoWays", "ConstructionObstacle",
        "ConstructionObstacleTwoWays", "HazardAtSideLane",
        "HazardAtSideLaneTwoWays", "ParkedObstacle", "ParkedObstacleTwoWays",
        "VehicleOpensDoorTwoWays",
    ],
    "Merging": [
        "CrossingBicycleFlow", "EnterActorFlow", "HighwayCutIn", "HighwayExit",
        "InterurbanActorFlow", "InterurbanAdvancedActorFlow",
        "MergerIntoSlowTraffic", "MergerIntoSlowTrafficV2",
        "NonSignalizedJunctionLeftTurn", "NonSignalizedJunctionLeftTurnEnterFlow",
        "NonSignalizedJunctionRightTurn", "ParkingExit", "SequentialLaneChange",
        "SignalizedJunctionLeftTurn", "SignalizedJunctionLeftTurnEnterFlow",
        "SignalizedJunctionRightTurn",
    ],
    "Emergency_Brake": [
        "BlockedIntersection", "ControlLoss", "DynamicObjectCrossing",
        "HardBreakRoute", "OppositeVehicleRunningRedLight",
        "OppositeVehicleTakingPriority", "ParkingCrossingPedestrian",
        "ParkingCutIn", "PedestrianCrossing", "StaticCutIn",
        "VehicleTurningRoute", "VehicleTurningRoutePedestrian",
    ],
    "Give_Way": ["InvadingTurn", "YieldToEmergencyVehicle"],
    "Traffic_Signs": [
        "BlockedIntersection", "CrossingBicycleFlow", "EnterActorFlow",
        "NonSignalizedJunctionLeftTurn", "NonSignalizedJunctionLeftTurnEnterFlow",
        "NonSignalizedJunctionRightTurn", "OppositeVehicleRunningRedLight",
        "OppositeVehicleTakingPriority", "PedestrianCrossing",
        "SignalizedJunctionLeftTurn", "SignalizedJunctionLeftTurnEnterFlow",
        "SignalizedJunctionRightTurn", "T_Junction", "VanillaNonSignalizedTurn",
        "VanillaNonSignalizedTurnEncounterStopsign",
        "VanillaSignalizedTurnEncounterGreenLight",
        "VanillaSignalizedTurnEncounterRedLight", "VehicleTurningRoute",
        "VehicleTurningRoutePedestrian",
    ],
}

#: Routes generated without any scenario are tagged with this name by
#: tritrack.patches; they measure pure navigation.
NAVIGATION_NAME = "Navigation"


def scenario_class(scenario_name: str) -> str:
    """Strip the per-route suffix off a scenario name.

    The leaderboard reports ``config.scenario_configs[0].name`` — the route
    XML's ``name=`` attribute — which by Bench2Drive convention is the class
    name plus ``_<n>`` so it stays unique across routes ("AccidentTwoWays_0").
    :data:`ABILITY_MAP` is keyed by the bare class name, so normalise here.
    """
    return re.sub(r"_\d+$", "", scenario_name)


def _load_ability_overrides() -> None:
    path = config.CONFIG_DIR / "abilities.json"
    if not path.is_file():
        return
    for ability, scenarios in json.loads(path.read_text()).items():
        ABILITY_MAP.setdefault(ability, [])
        for s in scenarios:
            if s not in ABILITY_MAP[ability]:
                ABILITY_MAP[ability].append(s)


_load_ability_overrides()


# --------------------------------------------------------------------------- #

def load_records(paths) -> list[dict]:
    records = []
    for path in paths:
        data = json.loads(Path(path).read_text())
        checkpoint = data.get("_checkpoint", {})
        for record in checkpoint.get("records", []):
            record = dict(record)
            record["_source"] = str(path)
            records.append(record)
    return records


def is_success(record: dict) -> bool:
    """Bench2Drive's per-scenario success: route finished, no infraction."""
    if record.get("scores", {}).get("score_route", 0) < 99.5:
        return False
    for name, events in record.get("infractions", {}).items():
        if name in IGNORED_INFRACTIONS:
            continue
        if events:
            return False
    return record.get("status", "").startswith("Completed") or \
        record.get("status", "") in ("Perfect", "Completed")


def infraction_counts(records) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        for name, events in record.get("infractions", {}).items():
            counts[name] += len(events)
    return dict(counts)


def summarise(records: list[dict]) -> dict:
    if not records:
        return {"n_routes": 0}

    ds = [r["scores"]["score_composed"] for r in records]
    rc = [r["scores"]["score_route"] for r in records]
    ip = [r["scores"]["score_penalty"] for r in records]
    successes = [is_success(r) for r in records]

    per_scenario: dict[str, list[bool]] = defaultdict(list)
    for record, ok in zip(records, successes):
        per_scenario[record.get("scenario_name") or "?"].append(ok)

    per_ability: dict[str, list[bool]] = defaultdict(list)
    for scenario, results in per_scenario.items():
        if scenario == NAVIGATION_NAME:
            per_ability["Navigation"].extend(results)
            continue
        cls = scenario_class(scenario)
        buckets = [a for a, names in ABILITY_MAP.items()
                   if scenario in names or cls in names]
        if not buckets:
            per_ability["Unassigned"].extend(results)
        for bucket in buckets:
            per_ability[bucket].extend(results)

    def stats(values):
        return {
            "mean": round(statistics.mean(values), 3),
            "std": round(statistics.pstdev(values), 3) if len(values) > 1 else 0.0,
            "min": round(min(values), 3),
            "max": round(max(values), 3),
        }

    return {
        "n_routes": len(records),
        "driving_score": stats(ds),
        "route_completion": stats(rc),
        "infraction_score": stats(ip),
        "success_rate": round(100.0 * sum(successes) / len(successes), 2),
        "total_km": round(sum(r["meta"].get("route_length", 0) for r in records) / 1000.0, 3),
        "game_hours": round(sum(r["meta"].get("duration_game", 0) for r in records) / 3600.0, 3),
        "infractions": infraction_counts(records),
        "per_scenario": {k: (sum(v), len(v)) for k, v in sorted(per_scenario.items())},
        "per_ability": {k: (sum(v), len(v)) for k, v in sorted(per_ability.items())},
    }


# --------------------------------------------------------------------------- #

def _rate(hit_total) -> str:
    hits, total = hit_total
    return f"{100.0 * hits / total:6.2f}%  ({hits}/{total})" if total else "     -"


def format_text(records, summary) -> str:
    if not records:
        return ("No route records found. Either the run has not finished a "
                "single route yet, or it crashed before the first one — check "
                "the .live.txt next to the results json.")

    lines = []
    lines.append("=" * 78)
    lines.append("PER ROUTE")
    lines.append("=" * 78)
    lines.append(f"{'route':<28} {'scenario':<26} {'DS':>7} {'RC':>7} {'IS':>6}  status")
    for r in records:
        lines.append(
            f"{r.get('route_id', '?'):<28} {str(r.get('scenario_name')):<26} "
            f"{r['scores']['score_composed']:7.2f} {r['scores']['score_route']:7.2f} "
            f"{r['scores']['score_penalty']:6.2f}  {r.get('status', '?')}"
            + ("" if is_success(r) else "   [not a success]"))

    lines.append("")
    lines.append("=" * 78)
    lines.append("AGGREGATE")
    lines.append("=" * 78)
    lines.append(f"routes evaluated   {summary['n_routes']}"
                 f"   ({summary['total_km']} km, {summary['game_hours']} h sim time)")
    for key, label in (("driving_score", "Driving Score"),
                       ("route_completion", "Route Completion"),
                       ("infraction_score", "Infraction Score")):
        s = summary[key]
        lines.append(f"{label:<18} {s['mean']:7.3f}  (sd {s['std']:.3f}, "
                     f"min {s['min']:.2f}, max {s['max']:.2f})")
    lines.append(f"{'Success Rate':<18} {summary['success_rate']:7.2f}%"
                 "   (route completed with zero infractions)")

    lines.append("")
    lines.append("INFRACTIONS (total events)")
    for name, count in sorted(summary["infractions"].items(), key=lambda kv: -kv[1]):
        if count:
            lines.append(f"   {name:<38} {count}")
    if not any(summary["infractions"].values()):
        lines.append("   none")

    lines.append("")
    lines.append("SUCCESS BY SCENARIO")
    for name, hit_total in summary["per_scenario"].items():
        lines.append(f"   {name:<38} {_rate(hit_total)}")

    lines.append("")
    lines.append("SUCCESS BY ABILITY")
    for name, hit_total in summary["per_ability"].items():
        lines.append(f"   {name:<38} {_rate(hit_total)}")
    if "Unassigned" in summary["per_ability"]:
        lines.append("   (assign your scenario classes to an ability in "
                     "tritrack/report.py ABILITY_MAP)")
    return "\n".join(lines)


def format_markdown(records, summary) -> str:
    out = ["# TriTrack evaluation summary", ""]
    out.append(f"- routes: **{summary['n_routes']}** "
               f"({summary['total_km']} km, {summary['game_hours']} h sim time)")
    out.append(f"- Driving Score: **{summary['driving_score']['mean']:.2f}** "
               f"(sd {summary['driving_score']['std']:.2f})")
    out.append(f"- Route Completion: **{summary['route_completion']['mean']:.2f}**")
    out.append(f"- Infraction Score: **{summary['infraction_score']['mean']:.2f}**")
    out.append(f"- Success Rate: **{summary['success_rate']:.2f}%**")
    out += ["", "## Per route", "",
            "| route | scenario | DS | RC | IS | status | success |",
            "|---|---|---:|---:|---:|---|---|"]
    for r in records:
        out.append(f"| {r.get('route_id','?')} | {r.get('scenario_name')} "
                   f"| {r['scores']['score_composed']:.2f} "
                   f"| {r['scores']['score_route']:.2f} "
                   f"| {r['scores']['score_penalty']:.2f} "
                   f"| {r.get('status','?')} | {'yes' if is_success(r) else 'no'} |")

    for title, key in (("Success by scenario", "per_scenario"),
                       ("Success by ability", "per_ability")):
        out += ["", f"## {title}", "", "| name | success rate | n |", "|---|---:|---:|"]
        for name, (hits, total) in summary[key].items():
            rate = f"{100.0 * hits / total:.1f}%" if total else "-"
            out.append(f"| {name} | {rate} | {total} |")

    out += ["", "## Infractions", "", "| type | events |", "|---|---:|"]
    for name, count in sorted(summary["infractions"].items(), key=lambda kv: -kv[1]):
        out.append(f"| {name} | {count} |")
    return "\n".join(out) + "\n"


def write_csv(records, path: Path) -> None:
    import csv

    infraction_names = sorted({k for r in records for k in r.get("infractions", {})})
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["route_id", "scenario", "weather", "driving_score",
                         "route_completion", "infraction_score", "status",
                         "success", "route_length_m", "duration_game_s"]
                        + infraction_names)
        for r in records:
            writer.writerow([
                r.get("route_id"), r.get("scenario_name"), r.get("weather_id"),
                r["scores"]["score_composed"], r["scores"]["score_route"],
                r["scores"]["score_penalty"], r.get("status"),
                int(is_success(r)), r["meta"].get("route_length"),
                r["meta"].get("duration_game"),
            ] + [len(r.get("infractions", {}).get(n, [])) for n in infraction_names])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+", help="one or more leaderboard results json")
    p.add_argument("--markdown", default=None, help="also write a markdown report")
    p.add_argument("--csv", default=None, help="also write a per-route csv")
    p.add_argument("--json", default=None, help="also write the summary as json")
    args = p.parse_args()

    records = load_records(args.results)
    summary = summarise(records)
    print(format_text(records, summary))

    if args.markdown:
        Path(args.markdown).write_text(format_markdown(records, summary))
        print(f"\nwrote {args.markdown}")
    if args.csv:
        write_csv(records, Path(args.csv))
        print(f"wrote {args.csv}")
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

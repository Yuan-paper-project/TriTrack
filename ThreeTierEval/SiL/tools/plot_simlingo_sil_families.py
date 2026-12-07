"""Grouped bar chart of SimLingo's SiL results on cs3_bench100 per scenario family.

Pools results/simlingo_r0_4.json, simlingo_r5_24.json and simlingo_r11_99.json as one
evaluation, maps every route to its scenario class via the September 2026 routes file,
groups classes into the five families of Table 4.2 and plots mean DS, RC and IS x 100.

    python tools/plot_simlingo_sil_families.py [--out PATH]
"""
import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RESULTS = [REPO / "results" / f for f in
           ("simlingo_r0_4.json", "simlingo_r5_24.json", "simlingo_r11_99.json")]
# The routes file the SimLingo runs used (Sept 2026). The live cs3_bench100.xml was
# revised on 2026-10-08; this backup is the pre-revision copy.
ROUTES = REPO / "routes" / "cs3_bench100.xml.bak-20261008-222043"

FAMILIES = {
    "Junction control": [
        "T_Junction", "BlockedIntersection", "VanillaNonSignalizedTurn",
        "VanillaNonSignalizedTurnEncounterStopsign",
        "VanillaSignalizedTurnEncounterGreenLight",
        "VanillaSignalizedTurnEncounterRedLight"],
    "Junction conflict": [
        "EnterActorFlow", "NonSignalizedJunctionLeftTurn",
        "NonSignalizedJunctionLeftTurnEnterFlow", "NonSignalizedJunctionRightTurn",
        "OppositeVehicleRunningRedLight", "OppositeVehicleTakingPriority",
        "SignalizedJunctionLeftTurn", "SignalizedJunctionLeftTurnEnterFlow",
        "SignalizedJunctionRightTurn", "VehicleTurningRoute",
        "VehicleTurningRoutePedestrian"],
    "Lane hazard": [
        "Accident", "ConstructionObstacle", "ControlLoss", "HardBreakRoute",
        "HazardAtSideLane", "ParkedObstacle", "YieldToEmergencyVehicle",
        "MotorcycleAtSideLane"],
    "Oncoming overtake": [
        "AccidentTwoWays", "ConstructionObstacleTwoWays", "HazardAtSideLaneTwoWays",
        "ParkedObstacleTwoWays", "VehicleOpensDoorTwoWays",
        "MotorcycleAtSideLaneTwoWays"],
    "Vulnerable road user": ["DynamicObjectCrossing", "PedestrianCrossing"],
}

EXPECTED_ROUTES = {
    5: "NonSignalizedJunctionRightTurn_1", 19: "Accident_1",
    40: "VanillaNonSignalizedTurnEncounterStopsign_2", 43: "BlockedIntersection_2",
    53: "ConstructionObstacle_2", 54: "HazardAtSideLane_2", 63: "PedestrianCrossing_2",
    84: "ParkedObstacle_3", 91: "VehicleOpensDoorTwoWays_3"}
EXPECTED_OVERALL = {"DS": 31.58, "RC": 60.79, "IS": 0.546}
EXPECTED_FAMILY = {"Junction control": (18, 43.5), "Junction conflict": (34, 25.6),
                   "Lane hazard": (24, 30.4), "Oncoming overtake": (18, 27.3),
                   "Vulnerable road user": (6, 47.4)}

COLORS = {"DS": "#2a78d6", "RC": "#eb6834", "IS": "#1baf7a"}
LABELS = {"DS": "Driving Score", "RC": "Route Completion (%)",
          "IS": "Infraction Score (× 100)"}


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def load_route_classes():
    names = {}
    for rt in ET.parse(ROUTES).getroot().iter("route"):
        scen = [s.get("name") for s in rt.iter("scenario")]
        if len(scen) != 1:
            fail(f"route {rt.get('id')} has {len(scen)} scenarios")
        names[int(rt.get("id"))] = scen[0]
    for rid, want in EXPECTED_ROUTES.items():
        if names.get(rid) != want:
            fail(f"route {rid} is {names.get(rid)}, expected {want}; wrong routes file?")
    return names


def load_records(names):
    recs = {}
    for path in RESULTS:
        for r in json.load(open(path))["_checkpoint"]["records"]:
            rid = int(re.match(r"RouteScenario_(\d+)_rep", r["route_id"]).group(1))
            if rid in recs:
                fail(f"route {rid} appears twice ({path.name})")
            if r["scenario_name"] != names[rid]:
                fail(f"route {rid}: result says {r['scenario_name']}, routes file says {names[rid]}")
            s = r["scores"]
            recs[rid] = {"DS": s["score_composed"], "RC": s["score_route"],
                         "IS": s["score_penalty"]}
    if sorted(recs) != list(range(100)):
        fail(f"expected routes 0-99, got {len(recs)} routes")
    return recs


def class_to_family():
    out = {}
    for fam, classes in FAMILIES.items():
        for c in classes:
            if c in out:
                fail(f"class {c} is in both {out[c]} and {fam}")
            out[c] = fam
    if len(out) != 33:
        fail(f"expected 33 classes, got {len(out)}")
    return out


def mean(xs):
    return sum(xs) / len(xs)


def aggregate():
    names = load_route_classes()
    recs = load_records(names)
    fam_of = class_to_family()
    used = {re.sub(r"_\d+$", "", n) for n in names.values()}
    if used != set(fam_of):
        fail(f"classes in routes but not in a family: {sorted(used - set(fam_of))}; "
             f"in a family but not in routes: {sorted(set(fam_of) - used)}")

    overall = {k: mean([r[k] for r in recs.values()]) for k in ("DS", "RC", "IS")}
    fams = {}
    for fam in FAMILIES:
        rs = [recs[i] for i in recs if fam_of[re.sub(r"_\d+$", "", names[i])] == fam]
        fams[fam] = {"n": len(rs), **{k: mean([r[k] for r in rs]) for k in ("DS", "RC", "IS")}}

    print(f"{'family':<22}{'n':>4}{'DS':>8}{'RC':>8}{'IS':>8}")
    for fam, v in fams.items():
        print(f"{fam:<22}{v['n']:>4}{v['DS']:>8.1f}{v['RC']:>8.1f}{v['IS']:>8.3f}")
    print(f"{'overall':<22}{len(recs):>4}{overall['DS']:>8.2f}{overall['RC']:>8.2f}"
          f"{overall['IS']:>8.3f}")

    if (round(overall["DS"], 2), round(overall["RC"], 2), round(overall["IS"], 3)) != \
            tuple(EXPECTED_OVERALL.values()):
        fail(f"overall means {overall} != {EXPECTED_OVERALL}")
    for fam, (n, ds) in EXPECTED_FAMILY.items():
        if fams[fam]["n"] != n or round(fams[fam]["DS"], 1) != ds:
            fail(f"{fam}: n={fams[fam]['n']} DS={fams[fam]['DS']:.2f}, expected {n} / {ds}")
    print("sanity checks passed")
    return fams, overall


def plot(fams, overall, out):
    # Latin Modern (the LaTeX default body font) ships with TeX Live but is not on
    # matplotlib's font path; register it if present, else fall back.
    for f in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lmroman10-*.otf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    })
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    keys = ("DS", "RC", "IS")
    width = 0.26
    gap_pt = 2.0  # white gap between adjacent bars, drawn as a white edge (half on each bar)
    for j, k in enumerate(keys):
        xs = [i + (j - 1) * width for i in range(len(fams))]
        vals = [v[k] * (100 if k == "IS" else 1) for v in fams.values()]
        ax.bar(xs, vals, width, color=COLORS[k], label=LABELS[k],
               edgecolor="white", linewidth=gap_pt / 2, zorder=3)
        for x, y in zip(xs, vals):
            ax.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom", fontsize=6.5, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ref = overall[k] * (100 if k == "IS" else 1)
        ax.axhline(ref, color=COLORS[k], lw=0.7, ls=(0, (4, 3)), alpha=0.8, zorder=2)

    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([f"{fam}\n$n$ = {v['n']}" for fam, v in fams.items()])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.55, len(fams) - 0.45)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False,
              handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "figures" / "simlingo_sil_families.pdf"))
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plot(*aggregate(), args.out)

"""Run the weight-window benchmark suite.

    python tools/vr_suite/run.py smoke                      # every case, briefly, analog
    python tools/vr_suite/run.py generate CASE [...]        # windows, saved under OUT/windows
    python tools/vr_suite/run.py run CASE ARM --histories N --seeds 1 2 3 4

An arm is ``analog``, or ``ww`` with the case's saved windows and their
default checks, optionally followed by ``:option=value`` settings passed to
the windows (for example ``ww:checks=collision`` for collision checks only, or
``ww:checks=collision+exit,crossing_factor=10``, or ``ww:interpolated=1`` for
windows blended between voxel centres). Each run appends one
JSON line to ``OUT/results.jsonl`` with the detector's mean, relative error,
transport time and figure of merit per transport second, so arms compare at
equal seeds and windows.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cases
import yamc

OUT = Path(os.environ.get("VR_SUITE_OUT", Path(__file__).resolve().parent / "out"))


def _windows_path(case: str, particle: str, tag: str = "") -> Path:
    return OUT / "windows" / f"{case}{tag}_{particle}.arrow"


def generate(
    case_name: str,
    histories: int,
    threads: int | None,
    energy_bins,
    local: bool = False,
    coupled: bool = False,
    default: bool = False,
    seed: int = 12345,
) -> None:
    """Generate DeGVR windows for every particle of the case, once, and save
    them, so every arm and seed uses the same windows. Windows with
    ``energy_bins="auto"`` (arm ``wwe``) and local windows for the detector
    cell (``local``, arm ``wwl``) are saved under their own names, and so are
    those of a user who sets nothing (``default``, arm ``wwd``): every choice
    automatic, aimed at the case's tallies."""
    if default:
        _generate_default(case_name, histories, threads, seed)
        return
    tag = "_localc" if local and coupled else "_local" if local else "_auto" if energy_bins == "auto" else ""
    case = cases.build(case_name)
    model = case.make_model([])
    targets = case.extra.get("target_cells", ["detector"])
    detector = [c for c in model.geometry.cells if c.name in targets] if local else None
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    if local and coupled:
        # Both particles' windows at once, from their forward importances.
        t0 = time.perf_counter()
        generator = yamc.WeightWindowGeneratorDeGVR(
            mesh=case.window_mesh, particle=list(case.particles), targets=detector
        )
        both = model.generate_weight_windows(
            generator, total_particles=histories, seed=seed, threads=threads
        )
        for windows in both:
            windows.to_arrow(str(_windows_path(case_name, windows.particle, tag)))
        print(f"{case_name}: coupled local windows in {time.perf_counter() - t0:.1f} s")
        return
    # A coupled case's global windows come from one coupled generation: its
    # passes see both particles, and windows from importances count the
    # photons a neutron makes. Generated a particle at a time, the photon
    # windows knew nothing of the neutrons (3x worse on c_steel_water).
    # Local windows serve the particle the source emits.
    if local:
        requests = [case.particles[0]]
    elif len(case.particles) > 1:
        requests = [list(case.particles)]
    else:
        requests = list(case.particles)
    for particle in requests:
        t0 = time.perf_counter()
        generator = yamc.WeightWindowGeneratorDeGVR(
            mesh=case.window_mesh,
            particle=particle,
            energy_bins=energy_bins,
            targets=detector if local else None,
        )
        generated = model.generate_weight_windows(
            generator, total_particles=histories, seed=seed, threads=threads
        )
        for windows in generated if isinstance(generated, list) else [generated]:
            windows.to_arrow(str(_windows_path(case_name, windows.particle, tag)))
            g = windows.generation or {}
            print(
                f"{case_name} {windows.particle}: generated in {time.perf_counter() - t0:.1f} s, "
                f"N={g.get('density_reduction')}, "
                f"bin errors {g.get('fiducial', {}).get('bin_relative_error')} / "
                f"{g.get('asymptotic', {}).get('bin_relative_error')}"
            )


def _generate_default(case_name: str, histories: int, threads: int | None, seed: int) -> None:
    """Windows from ``Model.generate_weight_windows`` with no generator, aimed at
    the tallies in the case's ``extra["target_tallies"]``, or at all of them
    but its global one."""
    case = cases.build(case_name)
    full = case.make_model([])
    names = case.extra.get("target_tallies")
    tallies = [
        t for t in full.tallies if (t.name in names if names else t.name != case.global_tally)
    ]
    # A mesh model does not give its geometry back, so a case with nothing to
    # leave out is generated for as it is.
    model = (
        full
        if len(tallies) == len(full.tallies)
        else yamc.Model(
            geometry=full.geometry,
            source=full.source,
            tallies=tallies,
            transport_secondary_photons=full.transport_secondary_photons,
            verbose=[],
        )
    )
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    generated = model.generate_weight_windows(total_particles=histories, seed=seed, threads=threads)
    for windows in generated if isinstance(generated, list) else [generated]:
        windows.to_arrow(str(_windows_path(case_name, windows.particle, "_default")))
    print(f"{case_name}: default windows in {time.perf_counter() - t0:.1f} s")


def _load_windows(case, tag: str = "") -> list:
    return [
        yamc.WeightWindowBounds.from_arrow(str(_windows_path(case.name, p, tag)))
        for p in case.particles
        if _windows_path(case.name, p, tag).exists()
    ]


def run(
    case_name: str,
    arm: str,
    histories: int | None,
    seeds,
    threads: int | None,
    maps: bool,
    seconds: float | None = None,
) -> None:
    """Run ``arm`` of the case once per seed, for ``histories`` or for
    ``seconds`` of wall time."""
    case = cases.build(case_name)
    kind, _, options = arm.partition(":")
    windows = {"analog": [], "ww": None, "wwe": None, "wwl": None, "wwlc": None, "wwd": None}[kind]
    if windows is None:
        windows = _load_windows(
            case, {"ww": "", "wwe": "_auto", "wwl": "_local", "wwlc": "_localc", "wwd": "_default"}[kind]
        )
    settings = dict(o.split("=", 1) for o in options.split(",") if o)
    for w in windows:
        if "checks" in settings:
            w.checks = settings["checks"].split("+")
        if "crossing_factor" in settings:
            w.crossing_factor = float(settings["crossing_factor"])
        if "interpolated" in settings:
            w.interpolated = settings["interpolated"] in ("1", "true", "yes")
    model = case.make_model(windows)
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        results = model.simulate_transport(
            total_particles=histories,
            max_runtime=seconds,
            seed=seed,
            threads=threads,
            weight_window_maps=maps and bool(windows),
        )
        r = results[case.tally]
        mean, rel, vov = cases.detector_result(results, case)
        n = r.n_histories
        t = results.time_to_error(case.tally, 0.05)
        secs = t["seconds_per_history"] * n
        record = {
            "case": case_name,
            "arm": arm,
            "seed": seed,
            "histories": n,
            "threads": threads,
            "mean": mean,
            "relative_error": rel,
            "transport_secs": secs,
            "fom": 1.0 / (rel**2 * secs) if rel > 0 else 0.0,
            "time_to_5pct": t["seconds"],
            "vov": vov,
            "global": cases.global_error(results, case),
            "doses": cases.doses(results, case),
            "checks": r.statistical_checks if hasattr(r, "statistical_checks") else None,
            "ww": results.weight_window_stats,
            "findings": [f["code"] for f in results.diagnose()],
            "tallies": {
                tt.name: [results[tt.name].mean[0], results[tt.name].relative_error[0]]
                for tt in model.tallies
            },
            "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(OUT / "results.jsonl", "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        print(
            f"{case_name} {arm} seed {seed}: {mean:.4e} +/- {rel:.3f}  "
            f"{secs:.1f} s  FOM {record['fom']:.3g}"
        )


def smoke(threads: int | None) -> None:
    for name in cases.CASES:
        case = cases.build(name)
        model = case.make_model([])
        t0 = time.perf_counter()
        results = model.simulate_transport(total_particles=20_000, seed=1, threads=threads)
        mean, rel, _ = cases.detector_result(results, case)
        print(
            f"{name:12s} {mean:.3e} +/- {rel:.3f}  "
            f"{time.perf_counter() - t0:.1f} s  lost {len(model.lost_particles) if hasattr(model, 'lost_particles') else '?'}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--threads", type=int)
    g = sub.add_parser("generate")
    g.add_argument("cases", nargs="+")
    g.add_argument("--histories", type=int, default=200_000)
    g.add_argument("--threads", type=int)
    g.add_argument("--energy-bins", default=None, help='"auto" for automatic groups')
    g.add_argument("--local", action="store_true", help="local windows for the detector cell")
    g.add_argument(
        "--coupled",
        action="store_true",
        help="with --local on a coupled case, both particles' windows from forward importances",
    )
    g.add_argument(
        "--default",
        action="store_true",
        help="windows with every setting automatic, aimed at the case's tallies",
    )
    g.add_argument("--seed", type=int, default=12345, help="the generation's random seed")
    r = sub.add_parser("run")
    r.add_argument("case")
    r.add_argument("arm")
    r.add_argument("--histories", type=int)
    r.add_argument("--seconds", type=float, help="wall time per run instead of --histories")
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    r.add_argument("--threads", type=int)
    r.add_argument("--maps", action="store_true")
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke(a.threads)
    elif a.cmd == "generate":
        names = cases.CASES if a.cases == ["all"] else a.cases
        for name in names:
            generate(name, a.histories, a.threads, a.energy_bins, a.local, a.coupled, a.default, a.seed)
    else:
        if (a.histories is None) == (a.seconds is None):
            ap.error("give one of --histories and --seconds")
        run(a.case, a.arm, a.histories, a.seeds, a.threads, a.maps, a.seconds)


if __name__ == "__main__":
    main()

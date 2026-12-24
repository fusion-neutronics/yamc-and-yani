"""Compare arms of a case fairly on a shared machine.

    python interleave.py CASE [CASE ...] --arms ARM [ARM ...] --seconds 15 --seeds 21 22 23 24

``run.py`` runs one arm for every seed, then the next arm, and scores each
run by its wall time: other work on the machine while one arm runs makes that
arm look slow. Here every arm of a case is built once and warmed up, then the
seeds are cycled over the arms (seed 1 of every arm, then seed 2, ...), so a
change in load falls on every arm alike. Each run also records the process's
CPU seconds, and its figure of merit is per CPU second, which other work on
the machine barely moves. Records go to ``$VR_SUITE_OUT/results.jsonl``, as
``run.py`` writes them, with ``fom`` per CPU second and ``fom_wall`` per
transport second.
"""

from __future__ import annotations

import argparse
import json
import time

import cases
import run as suite


def _arm_model(case, arm):
    kind, _, options = arm.partition(":")
    tag = {"ww": "", "wwe": "_auto", "wwl": "_local", "wwlc": "_localc", "wwd": "_default"}.get(kind)
    windows = [] if kind == "analog" else suite._load_windows(case, tag)
    settings = dict(o.split("=", 1) for o in options.split(",") if o)
    for w in windows:
        if "checks" in settings:
            w.checks = settings["checks"].split("+")
        if "crossing_factor" in settings:
            w.crossing_factor = float(settings["crossing_factor"])
        if "interpolated" in settings:
            w.interpolated = settings["interpolated"] in ("1", "true", "yes")
    return case.make_model(windows), bool(windows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[21, 22, 23, 24])
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    suite.OUT.mkdir(parents=True, exist_ok=True)
    for name in a.cases:
        case = cases.build(name)
        models = {}
        for arm in a.arms:
            try:
                models[arm] = _arm_model(case, arm)
            except Exception as e:  # missing windows for an arm: skip it
                print(f"{name} {arm}: skipped ({e})")
        for model, _ in models.values():
            model.simulate_transport(total_particles=200, seed=1, threads=a.threads)  # warm up
        for seed in a.seeds:
            for arm, (model, windowed) in models.items():
                cpu0, wall0 = time.process_time(), time.perf_counter()
                results = model.simulate_transport(max_runtime=a.seconds, seed=seed, threads=a.threads)
                cpu = time.process_time() - cpu0
                wall = time.perf_counter() - wall0
                r = results[case.tally]
                mean, rel, vov = cases.detector_result(results, case)
                n = r.n_histories
                transport = results.time_to_error(case.tally, 0.05)["seconds_per_history"] * n
                glob = cases.global_error(results, case)
                record = {
                    "case": name,
                    "arm": arm,
                    "seed": seed,
                    "histories": n,
                    "threads": a.threads,
                    "mean": mean,
                    "relative_error": rel,
                    "cpu_secs": cpu,
                    "wall_secs": wall,
                    "transport_secs": transport,
                    "fom": 1.0 / (rel**2 * cpu) if rel > 0 else 0.0,
                    "fom_wall": 1.0 / (rel**2 * transport) if rel > 0 else 0.0,
                    "vov": vov,
                    # Over the case's global mesh tally, if it has one; its
                    # figure of merit, per CPU second, is ``fomg``.
                    # Each detector's figure of merit, for cases with more
                    # than one target: windows for several tallies are
                    # judged by the one they serve worst.
                    "fom_tallies": {
                        name: (1.0 / (e**2 * cpu) if e > 0 else 0.0)
                        for name in case.extra.get("detector_tallies", [case.tally])
                        for e in [cases.detector_result(results, case, name)[1]]
                    },
                    "global": glob,
                    # A shutdown-dose case's dose at every cooling step.
                    "doses": cases.doses(results, case),
                    "fomg": 1.0 / (glob["mean_re2"] * cpu) if glob else None,
                    # Every tally's first bin, for cases scoring more than
                    # one (the tokamak's neutron and photon dose).
                    "tallies": {
                        t.name: [results[t.name].mean[0], results[t.name].relative_error[0]]
                        for t in model.tallies
                    },
                    "ww": results.weight_window_stats if windowed else None,
                    "findings": [f["code"] for f in results.diagnose()],
                    "method": "interleaved-cpu",
                    "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                with open(suite.OUT / "results.jsonl", "a") as f:
                    f.write(json.dumps(record, default=str) + "\n")
                print(
                    f"{name} {arm} seed {seed}: {mean:.4e} +/- {rel:.3f}  "
                    f"cpu {cpu:.0f} s  FOM/cpu-s {record['fom']:.3g}"
                    + (f"  global FOM/cpu-s {record['fomg']:.3g}" if glob else ""),
                    flush=True,
                )


if __name__ == "__main__":
    main()

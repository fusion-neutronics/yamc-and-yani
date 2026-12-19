#!/usr/bin/env python3
"""Regenerate the exact answers the CRAM48 solver is tested against.

Draws random decay and irradiation networks the way
``crates/yani/tests/cram_properties.rs`` does and writes, for each step,
exp(A t) n0 to ``crates/yani/tests/fixtures/cram_reference.json``, with the
matrices, so the test that reads it needs no high-precision library.

Each entry of A is one double and every step is a power of two, so the solver
forms A t without rounding: the matrix it factors is exactly the one
exponentiated here, and every error the test sees is the solver's own.

The exponential is arb's (python-flint), whose ball arithmetic bounds its own
error. A value is kept once its ball is narrower than 2^-100 of it plus 2^-200
of the network's atoms, raising the precision until every value is, so each is
the exact answer rounded to a double, to far below anything a double solve
resolves. The columns of A sum to zero, but for the rounding of its diagonal,
so the exact answer keeps the atoms to within 1e-9: each is checked to, which
a transposed matrix would fail.

Usage:
    pip install python-flint
    python scripts/gen_cram_reference.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import flint

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "crates/yani/tests/fixtures/cram_reference.json"
NETWORKS = 8
NUCLIDES = 40
# Shortest half-life (s), reactions drawn and steps of each regime, as in
# cram_properties.rs: 1 ms, 1 s, 1 h, 1 y, then 68 y and 36 million years for
# decay, 8.5 y and 68 y for irradiation, each to a power of two.
REGIMES = {
    "decay": (1e-17, 0, [2.0**k for k in (-10, 0, 12, 25, 31, 50)]),
    "irradiation": (1e-6, 30, [2.0**k for k in (-10, 0, 12, 25, 28, 31)]),
}


def six(x: float) -> float:
    """``x`` to six significant figures, which keeps the file short."""
    return float(f"{x:.5e}")


def draw(
    rng: random.Random, shortest: float, reactions: int
) -> tuple[list, list[float]]:
    """A matrix as (row, column, value) triplets, one per entry, and the atoms
    it starts from.

    Half-lives are log-uniform from ``shortest`` to 1e17 s. Four in five
    nuclides decay, the last never does, and a decay only feeds later
    nuclides. Reactions of 1e-12 to 1e-4 /s run between random nuclides, both
    ways, so they close production cycles. A quarter of the nuclides start
    empty, the rest with 1 to 1e22 atoms.
    """

    def below(k: int) -> int:
        return int(rng.random() * k)

    def log_uniform(lo: float, hi: float) -> float:
        return lo * (hi / lo) ** rng.random()

    n = NUCLIDES
    a = []
    for i in range(n - 1):
        if below(5) == 0:
            continue
        lam = six(math.log(2) / log_uniform(shortest, 1e17))
        a.append((i, i, -lam))
        for share in ([1.0], [0.5, 0.5], [0.5, 0.25, 0.25])[below(3)]:
            a.append((i + 1 + below(n - 1 - i), i, share * lam))
    for _ in range(reactions):
        origin = below(n)
        target = (origin + 1 + below(n - 1)) % n
        rate = six(log_uniform(1e-12, 1e-4))
        a += [(target, origin, rate), (origin, origin, -rate)]
    n0 = [0.0 if below(4) == 0 else six(log_uniform(1.0, 1e22)) for _ in range(n)]
    entries: dict[tuple[int, int], float] = {}
    for r, c, v in a:
        entries[r, c] = entries.get((r, c), 0.0) + v
    return [(r, c, v) for (r, c), v in sorted(entries.items())], n0


def exact(a: list, n0: list[float], t: float) -> list[float]:
    """exp(A t) n0, rounded to doubles."""
    total = sum(n0)
    for prec in (512, 1024, 2048, 4096):
        flint.ctx.prec = prec
        m = flint.arb_mat(len(n0), len(n0))
        for r, c, v in a:
            m[r, c] += v
        x = (m * t).exp() * flint.arb_mat([[v] for v in n0])
        balls = [x[i, 0] for i in range(len(n0))]
        if all(b.rad() < abs(b.mid()) * 2.0**-100 + total * 2.0**-200 for b in balls):
            break
    else:
        raise ValueError(f"exp(A t) n0 is not resolved at 4096 bits for t = {t}")
    atoms = sum(flint.arb(v) for v in n0)
    if not abs(sum(balls) - atoms) < atoms * 1e-9:
        raise ValueError(f"exp(A t) n0 loses atoms at t = {t}")
    return [float(b.mid().str(40, radius=False)) for b in balls]


def main() -> None:
    rng = random.Random(0)
    lines = []
    for regime, (shortest, reactions, steps) in REGIMES.items():
        for _ in range(NETWORKS):
            a, n0 = draw(rng, shortest, reactions)
            answers = [exact(a, n0, t) for t in steps]
            network = {
                "regime": regime,
                "matrix": a,
                "n0": n0,
                "steps": steps,
                "exact": answers,
            }
            lines.append(json.dumps(network, separators=(",", ":")))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text('{"networks":[\n' + ",\n".join(lines) + "\n]}\n")


if __name__ == "__main__":
    main()

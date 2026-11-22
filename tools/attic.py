"""Search where each liner passes the throat (decisions M21).

Usage: uv run python tools/attic.py [--seed N] [--rounds N]

Below the throat the liners fan out across the attic to their lanes, each on an S-bend of
LINER_BEND_RADIUS (cad/routes.py). Which place in the throat a liner takes, and how far it
runs straight on before it turns, decides how close two liners come. This tool searches both
for the widest gap between any two liners of a face and prints THROAT_PLAN for
cad/parameters.py. tests/test_routes.py holds the typed plan to the gap this finds.

The outer liners cross the attic furthest, about 30 mm towards +X and 22 mm towards -X,
through a corridor two liners wide, so they go first: the four bound for one side take the
four places at that end of the throat's first two rows, and every order and delay is tried.
The inner liners take the places between, and a climbing search tries their orders and delays.
"""

from __future__ import annotations

import argparse
import itertools
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from cad import forearm as F  # noqa: E402
from cad import parameters as P  # noqa: E402
from cad import routes as R  # noqa: E402

DELAYS = (0.0, P.ATTIC_STEP / 2, P.ATTIC_STEP)


def dense(pts: np.ndarray, step: float = 0.5) -> np.ndarray:
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out += [a + (b - a) * i / n for i in range(n)]
    return np.array(out + [pts[-1]])


def gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2).min()))


def outer_plan(face: "Face") -> dict[int, tuple[int, float]]:
    """Liner index -> (place, delay) for a face's outer liners: for each side of the forearm, every
    order of its four liners over the four places at that end of the throat's first two rows,
    with every choice of delay, and the one that keeps them furthest apart."""
    rows = [n for _, n in P.THROAT_ROWS]
    first, second = list(range(rows[0])), list(range(rows[0], rows[0] + rows[1]))
    out: dict[int, tuple[int, float]] = {}
    for col in (1, -1):
        liners = [i for i, s in enumerate(face.seats) if s.kind == "outer" and s.col == col]
        places = first[:2] + second[:2] if col > 0 else first[-2:] + second[-2:]
        best = (-1.0, None)
        for order in itertools.permutations(places, len(liners)):
            for delays in itertools.product(DELAYS, repeat=len(liners)):
                runs = [face.run(i, pl, d) for i, pl, d in zip(liners, order, delays)]
                if any(r is None for r in runs):
                    continue
                score = min(gap(a, b) for a, b in itertools.combinations(runs, 2))
                if score > best[0] + 1e-9:
                    best = (score, dict(zip(liners, zip(order, delays))))
        out.update(best[1])
    return out


class Face:
    def __init__(self, side: int):
        self.side = side
        self.seats = [s for s in F.row_seats() if s.side == side and s.joint != "spare"]
        self.places = F.throat_slots(side)
        self.cache: dict[tuple[int, int, float], np.ndarray | None] = {}
        self.gaps: dict[tuple, float] = {}
        self.fixed: dict[int, tuple[int, float]] = {}
        self.fixed = outer_plan(self)
        taken = {pl for pl, _ in self.fixed.values()}
        inner = [i for i, s in enumerate(self.seats) if s.kind == "inner"]
        self.groups = [(inner, [i for i in range(len(self.places)) if i not in taken])]  # (liners the search places, places they may use)

    def run(self, liner: int, place: int, delay: float) -> np.ndarray | None:
        key = (liner, place, delay)
        if key not in self.cache:
            try:
                self.cache[key] = dense(R.attic_run(self.seats[liner], self.places[place], delay)[1:])
            except ValueError:
                self.cache[key] = None
        return self.cache[key]

    def pair(self, a: tuple[int, int, float], b: tuple[int, int, float]) -> float:
        """Centre-to-centre gap between two liners, each given as (liner, place, delay); -1 if either does not fit."""
        key = (a, b) if a <= b else (b, a)
        if key not in self.gaps:
            ra, rb = self.run(*a), self.run(*b)
            self.gaps[key] = -1.0 if ra is None or rb is None else gap(ra, rb)
        return self.gaps[key]

    def score(self, plan: dict[int, tuple[int, float]]) -> float:
        """Smallest centre-to-centre distance between two liners; -1 if a liner's bend does not fit."""
        items = [(i, *plan[i]) for i in sorted(plan)]
        return min(self.pair(a, b) for a, b in itertools.combinations(items, 2))

    def search(self, rng: random.Random, rounds: int) -> tuple[float, dict[int, tuple[int, float]]]:
        """Annealing over the inner liners' places and delays: a move swaps two liners' places, moves
        one to a free place or changes one delay; a worse plan is kept with a chance that falls to nothing."""
        (liners, places), = self.groups
        plan: dict[int, tuple[int, float]] = dict(self.fixed)
        for i, pl in zip(liners, rng.sample(places, len(liners))):
            plan[i] = (pl, rng.choice(DELAYS))
        now = self.score(plan)
        best, best_plan = now, dict(plan)
        for step in range(rounds):
            heat = 0.3 * (1.0 - step / rounds)
            trial = dict(plan)
            kind = rng.random()
            a = rng.choice(liners)
            if kind < 0.45:
                b = rng.choice([x for x in liners if x != a])
                trial[a], trial[b] = (plan[b][0], plan[a][1]), (plan[a][0], plan[b][1])
            elif kind < 0.7:
                free = [pl for pl in places if pl not in {plan[i][0] for i in liners}]
                if not free:
                    continue
                trial[a] = (rng.choice(free), plan[a][1])
            else:
                trial[a] = (plan[a][0], rng.choice([d for d in DELAYS if d != plan[a][1]]))
            s = self.score(trial)
            if s >= now or rng.random() < math.exp((s - now) / max(heat, 1e-6)):
                plan, now = trial, s
                if now > best + 1e-9:
                    best, best_plan = now, dict(plan)
        return best, best_plan


def best_plan(side: int, seeds: int, rounds: int, seed0: int = 0) -> tuple[float, dict[str, tuple[int, float]]]:
    face = Face(side)
    top = (-2.0, {})
    for seed in range(seed0, seed0 + seeds):
        score, plan = face.search(random.Random(seed), rounds)
        if score > top[0]:
            top = (score, plan)
    return top[0], {R.plan_key(face.seats[i]): plan for i, plan in sorted(top[1].items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=12, help="random starts per face")
    ap.add_argument("--rounds", type=int, default=40000, help="moves tried per start")
    args = ap.parse_args(argv)
    print("THROAT_PLAN = {")
    for side in (1, -1):
        score, plan = best_plan(side, args.seeds, args.rounds)
        print(f"    {side}: {plan},  # liners at least {score:.2f} mm apart, centre to centre")
    print("}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

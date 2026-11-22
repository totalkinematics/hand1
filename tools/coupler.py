"""Search the PIP-to-DIP coupler's pivot positions (docs/decisions.md M5).

Usage: uv run python tools/coupler.py [chain ...]

For each chain this looks for pivot A (radius and angle on the phalanx before the
intermediate) and pivot B (y, z on the distal phalanx) that keep the coupled joint closest
to ratio x driving joint over the whole range, inside the walls:
- A's lobe leaves COUPLER_SKIN of dorsal skin, and the ear keeps COUPLER_EYE_WALL between the
  axle's clearance bore and the journal;
- B's dowel is in the distal phalanx's body, MIN_WALL - NOZZLE or more from its palmar face and
  from its proximal end, and clear of the DIP pin;
- the link, COUPLER_BAR_W wide, keeps 0.2 mm from the first joint's axle and from the DIP pin.
It prints the result beside what cad/parameters.py holds. The parameters are typed in from
this output, rounded; tests/test_coupler.py holds them to COUPLER_MAX_ERROR_DEG.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.optimize import differential_evolution  # noqa: E402

from cad import coupler  # noqa: E402
from cad import parameters as P  # noqa: E402
from cad.fingers import section  # noqa: E402

GAP = 0.2  # between the link and a pin it passes


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


def search(chain: str, seed: int = 2) -> tuple[tuple[float, float, float, float], float]:
    """Best (radius, angle, yB, zB) for a chain, and its largest tracking error in degrees."""
    lengths = P.FINGER_LENGTHS[chain]
    ground = lengths[1]
    _, t_first = section(chain, lengths[0])
    _, t_tip = section(chain, lengths[0] + lengths[1])
    now = coupler.linkage(chain)
    angles = np.linspace(0.0, now.hi, 51)
    bar = P.COUPLER_BAR_W / 2
    clear_first = P.BEARING_AXLE_D / 2 + GAP + bar
    clear_second = P.PIVOT_PIN_DIAMETER / 2 + GAP + bar
    wall = P.MIN_WALL - P.NOZZLE
    z_min = P.TONGUE_R_PIN + P.CLEARANCE + P.PIVOT_PIN_DIAMETER / 2 + 2 * P.NOZZLE
    bounds = [
        (P.AXLE_CLEAR_BORE / 2 + P.COUPLER_EYE_WALL + P.PIVOT_PIN_DIAMETER / 2 + 0.05, t_first / 2 - P.COUPLER_SKIN - coupler.R_EYE - P.CLEARANCE),
        (-25.0, 85.0),
        (-(t_tip / 2 - wall - P.PIVOT_PIN_DIAMETER / 2), -0.5),
        (z_min, z_min + 4.0),
    ]

    def cost(x: np.ndarray) -> float:
        radius, alpha, yb, zb = x
        a0 = (radius * math.sin(math.radians(alpha)), radius * math.cos(math.radians(alpha)))
        k = coupler.Linkage(chain, now.joint, now.hi, now.ratio, ground, a0, (yb, zb), math.hypot(a0[0] - yb, a0[1] - ground - zb))
        worst, penalty = 0.0, 0.0
        try:
            for t in angles:
                worst = max(worst, abs(k.dip(float(t)) - k.ratio * float(t)))
                a, b = (np.array(v) for v in k.pivots(float(t)))
                penalty += max(0.0, clear_first - _segment_distance(np.zeros(2), a, b))
                penalty += max(0.0, clear_second - _segment_distance(np.array((0.0, ground)), a, b))
        except ValueError:  # the linkage cannot close somewhere in the range
            return 1e3
        return worst + 50.0 * penalty

    result = differential_evolution(cost, bounds, seed=seed, tol=1e-8, maxiter=600, popsize=40)
    return tuple(float(v) for v in result.x), float(result.fun)


def main(argv: list[str] | None = None) -> int:
    chains = (argv if argv is not None else sys.argv[1:]) or list(coupler.CHAINS)
    for chain in chains:
        (radius, alpha, yb, zb), err = search(chain)
        k = coupler.linkage(chain)
        print(
            f"{chain:7s} found A = ({radius:.2f} mm, {alpha:.1f} deg), B = ({yb:.2f}, {zb:.2f}) mm, worst error {err:.2f} deg | "
            f"parameters {P.COUPLER[chain]}, link {k.length:.2f} mm, worst error {k.worst_error()[0]:.2f} deg at {k.worst_error()[1]:.0f} deg"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

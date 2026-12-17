"""Entry point: solve the figure-eight three-body problem with SciPy and plot it.

This is the SciPy-based baseline. It establishes a correct reference solution and
a timing target that our future hand-written engine must match and then beat.
"""

import logging
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from fast_numerical_integration.three_body import figure_eight_system
from fast_numerical_integration.visualize import plot_trajectories

logger = logging.getLogger(__name__)

# Default output location, resolved relative to the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = _REPO_ROOT / "outputs" / "figure_eight.png"


def main(output_path: str | Path = DEFAULT_OUTPUT) -> int:
    """Solve one period of the figure-eight orbit and save a trajectory PNG.

    Parameters
    ----------
    output_path : str | Path, default DEFAULT_OUTPUT
        Where the PNG is written.

    Returns
    -------
    int
        The process's exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    system = figure_eight_system()

    # Sample densely over one period for a smooth plot.
    t_span = (0.0, system.period)
    t_eval = np.linspace(*t_span, 2000)

    start = time.perf_counter()
    solution = solve_ivp(
        system.rhs,
        t_span,
        system.y0,
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
        dense_output=True,
    )
    elapsed = time.perf_counter() - start

    if not solution.success:
        logger.error("Solver failed: %s", solution.message)
        return 1

    energy_0 = system.energy(solution.y[:, 0])
    energy_end = system.energy(solution.y[:, -1])
    drift = abs(energy_end - energy_0)

    logger.info("System:        %s", system.name)
    logger.info("Method:        DOP853 (scipy solve_ivp)")
    logger.info("Period T:      %.6f", system.period)
    logger.info("Steps taken:   %d sampled, %d RHS evals", solution.t.size, solution.nfev)
    logger.info("Wall time:     %.2f ms", elapsed * 1e3)
    logger.info("Energy:        E0=%.6e  ET=%.6e  |drift|=%.2e", energy_0, energy_end, drift)

    out = plot_trajectories(solution, output_path)
    logger.info("Saved plot ->  %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

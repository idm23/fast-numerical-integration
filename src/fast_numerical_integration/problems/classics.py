"""Problems from Hairer, Norsett and Wanner, long-time integrations, and stiff or unstable ones."""

from collections.abc import Callable

import numpy as np

from fast_numerical_integration.integrators import OdeSystem
from fast_numerical_integration.nbody import NBodyGravity
from fast_numerical_integration.problems import native
from fast_numerical_integration.problems.orbits import (
    ARENSTORF_MU,
    ARENSTORF_PERIOD,
    ARENSTORF_Y0,
    C5_K2,
    C5_M0,
    C5_MASSES,
    C5_Y0,
    arenstorf_rhs,
    heliocentric_invariants,
    heliocentric_rhs,
    jacobi_constant,
    kepler_exact,
    kepler_invariants,
    kepler_rhs,
    kepler_y0,
    nbody_invariants,
    nbody_rhs,
)
from fast_numerical_integration.problems.problem import Problem, linear_exact
from fast_numerical_integration.three_body import figure_eight_system
from fast_numerical_integration.types import FloatArray, Rhs

# =============================================================================
# Hairer-Norsett-Wanner
# =============================================================================

HNW_SOURCE = "Hairer, Norsett & Wanner, Solving ODEs I"
PLEIADES_MASSES = np.arange(1.0, 8.0)
PLEIADES_Y0 = np.concatenate([
    np.column_stack([[3, 3, -1, -3, 2, -2, 2], [3, -3, 2, 0, 0, -4, 4]]).reshape(-1),
    np.column_stack([[0, 0, 0, 0, 0, 1.75, -1.5], [0, 0, 0, -1.25, 1, 0, 0]]).reshape(-1),
]).astype(float)


def hairer() -> list[Problem]:
    """Non-stiff problems from Hairer, Norsett and Wanner.

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []
    probs.append(Problem(
        "arenstorf", "Arenstorf orbit (restricted 3-body)", "hairer", arenstorf_rhs, native.Arenstorf,
        ARENSTORF_Y0.copy(), (0.0, ARENSTORF_PERIOD), y_end_ref=ARENSTORF_Y0.copy(),
        ref_source=HNW_SOURCE + " (periodic: y(T) = y0)",
        invariants={"Jacobi constant": jacobi_constant},
        plot="orbit", plot_pairs=((0, 1),), plot_opts={"bodies": [(-ARENSTORF_MU, 0.0, "Earth"),
                                                                    (1 - ARENSTORF_MU, 0.0, "Moon")]}))
    probs.append(Problem(
        "pleiades", "Pleiades (7-body, near collisions)", "hairer",
        nbody_rhs(PLEIADES_MASSES, 1.0, 2),
        lambda: NBodyGravity(PLEIADES_MASSES, g=1.0, n_dims=2), PLEIADES_Y0.copy(), (0.0, 3.0),
        ref_source=HNW_SOURCE + " / Hairer-Wanner II (PLEI)",
        invariants=nbody_invariants(PLEIADES_MASSES, 1.0, 2),
        plot="orbit", plot_pairs=tuple((2 * i, 2 * i + 1) for i in range(7)),
        labels=tuple(f"m={i}" for i in range(1, 8))))

    def brusselator(t: float, y: FloatArray) -> FloatArray:
        return np.array([1.0 + y[0] ** 2 * y[1] - 4.0 * y[0], 3.0 * y[0] - y[0] ** 2 * y[1]])

    probs.append(Problem(
        "brusselator", "Brusselator (A=1, B=3)", "hairer", brusselator, native.Brusselator,
        np.array([1.5, 3.0]), (0.0, 20.0), ref_source=HNW_SOURCE,
        plot="phase", plot_pairs=((0, 1),)))
    return probs


# =============================================================================
# Long-time / geometric integration
# =============================================================================

def long_time() -> list[Problem]:
    """Orbits integrated over many periods, where conserved quantities drift.

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []
    e = 0.6
    probs.append(Problem(
        "kepler_long", "Kepler e = 0.6, 100 orbits", "long_time", kepler_rhs, native.Kepler2D,
        kepler_y0(e), (0.0, 200 * np.pi), exact=kepler_exact(e),
        ref_source="Hairer, Lubich & Wanner, Geometric Numerical Integration (exact)",
        invariants=kepler_invariants(), plot="orbit", plot_pairs=((0, 1),), plot_opts={"sun": True}))
    probs.append(Problem(
        "outer_solar_system", "Outer solar system, 2e5 days", "long_time",
        heliocentric_rhs(C5_MASSES, C5_M0, C5_K2),
        lambda: native.HeliocentricPlanets(C5_MASSES, C5_M0, C5_K2), C5_Y0.copy(), (0.0, 2000.0),
        ref_source="DETEST C5 data over the Hairer-Lubich-Wanner interval",
        invariants=heliocentric_invariants(C5_MASSES, C5_M0, C5_K2),
        plot="orbit", plot_pairs=tuple((3 * i, 3 * i + 1) for i in range(5)),
        labels=("Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"), plot_opts={"sun": True}))

    fe = figure_eight_system()
    probs.append(Problem(
        "figure_eight_long", "Figure-eight choreography, 50 periods", "long_time",
        nbody_rhs(fe.masses, fe.g, 2), lambda: NBodyGravity(fe.masses, g=fe.g, n_dims=2),
        fe.y0.copy(), (0.0, 50 * fe.period),
        ref_source="Chenciner & Montgomery; periodic, but the published ICs (8 digits) "
                   "close the orbit only to ~2e-6, so the reference is a tight solve",
        invariants=nbody_invariants(fe.masses, fe.g, 2),
        plot="orbit", plot_pairs=((0, 1), (2, 3), (4, 5))))
    probs.append(Problem(
        "arenstorf_long", "Arenstorf orbit, 5 periods", "long_time", arenstorf_rhs, native.Arenstorf,
        ARENSTORF_Y0.copy(), (0.0, 5 * ARENSTORF_PERIOD),
        ref_source=HNW_SOURCE + "; the orbit is unstable, so after 5 periods even an "
                   "rtol=1e-13 solve is off by O(0.1): only invariants are meaningful",
        invariants={"Jacobi constant": jacobi_constant},
        plot="orbit", plot_pairs=((0, 1),), plot_opts={"bodies": [(-ARENSTORF_MU, 0.0, "Earth"),
                                                                    (1 - ARENSTORF_MU, 0.0, "Moon")]}))
    return probs


# =============================================================================
# Stability: stiff, unstable, chaotic, blow-up
# =============================================================================

LINEAR_STIFF_LAMBDA = -1000.0


def stability() -> list[Problem]:
    """Stiff, unstable, chaotic and blowing-up problems.

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []
    lam = LINEAR_STIFF_LAMBDA
    probs.append(Problem(
        "linear_stiff", f"y' = {lam:g} (y - cos t) - sin t", "stability",
        lambda t, y: lam * (y - np.cos(t)) - np.sin(t),
        lambda: native.ProtheroRobinson(lam), np.array([1.0]), (0.0, 10.0),
        exact=lambda t: np.cos(np.atleast_1d(t))[None, :],
        ref_source="Prothero-Robinson test equation (exact)", stiff=True,
        notes="Smooth solution cos t, but step size is capped by the stability "
              "region at |h lambda| ~ 2.5-6."))

    a_osc = np.array([[-1.0, -100.0], [100.0, -1.0]])
    probs.append(Problem(
        "damped_oscillator", "Lightly damped fast oscillator", "stability", lambda t, y: a_osc @ y,
        lambda: native.LinearSystem(a_osc), np.array([1.0, 0.0]), (0.0, 5.0),
        exact=linear_exact(a_osc, [1.0, 0.0]), ref_source="linear (exact)",
        plot="phase", plot_pairs=((0, 1),)))

    for mu in (1.0, 10.0, 100.0, 1000.0):
        probs.append(Problem(
            f"vdp_mu{int(mu)}", f"Van der Pol, mu = {mu:g}", "stability",
            _van_der_pol(mu), _native_van_der_pol(mu), np.array([2.0, 0.0]), (0.0, 20.0),
            ref_source=HNW_SOURCE, stiff=mu >= 100, plot="phase", plot_pairs=((0, 1),),
            plot_opts={"symlog_y": mu >= 100}))

    def robertson(t: float, y: FloatArray) -> FloatArray:
        r1 = 0.04 * y[0]
        r2 = 1e4 * y[1] * y[2]
        r3 = 3e7 * y[1] ** 2
        return np.array([-r1 + r2, r1 - r2 - r3, r3])

    probs.append(Problem(
        "robertson", "Robertson kinetics (stiff)", "stability", robertson, native.Robertson,
        np.array([1.0, 0.0, 0.0]), (0.0, 2.0), ref_source="Hairer & Wanner, Solving ODEs II",
        invariants={"sum y": lambda y: y.sum(axis=0)}, stiff=True,
        labels=("y1", "y2 x 1e4", "y3"), plot_opts={"scale": (1.0, 1e4, 1.0)}))

    probs.append(Problem(
        "lorenz", "Lorenz attractor (chaotic)", "stability",
        lambda t, y: np.array([10.0 * (y[1] - y[0]), y[0] * (28.0 - y[2]) - y[1],
                               y[0] * y[1] - 8.0 / 3.0 * y[2]]),
        native.Lorenz, np.array([-8.0, 8.0, 27.0]), (0.0, 20.0), ref_source=HNW_SOURCE,
        plot="phase", plot_pairs=((0, 2),), labels=("x", "y", "z"),
        notes="Max Lyapunov exponent ~0.9: errors grow ~e^{0.9 t}, so accuracy "
              "is only meaningful for t of order ten."))

    probs.append(Problem(
        "blowup", "y' = y^2 (singular at t = 1)", "stability", lambda t, y: y ** 2,
        native.Quadratic, np.array([1.0]), (0.0, 2.0),
        exact=lambda t: (1.0 / (1.0 - np.atleast_1d(t)))[None, :],
        ref_source="exact: y = 1 / (1 - t)", expect_failure=True, plot_opts={"logy": True}))
    return probs


def _van_der_pol(mu: float) -> Rhs:
    def rhs(t: float, y: FloatArray) -> FloatArray:
        return np.array([y[1], mu * (1.0 - y[0] ** 2) * y[1] - y[0]])
    return rhs


def _native_van_der_pol(mu: float) -> Callable[[], OdeSystem]:
    def make() -> OdeSystem:
        return native.VanDerPol(mu)
    return make

"""The DETEST problems A1 to E5 (see :mod:`fast_numerical_integration.problems.catalog` for the sources)."""

from typing import TYPE_CHECKING

import numpy as np
from scipy.special import ellipj

from fast_numerical_integration.problems import native
from fast_numerical_integration.problems.orbits import (
    C5_END,
    C5_K2,
    C5_M0,
    C5_MASSES,
    C5_Y0,
    heliocentric_invariants,
    heliocentric_rhs,
    kepler_exact,
    kepler_invariants,
    kepler_rhs,
    kepler_y0,
)
from fast_numerical_integration.problems.problem import Problem, linear_exact
from fast_numerical_integration.types import FloatArray

if TYPE_CHECKING:
    pass


DETEST_SOURCE = "DETEST (Hull et al. 1972; Enright & Pryce 1987 via Burkardt TEST_ODE)"


def detest_a() -> list[Problem]:
    """Class A: single equations (A1 to A5).

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []
    probs.append(Problem(
        "A1", "Exponential decay", "detest", lambda t, y: -y,
        lambda: native.LinearSystem([[-1.0]]), np.array([1.0]), (0.0, 20.0),
        exact=lambda t: np.exp(-np.atleast_1d(t))[None, :],
        y_end_ref=np.array([2.061153353012535e-09]), ref_source=DETEST_SOURCE,
        plot_opts={"logy": True}))
    probs.append(Problem(
        "A2", "y' = -y^3 / 2", "detest", lambda t, y: -0.5 * y ** 3,
        native.DetestA2, np.array([1.0]), (0.0, 20.0),
        exact=lambda t: (1.0 / np.sqrt(np.atleast_1d(t) + 1.0))[None, :],
        y_end_ref=np.array([0.2182178902359887]), ref_source=DETEST_SOURCE))
    probs.append(Problem(
        "A3", "y' = y cos t", "detest", lambda t, y: y * np.cos(t),
        native.DetestA3, np.array([1.0]), (0.0, 20.0),
        exact=lambda t: np.exp(np.sin(np.atleast_1d(t)))[None, :],
        y_end_ref=np.array([2.491650271850414]), ref_source=DETEST_SOURCE))
    probs.append(Problem(
        "A4", "Logistic growth", "detest", lambda t, y: y * (20.0 - y) / 80.0,
        native.DetestA4, np.array([1.0]), (0.0, 20.0),
        exact=lambda t: (20.0 / (1.0 + 19.0 * np.exp(-np.atleast_1d(t) / 4.0)))[None, :],
        y_end_ref=np.array([17.73016648131483]), ref_source=DETEST_SOURCE))
    probs.append(Problem(
        "A5", "y' = (y - t) / (y + t)", "detest", lambda t, y: (y - t) / (y + t),
        native.DetestA5, np.array([4.0]), (0.0, 20.0),
        y_end_ref=np.array([-0.788782668896419]), ref_source=DETEST_SOURCE))
    return probs


def detest_b() -> list[Problem]:
    """Class B: small systems (B1 to B5).

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []

    def b1(t: float, y: FloatArray) -> FloatArray:
        return np.array([2.0 * y[0] * (1.0 - y[1]), -y[1] * (1.0 - y[0])])

    probs.append(Problem(
        "B1", "Lotka-Volterra", "detest", b1, native.DetestB1, np.array([1.0, 3.0]), (0.0, 20.0),
        y_end_ref=np.array([0.6761876008576667, 0.1860816099640036]), ref_source=DETEST_SOURCE,
        invariants={"H = y1 - ln y1 + 2(y2 - ln y2)":
                    lambda y: y[0] - np.log(y[0]) + 2.0 * (y[1] - np.log(y[1]))},
        plot="phase", plot_pairs=((0, 1),), labels=("prey", "predator")))

    a_b2 = np.array([[-1.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -1.0]])
    probs.append(Problem(
        "B2", "Linear 3x3 chain", "detest", lambda t, y: a_b2 @ y,
        lambda: native.LinearSystem(a_b2), np.array([2.0, 0.0, 1.0]), (0.0, 20.0),
        exact=linear_exact(a_b2, [2.0, 0.0, 1.0]),
        y_end_ref=np.array([1.000000001030576, 1.000000000000000, 0.9999999989694235]),
        ref_source=DETEST_SOURCE, invariants={"sum y": lambda y: y.sum(axis=0)}))

    def b3(t: float, y: FloatArray) -> FloatArray:
        return np.array([-y[0], y[0] - y[1] ** 2, y[1] ** 2])

    probs.append(Problem(
        "B3", "Nonlinear chain", "detest", b3, native.DetestB3, np.array([1.0, 0.0, 0.0]), (0.0, 20.0),
        y_end_ref=np.array([2.061153488557776e-09, 5.257228022048349e-02, 9.474277177183630e-01]),
        ref_source=DETEST_SOURCE, invariants={"sum y": lambda y: y.sum(axis=0)}))

    def b4(t: float, y: FloatArray) -> FloatArray:
        norm = np.hypot(y[0], y[1])
        return np.array([-y[1] - y[0] * y[2] / norm, y[0] - y[1] * y[2] / norm, y[0] / norm])

    probs.append(Problem(
        "B4", "Spiral to a limit cycle", "detest", b4, native.DetestB4, np.array([3.0, 0.0, 0.0]), (0.0, 20.0),
        y_end_ref=np.array([9.826950928005993e-01, 2.198447081694832e00, 9.129452507276399e-01]),
        ref_source=DETEST_SOURCE, plot="phase", plot_pairs=((0, 1),)))

    def b5(t: float, y: FloatArray) -> FloatArray:
        return np.array([y[1] * y[2], -y[0] * y[2], -0.51 * y[0] * y[1]])

    def b5_exact(t: FloatArray) -> FloatArray:
        sn, cn, dn, _ = ellipj(np.atleast_1d(t), 0.51)
        return np.vstack([sn, cn, dn])

    probs.append(Problem(
        "B5", "Euler rigid body (Jacobi elliptic)", "detest", b5, native.EulerRigidBody,
        np.array([0.0, 1.0, 1.0]), (0.0, 20.0), exact=b5_exact,
        y_end_ref=np.array([-9.396570798729192e-01, -3.421177754000779e-01, 7.414126596199957e-01]),
        ref_source=DETEST_SOURCE, labels=("sn", "cn", "dn"),
        invariants={"y1^2 + y2^2": lambda y: y[0] ** 2 + y[1] ** 2,
                    "0.51 y1^2 + y3^2": lambda y: 0.51 * y[0] ** 2 + y[2] ** 2}))
    return probs


def _tridiagonal(n: int) -> FloatArray:
    return -2.0 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)


# Burkardt's C4 values at t = 20 (51 components).
_C4_END = np.array([
    3.124111453721466e-03, 6.015416842150318e-03, 8.470021834842650e-03, 1.033682931733337e-02,
    1.153249572873923e-02, 1.204549525737964e-02, 1.192957068015293e-02, 1.128883207111195e-02,
    1.025804501391024e-02, 8.982017581934167e-03, 7.597500902492453e-03, 6.219920556824985e-03,
    4.935916341009131e-03, 3.801432544256119e-03, 2.844213677587894e-03, 2.069123394222672e-03,
    1.464687282843915e-03, 1.009545263941126e-03, 6.779354330227017e-04, 4.437815269118510e-04,
    2.833264542938954e-04, 1.765005798796805e-04, 1.073342592697238e-04, 6.374497601777217e-05,
    3.698645309704183e-05, 2.097466832643746e-05, 1.162956710412555e-05, 6.306710405783322e-06,
    3.346286430868515e-06, 1.737760074184334e-06, 8.835366904275847e-07, 4.399520411127637e-07,
    2.146181897152360e-07, 1.025981211654928e-07, 4.807864068784215e-08, 2.209175152474847e-08,
    9.956251263138180e-09, 4.402193653748924e-09, 1.910149382204028e-09, 8.135892921473050e-10,
    3.402477118549235e-10, 1.397485617545782e-10, 5.638575303049199e-11, 2.235459707956947e-11,
    8.710498036398032e-12, 3.336554275346643e-12, 1.256679567784939e-12, 4.654359053128788e-13,
    1.693559145599857e-13, 5.996593816663054e-14, 1.891330702629865e-14,
])


def detest_c() -> list[Problem]:
    """Class C: moderate systems (C1 to C5).

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []
    n = 10
    a_c1 = -np.eye(n) + np.eye(n, k=-1)
    a_c1[-1, -1] = 0.0
    y0 = np.zeros(n)
    y0[0] = 1.0
    probs.append(Problem(
        "C1", "Radioactive decay chain (10)", "detest", lambda t, y: a_c1 @ y,
        lambda: native.LinearSystem(a_c1), y0, (0.0, 20.0), exact=linear_exact(a_c1, y0),
        y_end_ref=np.array([2.061153622240064e-09, 4.122307244619555e-08, 4.122307244716968e-07,
                            2.748204829855288e-06, 1.374102414941961e-05, 5.496409659803266e-05,
                            1.832136553274552e-04, 5.234675866508716e-04, 1.308668966628220e-03,
                            9.979127409508656e-01]),
        ref_source=DETEST_SOURCE, invariants={"sum y": lambda y: y.sum(axis=0)},
        plot_opts={"logy": True}))

    a_c2 = np.zeros((n, n))
    a_c2[0, 0] = -1.0
    for i in range(1, n - 1):
        a_c2[i, i - 1] = i
        a_c2[i, i] = -(i + 1)
    a_c2[n - 1, n - 2] = n - 1
    probs.append(Problem(
        "C2", "Decay chain, increasing rates (10)", "detest", lambda t, y: a_c2 @ y,
        lambda: native.LinearSystem(a_c2), y0, (0.0, 20.0), exact=linear_exact(a_c2, y0),
        y_end_ref=np.array([2.061153577984930e-09, 2.061153573736588e-09, 2.061153569488245e-09,
                            2.061153565239902e-09, 2.061153560991560e-09, 2.061153556743217e-09,
                            2.061153552494874e-09, 2.061153548246532e-09, 2.061153543998189e-09,
                            9.999999814496180e-01]),
        ref_source=DETEST_SOURCE, invariants={"sum y": lambda y: y.sum(axis=0)},
        plot_opts={"logy": True}))

    a_c3 = _tridiagonal(10)
    probs.append(Problem(
        "C3", "Tridiagonal diffusion (10)", "detest", lambda t, y: a_c3 @ y,
        lambda: native.LinearSystem(a_c3), y0, (0.0, 20.0), exact=linear_exact(a_c3, y0),
        y_end_ref=np.array([2.948119211022058e-03, 5.635380154844266e-03, 7.829072515926013e-03,
                            9.348257908594937e-03, 1.007943610301970e-02, 9.982674171429909e-03,
                            9.088693332766085e-03, 7.489115195185912e-03, 5.322964130953349e-03,
                            2.762434379029886e-03]),
        ref_source=DETEST_SOURCE, plot="heatmap"))

    a_c4 = _tridiagonal(51)
    y0_51 = np.zeros(51)
    y0_51[0] = 1.0
    probs.append(Problem(
        "C4", "Tridiagonal diffusion (51)", "detest", lambda t, y: a_c4 @ y,
        lambda: native.LinearSystem(a_c4), y0_51, (0.0, 20.0), exact=linear_exact(a_c4, y0_51),
        y_end_ref=_C4_END, ref_source=DETEST_SOURCE, plot="heatmap"))

    probs.append(Problem(
        "C5", "Outer planets, heliocentric (30)", "detest",
        heliocentric_rhs(C5_MASSES, C5_M0, C5_K2),
        lambda: native.HeliocentricPlanets(C5_MASSES, C5_M0, C5_K2), C5_Y0.copy(), (0.0, 20.0),
        y_end_ref=C5_END, ref_source=DETEST_SOURCE,
        invariants=heliocentric_invariants(C5_MASSES, C5_M0, C5_K2),
        plot="orbit", plot_pairs=tuple((3 * i, 3 * i + 1) for i in range(5)),
        labels=("Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"), plot_opts={"sun": True}))
    return probs


_D_END = {
    0.1: [2.198835352008397e-01, 9.427076846341813e-01, -9.787659841058176e-01, 3.287977990962036e-01],
    0.3: [-1.777027357140412e-01, 9.467784719905892e-01, -1.030294163192969e00, 1.211074890053952e-01],
    0.5: [-5.780432953035361e-01, 8.633840009194193e-01, -9.595083730380727e-01, -6.504915126712089e-02],
    0.7: [-9.538990293416394e-01, 6.907409024219432e-01, -8.212674270877433e-01, -1.539574259125825e-01],
    0.9: [-1.295266250987574e00, 4.003938963792321e-01, -6.775390924707566e-01, -1.270838154278686e-01],
}


def detest_d() -> list[Problem]:
    """Class D: Kepler orbits of increasing eccentricity (D1 to D5).

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []
    for k, e in enumerate([0.1, 0.3, 0.5, 0.7, 0.9], start=1):
        probs.append(Problem(
            f"D{k}", f"Kepler orbit, e = {e}", "detest", kepler_rhs, native.Kepler2D,
            kepler_y0(e), (0.0, 20.0), exact=kepler_exact(e), y_end_ref=np.array(_D_END[e]),
            ref_source=DETEST_SOURCE, invariants=kepler_invariants(),
            plot="orbit", plot_pairs=((0, 1),), plot_opts={"sun": True}))
    return probs


def detest_e() -> list[Problem]:
    """Class E: higher-order equations written as first-order systems (E1 to E5).

    Returns
    -------
    list[Problem]
        The problems.
    """
    probs = []

    def e1(t: float, y: FloatArray) -> FloatArray:
        x = t + 1.0
        return np.array([y[1], -(y[1] / x + (1.0 - 0.25 / x ** 2) * y[0])])

    def e1_exact(t: FloatArray) -> FloatArray:
        x = np.atleast_1d(t) + 1.0
        c = np.sqrt(2.0 / np.pi)
        return np.vstack([c * np.sin(x) / np.sqrt(x),
                          c * (np.cos(x) / np.sqrt(x) - 0.5 * np.sin(x) / x ** 1.5)])

    probs.append(Problem(
        "E1", "Bessel J_1/2", "detest", e1, native.DetestE1,
        np.array([0.6713967071418030, 0.09540051444747446]), (0.0, 20.0), exact=e1_exact,
        y_end_ref=np.array([1.456723600728308e-01, -9.883500195574063e-02]), ref_source=DETEST_SOURCE,
        plot="phase", plot_pairs=((0, 1),)))

    def e2(t: float, y: FloatArray) -> FloatArray:
        return np.array([y[1], (1.0 - y[0] ** 2) * y[1] - y[0]])

    probs.append(Problem(
        "E2", "Van der Pol, mu = 1", "detest", e2, lambda: native.VanDerPol(1.0),
        np.array([2.0, 0.0]), (0.0, 20.0),
        y_end_ref=np.array([2.008149762174948e00, -4.250887527320057e-02]), ref_source=DETEST_SOURCE,
        plot="phase", plot_pairs=((0, 1),)))

    def e3(t: float, y: FloatArray) -> FloatArray:
        return np.array([y[1], y[0] ** 3 / 6.0 - y[0] + 2.0 * np.sin(2.78535 * t)])

    probs.append(Problem(
        "E3", "Forced Duffing", "detest", e3, native.DetestE3, np.array([0.0, 0.0]), (0.0, 20.0),
        y_end_ref=np.array([-1.004178858647128e-01, 2.411400132095954e-01]), ref_source=DETEST_SOURCE,
        plot="phase", plot_pairs=((0, 1),)))

    def e4(t: float, y: FloatArray) -> FloatArray:
        return np.array([y[1], 0.032 - 0.4 * y[1] ** 2])

    def e4_exact(t: FloatArray) -> FloatArray:
        ts = np.atleast_1d(t)
        a, b = 0.032, 0.4
        w = np.sqrt(a * b)
        return np.vstack([30.0 + np.log(np.cosh(w * ts)) / b, np.sqrt(a / b) * np.tanh(w * ts)])

    probs.append(Problem(
        "E4", "Falling body with drag", "detest", e4, native.DetestE4, np.array([30.0, 0.0]), (0.0, 20.0),
        exact=e4_exact, y_end_ref=np.array([3.395091444646555e01, 2.767822659672869e-01]),
        ref_source=DETEST_SOURCE))

    def e5(t: float, y: FloatArray) -> FloatArray:
        return np.array([y[1], np.sqrt(1.0 + y[1] ** 2) / (25.0 - t)])

    def e5_exact(t: FloatArray) -> FloatArray:
        s = 25.0 - np.atleast_1d(t)
        v = 0.5 * (25.0 / s - s / 25.0)
        y = 0.5 * (-25.0 * np.log(s) + s ** 2 / 50.0) - 0.5 * (-25.0 * np.log(25.0) + 12.5)
        return np.vstack([y, v])

    probs.append(Problem(
        "E5", "Pursuit curve", "detest", e5, native.DetestE5, np.array([0.0, 0.0]), (0.0, 20.0),
        exact=e5_exact, y_end_ref=np.array([1.411797390542629e01, 2.400000000000002e00]),
        ref_source=DETEST_SOURCE))
    return probs

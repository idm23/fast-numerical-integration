"""Orbital mechanics: the Kepler, N-body, heliocentric and restricted three-body equations with their invariants."""

import numpy as np
import numpy.typing as npt

from fast_numerical_integration.types import FloatArray, Rhs, StateFunction, TimeFunction


def kepler_exact(e: float) -> TimeFunction:
    """Exact solution of the planar Kepler problem (mu = 1, a = 1).

    It starts at periapsis ``(1 - e, 0)`` with speed ``sqrt((1 + e) / (1 - e))``.

    Parameters
    ----------
    e : float
        Eccentricity.

    Returns
    -------
    TimeFunction
        ``exact(t)``, of shape (4, m) for m times.
    """
    b = np.sqrt(1.0 - e * e)

    def exact(t: FloatArray) -> FloatArray:
        mean = np.atleast_1d(np.asarray(t, dtype=float))
        ecc = mean + e * np.sin(mean)
        for _ in range(60):
            ecc = ecc - (ecc - e * np.sin(ecc) - mean) / (1.0 - e * np.cos(ecc))
        ecc_dot = 1.0 / (1.0 - e * np.cos(ecc))
        return np.vstack([np.cos(ecc) - e, b * np.sin(ecc), -np.sin(ecc) * ecc_dot, b * np.cos(ecc) * ecc_dot])

    return exact


def kepler_y0(e: float) -> FloatArray:
    """Initial state of :func:`kepler_exact`, at periapsis.

    Parameters
    ----------
    e : float
        Eccentricity.

    Returns
    -------
    FloatArray
        ``(x, y, vx, vy)``.
    """
    return np.array([1.0 - e, 0.0, 0.0, np.sqrt((1.0 + e) / (1.0 - e))])


def kepler_invariants() -> dict[str, StateFunction]:
    """Energy, angular momentum and Runge-Lenz vector length of the planar Kepler problem.

    Returns
    -------
    dict[str, StateFunction]
        Each conserved quantity as a function of the states, by name.
    """
    def energy(y: FloatArray) -> FloatArray:
        return 0.5 * (y[2] ** 2 + y[3] ** 2) - 1.0 / np.hypot(y[0], y[1])

    def angular_momentum(y: FloatArray) -> FloatArray:
        return y[0] * y[3] - y[1] * y[2]

    def runge_lenz(y: FloatArray) -> FloatArray:
        r = np.hypot(y[0], y[1])
        h = y[0] * y[3] - y[1] * y[2]
        ax = y[3] * h - y[0] / r
        ay = -y[2] * h - y[1] / r
        return np.hypot(ax, ay)

    return {"energy": energy, "angular momentum": angular_momentum, "Runge-Lenz |A|": runge_lenz}


def kepler_rhs(t: float, y: FloatArray) -> FloatArray:
    """Right-hand side of the planar Kepler problem (mu = 1).

    Parameters
    ----------
    t : float
        Time (unused).
    y : FloatArray
        State ``(x, y, vx, vy)``.

    Returns
    -------
    FloatArray
        Rate of change of the state.
    """
    r3 = np.hypot(y[0], y[1]) ** 3
    return np.array([y[2], y[3], -y[0] / r3, -y[1] / r3])


def nbody_rhs(masses: npt.ArrayLike, g: float, n_dims: int) -> Rhs:
    """Right-hand side of the gravitational N-body problem.

    Parameters
    ----------
    masses : npt.ArrayLike
        Masses of the bodies.
    g : float
        Gravitational constant.
    n_dims : int
        Number of spatial dimensions.

    Returns
    -------
    Rhs
        ``rhs(t, y)``, with ``y`` the positions of every body, then the velocities.
    """
    m = np.asarray(masses, dtype=float)
    n = m.size

    def rhs(t: float, y: FloatArray) -> FloatArray:
        pos = y[: n * n_dims].reshape(n, n_dims)
        diff = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]
        d2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(d2, 1.0)
        inv3 = d2 ** -1.5
        np.fill_diagonal(inv3, 0.0)
        acc = g * np.einsum("ij,ijk,j->ik", inv3, diff, m)
        return np.concatenate([y[n * n_dims:], acc.reshape(-1)])

    return rhs


def nbody_invariants(masses: npt.ArrayLike, g: float, n_dims: int) -> dict[str, StateFunction]:
    """Energy and angular momentum of the N-body problem.

    Parameters
    ----------
    masses : npt.ArrayLike
        Masses of the bodies.
    g : float
        Gravitational constant.
    n_dims : int
        Number of spatial dimensions.

    Returns
    -------
    dict[str, StateFunction]
        Each conserved quantity as a function of the states, by name.
    """
    m = np.asarray(masses, dtype=float)
    n = m.size

    def split(y: FloatArray) -> tuple[FloatArray, FloatArray]:
        pos = y[: n * n_dims].reshape(n, n_dims, -1)
        vel = y[n * n_dims:].reshape(n, n_dims, -1)
        return pos, vel

    def energy(y: FloatArray) -> FloatArray:
        pos, vel = split(y)
        kin = 0.5 * np.einsum("i,idm->m", m, vel * vel)
        pot = np.zeros(y.shape[1])
        for i in range(n):
            for j in range(i + 1, n):
                pot -= g * m[i] * m[j] / np.linalg.norm(pos[j] - pos[i], axis=0)
        return kin + pot

    def angular_momentum(y: FloatArray) -> FloatArray:
        pos, vel = split(y)
        if n_dims == 2:
            return np.einsum("i,im->m", m, pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0])
        h = np.einsum("i,idm->dm", m, np.cross(pos, vel, axis=1))
        return np.linalg.norm(h, axis=0)

    return {"energy": energy, "angular momentum": angular_momentum}


# DETEST C5: Jupiter, Saturn, Uranus, Neptune, Pluto around the Sun (+ inner
# planets folded into m0). Time unit 100 days, so k2 = G * 1e4.
C5_K2 = 2.95912208286
C5_M0 = 1.00000597682
C5_MASSES = np.array([0.954786104043e-03, 0.285583733151e-03, 0.437273164546e-04,
                      0.517759138449e-04, 0.277777777778e-05])
C5_Y0 = np.array([
    3.42947415189, 3.35386959711, 1.35494901715,
    6.64145542550, 5.97156957878, 2.18231499728,
    11.2630437207, 14.6952576794, 6.27960525067,
    -30.1552268759, 1.65699966404, 1.43785752721,
    -21.1238353380, 28.4465098142, 15.3882659679,
    -0.557160570446, 0.505696783289, 0.230578543901,
    -0.415570776342, 0.365682722812, 0.169143213293,
    -0.325325669158, 0.189706021964, 0.0877265322780,
    -0.0240476254170, -0.287659532608, -0.117219543175,
    -0.176860753121, -0.216393453025, -0.0148647893090,
])
C5_END = np.array([
    -4.792730224323733e00, -2.420550725448973e00, -9.212509306014886e-01,
    -4.217310404035213e00, 7.356202947498970e00, 3.223785985421212e00,
    4.035559443262270e00, 1.719865528670555e01, 7.478910794233703e00,
    -2.998759326324844e01, -4.107310937550929e00, -9.277008321754407e-01,
    -2.442125302518482e01, 2.381459045746554e01, 1.492096306951359e01,
    3.499208963063806e-01, -5.748487687912825e-01, -2.551694020879149e-01,
    -5.237040978903326e-01, -2.493000463579661e-01, -8.045341642044464e-02,
    -3.875289237334110e-01, 5.648603288767891e-02, 3.023606472143342e-02,
    4.133856546712445e-02, -2.862393029841379e-01, -1.183032405136207e-01,
    -1.511986457359206e-01, -2.460068894318766e-01, -3.189687411323877e-02,
])


def heliocentric_rhs(masses: npt.ArrayLike, m0: float, k2: float) -> Rhs:
    """Right-hand side of the planets' motion about the Sun (DETEST C5).

    Parameters
    ----------
    masses : npt.ArrayLike
        Masses of the bodies.
    m0 : float
        Mass of the Sun and the inner planets.
    k2 : float
        Gravitational constant.

    Returns
    -------
    Rhs
        ``rhs(t, y)``, with ``y`` the heliocentric positions of every planet, then the velocities.
    """
    m = np.asarray(masses, dtype=float)
    n = m.size

    def rhs(t: float, y: FloatArray) -> FloatArray:
        q = y[: 3 * n].reshape(n, 3)
        r3 = np.linalg.norm(q, axis=1) ** 3
        acc = -(m0 + m)[:, None] * q / r3[:, None]
        for i in range(n):
            for j in range(n):
                if j != i:
                    d = q[j] - q[i]
                    acc[i] += m[j] * (d / np.linalg.norm(d) ** 3 - q[j] / r3[j])
        return np.concatenate([y[3 * n:], k2 * acc.reshape(-1)])

    return rhs


def heliocentric_invariants(masses: npt.ArrayLike, m0: float, k2: float) -> dict[str, StateFunction]:
    """Barycentric energy and angular momentum of a heliocentric state.

    Parameters
    ----------
    masses : npt.ArrayLike
        Masses of the bodies.
    m0 : float
        Mass of the Sun and the inner planets.
    k2 : float
        Gravitational constant.

    Returns
    -------
    dict[str, StateFunction]
        Each conserved quantity as a function of the states, by name.
    """
    m = np.asarray(masses, dtype=float)
    n = m.size
    all_m = np.concatenate([[m0], m])
    total = all_m.sum()

    def barycentric(y: FloatArray) -> tuple[FloatArray, FloatArray]:
        q = y[: 3 * n].reshape(n, 3, -1)
        v = y[3 * n:].reshape(n, 3, -1)
        q_sun = -np.einsum("i,idm->dm", m, q) / total
        v_sun = -np.einsum("i,idm->dm", m, v) / total
        pos = np.concatenate([q_sun[None], q + q_sun[None]], axis=0)
        vel = np.concatenate([v_sun[None], v + v_sun[None]], axis=0)
        return pos, vel

    def energy(y: FloatArray) -> FloatArray:
        pos, vel = barycentric(y)
        kin = 0.5 * np.einsum("i,idm->m", all_m, vel * vel)
        pot = np.zeros(y.shape[1])
        for i in range(n + 1):
            for j in range(i + 1, n + 1):
                pot -= k2 * all_m[i] * all_m[j] / np.linalg.norm(pos[j] - pos[i], axis=0)
        return kin + pot

    def angular_momentum(y: FloatArray) -> FloatArray:
        pos, vel = barycentric(y)
        return np.linalg.norm(np.einsum("i,idm->dm", all_m, np.cross(pos, vel, axis=1)), axis=0)

    return {"energy": energy, "angular momentum": angular_momentum}


ARENSTORF_MU = 0.012277471
ARENSTORF_Y0 = np.array([0.994, 0.0, 0.0, -2.00158510637908252240537862224])
ARENSTORF_PERIOD = 17.0652165601579625588917206249


def arenstorf_rhs(t: float, y: FloatArray, mu: float = ARENSTORF_MU) -> FloatArray:
    """Right-hand side of the planar restricted three-body problem, in the rotating frame.

    Parameters
    ----------
    t : float
        Time (unused).
    y : FloatArray
        State ``(x, y, vx, vy)``.
    mu : float, default ARENSTORF_MU
        Mass ratio of the smaller primary.

    Returns
    -------
    FloatArray
        Rate of change of the state.
    """
    mu1 = 1.0 - mu
    d1 = ((y[0] + mu) ** 2 + y[1] ** 2) ** 1.5
    d2 = ((y[0] - mu1) ** 2 + y[1] ** 2) ** 1.5
    return np.array([
        y[2], y[3],
        y[0] + 2 * y[3] - mu1 * (y[0] + mu) / d1 - mu * (y[0] - mu1) / d2,
        y[1] - 2 * y[2] - mu1 * y[1] / d1 - mu * y[1] / d2,
    ])


def jacobi_constant(y: FloatArray, mu: float = ARENSTORF_MU) -> FloatArray:
    """Jacobi constant of the restricted three-body problem, which its flow conserves.

    Parameters
    ----------
    y : FloatArray
        States ``(x, y, vx, vy)``, shape (4,) or (4, m).
    mu : float, default ARENSTORF_MU
        Mass ratio of the smaller primary.

    Returns
    -------
    FloatArray
        The constant of each state.
    """
    mu1 = 1.0 - mu
    r1 = np.hypot(y[0] + mu, y[1])
    r2 = np.hypot(y[0] - mu1, y[1])
    return y[0] ** 2 + y[1] ** 2 + 2 * mu1 / r1 + 2 * mu / r2 - (y[2] ** 2 + y[3] ** 2)

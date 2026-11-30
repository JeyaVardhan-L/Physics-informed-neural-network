"""A spring that stiffens as it stretches. There is no formula for its motion.

    m x''(t) + c x'(t) + k x(t) + beta x(t)^3 = 0

This is the Duffing oscillator. With beta = 0 it is the spring of physics.py.
With beta > 0 the pull grows faster than the stretch, so large swings are
quicker than small ones and the period changes as the motion decays.

The least-squares shortcut of classical.py needed a formula that is linear in
two unknown constants. That formula no longer exists, so the truth here comes
from a numerical integrator, and the classical yardstick becomes a shooting
method: guess x(0) and x'(0), integrate, compare with the dots, correct.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .physics import Oscillator

STEP = 2e-4  # seconds per RK4 step. Halving it changes x by less than 1e-8.


@dataclass(frozen=True)
class Duffing:
    m: float = 1.0
    c: float = 3.0
    k: float = 225.0
    beta: float = 300.0
    x0: float = 1.0
    v0: float = 0.0

    def __post_init__(self):
        if self.m <= 0 or self.k <= 0 or self.c < 0 or self.beta < 0:
            raise ValueError("need m > 0, k > 0, c >= 0 and beta >= 0")

    def linearised(self):
        """The same spring with the cube dropped: what you get by ignoring beta."""
        return Oscillator(m=self.m, c=self.c, k=self.k, x0=self.x0, v0=self.v0)

    def position(self, t):
        return integrate(self, t, self.x0, self.v0)[0]

    def velocity(self, t):
        return integrate(self, t, self.x0, self.v0)[1]

    def energy(self, t):
        x, v = integrate(self, t, self.x0, self.v0)[:2]
        return 0.5 * self.m * v**2 + 0.5 * self.k * x**2 + 0.25 * self.beta * x**4


def integrate(spring, t, x0, v0, step=STEP):
    """Classical RK4 from t = 0, landing exactly on every requested time.

    x0 and v0 may be arrays, so many starts are integrated at once. Alongside
    x and v it integrates their sensitivities to x0 and v0 (the variational
    equations), which the shooting method needs as its Jacobian.

    Returns an array of shape (6, len(t), *shape of x0):
    x, v, dx/dx0, dv/dx0, dx/dv0, dv/dv0.
    """
    t = np.asarray(t, dtype=float).ravel()
    order = np.argsort(t)
    x0, v0 = np.broadcast_arrays(np.asarray(x0, dtype=float), np.asarray(v0, dtype=float))
    shape = x0.shape
    if not shape:  # plain floats are much faster than 0-d arrays in this loop
        x0, v0 = float(x0), float(v0)
    else:
        x0, v0 = x0.copy(), v0.copy()
    state = (x0, v0, 1.0 + 0 * x0, 0 * x0, 0 * x0, 1.0 + 0 * x0)
    m, c, k, b = spring.m, spring.c, spring.k, spring.beta

    def rate(x, v, xa, va, xb, vb):
        stiffness = (k + 3 * b * x * x) / m  # d(force)/dx, divided by m
        return (
            v,
            -(c * v + k * x + b * x * x * x) / m,
            va,
            -stiffness * xa - c / m * va,
            vb,
            -stiffness * xb - c / m * vb,
        )

    out, now = np.empty((6, len(t), *shape)), 0.0
    for i in order:
        if t[i] < 0:
            raise ValueError("times must be >= 0")
        n = int(np.ceil((t[i] - now) / step - 1e-9))
        if n > 0:
            h = (t[i] - now) / n
            for _ in range(n):
                k1 = rate(*state)
                k2 = rate(*(s + h / 2 * d for s, d in zip(state, k1)))
                k3 = rate(*(s + h / 2 * d for s, d in zip(state, k2)))
                k4 = rate(*(s + h * d for s, d in zip(state, k3)))
                state = tuple(
                    s + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4) for s, d1, d2, d3, d4 in zip(state, k1, k2, k3, k4)
                )
        now = t[i]
        for j in range(6):
            out[j, i] = state[j]
    return out


def shoot(spring, data, iterations=30):
    """Fit x(0) and x'(0) to the dots by Gauss-Newton, with the law known.

    This is the classical answer once there is no formula: the integrator is
    the model and the two starting values are its only unknowns. It uses
    exactly what the PINN uses, the dots and the equation.

    Returns (predict, (x0, v0)).
    """
    t, x = np.asarray(data.t), np.asarray(data.x)

    def model(start):
        out = integrate(spring, t, *start)
        return out[0], np.stack([out[2], out[4]], axis=1)

    # Start from the first dot and the slope of the first two.
    x0, v0 = _levenberg(model, np.array([x[0], (x[1] - x[0]) / (t[1] - t[0])]), x, iterations)
    return (lambda times: integrate(spring, times, x0, v0)[0]), (x0, v0)


LAW = ("x0", "v0", "c", "k", "beta")
_NUDGE = np.array([1e-6, 1e-5, 1e-5, 1e-4, 1e-4])  # finite-difference steps, one per unknown


def _law_curve(p, t, m=1.0):
    # A bare record instead of Duffing, so that a finite-difference nudge may
    # take beta a little below zero while the search starts from beta = 0.
    spring = SimpleNamespace(m=m, c=p[2], k=p[3], beta=p[4])
    return integrate(spring, t, p[0], p[1])[0]


def _law_jacobian(p, t):
    return np.stack(
        [(_law_curve(p + h * e, t) - _law_curve(p - h * e, t)) / (2 * h) for h, e in zip(_NUDGE, np.eye(5))],
        axis=1,
    )


def fit_law(data, c_guess=1.0, k_guess=100.0, beta_guess=0.0, iterations=200):
    """The classical inverse: fit x0, v0, c, k and beta to the dots at once.

    Five unknowns, ten dots, Levenberg-Marquardt with a finite-difference
    Jacobian. m is fixed at 1 for the same reason as in inverse.py. The
    guesses are the same poor ones the PINN starts from.

    Returns (predict, dict of the five numbers).
    """
    t, x = np.asarray(data.t), np.asarray(data.x)
    start = np.array([x[0], (x[1] - x[0]) / (t[1] - t[0]), c_guess, k_guess, beta_guess])
    p = _levenberg(lambda q: (_law_curve(q, t), _law_jacobian(q, t)), start, x, iterations)
    return (lambda times: _law_curve(p, times)), dict(zip(LAW, map(float, p)))


def law_covariance(spring, data):
    """Cramer-Rao bound for all five unknowns at once, at the data's noise.

    Its eigenvector with the largest variance is the combination of the law
    that the dots can hardly see.
    """
    p = np.array([spring.x0, spring.v0, spring.c, spring.k, spring.beta], dtype=float)
    J = _law_jacobian(p, np.asarray(data.t))
    return data.noise**2 * np.linalg.inv(J.T @ J)


def _levenberg(model, p, x, iterations):
    """Levenberg-Marquardt: Gauss-Newton steps, shortened when they overshoot.

    model(p) returns the curve at the dots and its Jacobian with respect to p.
    """
    curve, J = model(p)
    cost, damping = np.sum((curve - x) ** 2), 1e-3
    for _ in range(iterations):
        A, g = J.T @ J, J.T @ (curve - x)
        while True:
            step = np.linalg.solve(A + damping * np.diag(np.diag(A)), g)
            trial, trial_J = model(p - step)
            new = np.sum((trial - x) ** 2)
            if new <= cost or damping > 1e8:
                break
            damping *= 10
        if not new <= cost:
            break
        p, curve, J, cost, damping = p - step, trial, trial_J, new, max(damping / 10, 1e-9)
        if np.max(np.abs(step)) < 1e-10:
            break
    return p


def expected_future_mse(spring, data, t_future):
    """The noise floor, linearised around the true start.

    Near the truth, a small change in (x0, v0) moves every x(t) linearly, with
    the sensitivities as the matrix. That turns the shooting fit into the same
    least-squares problem as classical.py, and its covariance is again
    s^2 (J'J)^-1. For a nonlinear model this is the Cramer-Rao bound, which is
    reached when the noise is small.
    """
    near = integrate(spring, data.t, spring.x0, spring.v0)
    far = integrate(spring, t_future, spring.x0, spring.v0)
    J = np.stack([near[2], near[4]], axis=1)
    F = np.stack([far[2], far[4]], axis=1)
    cov = data.noise**2 * np.linalg.inv(J.T @ J)
    return float(np.mean(np.sum((F @ cov) * F, axis=1)))

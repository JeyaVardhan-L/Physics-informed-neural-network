"""A spring with no formula: the Duffing oscillator, m x'' + c x' + k x + beta x^3 = 0.

    python -m experiments.nonlinear             all three parts
    python -m experiments.nonlinear headline    ten seeds, six methods, beta = 300
    python -m experiments.nonlinear sweep       how much cube, three seeds each
    python -m experiments.nonlinear inverse     find c, k and beta from the dots

Nothing about the network, the loss weights or the optimiser changed from the
linear spring. beta = 300 was picked before any network was trained on it, by
one rule: the linear formula must miss the future clearly, by more than the
noise. The sweep then shows what happens either side of that choice.
"""

import sys

import numpy as np

from pinn import classical, nonlinear
from pinn.data import future_grid, measure
from pinn.inverse import discover
from pinn.models import dense_residual, future_mse, train_pinn, train_plain
from pinn.nonlinear import Duffing

from .common import CURVE_T, FEW_SEEDS, SEEDS, curve, median, run, save

SPRING = Duffing(beta=300.0)
BETAS = (0.0, 100.0, 300.0, 1000.0, 3000.0)


def job(method, seed, spring=SPRING):
    data = measure(spring, seed=seed)
    row, history, net = {"method": method, "seed": seed, "beta": spring.beta}, [], None
    if method == "plain":
        result = train_plain(data, seed=seed)
        predict, history = result.predict, result.history
    elif method == "pinn":
        result = train_pinn(data, spring, seed=seed)
        predict, history, net = result.predict, result.history, result.net
    elif method == "pinn_scaled":
        # Divide the residual by the largest stiffness, k + beta at x = 1, not by
        # k. Equivalently, scale the weight by (k / (k + beta))^2. It keeps the
        # equation as loud relative to the dots as it was on the linear spring.
        weight = 10.0 * (spring.k / (spring.k + spring.beta)) ** 2
        result = train_pinn(data, spring, seed=seed, weight=weight)
        predict, history, net = result.predict, result.history, result.net
    elif method == "pinn_linear":
        # The right network and the wrong law: the cube is left out of the loss.
        result = train_pinn(data, spring.linearised(), seed=seed)
        predict, history, net = result.predict, result.history, result.net
    elif method == "shooting":
        predict, (x0, v0) = nonlinear.shoot(spring, data)
        row["x0"], row["v0"] = x0, v0
    elif method == "linear_ls":
        # The shortcut from the linear spring, used on a spring it no longer fits.
        predict = classical.fit(spring.linearised(), data)
    elif method == "zero":
        predict = lambda t: 0 * t  # noqa: E731
    else:
        raise ValueError(f"unknown method {method!r}")
    row["mse"] = future_mse(predict, spring)
    if history:
        row["data_loss"] = history[-1]["data"]
        row["seconds"] = history[-1]["seconds"]
    if net is not None:
        row["physics_loss"] = history[-1]["physics"]
        # Always against the true law, whatever law the loss was told.
        row["dense_residual"] = dense_residual(net, spring)
    if seed < 3:
        row["curve"] = curve(predict)
        row["dots"] = {"t": data.t.tolist(), "x": data.x.tolist()}
    return row


def headline():
    methods = ["plain", "pinn", "pinn_linear", "shooting", "linear_ls", "zero"]
    rows = run(job, [(m, s) for m in methods for s in SEEDS])
    summary = {m: median(rows, method=m) for m in methods}
    floor = nonlinear.expected_future_mse(SPRING, measure(SPRING), future_grid())
    save(
        "nonlinear",
        {
            "beta": SPRING.beta,
            "median_mse": summary,
            "noise_floor": floor,
            "t": CURVE_T.round(4).tolist(),
            "truth": curve(SPRING.position),
            "linear_truth": curve(SPRING.linearised().position),
            "rows": rows,
        },
    )
    print(summary, "floor", floor)


def sweep():
    springs = {b: Duffing(beta=b) for b in BETAS}
    methods = ("pinn", "pinn_scaled", "shooting", "linear_ls")
    jobs = [(m, s, springs[b]) for b in BETAS for m in methods for s in FEW_SEEDS]
    rows = run(job, jobs)
    for row in rows:
        row["setting"] = row["beta"]
    floors = {str(b): nonlinear.expected_future_mse(s, measure(s), future_grid()) for b, s in springs.items()}
    truth = {str(b): curve(s.position) for b, s in springs.items()}
    save("nonlinear_sweep", {"truth": truth, "floors": floors, "rows": rows})


def inverse_job(method, noise, seed):
    data = measure(SPRING, seed=seed, noise=noise)
    if method == "pinn":
        result = discover(data, beta_guess=0.0, seed=seed)
        found, predict = {"c": result.c, "k": result.k, "beta": result.beta}, result.predict
    else:
        # The classical inverse, from the same poor guesses.
        predict, law = nonlinear.fit_law(data)
        found = {key: law[key] for key in ("c", "k", "beta")}
    row = {"method": method, "noise": noise, "seed": seed, **found, "mse": future_mse(predict, SPRING)}
    if seed == 0:
        row["curve"] = curve(predict)
    if seed == 0 and method == "pinn":
        row["trace"] = [[n, round(c, 4), round(k, 3), round(b, 2)] for n, c, k, b in result.trace]
    return row


def inverse():
    jobs = [(m, noise, s) for m in ("pinn", "fit_law") for noise in (0.0, 0.01) for s in FEW_SEEDS]
    rows = run(inverse_job, jobs)
    cov = nonlinear.law_covariance(SPRING, measure(SPRING))
    values, vectors = np.linalg.eigh(cov)
    weakest = vectors[:, -1] * np.sign(vectors[4, -1])  # the direction the dots barely see
    save(
        "nonlinear_inverse",
        {
            "rows": rows,
            "sd": dict(zip(nonlinear.LAW, np.sqrt(np.diag(cov)).tolist())),
            "corr_k_beta": float(cov[3, 4] / np.sqrt(cov[3, 3] * cov[4, 4])),
            "weakest": dict(zip(nonlinear.LAW, weakest.tolist())),
            # Moving along the weakest direction leaves k + slope * beta unchanged.
            "slope": float(-weakest[3] / weakest[4]),
        },
    )


if __name__ == "__main__":
    parts = {"headline": headline, "sweep": sweep, "inverse": inverse}
    for name in sys.argv[1:] or list(parts):
        print("==", name)
        parts[name]()

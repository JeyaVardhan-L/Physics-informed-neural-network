import numpy as np
import pytest
import torch

from pinn import nonlinear
from pinn.data import future_grid, measure
from pinn.losses import residual
from pinn.network import MLP, column
from pinn.nonlinear import Duffing

T = np.linspace(0, 1, 41)


def test_without_the_cube_it_is_the_linear_spring():
    spring = Duffing(beta=0.0, v0=0.7)
    linear = spring.linearised()
    np.testing.assert_allclose(spring.position(T), linear.position(T), atol=1e-10)
    np.testing.assert_allclose(spring.velocity(T), linear.velocity(T), atol=1e-8)


def test_friction_only_ever_removes_energy():
    e = Duffing().energy(T)
    assert np.all(np.diff(e) < 0)


def test_without_friction_energy_is_kept():
    e = Duffing(c=0.0).energy(T)
    np.testing.assert_allclose(e, e[0], rtol=1e-9)


def test_a_stiffening_spring_swings_faster():
    def first_zero(spring):
        t = np.linspace(0, 0.3, 3001)
        return t[np.argmax(spring.position(t) < 0)]

    assert first_zero(Duffing(beta=300.0)) < 0.9 * first_zero(Duffing(beta=0.0))


def test_sensitivities_match_finite_differences():
    spring, h = Duffing(), 1e-6
    out = nonlinear.integrate(spring, T, 1.0, 0.5)
    for row, (dx0, dv0) in ((2, (h, 0)), (4, (0, h))):
        up = nonlinear.integrate(spring, T, 1.0 + dx0, 0.5 + dv0)[0]
        down = nonlinear.integrate(spring, T, 1.0 - dx0, 0.5 - dv0)[0]
        np.testing.assert_allclose(out[row], (up - down) / (2 * h), atol=1e-6)


def test_times_can_come_in_any_order():
    spring = Duffing()
    shuffled = T[::-1].copy()
    np.testing.assert_array_equal(spring.position(shuffled), spring.position(T)[::-1])


def test_the_step_is_small_enough():
    spring = Duffing(beta=3000.0)
    fine = nonlinear.integrate(spring, T, 1.0, 0.0, step=nonlinear.STEP / 2)[0]
    assert np.max(np.abs(spring.position(T) - fine)) < 1e-8


def test_shooting_finds_the_start_from_perfect_dots():
    spring = Duffing(v0=0.4)
    predict, (x0, v0) = nonlinear.shoot(spring, measure(spring, noise=0.0))
    assert abs(x0 - 1.0) < 1e-8 and abs(v0 - 0.4) < 1e-6
    np.testing.assert_allclose(predict(future_grid()), spring.position(future_grid()), atol=1e-8)


def test_the_floor_is_the_average_shooting_error():
    # Linearised, so it is checked where linearising is fair: small noise.
    spring, t = Duffing(), future_grid(100)
    starts = np.array([nonlinear.shoot(spring, measure(spring, seed=s, noise=0.002))[1] for s in range(60)])
    # Every fitted start is carried into the future in one batched run.
    futures = nonlinear.integrate(spring, t, starts[:, 0], starts[:, 1])[0]
    errors = np.mean((futures - spring.position(t)[:, None]) ** 2, axis=0)
    expected = nonlinear.expected_future_mse(spring, measure(spring, noise=0.002), t)
    assert abs(np.mean(errors) / expected - 1) < 0.3


def test_the_cube_enters_the_residual():
    net, t = MLP(seed=3), column(np.linspace(0, 1, 9))
    extra = residual(net, t, 1.0, 3.0, 225.0, beta=300.0) - residual(net, t, 1.0, 3.0, 225.0)
    with torch.no_grad():
        expected = 300.0 * net(t) ** 3 / 225.0
    torch.testing.assert_close(extra.detach(), expected)


def test_negative_constants_are_refused():
    with pytest.raises(ValueError):
        Duffing(beta=-1.0)


def test_the_whole_law_is_found_from_perfect_dots():
    # From the PINN's poor starting guesses, so the information is in the dots.
    spring = Duffing()
    _, law = nonlinear.fit_law(measure(spring, noise=0.0))
    for key, true in (("c", 3.0), ("k", 225.0), ("beta", 300.0)):
        assert abs(law[key] - true) < 1e-6 * true


def test_the_dots_barely_separate_k_from_beta():
    cov = nonlinear.law_covariance(Duffing(), measure(Duffing()))
    corr = cov[3, 4] / np.sqrt(cov[3, 3] * cov[4, 4])
    assert corr < -0.99
    np.testing.assert_allclose(cov, cov.T)

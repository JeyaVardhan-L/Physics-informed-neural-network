import pytest

from pinn.data import measure
from pinn.inverse import discover
from pinn.nonlinear import Duffing
from pinn.physics import Oscillator


def test_the_guess_moves_towards_the_truth():
    osc = Oscillator()
    found = discover(measure(osc), adam_steps=1500, lbfgs_steps=500)
    assert abs(found.k - osc.k) < 0.2 * osc.k
    assert abs(found.trace[0][2] - 100) < 1e-9


def test_a_non_positive_guess_is_refused():
    # c and k are trained as logarithms, so 0 would freeze c and a negative would give NaN.
    data = measure(Oscillator())
    for bad in ({"c_guess": 0.0}, {"c_guess": -1.0}, {"k_guess": 0.0}):
        with pytest.raises(ValueError):
            discover(data, adam_steps=1, lbfgs_steps=0, **bad)


def test_beta_discovery_pins_the_combination_the_dots_can_see():
    # With a cubic term the dots fix k + 0.51 beta far better than k and beta
    # separately (README, "A spring with no formula"), so that is what is asserted.
    spring = Duffing(beta=300.0)
    found = discover(measure(spring), beta_guess=0.0, adam_steps=3000, lbfgs_steps=3000)
    slope = 0.5128  # recorded in results/nonlinear_inverse.json
    truth = spring.k + slope * spring.beta
    assert abs(found.k + slope * found.beta - truth) < 0.03 * truth
    assert found.beta > 0
    assert len(found.trace[0]) == 4  # call number, c, k, beta

import pytest

from experiments import headline, nonlinear


@pytest.mark.parametrize("module", [headline, nonlinear])
def test_an_unknown_method_name_fails_loudly(module):
    with pytest.raises(ValueError, match="unknown method"):
        module.job("pinnn", 0)

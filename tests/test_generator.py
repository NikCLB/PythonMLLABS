import pandas as pd
import pytest
from pydantic import ValidationError

from labcore.base import config
from labcore.generator import generate, psi


def test_generator():
    c = config()
    a = generate(c)
    train = pd.read_csv(c.path / "train.csv")
    assert list(a) == list(train)
    assert a.shape == (c.size, 31)
    assert a.to_csv(index=False) == generate(c).to_csv(index=False)
    assert not a.equals(generate(config(seed=c.seed + 1)))
    b = generate(config(mode="random"))
    assert (b.min() >= train.min()).all() and (b.max() <= train.max()).all()
    assert psi(a.iloc[:, 0], b.iloc[:, 0]) > 0.2
    assert (generate(config(shift=1)).mean()[:-1] > a.mean()[:-1]).all()
    assert generate(config(prior=1)).y.mean() == 1
    assert (generate(config(flip=1)).y == 1 - a.y).all()
    with pytest.raises(ValidationError):
        config(flip=2)


def test_broken_seed():
    def verify(x, y):
        assert x.equals(y)

    with pytest.raises(AssertionError):
        verify(generate(config()), generate(config(seed=9)))

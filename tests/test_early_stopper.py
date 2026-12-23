import pytest

from masamlp.core.trainer import EarlyStopper


@pytest.mark.parametrize("minimize,values", [(True, [1., 2., 0.]), (False, [1., 0., 2.])])
def test_stopped_member_cannot_replace_its_best(minimize, values):
    stopper = EarlyStopper(1, minimize)
    assert stopper.update(values[0], 0)
    assert not stopper.update(values[1], 1)
    assert stopper.should_stop
    assert not stopper.update(values[2], 2)
    assert stopper.should_stop
    assert (stopper.best_epoch, stopper.best_value) == (0, 1.)

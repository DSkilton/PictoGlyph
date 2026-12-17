import warnings
from unittest.mock import Mock

import pytest
import torch

from pictoglyphml.monitoring.training import TrainingCallbacks


def test_gradient_tracking_is_preserved_without_warning():
    callback = TrainingCallbacks(Mock(), Mock(), Mock())
    value = torch.tensor(2.0, requires_grad=True)
    loss = value.square()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        callback.check_loss(loss)
    assert not recorded
    loss.backward()
    assert value.grad.item() == 4.0


@pytest.mark.parametrize('value', [float('nan'), float('inf'), torch.tensor(float('nan'), requires_grad=True)])
def test_nonfinite_loss_is_rejected(value):
    run = Mock()
    callback = TrainingCallbacks(run, Mock(), Mock())
    with pytest.raises(FloatingPointError):
        callback.check_loss(value)
    run.event.assert_called_once_with('non_finite_loss')

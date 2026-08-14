import inspect
from consistory_run import run_batch_generation


def test_run_batch_generation_n_anchors_parameter():
    sig = inspect.signature(run_batch_generation)
    assert 'n_anchors' in sig.parameters
    assert 'n_achors' not in sig.parameters

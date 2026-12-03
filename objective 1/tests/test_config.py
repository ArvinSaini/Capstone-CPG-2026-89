import importlib.util
import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed locally")


def test_set_seed_returns_seed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # seed_log.txt written to cwd
    from utils.config import set_seed
    assert set_seed(123) == 123
    assert (tmp_path / "seed_log.txt").exists()


def test_set_seed_sets_speed_flags(tmp_path, monkeypatch):
    """set_seed must enable cuDNN autotune and TF32 matmul."""
    import torch
    monkeypatch.chdir(tmp_path)
    from utils.config import set_seed
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    set_seed(7)
    assert torch.backends.cudnn.benchmark is True
    assert torch.get_float32_matmul_precision() == 'medium'

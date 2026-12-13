import numpy as np
import pytest

torch = pytest.importorskip("torch")

from csr import compress  # noqa: E402
from csr.models import ResNet18, n_params  # noqa: E402


def test_pruning_reaches_the_requested_sparsity():
    torch.manual_seed(0)
    m = ResNet18(3, 0.25)
    for sp in (0.5, 0.9, 0.98):
        compress.apply_masks(m, compress.global_magnitude_masks(m, sp))
        assert abs(compress.sparsity_of(m) - sp) < 1e-3


def test_pruning_removes_the_smallest_weights():
    torch.manual_seed(0)
    m = ResNet18(3, 0.25)
    before = torch.cat([w.detach().abs().flatten() for w in compress.prunable(m)])
    compress.apply_masks(m, compress.global_magnitude_masks(m, 0.5))
    after = torch.cat([w.detach().abs().flatten() for w in compress.prunable(m)])
    assert before[after == 0].max() <= before[after != 0].min()


def test_quantised_channel_has_at_most_two_to_the_bits_values():
    torch.manual_seed(0)
    m = ResNet18(3, 0.25).to(memory_format=torch.channels_last)  # the layout the runner uses
    compress.quantize_weights_(m, 3)
    for w in compress.prunable(m):
        for ch in w.detach().reshape(w.shape[0], -1):
            assert ch.unique().numel() <= 2 ** 3 - 1


def test_eight_bit_quantisation_barely_moves_the_output():
    torch.manual_seed(0)
    m = ResNet18(3, 0.25).eval()
    x = torch.randn(4, 1, 64, 64)
    ref = m(x)
    compress.quantize_weights_(m, 8)
    assert torch.allclose(m(x), ref, atol=0.05)


def test_width_scales_parameters_quadratically():
    full, half = n_params(ResNet18(3, 1.0)), n_params(ResNet18(3, 0.5))
    assert 3.8 < full / half < 4.2


def test_no_patient_is_in_two_folds():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    torch.cuda.is_available() or pytest.skip("runner imports assume a GPU box")
    from run_grid import folds_by_patient
    groups = np.random.default_rng(0).integers(0, 233, size=3000)
    f = folds_by_patient(groups)
    for g in np.unique(groups):
        assert np.unique(f[groups == g]).size == 1

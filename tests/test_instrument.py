"""Each test checks the instrument against a case whose answer is known exactly."""

import numpy as np
import pytest

from csr import reliance, shortcuts

K = 4


def _labels(n, rng):
    return rng.integers(0, K, size=n)


def test_assigned_states_agree_with_labels_at_the_set_strength():
    rng = np.random.default_rng(0)
    y = _labels(200_000, rng)
    for strength in (0.25, 0.8, 0.95, 1.0):
        s = shortcuts.assign_states(y, K, strength, rng)
        assert abs(np.mean(s == y) - strength) < 0.005


def test_disagreeing_states_are_uniform_over_the_other_classes():
    rng = np.random.default_rng(1)
    y = np.zeros(90_000, dtype=int)
    s = shortcuts.assign_states(y, K, 0.0, rng)
    assert not np.any(s == 0)
    counts = np.bincount(s, minlength=K)[1:] / s.size
    assert np.allclose(counts, 1 / (K - 1), atol=0.01)


def test_counterfactual_state_never_equals_the_label():
    rng = np.random.default_rng(2)
    y = _labels(10_000, rng)
    assert not np.any(shortcuts.counterfactual_states(y, K, rng) == y)


def test_jpeg_error_grows_as_quality_falls():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    errs = [np.mean(np.abs(shortcuts.jpeg_roundtrip(img, q).astype(int) - img))
            for q in (95, 75, 50, 20)]
    assert errs == sorted(errs)
    assert errs[0] > 0


def test_jpeg_roundtrip_keeps_shape_for_grey_and_colour():
    rng = np.random.default_rng(4)
    for shape in ((32, 48), (32, 48, 3)):
        img = rng.integers(0, 256, size=shape, dtype=np.uint8)
        assert shortcuts.jpeg_roundtrip(img, 80).shape == shape


def test_tag_pair_differs_only_inside_the_tag():
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    a, b = shortcuts.make_pair(img, "tag", 0, 3, K)
    diff = np.any(a != b, axis=-1)
    assert diff[:8, :8].all()
    diff[:8, :8] = False
    assert not diff.any()


def test_a_classifier_that_reads_only_the_shortcut_scores_one():
    rng = np.random.default_rng(6)
    y = _labels(5_000, rng)
    s_cf = shortcuts.counterfactual_states(y, K, rng)
    s_aligned = y.copy()
    assert reliance.shortcut_following_rate(s_cf, s_cf, y) == 1.0
    assert reliance.flip_rate(s_aligned, s_cf) == 1.0


def test_a_classifier_that_reads_only_the_anatomy_scores_zero():
    rng = np.random.default_rng(7)
    y = _labels(5_000, rng)
    s_cf = shortcuts.counterfactual_states(y, K, rng)
    assert reliance.shortcut_following_rate(y, s_cf, y) == 0.0
    assert reliance.flip_rate(y, y) == 0.0


def test_a_classifier_that_follows_the_shortcut_a_known_fraction_of_the_time():
    rng = np.random.default_rng(8)
    y = _labels(200_000, rng)
    s_cf = shortcuts.counterfactual_states(y, K, rng)
    follow = rng.random(y.size) < 0.3
    pred = np.where(follow, s_cf, y)
    assert abs(reliance.shortcut_following_rate(pred, s_cf, y) - 0.3) < 0.005


def test_following_rate_refuses_a_state_equal_to_its_label():
    y = np.array([0, 1, 2])
    with pytest.raises(ValueError):
        reliance.shortcut_following_rate(y, y, y)


def test_clustered_interval_is_wider_than_a_naive_one_when_patients_are_correlated():
    rng = np.random.default_rng(9)
    n_patients, per = 40, 50
    groups = np.repeat(np.arange(n_patients), per)
    # every image of a patient shares one outcome: effective sample size is 40, not 2000
    x = np.repeat(rng.random(n_patients) < 0.5, per).astype(float)
    lo_c, hi_c = reliance.clustered_bootstrap(lambda i: x[i].mean(), groups, 1000, rng=rng)
    lo_n, hi_n = reliance.clustered_bootstrap(lambda i: x[i].mean(), np.arange(x.size),
                                              1000, rng=rng)
    assert (hi_c - lo_c) > 4 * (hi_n - lo_n)
    assert lo_c <= x.mean() <= hi_c

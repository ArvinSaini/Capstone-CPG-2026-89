"""Tests for MixedRegimeDataset, which shows each training document unmasked
with probability p_unmasked and masked otherwise."""
import importlib.util
import random

import pytest

torch_available = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not torch_available, reason="torch not installed")


def _pair(n=8):
    masked = [{"doc": i, "regime": "masked"} for i in range(n)]
    unmasked = [{"doc": i, "regime": "unmasked"} for i in range(n)]
    return masked, unmasked


def test_p_zero_is_exactly_the_pure_masked_protocol():
    from dataset.dataset import MixedRegimeDataset
    masked, unmasked = _pair()
    ds = MixedRegimeDataset(masked, unmasked, 0.0)
    assert len(ds) == len(masked)
    assert all(ds[i]["regime"] == "masked" for i in range(len(ds)))


def test_p_one_always_presents_the_unmasked_form():
    from dataset.dataset import MixedRegimeDataset
    masked, unmasked = _pair()
    ds = MixedRegimeDataset(masked, unmasked, 1.0)
    assert all(ds[i]["regime"] == "unmasked" for i in range(len(ds)))


def test_intermediate_p_mixes_but_never_changes_the_document():
    from dataset.dataset import MixedRegimeDataset
    masked, unmasked = _pair(n=4)
    ds = MixedRegimeDataset(masked, unmasked, 0.5)
    random.seed(0)
    seen = {"masked": 0, "unmasked": 0}
    for _ in range(100):
        for i in range(len(ds)):
            item = ds[i]
            assert item["doc"] == i          # regime varies, the document not
            seen[item["regime"]] += 1
    assert seen["masked"] > 0 and seen["unmasked"] > 0
    # 400 draws at p=0.5: a loose sanity bound, not a distribution test
    assert min(seen.values()) > 100


def test_misaligned_splits_are_refused():
    from dataset.dataset import MixedRegimeDataset
    masked, unmasked = _pair()
    with pytest.raises(ValueError):
        MixedRegimeDataset(masked, unmasked[:-1], 0.3)


def test_out_of_range_probability_is_refused():
    from dataset.dataset import MixedRegimeDataset
    masked, unmasked = _pair()
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            MixedRegimeDataset(masked, unmasked, bad)

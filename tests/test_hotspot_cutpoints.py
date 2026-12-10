import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import hotspot_cutpoints as hc  # noqa: E402


def bimodal(n_low=2000, n_high=60, seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(-4, 0.5, n_low), rng.normal(3, 0.5, n_high)])


def test_bimodal_methods_find_the_upper_mode():
    x = bimodal()
    for method in hc.METHODS:
        n, info = hc.site_count(x, method, cap=10_000, guard=False)
        assert abs(n - 60) <= 3, (method, n)
    _, info = hc.site_count(x, 'gmm', cap=10_000, guard=True)
    assert info['unimodal'] is False and info['ashman_d'] > 2


def test_unimodal_site_falls_back_to_p_half_and_cap():
    rng = np.random.default_rng(1)
    x = rng.normal(-4, 0.7, 2000)  # no hotspot mode, nothing above logit 0
    n, info = hc.site_count(x, 'otsu', cap=25, guard=True)
    assert info['unimodal'] is True
    assert n == 0
    n, _ = hc.site_count(x, 'otsu', cap=25, guard=False)
    assert n > 25  # the raw cut on a unimodal site calls many modules: what the guard prevents


def test_cap_always_applies_with_guard():
    x = bimodal(n_high=300)
    n, _ = hc.site_count(x, 'otsu', cap=50, guard=True)
    assert n == 50


def test_degenerate_inputs():
    x = np.full(100, -3.0)
    assert hc.otsu_cut(x) == float('inf')
    assert hc.gap_count(x) == 0
    assert hc.gap_count(np.array([1.0])) == 0
    n, info = hc.site_count(np.array([0.5]), 'gmm', cap=5, guard=True)
    assert n == 0


def test_gmm_cut_lies_between_means():
    x = bimodal()
    _, g2 = hc.gmm_fit(x)
    cut = hc.gmm_cut(g2)
    m = sorted(g2.means_.ravel())
    assert m[0] < cut <= m[1]

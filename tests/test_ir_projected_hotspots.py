from pathlib import Path
import sys

import numpy as np
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ir_projected_hotspots import Photo, append_new_outlines, cluster_projections, project, supported_projections
from score_ir_projected_outlines import ranking_terms


def photo(spec):
    return Photo([(i, {"points": list(box(x, 20, x + 10, 30).exterior.coords)[:-1]}, hot)
                  for i, (x, hot) in enumerate(spec)])


def test_projection_can_recover_missing_module_only_with_two_independent_local_anchors():
    source = photo([(15, False), (30, True), (45, False)])
    target = photo([(15, False), (45, False)])
    rows = list(supported_projections(source, target, np.eye(3)))
    assert len(rows) == 1 and rows[0][0] is None and rows[0][1].equals(box(30, 20, 40, 30))
    assert not list(supported_projections(source, photo([(15, False)]), np.eye(3)))
    assert not list(supported_projections(source, source, np.eye(3)))
    assert project(box(-1, 0, 10, 10), np.eye(3)) is None


def test_distinct_source_images_count_once_and_different_targets_remain_separate():
    shape = box(10, 10, 20, 20)
    out = cluster_projections([("a", None, shape), ("a", None, shape), ("b", None, shape),
                               ("b", 1, shape), ("c", None, box(50, 10, 60, 20))])
    assert [len(g[1]) for g in out] == [2, 1, 1]


def test_combined_outline_fusion_preserves_older_calls_and_suppresses_contained_fragments():
    def row(k, x, width):
        return (k, 0, {"points": list(box(x, 10, x + width, 25).exterior.coords)[:-1]})
    old = [row("a", 10, 20)]
    new = [row("a", 10, 3), row("b", 10, 20), row("a", 40, 20)]
    assert append_new_outlines(old, new) == old + new[1:]


def test_five_model_terms_keep_both_architectures_from_each_seed_together():
    values = np.array([[.2, .3, .9, .8, .5]])
    assert np.allclose(ranking_terms(values), [[.54, .5, .4, .9]])

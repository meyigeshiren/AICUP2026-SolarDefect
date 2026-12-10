import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ir_context import PALETTE_NAMES, colorize, context_crop, contour, normalize_panels, panel_quantiles
from ir_palette_route import identify_palette
import train_cls_v2 as train
import score_ir_context as score


def test_accumulated_gradient_equals_concatenated_batches_with_a_short_tail():
    x = torch.arange(30, dtype=torch.float64).reshape(15, 2) / 10
    y = x[:, 0] - x[:, 1] * .3
    ref = nn.Linear(2, 1, dtype=torch.float64)
    accumulated = nn.Linear(2, 1, dtype=torch.float64)
    accumulated.load_state_dict(ref.state_dict())
    direct = torch.optim.SGD(ref.parameters(), lr=.01)
    small = torch.optim.SGD(accumulated.parameters(), lr=.01)
    for k in range(0, len(x), 8):
        direct.zero_grad()
        (ref(x[k:k+8]).flatten() - y[k:k+8]).square().mean().backward()
        direct.step()
    small.zero_grad()
    for step, start in enumerate(range(0, len(x), 4)):
        batch = x[start:start+4]
        size, update = train.accumulation_window(step, len(x), 4, 2)
        loss = (accumulated(batch).flatten() - y[start:start+4]).square().mean()
        (loss * (len(batch) / size)).backward()
        if update:
            small.step()
            small.zero_grad()
    for a, b in zip(ref.parameters(), accumulated.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_mask_projection_learns_without_drifting_the_three_rgb_kernels():
    model = nn.Module()
    model.stem = nn.Sequential(nn.Conv2d(4, 2, 1)).requires_grad_(False)
    before = model.stem[0].weight.detach().clone()
    weight = train.train_mask_projection(model)
    optimizer = torch.optim.AdamW([{"params": [weight], "weight_decay": 0.}], lr=.01)
    model.stem(torch.ones(1, 4, 2, 2)).sum().backward()
    optimizer.step()
    assert torch.equal(before[:, :3], weight[:, :3])
    assert not torch.equal(before[:, 3:], weight[:, 3:])


def test_panel_quantiles_match_direct_measurement_for_every_palette_and_ignore_sky():
    gray = np.arange(100, dtype=np.uint8).reshape(10, 10) + 80
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    quad = [[1, 1], [3, 3]]
    other = [[6, 5], [8, 5], [8, 8], [6, 8]]
    mask = np.zeros(gray.shape, np.uint8)
    for poly in [quad, other]:
        cv2.fillPoly(mask, [contour(poly).astype(np.int32)], 1)
    changed = img.copy()
    changed[mask == 0] = 255
    profiles = panel_quantiles(img, [quad, other])
    alternate = panel_quantiles(changed, [quad, other])
    for name in ("native", *PALETTE_NAMES):
        rendered = img if name == "native" else colorize(gray, name)
        expected = np.percentile(cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY)[mask == 1], [25, 50, 75])
        np.testing.assert_allclose(profiles[name], expected)
        np.testing.assert_array_equal(profiles[name], alternate[name])
        output = normalize_panels(img, profiles, name)
        assert output.dtype == np.uint8 and output.shape == img.shape


def test_original_colored_acquisition_is_preserved_and_fourth_channel_is_true_geometry():
    y, x = np.mgrid[:100, :100]
    img = colorize((x + y).astype(np.uint8), "ironbow")
    concave = [[30, 40], [60, 40], [60, 58], [46, 51], [30, 58]]
    profiles = panel_quantiles(img, [concave])
    assert set(profiles) == {"native"}
    colored = normalize_panels(img, profiles)
    crop, mask = context_crop(colored, concave, 96)
    assert len(set(np.unique(mask))) == 2
    assert 500 < mask.sum() < 1050
    assert (crop[..., 0] != crop[..., 2]).any()
    assert mask[48, 48] == 1 and not mask[8, 8]
    with pytest.raises(ValueError):
        contour([[1, 1], [1, 1]])


def test_four_channel_stem_copies_pretrained_rgb_and_initializes_mask_from_mean(monkeypatch):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 5, 3, bias=True))
            self.stages = nn.Sequential(nn.Identity(), nn.Linear(5, 5))
            self.head = nn.Linear(5, 2)
    model = Model()
    initial = model.stem[0].weight.detach().clone()
    bias = model.stem[0].bias.detach().clone()
    monkeypatch.setattr(train.timm, "create_model", lambda *a, **kw: model)
    result = train.build_model("convnext_large.fb_in22k_ft_in1k", 224, "/data/pinned.safetensors")
    torch.testing.assert_close(result.stem[0].weight[:, :3], initial)
    torch.testing.assert_close(result.stem[0].weight[:, 3], initial.mean(1))
    torch.testing.assert_close(result.stem[0].bias, bias)
    assert result.head.weight.requires_grad and not result.stem[0].weight.requires_grad


def test_pseudo_rows_exclude_track_collisions_and_uncertain_positives(monkeypatch):
    keys = ["test/IR/image/a.jpg", "test/IR/image/b.jpg"]
    base = {key: [{"label": "hotspot"}, {"label": "solar_panel"}, {"label": "hotspot"}] for key in keys}
    rows = [{"key": key, "index": i, "cls": 0} for key in keys for i in range(3)]
    monkeypatch.setattr(train, "prediction_rows", lambda *a: rows)
    import multiview_vote
    monkeypatch.setattr(multiview_vote, "components", lambda *a:
                        [[(keys[0], 0), (keys[1], 0)], [(keys[0], 0), (keys[0], 2)],
                         [(keys[0], 1), (keys[1], 1)], [(keys[0], 2), (keys[1], 2)]])
    teacher = {keys[0]: {"0": .98, "1": .01, "2": .91}, keys[1]: {"0": .97, "1": .04, "2": .65}}
    result = train.multiview_pseudo(None, base, None, [], teacher)
    assert [r["cls"] for r in result] == [1, 1, 0, 0]
    assert {(r["key"], r["index"]) for r in result} == {(k, i) for k in keys for i in (0, 1)}


def test_cluster_rank_ensemble_keeps_requested_count_and_breaks_exact_ties_by_prior():
    same = [[.2, .2, .8, .95], [.35, .35, .8, .1]]
    prior = np.array([False, True, False, False])
    scores, alarms = score.select_calls(same, [0, 1], "rank", "quota", prior)
    assert list(alarms) == [False, False, True, False] and scores[2] == max(scores)
    _, alarms = score.select_calls([[.52] * 4], [1], "logit", "quota", prior)
    assert list(alarms) == list(prior)
    with pytest.raises(ValueError):
        score.select_calls([[1.01, 0, 0, 0]], [1], "rank", "quota", prior)


def test_palette_identification_survives_jpeg_on_all_six_public_renderings():
    ramp = np.tile(np.arange(256, dtype=np.uint8), (80, 1))
    poly = [[[0, 0], [255, 0], [255, 79], [0, 79]]]
    for name in ("gray", *PALETTE_NAMES):
        ok, encoded = cv2.imencode(".jpg", colorize(ramp, name), [cv2.IMWRITE_JPEG_QUALITY, 88])
        assert ok
        assert identify_palette(cv2.imdecode(encoded, cv2.IMREAD_COLOR), poly) == ("native" if name == "gray" else name)
    unexpected = np.zeros((80, 256, 3), np.uint8)
    unexpected[:, :] = [255, 0, 255]
    assert identify_palette(unexpected, poly) == "unknown"


def test_palette_router_preserves_protected_labels_and_site_budget():
    old = np.array([.7, .46, .44, .43, .45, .42, .41])
    new = 1 - old
    old_calls = np.array([True, False, False, True, True, False, False])
    names = ["jet", "turbo", "unknown", "native", "hot", "plasma", "ironbow"]
    routed = score.palette_rerank([old, new], old_calls, names)
    np.testing.assert_array_equal(routed[:3], old_calls[:3])
    assert sum(routed) == sum(old_calls)


def test_paired_tent_evaluator_uses_old_ensemble_count_for_both_rank_comparisons():
    from compare_ir_context_tent import variants
    old = np.array([.01, .04, .03, .14, .85, .97])
    plain = np.array([.22, .19, .35, .8, .91, .6])
    adapted = np.array([.35, .05, .61, .7, .65, .99])
    methods = variants(old, plain, adapted)
    n = methods["old_five/otsu"][1].sum()
    assert n == 2
    assert all(mask.sum() == n for name, (_, mask) in methods.items() if name.endswith("/old_count"))


def test_shot_one_index_alignment_allows_only_unscored_degenerate_normal_omissions():
    from audit_ir_context_deployment import align_source
    panel = {"label": "solar_panel", "points": [[0, 0], [20, 0], [20, 20], [0, 20]]}
    line = {"label": "solar_panel", "points": [[0, 0], [6, 6], [9, 9]]}
    hot = {"label": "hotspot", "points": [[30, 0], [50, 0], [50, 20], [30, 20]]}
    restored, omitted = align_source([panel, line, hot], [panel, hot], {"0", "2"})
    assert omitted == [1] and restored == [panel, line, hot]
    with pytest.raises(ValueError):
        align_source([panel, line, hot], [panel, hot], {"0", "1", "2"})
    with pytest.raises(ValueError):
        align_source([panel, line, hot], [line, hot], {"2"})


def test_localization_audit_compares_the_exact_held_out_coordinates(tmp_path):
    train_root = tmp_path / "train"
    labels = train_root / "IR" / "label"
    labels.mkdir(parents=True)
    key = "test/IR/image/train_0001.jpg"
    points = [[2, 2], [9, 2], [9, 9], [2, 9]]
    gt = {"points": points, "label": "hotspot", "reason": "旁路"}
    (labels / "train_0001.json").write_text(json.dumps({"shapes": [gt]}))
    g = tmp_path / "groups.csv"
    g.write_text("frame_id,group\ntrain_0001,G04\n")
    base = tmp_path / "raw.json"
    base.write_text(json.dumps({key: [gt]}))
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({key: {"0": .95}}))
    scores.with_suffix(".meta.json").write_text(json.dumps({"held_out": "G04", "expand_px": 0,
                                                           "base_sha256": train.file_hash(base)}))
    args = SimpleNamespace(out=tmp_path / "audit.json", base=base, held_out="G04", scores=scores,
                           groups=g, train_root=train_root, reference=None)
    score.audit(args)
    result = json.loads(args.out.read_bytes())["results"]
    assert result["context/fixed"]["F1_TIoU"] == 1 and result["context/fixed"]["tp"] == 1

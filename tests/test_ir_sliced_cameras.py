import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_sliced_cameras import crops_for, is_internal_cut, merge


def quad(x, y, w=10, h=10, score=.9):
    return {"points": [[x,y], [x+w,y], [x+w,y+h], [x,y+h]], "score": score}


def test_tiles_cover_real_frame_boundaries_and_reject_artificial_seams():
    windows = crops_for(640, 512)
    assert windows[0] == (0, 0, 400, 320) and windows[-1] == (240, 192, 640, 512)
    assert not is_internal_cut(quad(0, 0)["points"], windows[0], 640, 512)
    assert is_internal_cut(quad(0, 20)["points"], windows[1], 640, 512)
    assert is_internal_cut(quad(389, 0)["points"], windows[0], 640, 512)


def test_merging_adds_one_distinct_candidate_and_rejects_nested_duplicates():
    anchor = quad(0, 0, 20, 20)
    new = quad(40, 40)
    assert merge([anchor], [new, quad(1, 1, 5, 5), quad(41, 41, score=.3)]) == [anchor, new]

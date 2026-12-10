import copy
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import verify_submission_guard as guard  # noqa: E402

KEYS = ['test/EO/image/test_001.jpg', 'test/IR/image/test_001.jpg',
        'test/EO/image/test_002.jpg', 'test/IR/image/test_002.jpg']
HOT = '推測可能因內部隱裂、電性異常或局部電阻增加，導致異常發熱產生。'
CRACK = '模組面板有局部實體損傷，表面已破損。'


def quad(x, y, w=20, h=30):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def base_sub():
    return {
        KEYS[0]: [{'label': 'solar_panel', 'points': quad(10, 10)},
                  {'label': 'crack', 'points': quad(100, 10), 'reason': CRACK}],
        KEYS[1]: [{'label': 'solar_panel', 'points': quad(10, 10)},
                  {'label': 'hotspot', 'points': quad(100, 10), 'reason': HOT}],
        KEYS[2]: [{'label': 'solar_panel', 'points': quad(10, 10)}],
        KEYS[3]: [{'label': 'hotspot', 'points': quad(200, 100), 'reason': HOT}],
    }


@pytest.fixture
def files(tmp_path):
    test_list = tmp_path / 'test_images.csv'
    test_list.write_text('filename\n' + '\n'.join(KEYS) + '\n', encoding='utf-8')

    def write(name, obj, raw=None):
        p = tmp_path / name
        if raw is not None:
            p.write_bytes(raw)
        else:
            p.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')
        return p
    return tmp_path, test_list, write


def levels(report):
    return {(lv, ck) for lv, ck, _ in report.items}


def test_reference_against_itself_passes(files):
    _, test_list, write = files
    ref = write('ref.json', base_sub())
    report = guard.run(ref, ref, test_list)
    assert report.exit_code == 0, report.text()


@pytest.mark.parametrize('raw, check', [
    (b'\xef\xbb\xbf{}', 'a.file'),
    (b'{"test/IR/image/test_001.jpg": [{"label": "solar_panel", "points": [[0, 0], [NaN, 1]]}]}', 'a.json'),
    (b'{"test/IR/image/test_001.jpg": [], "test/IR/image/test_001.jpg": []}', 'a.json'),
])
def test_reading_rules(files, raw, check):
    _, test_list, write = files
    ref = write('ref.json', base_sub())
    cand = write('cand.json', None, raw=raw)
    report = guard.run(cand, ref, test_list)
    assert ('ERROR', check) in levels(report)
    assert report.exit_code == 1


@pytest.mark.parametrize('raw', [b'null', b'[]', b'{"test/IR/image/test_001.jpg": [{"label": ["hotspot"], "points": [[0, 0], [1, 1]]}]}',
                                 b'{"test/IR/image/test_001.jpg": [{"label": "hotspot"}]}'])
def test_malformed_input_is_an_error_not_a_crash(files, raw):
    _, test_list, write = files
    report = guard.run(write('cand.json', None, raw=raw), write('ref.json', base_sub()), test_list)
    assert report.exit_code == 1, report.text()


def test_known_exemption_is_one_for_one(files):
    _, test_list, write = files
    bowtie = [[0, 0], [10, 10], [10, 0], [0, 10]]
    ref = base_sub()
    ref[KEYS[1]].append({'label': 'solar_panel', 'points': bowtie})
    cand = copy.deepcopy(ref)
    cand[KEYS[1]].append({'label': 'solar_panel', 'points': bowtie})            # second copy: new defect
    cand[KEYS[3]].append({'label': 'hotspot', 'points': bowtie, 'reason': HOT})  # other frame: new defect
    report = guard.run(write('cand.json', cand), write('ref.json', ref), test_list)
    lv = [lv for lv, ck, _ in report.items if ck == 'a.polygon']
    assert lv.count('KNOWN') == 1 and lv.count('ERROR') == 2, report.text()


def test_keys_missing_and_unknown(files):
    _, test_list, write = files
    sub = base_sub()
    del sub[KEYS[2]]
    sub['test/IR/image/test_999.jpg'] = []
    report = guard.run(write('cand.json', sub), write('ref.json', base_sub()), test_list)
    msgs = [m for lv, ck, m in report.items if ck == 'a.keys']
    assert any('unknown' in m for m in msgs) and any('missing' in m for m in msgs)


def test_polygon_defects(files):
    _, test_list, write = files
    sub = base_sub()
    sub[KEYS[2]].append({'label': 'solar_panel', 'points': [[0, 0], [10, 10], [10, 0], [0, 10]]})  # bow-tie
    sub[KEYS[2]].append({'label': 'solar_panel', 'points': [[5, 5], [5, 40]]})                    # zero area
    sub[KEYS[2]].append({'label': 'solar_panel', 'points': quad(1915, 10)})                      # outside EO
    sub[KEYS[3]].append({'label': 'crack', 'points': quad(50, 50), 'reason': CRACK})            # crack on IR
    report = guard.run(write('cand.json', sub), write('ref.json', base_sub()), test_list)
    msgs = ' | '.join(m for lv, _, m in report.items if lv == 'ERROR')
    for text in ['self-intersecting', 'zero-area rectangle', 'outside the image', 'crack on IR']:
        assert text in msgs, msgs


def test_defect_inherited_from_reference_is_known(files):
    _, test_list, write = files
    ref = base_sub()
    ref[KEYS[1]].append({'label': 'solar_panel', 'points': [[0, 0], [10, 10], [10, 0], [0, 10]]})
    report = guard.run(write('cand.json', copy.deepcopy(ref)), write('ref.json', ref), test_list)
    assert ('KNOWN', 'a.polygon') in levels(report)
    assert report.exit_code == 0, report.text()


def test_many_label_and_sentence_changes_are_informational(files):
    _, test_list, write = files
    ref = base_sub()
    for i in range(14):  # exceed the old 20-change cutoff
        ref[KEYS[3]].append({'label': 'hotspot', 'points': quad(10 + 40 * i, 300), 'reason': HOT})
        ref[KEYS[3]].append({'label': 'solar_panel', 'points': quad(10 + 40 * i, 400)})
    cand = copy.deepcopy(ref)
    for o in cand[KEYS[3]]:
        o['label'] = 'solar_panel' if o['label'] == 'hotspot' else 'hotspot'
        o['reason'] = '新的句子，不在參考句型庫內。' if o['label'] == 'hotspot' else None
    report = guard.run(write('cand.json', cand), write('ref.json', ref), test_list, max_changes=3)
    lv = levels(report)
    assert ('INFO', 'b.library') in lv and ('INFO', 'b.modules') in lv
    assert any(ck == 'b.modules' and msg.startswith('29 ') for _, ck, msg in report.items)
    assert report.exit_code == 0 and not report.has_errors


def test_cli_blocks_invalid_reason_but_allows_diagnostics(files, monkeypatch):
    _, test_list, write = files
    ref = write('ref.json', base_sub())
    model = base_sub()
    model[KEYS[1]][1]['reason'] = ''
    cand = write('candidate.json', model)
    monkeypatch.setattr(sys, 'argv', ['guard', str(cand), '--reference', str(ref), '--test-list', str(test_list)])
    assert guard.main() == 0
    model[KEYS[1]][1]['reason'] = {'bad': 'type'}
    write('candidate.json', model)
    assert guard.main() == 1


def test_cluster_count_is_informational_and_incomplete_coverage_is_reported(files):
    tmp, test_list, write = files
    ref = base_sub()
    cand = copy.deepcopy(ref)
    cand[KEYS[3]] = []
    clusters = write('clusters.json', {'assign': {'IR': {KEYS[1]: 0, KEYS[3]: 1}, 'EO': {KEYS[0]: 0, KEYS[2]: 0}},
                                       'sizes': {}})
    report = guard.run(write('cand.json', cand), write('ref.json', ref), test_list, clusters=clusters)
    assert any(ck == 'c.cluster' and lv == 'INFO' and 'cluster 1' in m for lv, ck, m in report.items)
    partial = write('partial.json', {'assign': {'IR': {KEYS[1]: 0}, 'EO': {KEYS[0]: 0, KEYS[2]: 0}}, 'sizes': {}})
    report = guard.run(write('ref2.json', ref), write('ref.json', ref), test_list, clusters=partial)
    assert any(ck == 'c.coverage' for _, ck, _ in report.items)


V70 = Path(os.environ.get('V70_SUBMISSION', ROOT / 'upload' / 'v70_v60_testbg_cracks085.json'))


@pytest.mark.skipif(not V70.exists(), reason='v70 submission not available')
def test_v70_against_itself():
    clusters = os.environ.get('V70_CLUSTERS')
    report = guard.run(V70, V70, clusters=clusters if clusters and Path(clusters).exists() else None)
    assert report.exit_code == 0, report.text()

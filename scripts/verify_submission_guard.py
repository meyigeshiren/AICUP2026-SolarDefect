"""Pre-upload guard: compare a candidate submission with the reference best (v70) before spending an upload.

(a) Validity (errors): file size <= 50 MB, UTF-8 without BOM, standard JSON without NaN/Infinity,
    no duplicate keys at any level, keys exactly the official test list, list values, <= 500 objects
    per image and <= 400,000 in total, labels, 2-100 numeric finite vertices with |v| <= 1e6, reason
    string/null <= 500 characters, simple (non-self-intersecting) polygons with positive area, vertices
    inside the image (tolerance 1 px), hotspot only on IR and crack only on EO (annotation convention).
    A polygon defect present identically (same key, same points) in the reference is reported as
    "known" and does not fail the run: v70 itself carries six zero-area IR panels.
(b) Reference comparisons (information): new sentences, per-label and per-cause counts, and
    promotions, demotions and reason changes on modules matched by IoU >= 0.5. A cause inconsistent
    with its label is a separate quality warning.
(c) Virtual-site counts (information, needs --clusters): per-cluster hotspot and crack changes.
    Incomplete metadata coverage is a warning.
Self-intersecting polygons are errors even though the scorer repairs them with buffer(0): the repaired
shape can lose area (README 3.1), and the brief for this guard requires simple polygons.

Report severity 0: clean, 1: errors, 2: warnings. Only validation errors fail the CLI.
Official upload validation also runs in the official checker and the strict geometry publisher.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'src'))

MAX_BYTES = 52_428_800
LABELS = {'solar_panel', 'hotspot', 'crack'}
ANOMALY = {'hotspot', 'crack'}
DEFAULT_SIZE = {'IR': (640, 512), 'EO': (1920, 1080)}
TEST_LIST = ROOT / 'data' / 'evaluation_kit' / 'author-kit_1012' / 'test_images.csv'


class Report:
    def __init__(self):
        self.items = []

    def add(self, level, check, message):
        self.items.append((level, check, message))

    def count(self, level):
        return sum(1 for lv, _, _ in self.items if lv == level)

    @property
    def has_errors(self):
        return self.count('ERROR') > 0

    @property
    def exit_code(self):
        return 1 if self.has_errors else 2 if self.count('WARN') else 0

    def text(self, levels=None):
        lines = [f'{lv:5s} [{ck}] {msg}' for lv, ck, msg in self.items if levels is None or lv in levels]
        lines.append(f"summary: {self.count('ERROR')} error(s), {self.count('WARN')} warning(s), "
                     f"{self.count('KNOWN')} known, {self.count('INFO')} info")
        return '\n'.join(lines)


FAILED = object()  # parse failure, distinct from a parsed JSON null
STRUCTURAL = ('points must be', 'vertex must be', 'non-numeric', 'non-finite', 'out of range')


def _no_dup_pairs(pairs):
    keys = [k for k, _ in pairs]
    dup = [k for k, n in Counter(keys).items() if n > 1]
    if dup:
        raise ValueError(f'duplicate key(s): {dup[:3]}')
    return dict(pairs)


def _bad_constant(name):
    raise ValueError(f'non-finite constant {name}')


def load_strict(path, report):
    """Parse a submission with the platform's reading rules; returns the dict or None."""
    raw = Path(path).read_bytes()
    if len(raw) > MAX_BYTES:
        report.add('ERROR', 'a.file', f'{len(raw)} bytes > 50 MB')
    if raw.startswith(b'\xef\xbb\xbf'):
        report.add('ERROR', 'a.file', 'UTF-8 BOM present')
        raw = raw[3:]
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as e:
        report.add('ERROR', 'a.file', f'not UTF-8: {e}')
        return FAILED
    try:
        return json.loads(text, object_pairs_hook=_no_dup_pairs, parse_constant=_bad_constant)
    except ValueError as e:
        report.add('ERROR', 'a.json', str(e))
        return FAILED


def load_plain(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def modality(key):
    return 'IR' if '/IR/' in key else 'EO'


def polygon_issue(points, size, tol=1.0):
    """Return a short issue string for one points list, or None when the polygon is fine."""
    from shapely.geometry import Polygon
    if not isinstance(points, list) or not 2 <= len(points) <= 100:
        return 'points must be a list of 2-100 vertices'
    for v in points:
        if not isinstance(v, list) or len(v) != 2:
            return 'vertex must be [x, y]'
        for c in v:
            if isinstance(c, bool) or not isinstance(c, (int, float)):
                return 'non-numeric coordinate'
            if not math.isfinite(c):
                return 'non-finite coordinate'
            if abs(c) > 1_000_000:
                return 'coordinate out of range'
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        if abs(x2 - x1) * abs(y2 - y1) <= 0:
            return 'zero-area rectangle'
    else:
        g = Polygon(points)
        if not g.is_valid:
            return 'self-intersecting or invalid polygon'
        if g.area <= 0:
            return 'zero-area polygon'
    if size is not None:
        w, h = size
        if any(x < -tol or y < -tol or x > w + tol or y > h + tol for x, y in points):
            return 'vertex outside the image'
    return None


def check_validity(sub, report, test_keys, ref=None, sizes=None):
    """Record validity issues; return True when every object is structurally usable downstream."""
    if not isinstance(sub, dict):
        report.add('ERROR', 'a.keys', 'top level is not an object keyed by image path')
        return False
    usable = True
    unknown = sorted(set(sub) - set(test_keys))
    missing = sorted(set(test_keys) - set(sub))
    if unknown:
        report.add('ERROR', 'a.keys', f'{len(unknown)} unknown image key(s), e.g. {unknown[:2]}')
    if missing:
        report.add('ERROR', 'a.keys', f'{len(missing)} test image(s) missing, e.g. {missing[:2]}')
    total = 0
    issues = Counter()
    for key, objs in sub.items():
        if not isinstance(objs, list):
            report.add('ERROR', 'a.value', f'{key}: value is not a list')
            usable = False
            continue
        total += len(objs)
        if len(objs) > 500:
            report.add('ERROR', 'a.count', f'{key}: {len(objs)} objects > 500')
        # inherited defects are exempt one-for-one on (label, geometry)
        ref_left = Counter((o.get('label'), json.dumps(o.get('points'))) for o in (ref or {}).get(key, [])
                           if isinstance(o, dict))
        seen = Counter()
        for i, o in enumerate(objs):
            if not isinstance(o, dict):
                report.add('ERROR', 'a.object', f'{key}[{i}] is not an object')
                usable = False
                continue
            label = o.get('label')
            if not isinstance(label, str) or label not in LABELS:
                report.add('ERROR', 'a.label', f'{key}[{i}] invalid label {label!r}')
                usable = False
                continue
            if label in ANOMALY:
                r = o.get('reason')
                if r is not None and not isinstance(r, str):
                    report.add('ERROR', 'a.reason', f'{key}[{i}] reason is not a string')
                    usable = False
                elif isinstance(r, str) and len(r) > 500:
                    report.add('ERROR', 'a.reason', f'{key}[{i}] reason > 500 characters')
                elif not (isinstance(r, str) and r.strip()):
                    report.add('WARN', 'a.reason', f'{key}[{i}] {label} with empty reason scores s = 0 when matched')
                if (label == 'hotspot') != (modality(key) == 'IR'):
                    report.add('ERROR', 'a.modality', f'{key}[{i}] {label} on {modality(key)} frame')
            size = (sizes or {}).get(key) or DEFAULT_SIZE[modality(key)]
            issue = polygon_issue(o.get('points'), size)
            pts = json.dumps(o.get('points'))
            seen[pts] += 1
            if issue and issue.startswith(STRUCTURAL):
                usable = False
            if issue:
                known = ref_left[(label, pts)] > 0
                if known:
                    ref_left[(label, pts)] -= 1
                issues[(issue, known)] += 1
                report.add('KNOWN' if known else 'ERROR', 'a.polygon',
                           f'{key}[{i}] {label}: {issue}' + (' (same polygon in reference)' if known else ''))
        dups = sum(n - 1 for n in seen.values() if n > 1)
        if dups:
            report.add('WARN', 'a.duplicate', f'{key}: {dups} identical polygon(s)')
    if total > 400_000:
        report.add('ERROR', 'a.count', f'{total} objects > 400,000')
    report.add('INFO', 'a.summary', f'{len(sub)} keys, {total} objects, polygon issues {dict(issues)}')
    return usable


def _cause(label, reason):
    from rootcause import categorize
    return categorize(label, reason or '')


def module_transitions(cand, ref):
    """Count label/reason transitions on the same module (one-to-one IoU >= 0.5 per image)."""
    from evaluate import match, to_poly
    trans = Counter()
    for key, robjs in ref.items():
        cobjs = cand.get(key, [])
        if cobjs == robjs:
            continue
        rp = [to_poly(o['points']) for o in robjs]
        cp = [to_poly(o['points']) for o in cobjs]
        pairs = match(rp, cp)
        hit_r = {i for i, _ in pairs}
        hit_c = {j for _, j in pairs}
        for i, j in pairs:
            a, b = robjs[i], cobjs[j]
            if a['label'] != b['label']:
                trans[('label', a['label'], b['label'])] += 1
            elif a['label'] in ANOMALY and a.get('reason') != b.get('reason'):
                trans[('reason', _cause(a['label'], a.get('reason')), _cause(b['label'], b.get('reason')))] += 1
        for i, o in enumerate(robjs):
            if i not in hit_r and o['label'] in ANOMALY:
                trans[('removed', o['label'], '-')] += 1
        for j, o in enumerate(cobjs):
            if j not in hit_c and o['label'] in ANOMALY:
                trans[('added', '-', o['label'])] += 1
    return trans


def check_text_risk(cand, ref, report):
    pick = lambda s: Counter((o['label'], o.get('reason')) for v in s.values() for o in v
                             if isinstance(o, dict) and o.get('label') in ANOMALY)
    lib_c, lib_r = pick(cand), pick(ref)
    new = [k for k in lib_c if k not in lib_r]
    for label, reason in new:
        report.add('INFO', 'b.library', f'new {label} sentence not in reference ({lib_c[(label, reason)]}x): '
                                        f'{(reason or "")[:40]!r}')
    for (label, reason), n in lib_c.items():
        c = _cause(label, reason)
        if not c.startswith({'hotspot': 'H_', 'crack': 'C_'}[label]):
            report.add('WARN', 'b.cause', f'{label} sentence categorised as {c} ({n}x)')
    lab = lambda s: Counter(o['label'] for v in s.values() for o in v if isinstance(o, dict))
    lc, lr = lab(cand), lab(ref)
    for label in sorted(LABELS):
        a, b = lc[label], lr[label]
        if a != b:
            report.add('INFO', 'b.labels', f'{label}: {b} -> {a} ({(a - b) / b:+.1%})' if b else f'{label}: 0 -> {a}')
    cause = lambda lib: sum((Counter({_cause(l, r): n}) for (l, r), n in lib.items()), Counter())
    cc, cr = cause(lib_c), cause(lib_r)
    for c in sorted(set(cc) | set(cr)):
        a, b = cc[c], cr[c]
        if a != b:
            report.add('INFO', 'b.causes', f'{c}: {b} -> {a}')
    trans = module_transitions(cand, ref)
    changed = sum(trans.values())
    detail = ', '.join(f'{k[0]} {k[1]}->{k[2]}: {n}' for k, n in trans.most_common(8))
    report.add('INFO', 'b.modules', f'{changed} anomaly module changes vs reference'
               + (f': {detail}' if detail else ''))


def check_clusters(cand, ref, clusters, report):
    for mod, label in [('IR', 'hotspot'), ('EO', 'crack')]:
        assign = clusters['assign'].get(mod, {})
        expected = {k for k in ref if modality(k) == mod}
        if set(assign) != expected:
            report.add('WARN', 'c.coverage', f'{mod} cluster assignment covers {len(set(assign) & expected)} of '
                                             f'{len(expected)} reference frames')
        cnt = lambda s: Counter(assign[k] for k in assign for o in s.get(k, [])
                                if isinstance(o, dict) and o.get('label') == label)
        a, b = cnt(cand), cnt(ref)
        for c in sorted(set(assign.values())):
            x, y = a[c], b[c]
            if x != y:
                report.add('INFO', 'c.cluster', f'{mod} cluster {c}: {label} {y} -> {x}')
        report.add('INFO', 'c.cluster', f'{mod} {label} per cluster ref {dict(sorted(b.items()))} '
                                        f'cand {dict(sorted(a.items()))}')


def run(candidate, reference, test_list=TEST_LIST, clusters=None, max_changes=None):
    """The legacy max_changes argument is accepted for reproducibility of earlier invocations."""
    report = Report()
    cand = load_strict(candidate, report)
    ref = load_plain(reference)
    with open(test_list, encoding='utf-8') as stream:
        test_keys = [r['filename'] for r in csv.DictReader(stream)]
    cl = load_plain(clusters) if clusters else None
    if cand is FAILED:
        return report
    usable = check_validity(cand, report, test_keys, ref, (cl or {}).get('sizes'))
    if not usable:
        report.add('INFO', 'b.skipped', 'structural errors: text-risk and cluster comparisons skipped')
        return report
    check_text_risk(cand, ref, report)
    if cl:
        check_clusters(cand, ref, cl, report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('candidate', type=Path)
    ap.add_argument('--reference', type=Path, default=ROOT / 'upload' / 'v70_v60_testbg_cracks085.json')
    ap.add_argument('--test-list', type=Path, default=TEST_LIST)
    ap.add_argument('--clusters', type=Path, help='test_clusters.json from scripts/diag_test_clusters.py')
    ap.add_argument('--max-anomaly-changes', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--quiet', action='store_true', help='print only errors, warnings and the summary')
    a = ap.parse_args()
    report = run(a.candidate, a.reference, a.test_list, a.clusters, a.max_anomaly_changes)
    print(report.text(('ERROR', 'WARN') if a.quiet else None))
    print(f"telemetry severity: {report.exit_code}")
    return int(report.has_errors)


if __name__ == '__main__':
    sys.exit(main())

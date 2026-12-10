"""Matched IR hotspot-transplant arms that keep the control's frames, renderings and slot count.

Run on a freshly prepared YOLO IR training directory (fid.jpg plus its fid_cm.jpg rendering). 25% of
all slots, taken from the _cm half, are re-rendered from their OWN frame with composites added, using
the palette prepare_data gave that slot, so only the pasted modules differ from the control. Every
original stays untouched. Placements depend only on --seed and geometry, never on --blend:
  std     donor deviations scaled to the host standard deviation, host mean
  mean    donor deviations unscaled, host mean
  excess  host plus the signed difference between the donor and the median of aligned normal peers
  sham    a normal peer of the donor pasted with the mean blend; the host stays labelled normal
Donor pixels outside the donor polygon are never used, and pixels change only inside the host polygon
before encoding. Slots are saved as JPEG like the control's, so faint ringing may cross the border.
"""
import argparse
import json
import random
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from irnorm import ir_to_gray  # noqa: E402
from prepare_data import PALETTES, TRAIN  # noqa: E402
from rootcause import categorize  # noqa: E402



def read_labels(path, width, height):
    rows = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) < 7 or len(values) % 2 == 0:
            raise ValueError(f'Unexpected label row in {path}')
        rows.append((int(values[0]), np.array(values[1:], float).reshape(-1, 2) * [width, height], line))
    return rows


def ordered_quad(points):
    """tl, tr, br, bl with the long side vertical; annotated corners for convex quads, else the minimum-area
    rectangle. The directed long axis always points down (or right when horizontal)."""
    p = np.asarray(points, np.float32)
    if len(p) != 4 or not cv2.isContourConvex(p):
        p = cv2.boxPoints(cv2.minAreaRect(p))
    center = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0]))]
    best = None
    for shift in range(4):
        q = np.roll(p, -shift, axis=0)
        axis = (q[3] + q[2] - q[0] - q[1]) / 2
        across = (q[1] + q[2] - q[0] - q[3]) / 2
        angle = np.degrees(np.arctan2(axis[1], axis[0])) % 360
        key = (np.linalg.norm(axis) < np.linalg.norm(across), not 0 <= angle < 180, shift)
        if best is None or key < best[0]:
            best = (key, q)
    return best[1].astype(np.float32)


def aligned_quad(points, reference):
    """Corners of points, rotated so their edges best agree in direction with the reference quad."""
    q = ordered_quad(points)

    def unit(v):
        return v / max(float(np.linalg.norm(v)), 1e-6)
    ref = [unit(reference[(i + 1) % 4] - reference[i]) for i in range(4)]
    shifts = [np.roll(q, -k, axis=0) for k in range(4)]
    return max(shifts, key=lambda c: sum(float(unit(c[(i + 1) % 4] - c[i]) @ ref[i]) for i in range(4)))


def short_side(quad):
    return float(min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0])))


def sides(quad):
    return (float((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2),
            float((np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2))


def axis_angle(points):
    q = ordered_quad(points)
    v = (q[3] + q[2] - q[0] - q[1]) / 2
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180)


def rectify(values, quad, size):
    """Warp a quad to size (w, h), area-averaging when the source is larger than the target."""
    w, h = size
    qw, qh = sides(quad)
    k = max(1, int(np.ceil(max(qw / w, qh / h))))
    W, H = w * k, h * k
    target = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    big = cv2.warpPerspective(values.astype(np.float32), cv2.getPerspectiveTransform(quad, target), (W, H),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA) if k > 1 else big


def module(gray, rows, index, size, reference=None):
    """Rectified values and validity; only pixels of this polygon outside every other polygon are valid."""
    mask = polygon_mask(rows[index][1], gray.shape)
    for j, (_, points, _) in enumerate(rows):
        if j != index:
            mask[polygon_mask(points, gray.shape) > 0] = 0
    quad = ordered_quad(rows[index][1]) if reference is None else aligned_quad(rows[index][1], reference)
    weight = rectify(mask, quad, size)
    values = rectify(gray.astype(np.float32) * mask, quad, size) / np.maximum(weight, 1e-3)
    return values, weight > 0.9


def polygon_mask(points, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask


def peer_indices(rows, index):
    """Nearest three to five normal modules with area ratio 0.5-2 and the same long axis (within 20 degrees)."""
    points = rows[index][1]
    center, area, angle = points.mean(0), cv2.contourArea(points.astype(np.float32)), axis_angle(points)
    peers = []
    for j, (cls, other, _) in enumerate(rows):
        if j == index or cls != 0 or len(other) < 4:
            continue
        ratio = cv2.contourArea(other.astype(np.float32)) / max(area, 1e-6)
        turn = abs(axis_angle(other) - angle)
        if 0.5 <= ratio <= 2 and min(turn, 180 - turn) <= 20:
            peers.append((np.linalg.norm(other.mean(0) - center), j))
    peers = [j for _, j in sorted(peers)[:5]]
    return peers if len(peers) >= 3 else None


def prepare_paste(shape, rows, index, frames, donor, sham):
    """Everything blend-independent for one target, or None. The mask is common to all four arms."""
    quad = ordered_quad(rows[index][1])
    size = tuple(max(4, int(round(v))) for v in sides(quad))
    dgray, drows = frames[donor['frame']]
    values, valid = module(dgray, drows, donor['index'], size)
    reference_quad = ordered_quad(drows[donor['index']][1])
    stack = []
    for j in donor['peers']:
        peer, ok = module(dgray, drows, j, size, reference_quad)
        stack.append(np.where(ok, peer, np.nan))
    stack = np.array(stack)
    enough = np.isfinite(stack).sum(0) >= 3
    reference = np.nanmedian(np.where(enough, stack, 0), axis=0)
    sgray, srows = frames[sham[0]]
    sham_values, sham_valid = module(sgray, srows, sham[1], size)
    common = valid & enough & sham_valid
    w, h = size
    matrix = cv2.getPerspectiveTransform(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32), quad)
    height, width = shape

    def to_host(array):
        return cv2.warpPerspective(array.astype(np.float32), matrix, (width, height), flags=cv2.INTER_LINEAR)
    weight = to_host(common)
    mask = polygon_mask(rows[index][1], shape)
    area = int(mask.sum())
    for j, (_, points, _) in enumerate(rows):
        if j != index:
            mask[polygon_mask(points, shape) > 0] = 0
    mask[weight < 0.9] = 0
    if mask.sum() < max(16, 0.5 * area):
        return None
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    layer = {name: to_host(np.where(common, v, 0)) / np.maximum(weight, 1e-3)
             for name, v in (('donor', values), ('excess', values - reference), ('sham', sham_values))}
    return {'region': mask > 0, 'alpha': np.clip(distance / max(1.0, 0.03 * short_side(quad)), 0, 1), **layer}


def composite(image, paste, blend):
    region, alpha = paste['region'], paste['alpha']
    if blend == 'excess':
        pasted = image + paste['excess']
    else:
        warped = paste['sham' if blend == 'sham' else 'donor']
        gain = image[region].std() / (warped[region].std() + 1e-3) if blend == 'std' else 1.0
        pasted = (warped - warped[region].mean()) * gain + image[region].mean()
    return np.where(region, image * (1 - alpha) + pasted * alpha, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', type=Path, required=True)
    parser.add_argument('--blend', choices=['std', 'mean', 'excess', 'sham'], required=True)
    parser.add_argument('--min-side', type=float, default=15)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    marker = args.train_dir.parent / 'heat_transplant.json'
    if marker.exists():
        raise FileExistsError(f'{marker}: this directory already holds composites')
    palette_rng = np.random.default_rng(0)  # prepare_data draws one palette per training frame in this order
    frames, colours, palettes, donors, skipped = {}, {}, {}, [], 0
    stems = sorted(p.stem for p in (args.train_dir / 'labels').glob('*.txt') if not p.stem.endswith('_cm'))
    for stem in stems:
        palettes[stem] = int(palette_rng.choice(PALETTES))
        image = cv2.imread(str(TRAIN / 'IR/image' / f'{stem}.jpg'))
        if image is None:
            raise RuntimeError(f'Cannot read frame {stem}')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rows = read_labels(args.train_dir / 'labels' / f'{stem}.txt', gray.shape[1], gray.shape[0])
        shapes = json.loads((TRAIN / 'IR/label' / f'{stem}.json').read_text(encoding='utf-8'))['shapes']
        if [c for c, _, _ in rows] != [int(s['label'] == 'hotspot') for s in shapes]:
            raise RuntimeError(f'Label rows and annotations differ in {stem}')
        frames[stem], colours[stem] = (gray, rows), image
        for i, (cls, points, _) in enumerate(rows):
            if len(points) < 4:
                continue
            if cls == 1:
                peers = peer_indices(rows, i)
                if peers is None:
                    skipped += 1
                else:
                    donors.append({'frame': stem, 'index': i, 'peers': peers,
                                   'cause': categorize('hotspot', shapes[i]['reason'])})
    if not donors:
        raise SystemExit('No usable hotspot donors in the training split')

    def render(values, stem):
        fake = cv2.applyColorMap(values, palettes[stem])
        fake[colours[stem].max(axis=2) <= 8] = 0
        return ir_to_gray(fake)

    def targets_of(stem):
        return [i for i, (c, p, _) in enumerate(frames[stem][1])
                if c == 0 and len(p) >= 4 and short_side(ordered_quad(p)) >= args.min_side]

    for stem in stems[::max(1, len(stems) // 20)]:  # the reproduced rendering must match the control's slot
        saved = cv2.imread(str(args.train_dir / 'images' / f'{stem}_cm.jpg'))
        if saved is None or np.abs(saved.astype(int) - render(frames[stem][0], stem).astype(int)).mean() > 3:
            raise RuntimeError(f'Control rendering not reproduced for {stem}')
    rng = random.Random(args.seed)
    total = 2 * len(stems)
    eligible = [stem for stem in stems if targets_of(stem)]
    if len(eligible) < total // 4:
        raise SystemExit('Not enough eligible slots')
    chosen = sorted(rng.sample(eligible, total // 4))
    first = rng.sample(range(len(donors)), len(donors))
    by_cause = {}
    for n, donor in enumerate(donors):
        by_cause.setdefault(donor['cause'], []).append(n)
    log, rejected = [], 0
    for stem in chosen:
        gray, rows = frames[stem]
        available = targets_of(stem)
        targets = rng.sample(available, min(len(available), rng.randint(1, 3)))
        current, changed, used = gray.astype(np.float32), [], []
        for i in targets:
            # Every donor annotation once (counted on acceptance), then cause-balanced repeats.
            n = first[-1] if first else rng.choice(by_cause[rng.choice(sorted(by_cause))])
            sham = (donors[n]['frame'], rng.choice(donors[n]['peers']))  # same capture and size as the donor
            paste = prepare_paste(gray.shape, rows, i, frames, donors[n], sham)
            if paste is None:
                rejected += 1
                if first:  # retry this donor later so one bad host cannot consume its turn
                    first.insert(0, first.pop())
                continue
            if first:
                first.pop()
            current = composite(current, paste, args.blend)
            changed.append(i)
            used.append([donors[n]['frame'], donors[n]['index'], donors[n]['cause'], *sham])
        image = render(np.clip(current, 0, 255).astype(np.uint8), stem)
        if not cv2.imwrite(str(args.train_dir / 'images' / f'{stem}_cm.jpg'), image):
            raise RuntimeError(f'Cannot write {stem}_cm')
        lines = [f"{1 if i in changed and args.blend != 'sham' else cls} " + line.split(' ', 1)[1]
                 for i, (cls, _, line) in enumerate(rows)]
        (args.train_dir / 'labels' / f'{stem}_cm.txt').write_text('\n'.join(lines))
        log.append({'slot': f'{stem}_cm', 'targets': changed, 'planned': targets, 'donors': used})
    summary = {'blend': args.blend, 'seed': args.seed, 'slots_total': total, 'slots_selected': len(chosen),
               'slots_replaced': sum(bool(x['targets']) for x in log),
               'donor_annotations': len(donors), 'donors_without_peers': skipped, 'rejected_pastes': rejected,
               'pastes': sum(len(x['targets']) for x in log),
               'pastes_by_cause': {c: sum(d[2] == c for x in log for d in x['donors'])
                                   for c in sorted({d[2] for x in log for d in x['donors']})}}
    marker.write_text(json.dumps({**summary, 'placements': log}))
    print(summary)


if __name__ == '__main__':
    main()

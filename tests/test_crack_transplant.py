import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'crack_transplant.py'
IMAGES = 8


def make_split(root, frames=6, seed=123, cracks=True, prefix='frame', fill=None):
    """Tiny YOLO split: each frame has a 3x2 grid of 60x90 px modules; with cracks, every other frame has one crack.

    fill=None gives random-noise frames; an integer gives a flat grey frame (recognisable target background)."""
    rng = np.random.default_rng(seed)
    (root / 'images').mkdir(parents=True)
    (root / 'labels').mkdir()
    for f in range(frames):
        image = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) if fill is None else np.full((240, 320, 3), fill, np.uint8)
        lines = []
        for k in range(6):
            x0, y0 = 20 + (k % 3) * 100, 20 + (k // 3) * 110
            box = np.array([[x0, y0], [x0 + 60, y0], [x0 + 60, y0 + 90], [x0, y0 + 90]], float) / [320, 240]
            cls = 1 if cracks and f % 2 == 0 and k == 0 else 0
            lines.append(f'{cls} ' + ' '.join(f'{x:.6f} {y:.6f}' for x, y in box))
        cv2.imwrite(str(root / 'images' / f'{prefix}_{f:04d}.jpg'), image)
        (root / 'labels' / f'{prefix}_{f:04d}.txt').write_text('\n'.join(lines))


def run(test, seed, target=False):
    """Run the script on a fresh split; return (names, content digest) of the generated tp_ files."""
    with tempfile.TemporaryDirectory() as tmp:
        split = Path(tmp) / 'train'
        make_split(split)
        cmd = [sys.executable, str(SCRIPT), '--train-dir', str(split), '--images', str(IMAGES), '--seed', str(seed)]
        if target:  # stand-in for make_test_targets.py output: unlabeled-style backgrounds with panel labels only
            make_split(Path(tmp) / 'targets', seed=456, cracks=False, prefix='bg', fill=200)
            cmd += ['--target-dir', str(Path(tmp) / 'targets')]
        subprocess.run(cmd, check=True, capture_output=True)
        images = sorted(p.name for p in (split / 'images').glob('tp_*.jpg'))
        labels = sorted(p.name for p in (split / 'labels').glob('tp_*.txt'))
        test.assertEqual(len(images), IMAGES)
        test.assertEqual([n[:-4] for n in labels], [n[:-4] for n in images])
        if target:
            test.assertTrue(all(n.split('_', 2)[2].startswith('bg_') for n in images))  # pasted onto targets only
            for n in images:  # pixels outside every module (corner strip) must be the flat target grey, not training noise
                corner = cv2.imread(str(split / 'images' / n))[:12, :12].astype(float)
                test.assertLess(abs(corner.mean() - 200), 4)
                test.assertLess(corner.std(), 4)
        content = hashlib.sha256()
        for sub, names in (('images', images), ('labels', labels)):
            for n in names:
                content.update((split / sub / n).read_bytes())
        return images, content.hexdigest()


class CrackTransplantTests(unittest.TestCase):
    def check(self, target):
        first = run(self, 0, target)
        self.assertEqual(run(self, 0, target), first)  # same seed: same names and same bytes
        self.assertNotEqual(run(self, 1, target)[1], first[1])  # other seed: different image/label content

    def test_training_backgrounds_are_reproducible(self):
        self.check(target=False)

    def test_target_backgrounds_are_reproducible(self):
        self.check(target=True)


if __name__ == '__main__':
    unittest.main()

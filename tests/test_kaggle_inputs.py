import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/kaggle_ir_trial.py'
spec = importlib.util.spec_from_file_location('kaggle_ir_trial', SCRIPT)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


class KaggleInputTests(unittest.TestCase):
    def test_extracted_and_archived_mounts_preserve_verified_contents(self):
        for extracted in (True, False):
            with self.subTest(extracted=extracted), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / 'input/dataset'
                source.mkdir(parents=True)
                payload = b'training fixture'
                manifest = json.dumps({'sample.txt': hashlib.sha256(payload).hexdigest()})
                if extracted:
                    (source / 'sample.txt').write_bytes(payload)
                    (source / 'input_manifest.json').write_text(manifest)
                else:
                    with zipfile.ZipFile(source / 'solar_training.zip', 'w') as archive:
                        archive.writestr('sample.txt', payload)
                        archive.writestr('input_manifest.json', manifest)
                trial.stage_inputs(root / 'input', root / 'output')
                self.assertEqual((root / 'output/sample.txt').read_bytes(), payload)

    def test_corrupt_extracted_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input'
            source.mkdir()
            (source / 'sample.txt').write_bytes(b'corrupt')
            (source / 'input_manifest.json').write_text(json.dumps({'sample.txt': 'wrong'}))
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                trial.stage_inputs(source, root / 'output')

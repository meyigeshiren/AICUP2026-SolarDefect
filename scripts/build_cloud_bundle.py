"""Package only the files needed for cloud classifier experiments (no raw images)."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "work/deliverables/solar_cloud_bundle.zip")
    a = ap.parse_args()
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    files += [ROOT / p for p in ["README.md", "CLOUD_START.md", "notebooks/colab_free_gpu.ipynb",
                               "work/pred_val_thermal.json", "work/yolo/val_gt.json",
                               "work/submission_v3b.json", "work/reason_matrix.json"]]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.out, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr("cloud_manifest.json", json.dumps(manifest, indent=2))
    with ZipFile(a.out) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Corrupt archive member: {bad}")
    print(f"{a.out}: {a.out.stat().st_size / 1024**2:.2f} MiB, {len(files)} files")


if __name__ == "__main__":
    main()

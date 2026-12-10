"""Build official-format SFT examples with acquisition-group separation.

Reuses the provided baseline's scene descriptors and augmentation, but restricts
candidate sentences and oversampling statistics to training groups only.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--official', type=Path, required=True)
    ap.add_argument('--train-root', type=Path, required=True)
    ap.add_argument('--groups', type=Path, required=True)
    ap.add_argument('--val-groups', default='G01,G03,G09,G12')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--aug', type=int, default=2)
    ap.add_argument('--min-group', type=int, default=150)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(a.official.resolve() / 'reason'))
    from common import ANOMALY, MODS, approx_group, build_messages, describe, load_labelme
    from build_sft_data import jitter

    mapping = {r['frame_id']: r['group'] for r in csv.DictReader(a.groups.open())}
    heldout = set(filter(None, a.val_groups.split(',')))
    assert heldout and heldout <= set(mapping.values()), 'Invalid validation groups'
    ann = {(mod, p.stem): load_labelme(str(p))
           for mod in MODS for p in sorted((a.train_root / mod / 'label').glob('*.json'))}
    stems = sorted({stem for _, stem in ann})
    assert stems and set(stems) <= mapping.keys(), 'Missing frame/group metadata'
    val_stems = {s for s in stems if mapping[s] in heldout}
    train_stems = set(stems) - val_stems
    assert val_stems and train_stems and not val_stems & train_stems
    counts = Counter(approx_group(o['label'], o['reason'])
                     for (_, stem), (_, _, objs) in ann.items() if stem in train_stems
                     for o in objs if o['label'] in ANOMALY and o['reason'])
    a.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(a.seed)
    cands = {label: Counter() for label in ANOMALY}
    records = Counter()
    coverage = {'train': Counter(), 'val': Counter()}
    with (a.out / 'train.jsonl').open('w', encoding='utf-8') as tr, \
            (a.out / 'val.jsonl').open('w', encoding='utf-8') as va:
        for stem in stems:
            split = 'val' if stem in val_stems else 'train'
            for mod in MODS:
                if (mod, stem) not in ann:
                    continue
                W, H, objs = ann[(mod, stem)]
                other = 'IR' if mod == 'EO' else 'EO'
                pW, pH, pobjs = ann.get((other, stem), (None, None, None))
                for index, target in enumerate(objs):
                    if target['label'] not in ANOMALY or not target['reason']:
                        continue
                    group = approx_group(target['label'], target['reason'])
                    coverage[split][group] += 1
                    marked = [dict(o, _target=(i == index)) for i, o in enumerate(objs)]
                    variants = [(marked, pobjs)]
                    if split == 'train':
                        cands[target['label']][target['reason']] += 1
                        extra = max(a.aug, math.ceil(a.min_group / counts[group]) - 1)
                        variants += [(jitter(marked, W, H, rng),
                                      jitter(pobjs, pW, pH, rng) if pobjs is not None else None)
                                     for _ in range(extra)]
                    for vo, vp in variants:
                        tgt = next(o for o in vo if o['_target'])
                        prompt = describe(tgt, vo, W, H, mod, vp, pW, pH)
                        rec = {'id': f'{mod}/{stem}#{index}', 'label': target['label'],
                               'messages': build_messages(prompt, target['reason'])}
                        (va if split == 'val' else tr).write(json.dumps(rec, ensure_ascii=False) + '\n')
                        records[split] += 1
    assert all(records[k] for k in ['train', 'val']), 'Empty training or validation examples'
    (a.out / 'candidates.json').write_text(json.dumps(
        {k: v.most_common() for k, v in cands.items()}, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {'train_groups': sorted({mapping[s] for s in train_stems}),
                'val_groups': sorted(heldout), 'train_frames': sorted(train_stems),
                'val_frames': sorted(val_stems), 'records': dict(records),
                'inferred_cause_coverage': {k: dict(v) for k, v in coverage.items()},
                'unseen_validation_causes': sorted(set(coverage['val']) - set(coverage['train'])),
                'candidate_sentences_from_training_only': True,
                'groups_csv_sha256': hashlib.sha256(a.groups.read_bytes()).hexdigest(),
                'note': 'Validation uses GT scene descriptions; not an end-to-end official score.'}
    (a.out / 'split_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in manifest.items() if not k.endswith('_frames')}, indent=2))


if __name__ == '__main__':
    main()

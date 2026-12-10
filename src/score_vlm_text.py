"""BERTScore development diagnostic using held-out reasons and GT regions, never official test GT."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def aggregate(values, groups):
    buckets = defaultdict(list)
    for value, group in zip(values, groups):
        buckets[group].append(float(value))
    means = {k: sum(v) / len(v) for k, v in buckets.items()}
    raw = len(means) / sum(1 / v for v in means.values()) if means and all(v > 0 for v in means.values()) else 0.0
    return {'per_inferred_group_mean_F1': means, 'harmonic_F1': raw,
            'normalized_text_proxy': min(1.0, max(0.0, (raw - 0.30) / 0.40))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True, help='VLM model output directory')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    from bert_score import BERTScorer
    rows = [json.loads(line) for line in (a.data / 'val.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    by_id = {r['id']: r for r in rows}
    candidates = json.loads((a.data / 'candidates.json').read_text(encoding='utf-8'))
    variants = {'training_label_prior': [candidates[r['label']][0][0] for r in rows]}
    for prefix, filename, marker in [
        ('zeroshot', 'zeroshot_generations.json', 'zeroshot_metrics.json'),
        ('finetuned', 'validation_generations.json', 'validation_metrics.json')]:
        if not (a.run / marker).is_file():
            continue
        predictions = json.loads((a.run / filename).read_text(encoding='utf-8'))
        assert {r['id'] for r in predictions} == set(by_id) and len(predictions) == len(rows)
        lookup = {r['id']: r for r in predictions}
        for field in ['reason', 'snapped_reason']:
            variants[prefix + '_' + field] = [lookup[r['id']][field] for r in rows]
    scorer = BERTScorer(model_type='bert-base-chinese', num_layers=8, lang='zh',
        idf=False, rescale_with_baseline=True, use_fast_tokenizer=False, device='cpu', batch_size=8)
    report = {'proxy_only': True, 'official_score': None,
              'ground_truth_regions': True, 'reference_policy': 'One actual held-out reason per target',
              'group_policy': 'Official tutorial approximate categories, not private scoring categories',
              'note': 'No detection matching; official private reference sets are unavailable. Not an official text score.',
              'bert_score_model': 'bert-base-chinese', 'num_layers': 8, 'device': 'cpu',
              'rescale_with_baseline': True, 'negative_sentence_scores_preserved': True,
              'variants': {}}
    for name, texts in variants.items():
        scores = [0.0] * len(rows)
        indices = [i for i, text in enumerate(texts) if isinstance(text, str) and text.strip()]
        if indices:
            _, _, f1 = scorer.score([texts[i].strip() for i in indices], [rows[i]['reason'] for i in indices])
            for index, value in zip(indices, f1.tolist()):
                scores[index] = value if math.isfinite(value) else 0.0
        summary = aggregate(scores, [r['inferred_cause'] for r in rows])
        summary['empty_reasons'] = len(rows) - len(indices)
        report['variants'][name] = summary
        print(name, json.dumps(summary, ensure_ascii=False), flush=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

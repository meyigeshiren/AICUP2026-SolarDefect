"""Image-conditioned LoRA experiment. CPU probe validates image expansion and loss masking first."""
import argparse
from collections import Counter, defaultdict
import difflib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys

from PIL import Image
import torch
from build_vlm_data import messages

MODEL = 'Qwen/Qwen3-VL-4B-Instruct'
REVISION = 'ebb281ec70b05090aa6165b016eac8ec08e71b17'
PIXELS = {'shortest_edge': 112 * 112, 'longest_edge': 448 * 448}


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def completion_labels(input_ids, attention_mask, marker):
    """Only assistant completion and its EOS are supervised; all visual/user/pad tokens are masked."""
    labels = torch.full_like(input_ids, -100)
    for row, (ids, mask) in enumerate(zip(input_ids, attention_mask)):
        n = int(mask.sum())
        values = ids[:n].tolist()
        positions = [i for i in range(n - len(marker) + 1) if values[i:i + len(marker)] == marker]
        if not positions:
            raise ValueError('Assistant marker missing from processed multimodal sequence')
        start = positions[-1] + len(marker)
        if start >= n:
            raise ValueError('Empty assistant completion')
        labels[row, start:n] = input_ids[row, start:n]
    return labels


class Records(torch.utils.data.Dataset):
    def __init__(self, rows, training):
        self.training = training
        counts = Counter(r['inferred_cause'] for r in rows)
        self.rows = []
        for record in rows:
            repeats = max(1, (32 + counts[record['inferred_cause']] - 1) // counts[record['inferred_cause']]) if training else 1
            self.rows.extend([record] * repeats)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return dict(self.rows[index], _training=self.training)


class VisionCollator:
    def __init__(self, processor, directory, augment=True):
        self.processor, self.directory, self.augment = processor, directory, augment
        self.marker = processor.tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)

    def __call__(self, records):
        texts, images = [], []
        self.processor.tokenizer.padding_side = 'right'
        for record in records:
            texts.append(self.processor.apply_chat_template(
                messages(record, self.directory, answer=True), tokenize=False, add_generation_prompt=False))
            for index, name in enumerate(record['images']):
                with Image.open(self.directory / name) as source:
                    image = source.convert('RGB')
                if index == 0 and record.get('_training') and self.augment:
                    scale = random.choice([1.0, 0.5, 0.25])
                    if scale < 1:
                        size = image.size
                        image = image.resize((max(1, round(size[0] * scale)), max(1, round(size[1] * scale))), Image.Resampling.BOX)
                        image = image.resize(size, Image.Resampling.BILINEAR)
                images.append(image)
        batch = self.processor(text=texts, images=images, padding=True, return_tensors='pt')
        if batch['input_ids'].shape[1] > 2048:
            raise ValueError('Sequence exceeds configured experiment budget; refusing unsafe truncation')
        batch['labels'] = completion_labels(batch['input_ids'], batch['attention_mask'], self.marker)
        image_id = self.processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        assert not (batch['labels'] == image_id).any(), 'Visual tokens must never be completion targets'
        return batch


def proxy_metrics(results):
    if not results:
        raise ValueError('No validation generations')
    groups = defaultdict(list)
    for result in results:
        groups[result['inferred_cause']].append(result['correct_group'])
    per_group = {k: {'correct': sum(v), 'count': len(v)} for k, v in groups.items()}
    recalls = [v['correct'] / v['count'] for v in per_group.values()]
    harmonic = len(recalls) / sum(1 / r for r in recalls) if all(r > 0 for r in recalls) else 0.0
    return {'proxy_only': True, 'official_score': None, 'inputs_are_ground_truth_regions': True,
            'note': 'GT module crops and scenes; inferred cause grouping, not official text scoring.',
            'group_accuracy': sum(r['correct_group'] for r in results) / len(results),
            'raw_group_accuracy': sum(r['correct_raw_group'] for r in results) / len(results),
            'empty_generations': sum(not r['reason'] for r in results),
            'per_group': per_group, 'group_harmonic_recall': harmonic,
            'hold_submission': harmonic == 0.0}


def generate_validation(model, processor, records, directory, candidates, group_of):
    model.eval()
    results = []
    for record in records:
        prompt = processor.apply_chat_template(messages(record, directory), tokenize=False, add_generation_prompt=True)
        images = []
        for name in record['images']:
            with Image.open(directory / name) as image:
                images.append(image.convert('RGB'))
        inputs = processor(text=[prompt], images=images, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=96, do_sample=False, use_cache=True)
        reason = processor.tokenizer.decode(outputs[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        pool = [s for s, _ in candidates[record['label']]]
        snapped = max(pool, key=lambda s: difflib.SequenceMatcher(None, reason, s).ratio()) if reason else pool[0]
        results.append({'id': record['id'], 'inferred_cause': record['inferred_cause'],
            'reason': reason, 'snapped_reason': snapped,
            'correct_group': group_of(record['label'], snapped) == record['inferred_cause'],
            'correct_raw_group': bool(reason) and group_of(record['label'], reason) == record['inferred_cause']})
        if len(results) % 12 == 0:
            print('VALIDATION_GENERATED', len(results), '/', len(records), flush=True)
    return results, proxy_metrics(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--official', type=Path, required=True)
    ap.add_argument('--probe-only', action='store_true')
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--grad-accum', type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'arguments.json').write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))
    sources = args.out / 'source'
    sources.mkdir()
    for name in ['train_vlm.py', 'build_vlm_data.py']:
        shutil.copy2(Path(__file__).parent / name, sources / name)
    torch.set_num_threads(4)
    random.seed(42)
    manifest = json.loads((args.data / 'manifest.json').read_text())
    assert not set(manifest['train_groups']) & set(manifest['val_groups'])
    train, val = read_records(args.data / 'train.jsonl'), read_records(args.data / 'val.jsonl')
    assert not {r['frame'] for r in train} & {r['frame'] for r in val}
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, token=False,
                                             cache_dir=str(args.cache), size=PIXELS)
    # Qwen3 uses size.shortest_edge/longest_edge, unlike the older min_pixels/max_pixels API.
    assert dict(processor.image_processor.size) == PIXELS, processor.image_processor.size
    collate = VisionCollator(processor, args.data)
    probe_records = [train[0], next(r for r in val if r['modality'] == 'IR')]
    probe = collate(probe_records)
    decoded = [processor.tokenizer.decode(ids[ids != -100], skip_special_tokens=True).strip() for ids in probe['labels']]
    assert decoded == [r['reason'] for r in probe_records], 'Completion masking changes the training answer'
    grid = probe['image_grid_thw']
    assert len(grid) == 3 * len(probe_records)
    areas = grid.prod(dim=1) * processor.image_processor.patch_size ** 2
    assert int(areas.max()) <= PIXELS['longest_edge']
    report = {'model': MODEL, 'revision': REVISION, 'image_size': PIXELS,
              'input_shape': list(probe['input_ids'].shape), 'image_grids': grid.tolist(),
              'supervised_tokens': (probe['labels'] != -100).sum(dim=1).tolist(),
              'completion_matches_ground_truth': True, 'train_records': len(train), 'val_records': len(val),
              'probe_only': args.probe_only, 'official_score': None}
    (args.out / 'processor_probe.json').write_text(json.dumps(report, indent=2))
    print('PROCESSOR_PROBE_OK', json.dumps(report), flush=True)
    if args.probe_only:
        return
    assert torch.cuda.is_available(), 'CUDA required; refusing CPU training'
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, TrainerCallback
    status = {'pid': os.getpid(), 'state': 'loading_model', 'model': MODEL, 'revision': REVISION,
              'gpu': torch.cuda.get_device_name(0), 'official_score': None}
    def save():
        tmp = args.out / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(args.out / 'status.json')
    save()
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, token=False, cache_dir=str(args.cache),
            dtype=torch.bfloat16, attn_implementation='sdpa')
        model.to('cuda')
        sys.path.insert(0, str(args.official / 'reason'))
        from common import approx_group
        candidates = json.loads((args.data / 'candidates.json').read_text(encoding='utf-8'))
        status.update(state='generating_zeroshot_baseline')
        save()
        baseline_results, baseline_metric = generate_validation(model, processor, val, args.data, candidates, approx_group)
        (args.out / 'zeroshot_generations.json').write_text(json.dumps(baseline_results, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.out / 'zeroshot_metrics.json').write_text(json.dumps(baseline_metric, indent=2))
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
            task_type='CAUSAL_LM', revision=REVISION,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
        assert not any(p.requires_grad for name, p in model.named_parameters() if '.visual.' in name)
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.to('cuda')
        model.print_trainable_parameters()
        train_ds, val_ds = Records(train, True), Records(val, False)
        status.update(state='training', effective_training_examples=len(train_ds), validation_examples=len(val_ds))
        save()
        class StatusCallback(TrainerCallback):
            def on_log(self, arguments, state, control, logs=None, **kwargs):
                if logs and any(not math.isfinite(float(logs[k])) for k in ['loss', 'grad_norm', 'eval_loss'] if k in logs):
                    raise FloatingPointError(f'Non-finite training metric: {logs}')
                status.update(step=state.global_step, epoch=state.epoch, latest_log=logs)
                save()
        trainer = Trainer(model=model,
            args=TrainingArguments(output_dir=str(args.out / 'checkpoints'), num_train_epochs=args.epochs,
                learning_rate=1e-4, per_device_train_batch_size=args.batch,
                per_device_eval_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
                bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
                lr_scheduler_type='cosine', warmup_ratio=0.05, weight_decay=0.01,
                logging_steps=10, eval_strategy='epoch', save_strategy='epoch', save_total_limit=1,
                load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
                report_to='none', remove_unused_columns=False, dataloader_num_workers=0, seed=42),
            train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate, callbacks=[StatusCallback()])
        trainer.train()
        model.save_pretrained(args.out / 'adapter')
        processor.save_pretrained(args.out / 'adapter')
        trainer.save_state()
        status.update(state='generating_validation')
        save()
        results, metric = generate_validation(model, processor, val, args.data, candidates, approx_group)
        metric['zeroshot_harmonic_recall'] = baseline_metric['group_harmonic_recall']
        metric['improved_vs_zeroshot'] = metric['group_harmonic_recall'] > baseline_metric['group_harmonic_recall']
        metric['hold_submission'] |= not metric['improved_vs_zeroshot']
        (args.out / 'validation_generations.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.out / 'validation_metrics.json').write_text(json.dumps(metric, indent=2))
        status.update(state='complete', validation=metric, peak_cuda_memory_bytes=torch.cuda.max_memory_allocated())
        save()
    except BaseException as error:
        status.update(state='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise


if __name__ == '__main__':
    main()

"""Train one model on frozen pilot IDs; select checkpoints on validation only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from triage.experiment import load_frozen_splits, save_json, summarize_predictions
from triage.neural import BiLSTMClassifier

MODEL_DIR = ROOT / 'models/distilbert-base-uncased'
MAX_LENGTH = 384


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_data(parts, labels, tokenizer):
    datasets, diagnostics = {}, {}
    for name, rows in parts.items():
        texts = [r['text'] for r in rows]
        full = tokenizer(texts, truncation=False, verbose=False)['input_ids']
        lengths = np.array([len(x) for x in full])
        enc = tokenizer(texts, padding='max_length', truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
        datasets[name] = TensorDataset(enc['input_ids'], enc['attention_mask'],
                                      torch.tensor([labels.index(r['label']) for r in rows]))
        diagnostics[name] = dict(n=len(rows), truncated=int((lengths > MAX_LENGTH).sum()),
            truncation_rate=float(np.mean(lengths > MAX_LENGTH)), median_tokens=float(np.median(lengths)),
            p90_tokens=float(np.quantile(lengths, .9)))
    return datasets, diagnostics


def new_model(kind, labels, tokenizer):
    if kind == 'bilstm':
        return BiLSTMClassifier(len(tokenizer), len(labels))
    return AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True,
        num_labels=len(labels), id2label=dict(enumerate(labels)), label2id={s: i for i, s in enumerate(labels)})


def logits(model, ids, mask):
    output = model(input_ids=ids, attention_mask=mask)
    return output if isinstance(output, torch.Tensor) else output.logits


@torch.no_grad()
def predict(model, dataset, microbatch):
    model.eval()
    probabilities = []
    for ids, mask, _ in DataLoader(dataset, batch_size=microbatch):
        scores = logits(model, ids.cuda(), mask.cuda())
        probabilities.append(scores.float().softmax(-1).cpu().numpy())
    return np.concatenate(probabilities)


def train_epoch(model, loader, optimizer, scheduler, scaler, weights, microbatch, epoch):
    model.train()
    total_loss = 0.
    updates, skipped = 0, 0
    for step, (ids, mask, targets) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        # Normalize over the whole effective batch, including a short final batch.
        denominator = weights[targets.cuda()].sum()
        for start in range(0, len(ids), microbatch):
            section = slice(start, start + microbatch)
            with torch.autocast('cuda', dtype=torch.float16, enabled=scaler.is_enabled()):
                output = logits(model, ids[section].cuda(), mask[section].cuda())
                loss = nn.functional.cross_entropy(output, targets[section].cuda(), weight=weights,
                                                    reduction='sum') / denominator
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            scaler.scale(loss).backward()
            total_loss += loss.item()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            updates += 1
            if scheduler is not None:
                scheduler.step()
        else:
            skipped += 1
        if step % 25 == 0 or step == len(loader):
            print(f'epoch={epoch} step={step}/{len(loader)} loss={total_loss/step:.4f}', flush=True)
    return total_loss / len(loader), updates, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['bilstm', 'transformer'], required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--microbatch', type=int, default=None)
    args = parser.parse_args()
    output_dir = ROOT / 'models' / (args.model + ('_smoke' if args.smoke else ''))
    if output_dir.exists():
        raise FileExistsError('Model output already exists; use a fresh research checkout')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this experiment')
    torch.set_num_threads(4)
    seed_all()
    started = time.perf_counter()
    parts, labels, provenance = load_frozen_splits(ROOT)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    datasets, diagnostics = make_data(parts, labels, tokenizer)
    counts = Counter(r['label'] for r in parts['train'])
    weights = torch.tensor([len(parts['train']) / (len(labels) * counts[s]) for s in labels], device='cuda')
    transformer = args.model == 'transformer'
    epochs, patience, lr, microbatch = (4, 2, 2e-5, 8) if transformer else (12, 3, 1e-3, 32)
    if args.microbatch is not None:
        if not 1 <= args.microbatch <= 32:
            raise ValueError('Microbatch must be between 1 and effective batch 32')
        microbatch = args.microbatch
    config = dict(model=args.model, seed=42, max_length=MAX_LENGTH, effective_batch=32, microbatch=microbatch,
                  max_epochs=epochs, patience=patience, learning_rate=lr, weight_decay=.01,
                  class_weights=weights.cpu().tolist(), gradient_clip=1., mixed_precision=transformer,
                  checkpoint_selection='maximum validation macro-F1', labels=labels,
                  embedding_dim=None if transformer else 128, hidden_dim=None if transformer else 128,
                  dropout='pretrained defaults' if transformer else .3,
                  pretrained=json.loads((ROOT/'reports/pretrained_model.json').read_text(encoding='utf-8')))
    model = new_model(args.model, labels, tokenizer).cuda()
    config['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    smoke_parameter = model.classifier.weight if transformer else model.head[1].weight
    before_smoke = smoke_parameter.detach().clone() if args.smoke else None
    train_data = datasets['train']
    if args.smoke:
        train_data = TensorDataset(*(t[:32] for t in train_data.tensors))
        epochs = 1
    loader = DataLoader(train_data, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1 * len(loader) * epochs), len(loader)*epochs) if transformer else None
    scaler = torch.amp.GradScaler('cuda', enabled=transformer)
    output_dir = ROOT / 'models' / (args.model + ('_smoke' if args.smoke else ''))
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = output_dir / 'best.pt'
    torch.cuda.reset_peak_memory_stats()
    history, best, stale = [], -1., 0
    from sklearn.metrics import f1_score, accuracy_score
    validation_data = datasets['validation']
    if args.smoke:
        validation_data = TensorDataset(*(t[:16] for t in validation_data.tensors))
    validation_y = validation_data.tensors[2].numpy()
    for epoch in range(1, epochs + 1):
        begin = time.perf_counter()
        loss, updates, skipped = train_epoch(model, loader, optimizer, scheduler, scaler, weights, microbatch, epoch)
        val_prob = predict(model, validation_data, microbatch)
        val_f1 = float(f1_score(validation_y, val_prob.argmax(1), labels=list(range(len(labels))), average='macro', zero_division=0))
        item = dict(epoch=epoch, train_loss=loss, validation_macro_f1=val_f1,
                    optimizer_updates=updates, skipped_updates=skipped,
                    validation_accuracy=float(accuracy_score(validation_y, val_prob.argmax(1))),
                    seconds=time.perf_counter()-begin)
        history.append(item)
        print(json.dumps(item), flush=True)
        if val_f1 > best:
            best, stale = val_f1, 0
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, config=config), checkpoint)
        else:
            stale += 1
        save_json(output_dir / 'history.json', history)
        if stale >= patience:
            break
    state = torch.load(checkpoint, map_location='cuda', weights_only=True)
    model.load_state_dict(state['state_dict'])
    val_prob = predict(model, validation_data, microbatch)
    if args.smoke:
        # Reconstruct independently and verify persisted weights produce the same probabilities.
        if not np.isfinite(val_prob).all():
            raise RuntimeError('Smoke produced non-finite probabilities')
        if torch.equal(before_smoke, smoke_parameter.detach()):
            raise RuntimeError('Smoke optimizer did not update classifier weights')
        clone = new_model(args.model, labels, tokenizer).cuda()
        clone.load_state_dict(state['state_dict'])
        np.testing.assert_allclose(val_prob, predict(clone, validation_data, microbatch), atol=1e-6)
        print('SMOKE PASSED: GPU backward, finite probabilities, checkpoint reload', flush=True)
        return
    evaluation_prob = predict(model, datasets['pilot_evaluation'], microbatch)
    result = summarize_predictions(labels, [r['label'] for r in parts['pilot_evaluation']], val_prob, evaluation_prob)
    result.update(config=config, provenance=provenance, truncation=diagnostics, history=history,
        selected_epoch=state['epoch'], validation_macro_f1=best, seconds=time.perf_counter()-started,
        peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,
        environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        stage='DEVELOPMENT PILOT; NOT FINAL HOLDOUT')
    save_json(ROOT / f'reports/{args.model}_results.json', result)
    np.savez_compressed(ROOT / f'data/processed/{args.model}_probabilities.npz', labels=np.array(labels),
        validation=val_prob, pilot_evaluation=evaluation_prob,
        validation_ids=np.array([r['id'] for r in parts['validation']]),
        pilot_evaluation_ids=np.array([r['id'] for r in parts['pilot_evaluation']]))
    print(json.dumps({k: result[k] for k in ['accuracy','macro_f1','selected_epoch','seconds','peak_gpu_memory_gib']}), flush=True)


if __name__ == '__main__':
    main()

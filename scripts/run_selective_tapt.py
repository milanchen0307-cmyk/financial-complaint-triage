"""Bounded offline train/validation experiment. No evaluation-data branch."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, get_linear_schedule_with_warmup
from scripts.train_neural import MODEL_DIR, make_data, new_model, predict, seed_all, train_epoch
from triage.experiment import save_json
from triage.selective_tapt import load_inputs, selection_metrics, select_epochs


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def mlm_batch_loss(model, batch, scaler, microbatch=4):
    """Accumulate exact masked-token mean across the effective batch."""
    count=int((batch['labels'] != -100).sum())
    if not count: raise ValueError('No masked tokens in MLM batch')
    loss_value=0.
    for start in range(0,len(batch['input_ids']),microbatch):
        mini={k:v[start:start+microbatch].cuda() for k,v in batch.items()}
        targets=mini.pop('labels')
        if not (targets != -100).any(): continue
        with torch.autocast('cuda',dtype=torch.float16):
            scores=model(**mini).logits
            loss=torch.nn.functional.cross_entropy(scores.reshape(-1,scores.shape[-1]),targets.reshape(-1),ignore_index=-100,reduction='sum')/count
        if not torch.isfinite(loss): raise RuntimeError('Non-finite MLM loss')
        scaler.scale(loss).backward()
        loss_value+=float(loss.detach())
    return loss_value, count


def adapt_encoder(dataset, tokenizer, output, smoke):
    seed_all()
    model=AutoModelForMaskedLM.from_pretrained(MODEL_DIR,local_files_only=True).cuda()
    # No labels and no validation examples reach the MLM collator.
    records=[dict(input_ids=ids,attention_mask=mask) for ids,mask,_ in dataset]
    collator=DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm_probability=.15)
    loader=DataLoader(records,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42),collate_fn=collator)
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*len(loader)),len(loader))
    scaler=torch.amp.GradScaler('cuda')
    model.train(); begin=time.perf_counter(); rows=[]
    before=model.distilbert.embeddings.word_embeddings.weight.detach().cpu().clone() if smoke else None
    for step,batch in enumerate(loader,1):
        optimizer.zero_grad(set_to_none=True)
        loss,count=mlm_batch_loss(model,batch,scaler)
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        old=scaler.get_scale(); scaler.step(optimizer); scaler.update()
        skipped=scaler.get_scale()<old
        if not skipped: scheduler.step()
        rows.append(dict(step=step,loss=loss,masked_tokens=count,skipped=bool(skipped)))
        if step%25==0 or step==len(loader):
            print(json.dumps(dict(stage='tapt',step=step,total=len(loader),loss=loss,seconds=time.perf_counter()-begin)),flush=True)
        save_json(output/'mlm_history.json',rows)
    if smoke and torch.equal(before,model.distilbert.embeddings.word_embeddings.weight.detach().cpu()):
        raise RuntimeError('TAPT encoder did not update')
    path=output/'adapted_encoder.pt'
    torch.save({k:v.detach().cpu() for k,v in model.distilbert.state_dict().items()},path)
    save_json(output/'mlm_summary.json',dict(epochs=1,training_examples=len(records),optimizer_updates=sum(not r['skipped'] for r in rows),
        skipped_updates=sum(r['skipped'] for r in rows),seconds=time.perf_counter()-begin,
        masked_token_loss=sum(r['loss']*r['masked_tokens'] for r in rows)/sum(r['masked_tokens'] for r in rows),
        encoder_sha256=sha(path),input_partition='train',smoke=smoke))
    del model,optimizer,scheduler,scaler
    gc.collect(); torch.cuda.empty_cache()
    return path


def classify(arm, datasets, labels, weights, tokenizer, output, prediction_dir, config, encoder_path=None):
    seed_all()
    model=new_model('transformer',labels,tokenizer).cuda()
    # Instantiate the same head with the same seed BEFORE replacing encoder weights.
    if encoder_path is not None:
        model.distilbert.load_state_dict(torch.load(encoder_path,map_location='cpu',weights_only=True))
    head_digest=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for n,p in model.named_parameters() if not n.startswith('distilbert.'))).hexdigest()
    epochs=1 if config['smoke'] else 8
    loader=DataLoader(datasets['train'],batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*len(loader)*epochs),len(loader)*epochs)
    scaler=torch.amp.GradScaler('cuda')
    y=datasets['validation'].tensors[2].numpy()
    history=[]; begin=time.perf_counter()
    for epoch in range(1,epochs+1):
        epoch_start=time.perf_counter()
        print(f'ARM {arm} EPOCH {epoch}/{epochs}',flush=True)
        loss,updates,skipped=train_epoch(model,loader,optimizer,scheduler,scaler,weights,8,epoch)
        prob=predict(model,datasets['validation'],8)
        row=dict(epoch=epoch,train_loss=loss,optimizer_updates=updates,skipped_updates=skipped,
                 seconds=time.perf_counter()-epoch_start,**selection_metrics(prob,y))
        history.append(row)
        checkpoint=output/f'epoch_{epoch}.pt'
        torch.save(dict(state_dict=model.state_dict(),epoch=epoch,config=config),checkpoint)
        np.savez_compressed(prediction_dir/f'{arm}_epoch_{epoch}.npz',probabilities=prob,targets=y)
        save_json(output/'history.json',history)
        print(json.dumps(dict(arm=arm,**row)),flush=True)
    chosen=select_epochs(history)
    selected={}
    for selector,epoch in chosen.items():
        path=output/f'epoch_{epoch}.pt'
        state=torch.load(path,map_location='cuda',weights_only=True)
        model.load_state_dict(state['state_dict'])
        saved=np.load(prediction_dir/f'{arm}_epoch_{epoch}.npz')['probabilities']
        np.testing.assert_allclose(predict(model,datasets['validation'],8),saved,atol=1e-6)
        selected[selector]=dict(history[epoch-1],checkpoint_sha256=sha(path))
        del state
    result=dict(arm=arm,smoke=config['smoke'],head_initialization_sha256=head_digest,selected=selected,
                history=history,seconds=time.perf_counter()-begin)
    save_json(output/'result.json',result)
    del model,optimizer,scheduler,scaler
    gc.collect(); torch.cuda.empty_cache()
    return result


def main():
    from triage.reproduction_data import require_workspace
    require_workspace(ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    parts,labels,provenance=load_inputs(ROOT,smoke=args.smoke)
    name='smoke' if args.smoke else 'full'
    output=ROOT/'models/selective_tapt'/name
    predictions=ROOT/'data/processed/selective_tapt'/name
    report=ROOT/'reports/selective_tapt'/name
    for p in (output,predictions,report):
        if p.exists(): raise FileExistsError(f'Refusing overwrite: {p}')
    for p in (output,predictions,report): p.mkdir(parents=True)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True)
    # Restrict before tokenization for smoke; full input admission still runs first.
    used={k:rows[:32] if args.smoke else rows for k,rows in parts.items()}
    datasets,diagnostics=make_data(used,labels,tokenizer)
    counts=Counter(r['label'] for r in parts['train'])
    weights=torch.tensor([len(parts['train'])/(len(labels)*counts[s]) for s in labels],device='cuda')
    config=dict(smoke=args.smoke,seed=42,classification_epochs=1 if args.smoke else 8,mlm_epochs=1,
        max_length=384,effective_batch=32,classification_microbatch=8,mlm_microbatch=4,
        classification_lr=2e-5,mlm_lr=5e-5,weight_decay=.01,warmup_fraction=.1,
        mlm_probability=.15,f1_guardrail=.01,coverage_grid=[.5,.7,.9],class_weights=weights.cpu().tolist(),
        labels=labels,provenance=provenance,diagnostics=diagnostics,
        protocol_sha256=sha(ROOT/'docs/SELECTIVE_TAPT_PROTOCOL.md'),
        pretrained_sha256=sha(MODEL_DIR/'model.safetensors'),
        torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        stage='REUSED VALIDATION ONLY; NO INDEPENDENT TEST; NO PROMOTION')
    save_json(report/'manifest.json',config)
    np.savez_compressed(predictions/'validation_ids.npz',ids=np.array([r['id'] for r in used['validation']]))
    baseline_dir=output/'baseline'; baseline_dir.mkdir()
    baseline=classify('baseline',datasets,labels,weights,tokenizer,baseline_dir,predictions,config)
    save_json(report/'baseline.json',baseline)
    print('BASELINE COMPLETE '+json.dumps(baseline['selected']),flush=True)
    tapt_dir=output/'tapt'; tapt_dir.mkdir()
    encoder_path=adapt_encoder(datasets['train'],tokenizer,tapt_dir,args.smoke)
    save_json(report/'mlm_summary.json',json.loads((tapt_dir/'mlm_summary.json').read_text()))
    tapt=classify('tapt',datasets,labels,weights,tokenizer,tapt_dir,predictions,config,encoder_path)
    if baseline['head_initialization_sha256'] != tapt['head_initialization_sha256']:
        raise RuntimeError('Classifier initialization differs across arms')
    save_json(report/'tapt.json',tapt)
    result=dict(stage=config['stage'],smoke=args.smoke,baseline=baseline['selected'],tapt=tapt['selected'])
    save_json(report/'comparison.json',result)
    print('EXPERIMENT COMPLETE '+json.dumps(result),flush=True)


if __name__=='__main__': main()

"""Fixed 8-epoch LR experiment. This runner has no evaluation prediction branch."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import accuracy_score,classification_report,f1_score
from transformers import AutoTokenizer,get_linear_schedule_with_warmup
from scripts.train_neural import MODEL_DIR,make_data,new_model,predict,seed_all,train_epoch
from triage.experiment import save_json
from triage.tuning import load_tuning_splits,reserve_run_directory

LEARNING_RATES=[2e-5,1e-5,3e-5]


def validation_metrics(prob,y,weights,k):
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(1),1,atol=1e-5):
        raise ValueError('Invalid validation probabilities')
    pred=prob.argmax(1)
    loss=-np.log(np.clip(prob[np.arange(len(y)),y],1e-12,1))
    sample_weights=weights[y]
    return dict(validation_macro_f1=float(f1_score(y,pred,labels=np.arange(k),average='macro',zero_division=0)),
                validation_accuracy=float(accuracy_score(y,pred)),validation_nll=float(loss.mean()),
                validation_weighted_nll=float(np.dot(sample_weights,loss)/sample_weights.sum()))


def run_one(lr,parts,labels,provenance,tokenizer,datasets,diagnostics,smoke=False):
    seed_all()
    run_id=('smoke_' if smoke else '')+f'lr{lr:.0e}'.replace('-0','-')
    result_path=ROOT/f'reports/validation_sweep/{run_id}.json'
    probability_path=ROOT/f'data/processed/validation_sweep/{run_id}.npz'
    if result_path.exists() or probability_path.exists(): raise FileExistsError(run_id)
    output_dir=reserve_run_directory(ROOT,run_id)
    checkpoint=output_dir/'best.pt'
    started=time.perf_counter()
    model=new_model('transformer',labels,tokenizer).cuda()
    before=model.classifier.weight.detach().clone() if smoke else None
    train_data=datasets['train']
    val_data=datasets['validation']
    epochs=1 if smoke else 8
    if smoke:
        train_data=TensorDataset(*(t[:32] for t in train_data.tensors))
        val_data=TensorDataset(*(t[:16] for t in val_data.tensors))
    counts=Counter(r['label'] for r in parts['train'])
    weights=torch.tensor([len(parts['train'])/(len(labels)*counts[s]) for s in labels],device='cuda')
    weights_cpu=weights.cpu().numpy()
    y=val_data.tensors[2].numpy()
    loader=DataLoader(train_data,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*len(loader)*epochs),len(loader)*epochs)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    config=dict(run_id=run_id,learning_rate=lr,max_epochs=epochs,patience=2,seed=42,max_length=384,
                effective_batch=32,microbatch=8,weight_decay=.01,warmup_fraction=.1,
                planned_updates=len(loader)*epochs,gradient_clip=1.,mixed_precision='fp16',
                class_weights=weights_cpu.tolist(),labels=labels,
                pretrained=json.loads((ROOT/'reports/pretrained_model.json').read_text()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                checkpoint_selection='highest validation macro-F1; earliest epoch on exact tie',
                stage='VALIDATION-ONLY TUNING; NO EVALUATION INFERENCE')
    save_json(output_dir/'config.json',config)
    history=[]
    best=-1.
    stale=0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,epochs+1):
        begin=time.perf_counter()
        print(f'RUN {run_id} epoch={epoch} starting',flush=True)
        loss,updates,skipped=train_epoch(model,loader,optimizer,scheduler,scaler,weights,8,epoch)
        prob=predict(model,val_data,8)
        metrics=validation_metrics(prob,y,weights_cpu,len(labels))
        row=dict(epoch=epoch,train_loss=loss,optimizer_updates=updates,skipped_updates=skipped,
                 seconds=time.perf_counter()-begin,**metrics)
        history.append(row)
        print(json.dumps(dict(run_id=run_id,**row)),flush=True)
        if metrics['validation_macro_f1']>best:
            best=metrics['validation_macro_f1']
            stale=0
            torch.save(dict(state_dict=model.state_dict(),epoch=epoch,config=config),checkpoint)
        else: stale+=1
        save_json(output_dir/'history.json',history)
        if stale>=2: break
    state=torch.load(checkpoint,map_location='cuda',weights_only=True)
    model.load_state_dict(state['state_dict'])
    prob=predict(model,val_data,8)
    metrics=validation_metrics(prob,y,weights_cpu,len(labels))
    np.testing.assert_allclose(metrics['validation_macro_f1'],best,atol=1e-12)
    if smoke:
        if torch.equal(before,model.classifier.weight): raise RuntimeError('No smoke optimizer update')
        clone=new_model('transformer',labels,tokenizer).cuda()
        clone.load_state_dict(state['state_dict'])
        np.testing.assert_allclose(prob,predict(clone,val_data,8),atol=1e-6)
        del clone
    result=dict(run_id=run_id,config=config,provenance=provenance,history=history,**metrics,
                selected_epoch=state['epoch'],epochs_completed=len(history),
                stopping_reason='patience_2' if stale>=2 else 'epoch_budget',
                seconds=time.perf_counter()-started,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                classification_report=classification_report(y,prob.argmax(1),labels=np.arange(len(labels)),target_names=labels,output_dict=True,zero_division=0),
                truncation=diagnostics,input_partitions=['train','validation'],prediction_partition='validation',
                environment=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))
    save_json(result_path,result)
    probability_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(probability_path,labels=labels,validation=prob,
                        validation_ids=np.array([r['id'] for r in parts['validation'][:len(y)]]))
    print('COMPLETED',json.dumps({key:result[key] for key in ['run_id','validation_macro_f1','selected_epoch','epochs_completed','seconds']}),flush=True)
    del state,model,optimizer,scheduler,scaler,weights
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if not args.smoke:
        annotations=json.loads((ROOT/'reports/validation_error_audit_annotations.json').read_text(encoding='utf-8'))
        if len(annotations['annotations'])!=68 or not annotations['review_complete']:
            raise ValueError('Complete the 60-error + 8-control audit before training')
    torch.set_num_threads(4)
    parts,labels,provenance=load_tuning_splits(ROOT)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True)
    datasets,diagnostics=make_data(parts,labels,tokenizer)
    for lr in ([2e-5] if args.smoke else LEARNING_RATES):
        run_one(lr,parts,labels,provenance,tokenizer,datasets,diagnostics,args.smoke)


if __name__=='__main__': main()

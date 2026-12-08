import json
import numpy as np
import pytest

from triage.selective_tapt import selection_metrics, select_epochs, load_inputs


def row(epoch, f1, risk):
    return dict(epoch=epoch, validation_macro_f1=f1, selective_score=risk)


def test_guardrail_precedes_risk_and_ties_are_deterministic():
    rows = [row(1,.64,.1), row(2,.66,.3), row(3,.655,.2), row(4,.655,.2)]
    assert select_epochs(rows) == {'macro_f1':2, 'selective':3}
    assert select_epochs(rows[::-1]) == select_epochs(rows)


def test_guardrail_includes_boundary_and_identical_choices():
    assert select_epochs([row(1,.65,.1),row(2,.66,.2)])['selective'] == 1
    assert select_epochs([row(1,.66,.1),row(2,.66,.1)]) == {'macro_f1':1,'selective':1}


def test_equal_confidence_ties_are_order_invariant():
    p=np.array([[.8,.2]]*4); y=np.array([0,0,1,1])
    m=selection_metrics(p,y)
    assert m['selective_score'] == pytest.approx(.5)
    other=selection_metrics(p[::-1],y[::-1])
    assert m['equal_coverage_risk'] == other['equal_coverage_risk']
    assert m['validation_nll'] == pytest.approx(other['validation_nll'])


@pytest.mark.parametrize('p', [[[np.nan,.5]], [[.7,.7]], [[-.2,1.2]], []])
def test_invalid_probabilities_rejected(p):
    with pytest.raises(ValueError): selection_metrics(p,np.array([0]))


def test_nonfinite_scores_and_duplicate_epochs_rejected():
    for rows in [[],[row(1,.6,np.nan)],[row(1,.6,.2),row(1,.7,.1)]]:
        with pytest.raises(ValueError): select_epochs(rows)


def payload():
    return {'train':[dict(id='a',date='2024-08-01',label='x',text='training only')],
            'validation':[dict(id='b',date='2024-12-01',label='x',text='validation only')],
            'labels':['x'],'provenance':{}}


def write_payload(tmp_path, data):
    path=tmp_path/'data/processed/tuning_train_validation.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data),encoding='utf8')


def test_train_only_mlm_and_full_counts(tmp_path):
    write_payload(tmp_path,payload())
    parts, labels, provenance=load_inputs(tmp_path,smoke=True)
    assert [r['text'] for r in parts['train']] == ['training only']
    with pytest.raises(ValueError): load_inputs(tmp_path)


def test_final_test_disguised_as_validation_is_rejected(tmp_path):
    d=payload(); d['validation'][0]['date']='2025-02-01'; write_payload(tmp_path,d)
    with pytest.raises(ValueError): load_inputs(tmp_path,smoke=True)


def test_extra_partition_and_cross_split_duplicate_rejected(tmp_path):
    d=payload(); d['test']=[]; write_payload(tmp_path,d)
    with pytest.raises(ValueError): load_inputs(tmp_path,smoke=True)
    d=payload(); d['validation'][0]['id']='a'; write_payload(tmp_path,d)
    with pytest.raises(ValueError): load_inputs(tmp_path,smoke=True)


def test_mlm_mask_excludes_special_and_padding_tokens(tmp_path):
    import torch
    from transformers import DistilBertTokenizerFast, DataCollatorForLanguageModeling
    vocab=tmp_path/'vocab.txt'
    vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncredit\ncard\npayment\n',encoding='utf8')
    tok=DistilBertTokenizerFast(vocab_file=str(vocab))
    encoded=tok(['credit card payment']*4,padding='max_length',max_length=32,return_tensors='pt')
    collator=DataCollatorForLanguageModeling(tok,mlm_probability=1.)
    batch=collator([{k:v[i] for k,v in encoded.items()} for i in range(4)])
    original=encoded['input_ids']
    for token in tok.all_special_ids:
        assert torch.all(batch['labels'][original==token] == -100)
    assert (batch['labels'] != -100).any()


def test_loader_opens_only_allowlisted_input(tmp_path,monkeypatch):
    from pathlib import Path
    write_payload(tmp_path,payload())
    real=Path.open; opened=[]
    def checked(path,*args,**kwargs):
        assert path == tmp_path/'data/processed/tuning_train_validation.json'
        opened.append(path)
        return real(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',checked)
    load_inputs(tmp_path,smoke=True)
    assert opened


def test_mlm_accumulation_matches_full_masked_token_mean(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from scripts.run_selective_tapt import mlm_batch_loss
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    monkeypatch.setattr(torch,'autocast',lambda *a,**k:nullcontext())
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=torch.nn.Embedding(7,7)
        def forward(self,input_ids,attention_mask):
            return SimpleNamespace(logits=self.embedding(input_ids))
    torch.manual_seed(42)
    model=Model(); reference=Model(); reference.load_state_dict(model.state_dict())
    batch=dict(input_ids=torch.tensor([[1,2,3],[2,3,4],[3,4,5],[4,5,6],[5,6,1]]),
               attention_mask=torch.ones(5,3,dtype=torch.long),
               labels=torch.tensor([[1,-100,-100],[2,3,4],[-100,-100,-100],[-100,-100,-100],[5,-100,1]]))
    scaler=SimpleNamespace(scale=lambda loss:loss)
    value,count=mlm_batch_loss(model,batch,scaler,microbatch=2)
    expected=torch.nn.functional.cross_entropy(reference(**{k:v for k,v in batch.items() if k!='labels'}).logits.reshape(-1,7),batch['labels'].reshape(-1),ignore_index=-100)
    expected.backward()
    assert count==6
    assert value==pytest.approx(expected.item(),abs=1e-6)
    torch.testing.assert_close(model.embedding.weight.grad,reference.embedding.weight.grad)

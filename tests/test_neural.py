import pytest
import torch

from triage.neural import BiLSTMClassifier


def test_padding_invariance_and_gradients():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model=BiLSTMClassifier(vocab_size=20,num_classes=3,embedding_dim=8,hidden_dim=6,dropout=0)
    ids=torch.tensor([[2,3,4],[5,6,0]])
    mask=(ids!=0).long()
    model.eval()
    scores=model(ids,mask)
    extended=torch.nn.functional.pad(ids,(0,4))
    assert scores.shape==(2,3)
    torch.testing.assert_close(scores,model(extended,(extended!=0).long()),atol=1e-6,rtol=1e-5)
    torch.nn.functional.cross_entropy(scores,torch.tensor([0,2])).backward()
    assert model.embedding.weight.grad[2].abs().sum()>0
    assert model.embedding.weight.grad[0].abs().sum()==0


def test_empty_sequence_rejected():
    model=BiLSTMClassifier(20,3,8,6)
    with pytest.raises(ValueError): model(torch.zeros(1,3,dtype=torch.long),torch.zeros(1,3,dtype=torch.long))

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from prefopt.data import normalize, validate_pair
from prefopt.reference import check_rows
from prefopt.scoring import FrozenHeadLogprob, collate, scores


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids).cumsum(dim=1))


def test_shift_and_padding():
    torch.manual_seed(4)
    backbone = TinyBackbone()
    head = nn.Linear(8,16,bias=False)
    net = SimpleNamespace(model=backbone,lm_head=head)
    row = {"prefix":[1,2,3],"chosen":[4,5,9],"rejected":[6,9]}
    batch = collate([row],0,"cpu")
    result,lengths = scores(net,batch)
    assert lengths.tolist() == [3,2]
    for i, branch in enumerate(("chosen","rejected")):
        seq = torch.tensor([row["prefix"]+row[branch]])
        logits = head(backbone(seq).last_hidden_state).log_softmax(-1)
        expected = sum(logits[0,j-1,seq[0,j]] for j in range(3,seq.shape[1]))
        torch.testing.assert_close(result[i],expected)
    padded,_ = scores(net,collate([row],0,"cpu",extra_pad=5))
    torch.testing.assert_close(padded,result)


def test_reference_id_and_length():
    row = {"prompt_id":"a","chosen":[2,9],"rejected":[8,3,9]}
    corpus = SimpleNamespace(rows={"a":row})
    ref = {"prompt_id":"a","chosen":-1.0,"rejected":-2.0,"lc":2,"lr":3}
    assert check_rows(corpus,["a"],[ref])["a"] == ref
    with pytest.raises(ValueError):
        check_rows(corpus,["a"],[{**ref,"lc":3}])
    with pytest.raises(ValueError):
        check_rows(corpus,["a"],[ref,ref])


def test_filter_and_normalization():
    assert normalize(" Ａ  B\n") == "a b"
    user={"role":"user","content":"hello"}
    row={"prompt_id":"id","prompt":"hello","chosen":[user,{"role":"assistant","content":"A"}],
         "rejected":[user,{"role":"assistant","content":"B"}],"score_chosen":4.0,"score_rejected":1.0}
    assert validate_pair(row) is None
    assert validate_pair({**row,"score_chosen":1.0}) == "nonpositive_score_gap"
    assert validate_pair({**row,"rejected":row["chosen"]}) == "identical_answer"


def test_frozen_head_gradient():
    torch.manual_seed(8)
    h=torch.randn(519,7,requires_grad=True)
    w=torch.randn(17,7)
    targets=torch.randint(17,(519,))
    direction=torch.randn(519)
    lp=FrozenHeadLogprob.apply(h,w,targets)
    dense=(h@w.T).log_softmax(-1).gather(1,targets[:,None]).squeeze(1)
    torch.testing.assert_close(lp,dense)
    torch.testing.assert_close(torch.autograd.grad(lp,h,direction)[0],torch.autograd.grad(dense,h,direction)[0])

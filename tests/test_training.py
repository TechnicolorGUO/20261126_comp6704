import torch

from prefopt.objectives import objective
from prefopt.optim import learning_rate


def test_gradient_accumulation_and_resume(tmp_path):
    torch.manual_seed(5)
    x=torch.randn(32,3)
    def train(micro,interrupt):
        w=torch.nn.Parameter(torch.zeros(3))
        opt=torch.optim.SGD([w],lr=0.05,momentum=0.9)
        for update in range(2):
            opt.zero_grad()
            learning_rate(opt,0.05,update+1)
            for block in x[update*16:(update+1)*16].split(micro):
                c=block@w
                z=torch.zeros_like(c)
                loss,_,_=objective("dpo",c,z,1,1,z,z,0.1)
                (loss.sum()/16).backward()
            opt.step()
            if interrupt and update==0:
                torch.save((w.detach(),opt.state_dict(),16),tmp_path/"state.pt")
                param,state,cursor=torch.load(tmp_path/"state.pt",weights_only=True)
                assert cursor==16
                w=torch.nn.Parameter(param)
                opt=torch.optim.SGD([w],lr=0.05,momentum=0.9)
                opt.load_state_dict(state)
        return w.detach()
    direct=train(16,False)
    assert direct.norm()>0
    torch.testing.assert_close(train(4,True),direct)

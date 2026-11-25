import math

import pytest
import torch

from prefopt.objectives import credit, objective
from prefopt.optim import learning_rate, optimizer_for
from prefopt.storage import Experiment


@pytest.mark.parametrize("name,beta,expected",[("dpo",0.1,math.log(2)),("hinge",0.1,1.0),("ipo",1.0,0.25)])
def test_reference_equal(name,beta,expected):
    c,r=torch.tensor([-3.]),torch.tensor([-6.])
    loss,h,_=objective(name,c,r,2,4,c,r,beta)
    assert loss.item()==pytest.approx(expected)
    assert h.item()==0


def test_sft_simpo_and_reverse():
    c,r=torch.tensor([-2.]),torch.tensor([-8.])
    sft,_,_=objective("sft",c,r,2,4,None,None,0)
    sim,h,_=objective("simpo",c,r,2,4,None,None,2,1)
    assert sft.item()==1 and h.item()==1 and sim.item()==pytest.approx(math.log1p(math.exp(-1)))
    for method in ("simpo","ipo","dpo","hinge"):
        rc,rr=torch.tensor([-3.]),torch.tensor([-4.])
        first=objective(method,c,r,2,4,rc,rr,1,1)[1]
        second=objective(method,r,c,4,2,rr,rc,1,1)[1]
        torch.testing.assert_close(first,-second)


@pytest.mark.parametrize("method,points,expected",[("hinge",[9.,10.,11.],[-0.1,0.,0.]),("ipo",[0.,0.5,1.],[-1.,0.,1.])])
def test_derivatives(method,points,expected):
    c=torch.tensor(points,requires_grad=True)
    z=torch.zeros_like(c)
    loss,_,analytic=objective(method,c,z,1,1,z,z,0.1 if method=="hinge" else 1.)
    grad,=torch.autograd.grad(loss.sum(),c)
    torch.testing.assert_close(grad,torch.tensor(expected))
    torch.testing.assert_close(analytic,grad)


@pytest.mark.parametrize("opt,expected",[("sgd",0.81),("nesterov",0.729)])
def test_two_sgd_steps(opt,expected):
    p=torch.nn.Parameter(torch.tensor([1.0]))
    optimizer=optimizer_for(Experiment.load().spec,opt,[p],0.1)
    for g in (1.0,0.0):
        p.grad=torch.tensor([g])
        optimizer.step()
    assert p.item()==pytest.approx(expected)
    assert optimizer.state[p]["momentum_buffer"].item()==pytest.approx(0.9)
    assert [learning_rate(optimizer,0.08,i) for i in (1,8,9)]==[0.01,0.08,0.08]


def test_ties():
    assert credit(torch.tensor([-2e-6,-1e-6,0.,1e-6,2e-6])).tolist()==[0,0.5,0.5,0.5,1]

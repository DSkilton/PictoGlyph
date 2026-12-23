from __future__ import annotations

import torch
from torch import nn


class GridRestorer(nn.Module):
    def __init__(self, channels=16, width=48, stochastic=True):
        super().__init__()
        self.channels=channels
        self.stochastic=stochastic
        self.rule=nn.Sequential(nn.Conv2d(channels+2,width,3,padding=1),nn.ReLU(),
                                nn.Conv2d(width,channels,1))
        nn.init.zeros_(self.rule[-1].weight)
        nn.init.zeros_(self.rule[-1].bias)

    def forward(self, observed, missing, steps=8, generator=None):
        state=torch.cat((observed,observed.new_zeros(len(observed),self.channels-1,*observed.shape[-2:])),dim=1)
        for _ in range(steps):
            delta=self.rule(torch.cat((state,observed,missing),dim=1))
            if self.stochastic:
                update=torch.rand((len(state),1,*state.shape[-2:]),device=state.device,generator=generator)<.5
                delta=delta*update
            state=state+delta
            state=torch.cat((state[:,:1]*missing+observed,state[:,1:]),dim=1)
        return state[:,:1]


class ConvRestorer(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.ReLU(),
                               nn.Conv2d(width,width,3,padding=2,dilation=2),nn.ReLU(),
                               nn.Conv2d(width,width,3,padding=4,dilation=4),nn.ReLU(),
                               nn.Conv2d(width,1,3,padding=1))

    def forward(self, observed, missing, steps=1, generator=None):
        return self.net(torch.cat((observed,missing),dim=1))


def composite(logits, observed, missing):
    return logits.sigmoid()*missing+observed

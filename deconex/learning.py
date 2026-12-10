"""C2: verification-supervised ranking on recorded training rollouts."""
import torch
from torch import nn
from torch.nn import functional as F

class Ranker(nn.Module):
    """Three heads: preference, horizon success logit, positive cost."""
    def __init__(self, features, hidden=64):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(features,hidden),nn.ReLU(),
                                   nn.Linear(hidden,hidden),nn.ReLU())
        self.head=nn.Linear(hidden,3)

    def forward(self,x):
        u,v,c=self.head(self.encoder(x)).unbind(-1)
        return u,v,F.softplus(c)+1e-6

def preference_pairs(state_ids, y, j, c):
    """Success, then lower successful intervention cost, then lower rollout cost."""
    groups={}
    for i,s in enumerate(state_ids):
        groups.setdefault(s,[]).append(i)
    def key(i):
        return (-int(y[i]),float(j[i]) if y[i] else float("inf"),float(c[i]))
    pairs=[]
    for ids in groups.values():
        for offset,a in enumerate(ids):
            for b in ids[offset+1:]:
                ka,kb=key(a),key(b)
                if ka<kb: pairs.append((a,b))
                elif kb<ka: pairs.append((b,a))
    return pairs

def objective(outputs,y,c,pairs,lambda_v=1.,lambda_c=1.):
    u,v,cp=outputs
    if pairs is None or len(pairs)==0:
        rank=u.sum()*0.
    else:
        p=torch.as_tensor(pairs,dtype=torch.long,device=u.device)
        rank=F.softplus(u[p[:,1]]-u[p[:,0]]).mean()
    return (rank+lambda_v*F.binary_cross_entropy_with_logits(v,y.float())
            +lambda_c*F.huber_loss(cp.log(),torch.log1p(c.float())))

@torch.no_grad()
def priorities(model,x,normalized_cost,eta=1.,gamma=1.):
    u,v,c=model(x)
    return u.sigmoid()+eta*v.sigmoid()/(1+c)-gamma*normalized_cost

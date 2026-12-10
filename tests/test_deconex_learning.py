import unittest
import torch
from deconex.learning import Ranker, preference_pairs, objective, priorities

class LearningTests(unittest.TestCase):
    def test_preferences(self):
        self.assertEqual(preference_pairs(["s","s","other"],[0,1,1],[0,2,1],[1,3,1]),[(1,0)])
    def test_train_step(self):
        torch.manual_seed(42)
        model=Ranker(4,8)
        x=torch.randn(3,4)
        y=torch.tensor([1.,0.,1.])
        c=torch.tensor([3.,5.,2.])
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        opt.zero_grad()
        loss=objective(model(x),y,c,[(0,1),(2,1)])
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(priorities(model,x,torch.zeros(3))).all().item())

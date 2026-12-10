import unittest
import numpy as np
from deconex.contract import Field,Closure,incident_means
from deconex.assurance import verify_graph_record
from deconex.inference import Candidate,Budget,audit_frontier

class AssuranceTests(unittest.TestCase):
    def test_independent_graph(self):
        schema=Closure({"x":Field("unit",True)})
        x=np.array([[1.],[2.]])
        src=np.array([0,0]);dst=np.array([1,1])
        old,_=incident_means(x,src,dst,2)
        changed=x.copy();changed[0]=0
        new,_=incident_means(changed,src,dst,2)
        args=dict(schema=schema,original_raw={"x":1},proposed_raw={"x":0},
                  preprocess=lambda raw:[raw["x"]],original_edges=x,proposed_edge=[0],
                  src=src,dst=dst,n=2,k=0,score=lambda e,h:-1,margin=.1)
        self.assertTrue(verify_graph_record(proposed_hosts=new,**args)[0])
        self.assertEqual(verify_graph_record(proposed_hosts=old,**args)[2],"graph_policy")
    def test_disagree(self):
        a=Candidate("q",1,1,b"fixture")
        r=audit_frontier([a],lambda c:-2,lambda c:(True,-1,"pass"),Budget(2),.1)
        self.assertEqual(r.status,"Abstain")
        self.assertEqual(r.ledger[0][1],"score_discrepancy")
    def test_immutable_payload(self):
        with self.assertRaises(TypeError):
            Candidate("q",1,1,{"mutable":True})

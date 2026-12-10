import unittest
import numpy as np
from deconex.contract import Field,Rate,Closure,incident_means,affine_update,discrepancy_bound
from deconex.inference import Candidate,Budget,audit_frontier

class CoreTests(unittest.TestCase):
    def test_closure(self):
        schema=Closure({"total":Field("units",True,True,0),
                        "time":Field("s",True,False,.01),
                        "rate":Field("units/s",True,False,0)},
                       [Rate("rate","total","time","synthetic fixture")])
        original={"total":4,"time":2,"rate":2}
        self.assertEqual(schema.complete(original,{}),original)
        self.assertEqual(schema.complete(original,{"total":8})["rate"],4)
        with self.assertRaises(ValueError):
            schema.complete(original,{"rate":9})
        with self.assertRaises(ValueError):
            schema.complete(original,{"time":0})

    def test_graph(self):
        x=np.array([[1.,2.],[3.,4.],[5.,6.]])
        src=np.array([0,0,1]); dst=np.array([0,1,1])
        h,d=incident_means(x,src,dst,3)
        for k in range(len(x)):
            delta=np.array([.7,-.3]); xp=x.copy();xp[k]+=delta
            actual,_=incident_means(xp,src,dst,3)
            np.testing.assert_allclose(affine_update(h,delta,src,dst,k,d),actual)
        self.assertAlmostEqual(discrepancy_bound(1,2,3,4,5),38)

    def test_budget_and_incumbent(self):
        items=[Candidate("a",3,3,None),Candidate("b",1,2,None),
               Candidate("c",2,1,None)]
        def oracle(c): return -1
        def verifier(c): return (c.key!="b",-1,"reject")
        r=audit_frontier(items,oracle,verifier,Budget(5),.1)
        self.assertEqual(r.calls,4)
        self.assertEqual(r.incumbent.key,"a")
        r=audit_frontier(items,oracle,verifier,Budget(6),.1)
        self.assertEqual(r.incumbent.key,"c")
        self.assertEqual(r.calls,6)
        self.assertEqual(audit_frontier(items,oracle,verifier,Budget(1),.1).status,"Abstain")

if __name__=="__main__":
    unittest.main()

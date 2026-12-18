"""Run with python -m unittest -v test_unified."""
import unittest
import numpy as np
import pandas as pd
from decisions import Strategy, compare, evaluate_agent, minimum, train_agent
from history import Rules, example, ledger, fast_loss, attribute, open_orders
from engine import Config, simulate


class Tests(unittest.TestCase):
    def setUp(self):
        self.raw=example()
        self.f=ledger(self.raw)
        self.r=Rules()

    def test_partial_demand_and_minimum_input(self):
        raw=pd.DataFrame(dict(sales=[1,2,0],order_qty=[2,0,0],ending_inventory=[0,0,0]))
        self.assertEqual(ledger(raw,1).demand.tolist(),[1,2,0])
        raw['demand']=[np.nan,3,np.nan]
        self.assertEqual(ledger(raw,1,extra=2).demand.tolist(),[3,3,2])
        with self.assertRaises(ValueError):
            ledger(raw,2)

    def test_balance(self):
        for col in ['ending_inventory','receipts','sales','period']:
            raw=self.raw.copy()
            raw.loc[10,col]+=1
            with self.assertRaises(ValueError):
                ledger(raw)

    def test_fixed_carry_in(self):
        a,b,t,o=attribute(self.f,532,559,self.r,budget=80,k=3,pairs=12)
        self.assertGreater(b['fixed_receipts'],0)
        self.assertAlmostEqual(a.contribution.sum(),b['observed']-b['reference'])
        self.assertTrue((a.decision_period>=self.f.label.iloc[532]).all())

    def test_delay_cross_boundary(self):
        raw=pd.DataFrame(dict(sales=[1,0,0,1],demand=[1,1,1,1],order_qty=[2,0,0,0],
             ending_inventory=[0,0,0,1],planned_lead=[1,1,1,1],actual_lead=[3,1,1,1]))
        f=ledger(raw)
        a,b,*_=attribute(f,0,2,Rules(weight=1),budget=40)
        self.assertAlmostEqual(b['observed'],2/3)
        self.assertIn('Delay',a.type.tolist())
        self.assertAlmostEqual(a.contribution.sum(),b['gap'])
        self.assertEqual(open_orders(f,2),[(1,2)])

    def test_reflected_balance(self):
        rng=np.random.default_rng(42)
        for _ in range(40):
            d=rng.integers(0,10,45)
            q=rng.integers(0,20,18)
            i=rng.choice(45,18,replace=False)
            lag=rng.integers(1,7,18)
            cfg=Config(initial_inventory=3,initial_pipeline=((0,3),(11,4)))
            fixed=np.zeros(45)
            fixed[[0,11]]=[3,4]
            self.assertAlmostEqual(fast_loss(d,i,q,lag,fixed,cfg),simulate(d,i,q,lag,cfg)['loss'])

    def test_risk_alignment_and_cap(self):
        s,paths=compare(self.f,Rules(cap=12),[Strategy(),Strategy('Moving average',review=3)],25,4)
        self.assertEqual(len(s),8)
        self.assertTrue((s.groupby('run').start.nunique()==1).all())
        self.assertLessEqual(paths.order_at_previous_close.max(),12)
        for _,g in paths.groupby(['policy','run']):
            if 'Moving' in g.policy.iat[0]:
                self.assertTrue((g.order_at_previous_close.iloc[1::3]==0).all())

    def test_timing(self):
        f=ledger(pd.DataFrame({'sales':[0]*50,'order_qty':[0]*50,'ending_inventory':[0]*50,'demand':[3]*50}))
        s,path=compare(f,Rules(lead=2),[Strategy('Ridge',5)],10,1)
        self.assertGreater(path.order_at_previous_close.iat[0],0)
        self.assertEqual(path.receipts.iat[0],0)
        self.assertEqual(path.receipts.iat[1],path.order_at_previous_close.iat[0])

    def test_learning_guard(self):
        self.assertEqual(minimum(self.r,14),(120,30))
        with self.assertRaises(ValueError):
            evaluate_agent(self.f.iloc[:149],self.r,14,30,Strategy())

    def test_no_holdout_leakage(self):
        r=Rules(lead=3,cap=17)
        f=self.f.copy()
        a,_,_,paths=evaluate_agent(f,r,14,112,Strategy())
        f.loc[448:,'demand']+=50
        b,_,_,other=evaluate_agent(f,r,14,112,Strategy())
        np.testing.assert_array_equal(a.theta,b.theta)
        self.assertGreater(np.linalg.norm(a.theta),.1)
        self.assertEqual(paths.order_at_previous_close.iat[0],other.order_at_previous_close.iat[0])
        self.assertLessEqual(paths.order_at_previous_close.max(),17)
        self.assertEqual(a.decision(10000,[5]*14,[0]*3)[0],0)
        self.assertEqual(a.decision(0,[5]*14,[300,0,0])[0],0)
        with self.assertRaises(ValueError):
            a.decision(0,[5]*14,[0,-1,0])


if __name__=='__main__':
    unittest.main()

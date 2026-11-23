import unittest
import numpy as np
from campaign import SerialPairs
class FakeModel:
 def __init__(self):self.calls=[];self.seed=123
 def energy_of_params(self,x,L,method):
  x=np.asarray(x);self.calls.append(x.copy());return float(x@x),np.zeros((1,4))
class Tests(unittest.TestCase):
 def test_pair_order_and_scalar_calls(self):
  m=FakeModel();a=SerialPairs(m);E,v=a.energy_of_params(np.array([[1.,2.],[-1.,3.]]),2,'nov3');np.testing.assert_array_equal(E,[5,10]);self.assertIsNone(v);self.assertEqual([x.ndim for x in m.calls],[1,1]);np.testing.assert_array_equal(m.calls[0],[1,2]);np.testing.assert_array_equal(m.calls[1],[-1,3])
 def test_single_and_delegation(self):
  m=FakeModel();a=SerialPairs(m);self.assertEqual(a.seed,123);E,v=a.energy_of_params(np.array([2.,3.]),1,'qaoa');self.assertEqual(E,13);self.assertIsNone(v)
if __name__=='__main__':unittest.main()

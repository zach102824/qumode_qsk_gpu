import unittest
from analyze import fit,predict,cv,N,np
class Tests(unittest.TestCase):
 def test_known_curves(self):
  for kind,rate in [('linear',.006),('exponential',.015),('power',.18)]:
   y=predict(np.array(.85),np.array(rate),N,kind);a,b=fit(y,N,kind);self.assertAlmostEqual(float(a),.85,places=10);self.assertAlmostEqual(float(b),rate,places=10);self.assertLess(float(cv(y,kind)),1e-10)
 def test_vectorized_fit(self):
  for kind,rate in [('linear',.006),('exponential',.015),('power',.18)]:
   y=predict(np.array([.7,.8,.9]),np.array([rate,rate*1.1,rate*.9]),N,kind);a,b=fit(y,N,kind);np.testing.assert_allclose(a,[.7,.8,.9],atol=1e-10);np.testing.assert_allclose(b,[rate,rate*1.1,rate*.9],atol=1e-10)
 def test_interval_rate_identity(self):
  for ratio in (.7,.8,.9):
   k=-np.log(ratio)/15;loss=-np.expm1(-k);self.assertAlmostEqual((1-loss)**15,ratio)
if __name__=='__main__':unittest.main()

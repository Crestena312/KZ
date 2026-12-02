import unittest
import itertools
import numpy as np
from algorithms import *

class Tests(unittest.TestCase):
    def test_threshold(self):
        np.testing.assert_array_equal(threshold(np.array([[0,127,128,255]]),127),[[0,0,255,255]])
    def test_otsu(self):
        self.assertEqual(otsu(np.array([[10,10,200,200]],dtype=np.uint8)),10)
        self.assertEqual(otsu(np.full((4,4),55,dtype=np.uint8)),0)
    def test_convolution(self):
        x = np.arange(25).reshape(5,5)
        np.testing.assert_array_equal(convolve(x,np.array([[1.]])),x)
        np.testing.assert_allclose(gaussian(np.ones((5,5))*7,1),7)
        self.assertEqual(convolve(x,np.array([[1,0,0]]))[2,2],13)
    def test_grow(self):
        a = np.array([[0,1],[1,0]])
        self.assertEqual(grow(a,4).max()+1,4)
        self.assertEqual(grow(a,8).max()+1,2)
    def test_xdog(self):
        style,d = winnemoller(np.full((8,8),100,dtype=np.uint8))
        np.testing.assert_allclose(d,.02*100/255,atol=1e-12)
        self.assertTrue((style==255).all())
    def test_mean_shift(self):
        a = np.zeros((4,6,3),np.uint8); a[:,3:]=240
        labels,info = mean_shift(a,bins=8,bandwidth=30,merge=10)
        self.assertEqual(info['feature_classes'],2)
        self.assertEqual(grow(labels).max()+1,2)
    def test_bp_no_smooth(self):
        gray = np.array([[0,80],[170,255]],np.uint8)
        levels = [0,128,255]
        labels,_ = belief_propagation(gray,levels,smooth=0)
        expected = np.argmin((gray[...,None].astype(float)-levels)**2,axis=2)
        np.testing.assert_array_equal(labels,expected)
    def test_bp_tree_exact(self):
        gray = np.array([[0,110,250]],np.uint8); levels=[0,255]; lam=.2
        labels,info = belief_propagation(gray,levels,lam,max_iter=100,damping=0)
        data=((gray[...,None].astype(float)-levels)/255)**2
        optimum=min(energy(np.array(v).reshape(1,3),data,lam)
                    for v in itertools.product(range(2),repeat=3))
        self.assertAlmostEqual(info['energy'],optimum)

if __name__=='__main__': unittest.main(verbosity=2)

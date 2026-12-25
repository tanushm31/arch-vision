"""Camera checks must not depend on feature detector enumeration."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_refine import cross_validate, optimize, samples, split


class CameraStability(unittest.TestCase):
    names = ['first', 'second', 'third']

    def setUp(self):
        rng = np.random.default_rng(12)
        self.points = rng.uniform([-1,-1,2],[1,1,4],(240,3))
        self.args = (np.array([[0.,0,0],[.32,0,0],[.5,0,0]]),
                     np.array([np.eye(3)]*3),np.array([np.diag([320.,320.,1.])]*3))

    def link(self, ids, camera=1):
        world = self.points[ids]
        right = world.copy()
        right[:,0] += .07
        right[ids%5==0,0] += .35
        u,v = [(world[:,:2]-[dx,0])*320/world[:,2:] for dx in (0,self.args[0][camera,0]-.07)]
        return dict(left=self.names[0], right=self.names[camera],
                    world1=world,world2=right,uv1=u,uv2=v)

    def test_permutations_do_not_change_scores_or_final_pose(self):
        rng = np.random.default_rng(13)
        for count in (8,19,240):
            links = [self.link(np.arange(count)),self.link(np.arange(17),2)]
            rows = samples(links,self.names)
            shuffled = samples([self.link(rng.permutation(17),2),
                                self.link(rng.permutation(count))],self.names)
            self.assertEqual(cross_validate(rows,*self.args),cross_validate(shuffled,*self.args))
            for a,b in zip(optimize(split(rows),*self.args),optimize(split(shuffled),*self.args)):
                np.testing.assert_array_equal(a,b)

    def test_unique_match_gate_and_no_repeat_votes(self):
        self.assertEqual(samples([self.link(np.arange(14)%7)],self.names),[])
        rows = samples([self.link(np.arange(18)%9)],self.names)
        self.assertEqual(len(rows[0][2]),9)
        seen = []
        for fold in range(3):
            *_,train,test = split(rows,fold)[0]
            self.assertFalse(set(train)&set(test))
            seen.extend(test)
        self.assertEqual(sorted(seen),list(range(9)))

    def test_pair_local_split_and_cap(self):
        pair = self.link(np.arange(240),2)
        for fold in (0,1,2,None):
            *_,fit,test = split(samples([pair],self.names),fold)[0]
            *_,new_fit,new_test = split(samples([self.link(np.arange(19)),pair],self.names),fold)[1]
            self.assertEqual(len(fit),100)
            self.assertFalse(set(fit)&set(test))
            np.testing.assert_array_equal(fit,new_fit)
            np.testing.assert_array_equal(test,new_test)

    def test_bad_pair_remains_bad(self):
        pair = self.link(np.arange(60))
        pair['uv2'] = pair['uv2'][::-1]
        rows = samples([pair],self.names)
        self.assertGreater(cross_validate(rows,*self.args)[0][1],12)

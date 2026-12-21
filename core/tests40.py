"""Reconstruct scalar identity evidence with synthetic features and lidar."""
import unittest
from types import SimpleNamespace
import numpy as np
import tests39 as base
from identity40 import sample
from follow.vision import Person

A=np.array([1.,0.,0.])
B=np.array([0.,1.,0.])

def features(a=.4570903182029724,b=.8630282878875732):
    return np.array([a,b,np.sqrt(1-a*a-b*b)])

class Direction40(unittest.TestCase):
    def setUp(self):
        self.x=base.People39()
        self.x.setUp()
        self.g=self.x.tgt
        self.lock=self.g.lock
        self.old=(893,171,1070,578)
        self.box=(912,173,1080,573)
        self.start(self.old)

    def start(self,box):
        self.lock._new(self.make(box,A),30.924958)
        self.lock.status="TRACK"
        self.lock.recent=B.copy()
        self.g.last40=sample(1,310,30.924958,1,box)

    def make(self,box,f,tid=1):
        x,y,w,h=box
        mask=np.zeros_like(self.x.a.mask)
        mask[y:h,x:w]=True
        return Person(tid,box,.88,f,mask)

    def step(self,i=311,f=None,tid=1,box=None,other=None,depth=True):
        t=31.028759+(i-311)*.1
        p=self.make(box or self.box,features() if f is None else f,tid)
        people=([p] if tid else [])+([other] if other else [])
        v=SimpleNamespace(n_detected=len(people),scene_features=None,
                          scene_masks39=(),overlap_review=None)
        if other:
            v.scene_features=np.stack([q.feat for q in people])
            v.scene_masks39=[q.mask for q in people]
            v.overlap_review=base.observe([q.box for q in people],[q.confidence for q in people],
                                         v.scene_features,v.scene_masks39)
            for raw,q in zip(v.overlap_review['raw'],people):
                raw['track_id']=q.tid
        r=dict(task=1,seq=i,t_s=t,stamp_ns=int(t*1e9),gap_ms=12.)
        self.g.update(r,self.x.image,v,people,base.cloud39(4,n=0) if depth else None,t)
        self.x.link.inspect(r)
        return r,self.x.follow.step(r,base.world())

    def test_frame311(self):
        r,p=self.step()
        link=r['identity']['trajectory40']
        self.assertTrue(link['used'] and link['weak_initial'])
        self.assertAlmostEqual(link['iou'],.831,places=3)
        self.assertEqual(r['state'],'TRACK')
        self.assertTrue(link['recent_updated'],r)
        self.assertGreater(p['cmd'][0],0,p['why'])
        self.assertLess(p['cmd'][2],0)
        np.testing.assert_array_equal(self.lock.anchor,A)

    def test_left_mirror(self):
        mirror=lambda b:(1920-b[2],b[1],1920-b[0],b[3])
        self.start(mirror(self.old))
        r,p=self.step(box=mirror(self.box))
        self.assertTrue(r['identity']['trajectory40']['used'])
        self.assertGreater(p['cmd'][2],0,p['why'])

    def test_turn_and_return(self):
        self.lock.recent=A.copy()
        for i,a in enumerate(np.r_[np.linspace(0,1.28,24),np.linspace(1.28,0,24)],311):
            r,p=self.step(i,np.array([np.cos(a),np.sin(a),0.]))
            self.assertEqual(r['state'],'TRACK')
            self.assertGreater(p['cmd'][0],0,p['why'])
        np.testing.assert_array_equal(self.lock.anchor,A)

    def test_distant_person(self):
        r,p=self.step(other=self.make((1330,210,1530,805),-A,3))
        self.assertEqual(r['identity_check'],'DISTINCT')
        self.assertTrue(r['identity']['trajectory40']['used'])
        self.assertGreater(p['cmd'][0],0)

    def test_competing_person(self):
        r,p=self.step(other=self.make((965,220,1140,585),features(),3))
        self.assertEqual(r['state'],'UNCERTAIN')
        self.assertFalse(any(p['cmd']))
        np.testing.assert_array_equal(self.lock.recent,B)

    def test_overlap_no_depth(self):
        r,p=self.step(other=self.make((965,220,1140,585),-B,3))
        self.assertEqual(r['identity_check'],'TARGET_OVERLAP')
        self.assertFalse(any(p['cmd']))
        np.testing.assert_array_equal(self.lock.recent,B)

    def test_range_missing(self):
        r,p=self.step(depth=False)
        self.assertFalse(any(p['cmd']))
        self.assertEqual(r['status'],'NO_MASK_OR_SCAN')
        np.testing.assert_array_equal(self.lock.recent,B)

    def test_missing_and_return(self):
        self.step(tid=0)
        r,p=self.step(312)
        self.assertEqual(r['state'],'LOST')
        self.assertFalse(any(p['cmd']))

    def test_switched_id_and_recovery(self):
        r,p=self.step(tid=7)
        self.assertEqual(r['state'],'LOST')
        self.assertFalse(any(p['cmd']))
        self.lock.recent=A.copy()
        for i,status in enumerate(('CONFIRM','CONFIRM','REBOUND','TRACK'),312):
            r,p=self.step(i,A,7)
            self.assertEqual(r['state'],status)
            if status!='TRACK':
                self.assertFalse(any(p['cmd']))
        self.assertEqual(r['target_id'],7)
        self.assertGreater(p['cmd'][0],0)

    def test_jump_with_strong_appearance(self):
        self.lock.recent=A.copy()
        r,p=self.step(f=A,box=(1400,171,1580,578))
        self.assertEqual(r['state'],'CONFIRM')
        self.assertFalse(any(p['cmd']))

    def test_gap(self):
        r,p=self.step(315)
        self.assertEqual(r['state'],'LOST')
        self.assertFalse(any(p['cmd']))

    def test_bad_match(self):
        r,p=self.step(f=-B)
        self.assertEqual(r['state'],'LOST')
        self.assertFalse(any(p['cmd']))

    def test_cancel(self):
        self.g.clear("")
        self.assertIsNone(self.g.last40)
        r,p=self.step()
        self.assertEqual(r['state'],'PAUSED')
        self.assertFalse(any(p['cmd']))

"""Exercise the production selector, both lidar projections, planner and mock SDK."""
import unittest
import time
from types import SimpleNamespace
from concurrent.futures import Future
from unittest.mock import patch
import numpy as np
import requests
from depth43 import ROT, TL, RC, TC
from follow.vision import Person
from person6 import Target, settings
from tests17 import world, make_row, MID, Follow, verified
from vision45 import observe
from continuity26 import Continuity
from ground21 import GroundMemory
from tests17 import sample


def person(tid=1):
    return Person(tid,(855,210,1065,838),.93,np.array([1.,0.]),np.ones((4,4),bool))


def immediate(job,threaded):
    f=Future()
    try:
        f.set_result(job())
    except Exception as exc:
        f.set_exception(exc)
    return f


class Query39(unittest.TestCase):
    def setUp(self):
        self.images=[]
        test=self
        self.failure=requests.ReadTimeout()
        class Fake:
            def choose(self,command,frame,people):
                test.images.append((command,int(frame[0,0,0]),people[0].tid))
                if test.failure:
                    raise test.failure
                return "select",people[0].tid
        self.target=Target(settings(),"A",client=Fake())
        self.lock=self.target.lock
        self.p=person()
        patcher=patch("follow.selection.dispatch",immediate)
        patcher.start()
        self.addCleanup(patcher.stop)

    def send(self,t,n=1):
        return self.lock.step(np.full((4,4,3),n,dtype=np.uint8),[self.p],t)

    def test_timeout_fresh_frame_same_task(self):
        self.send(0)
        self.assertEqual(self.lock.status,"RETRY_WAIT")
        self.assertEqual(self.lock.report(0)["retry_in_s"],2.)
        self.send(1.9)
        self.assertEqual(len(self.images),1)
        self.failure=None
        self.p=person(3)
        self.assertIs(self.send(2.,42),self.p)
        self.assertEqual(self.images,[("A",1,1),("A",42,3)])
        self.assertEqual(self.lock.status,"LOCKED")
        self.send(2.1)
        self.assertEqual(self.lock.status,"TRACK")
        self.assertEqual(self.lock.calls,2)

    def test_async_real_worker(self):
        with patch("follow.selection.dispatch", self.real):
            self.send(1.)
            for i in range(50):
                if self.lock.status=="RETRY_WAIT":
                    break
                time.sleep(.002)
                self.send(1.1)
            self.assertEqual(self.lock.status,"RETRY_WAIT")
            self.failure=None
            self.send(3.2,9)
            for i in range(50):
                if self.lock.status=="LOCKED":
                    break
                time.sleep(.002)
                self.send(3.21,9)
            self.assertEqual(self.lock.status,"LOCKED")
            self.assertEqual(self.lock.calls,2)

    from follow.selection import dispatch as _real
    real=staticmethod(_real)

    def test_retry_limit(self):
        for t in (0.,2.,4.,8.,20.):
            self.send(t)
        self.assertEqual(len(self.images),3)
        self.assertEqual(self.lock.status,"API_ERROR")

    def test_permanent_error(self):
        self.failure=requests.HTTPError(response=SimpleNamespace(status_code=401))
        self.send(0)
        self.send(8.)
        self.assertEqual(len(self.images),1)
        self.assertEqual(self.lock.status,"API_ERROR")

    def test_stop_and_replacement(self):
        self.send(0)
        self.target.clear("")
        self.send(4.)
        self.assertEqual(len(self.images),1)
        self.failure=None
        self.target.clear("B")
        self.send(4.1,5)
        self.assertEqual(self.images[-1],("B",5,1))

    def test_late_answer_discard(self):
        f=Future()
        with patch("follow.selection.dispatch",return_value=f):
            self.send(0)
        self.target.clear("")
        f.set_result(("select",1))
        self.send(4.)
        self.assertIsNone(self.lock.tid)
        self.assertEqual(self.lock.status,"PAUSED")


class Ground39(unittest.TestCase):
    def setup_world(self):
        m=world()
        m.floor[:MID+1]=False
        m.diag.update(imu_error=.001,pose_model="INTEGRATED_BODY_VELOCITY_ASSUMED")
        mem=GroundMemory()
        for i in range(10):
            m.supported=mem.sample(m,sample(1+i*.1),1+i*.1,i+1)
        return m

    def test_initial_rear_gap_both_directions(self):
        for px in (-66,66):
            m=self.setup_world()
            r=make_row(px=px)
            p=Follow(settings(),.86).step(r,m)
            self.assertGreater(p["cmd"][0],.28)
            self.assertEqual(p["corridor38"]["kind"],"TARGET")
            self.assertIn("command",r["sweep17"].get("rear39",[]))
            self.assertFalse(m.floor[:MID].any())

    def test_large_swing_not_covered(self):
        m=self.setup_world()
        r=make_row(px=200)
        Follow(settings(),.86).step(r,m)
        self.assertEqual(r["sweep17"]["tests"][0]["status"],"UNKNOWN_GROUND")

    def test_full_speed_gentle_curve_rechecked(self):
        for px in (-100,100):
            m=self.setup_world()
            r=make_row(px=px)
            p=Follow(settings(),.86).step(r,m)
            self.assertEqual(p["corridor38"]["kind"],"GENTLE")
            orig=r["sweep17"]["routes38"][0]["cmd"]
            self.assertEqual(p["cmd"],[orig[0],0.,orig[2]/2])
            self.assertTrue(verified(dict(p,t=.1)))
            self.assertEqual(r["sweep17"]["tests"][-1]["label"],"front_clearance")
            self.assertEqual(r["sweep17"]["tests"][-1]["status"],"CLEAR")

    def test_front_or_occupancy_still_matters(self):
        for obstacle in (False,True):
            m=self.setup_world()
            if obstacle:
                m.occupied[MID+9,MID]=True
            else:
                m.supported[:]=False
                m.floor[:]=False
            p=Follow(settings(),.86).step(make_row(px=66),m)
            self.assertFalse(p["cmd"][0])

    def test_no_stance_anchor_no_exception(self):
        m=self.setup_world()
        m.diag["support21"]["corridor24"]=None
        p=Follow(settings(),.86).step(make_row(px=66),m)
        self.assertEqual(p["corridor38"]["kind"],"SLOW_TARGET")


def cloud39(z,side=.21,n=75):
    # Generate unprojected lidar coordinates from two camera-space torso strips.
    # The return clouds are projected through the production extrinsics and distortion.
    cam = np.array([[x*d,a*d,d] for x,d,count in [(0.,2.35,120),(side,z,n)]
                    for a in np.linspace(-.38,.10,count)])
    return (cam@RC.T+TC-TL)@ROT["CAD_Z90"]


class People39(unittest.TestCase):
    def setUp(self):
        self.image=np.zeros((1080,1920,3),np.uint8)
        self.tgt=Target(settings(),"test",client=object())
        self.a=person()
        self.a.mask=np.zeros((1080,1920),bool)
        self.a.mask[210:838,855:1065]=True
        self.tgt.lock._new(self.a,0.)
        self.follow=Follow(settings(),.86)
        self.link=Continuity()

    def step(self,z,i=1,tracked=True,side=.21,n=75,shared=False,similar=False,far=False):
        x=1320 if far else 1030
        mask=np.zeros_like(self.a.mask)
        mask[235:806,x:x+190]=True
        if shared:
            mask=self.a.mask.copy()
        b=Person(3,(x,235,x+190,806),.82,np.array([1.,0.]) if similar else np.array([0.,1.]),mask)
        persons=[self.a,b]
        features=np.stack([q.feat for q in persons])
        masks=[q.mask for q in persons]
        review=observe([q.box for q in persons],[q.confidence for q in persons],features,masks)
        shown=persons if tracked else [self.a]
        for k,q in enumerate(shown):
            review["raw"][k]["track_id"]=q.tid
        v=SimpleNamespace(n_detected=2,scene_features=features,scene_masks39=masks,overlap_review=review)
        r=dict(seq=i,stamp_ns=i*100000000,t_s=i*.1,task=1,gap_ms=12.)
        self.tgt.update(r,self.image,v,shown,cloud39(z,side,n),i*.1)
        self.link.inspect(r)
        return r,self.follow.step(r,world())

    def test_person_behind(self):
        for i in range(1,5):
            r,p=self.step(3.9,i,tracked=i>1)
            self.assertEqual(r["identity_check"],"DISTINCT",r)
            self.assertEqual(r["people39"]["others"][0]["relation"],"BEHIND")
            self.assertTrue(verified(dict(p,t=r["t_s"])))
            self.assertGreater(p["cmd"][0],0)
            self.assertEqual(p["track"],1)

    def test_person_in_front_then_back(self):
        r,p=self.step(3.9)
        r,p=self.step(.95,2)
        self.assertEqual(r["people39"]["others"][0]["relation"],"FOREGROUND")
        self.assertEqual(p["why"],"TARGET_OVERLAP")
        self.assertFalse(any(p["cmd"]))
        r,p=self.step(3.9,3)
        self.assertGreater(p["cmd"][0],0)
        self.assertEqual(p["track"],1)

    def test_lateral_partial_box_overlap(self):
        r,p=self.step(2.35,side=.31)
        self.assertEqual(r["people39"]["others"][0]["relation"],"LATERAL")
        self.assertGreater(p["cmd"][0],0)

    def test_side_no_interruption(self):
        r,p=self.step(1.2,side=.75,far=True)
        self.assertEqual(r["identity_check"],"DISTINCT")
        self.assertGreater(p["cmd"][0],0)
        self.assertNotIn("people39",r)

    def test_sparse_depth_no_false_pass(self):
        r,p=self.step(4.,n=1)
        self.assertEqual(p["why"],"TARGET_OVERLAP")
        self.assertEqual(r["people39"]["others"][0]["relation"],"NO_SEPARATE_DEPTH")

    def test_contained_low_conf_split_resolves(self):
        # A detector that splits one person into a full-body box plus a
        # low-confidence legs sub-box fully inside it must resolve to
        # DISTINCT, not freeze motion as TARGET_OVERLAP.
        mask = np.zeros_like(self.a.mask)
        mask[500:838, 870:1045] = True
        b = Person(3, (870, 500, 1045, 838), 0.15, np.array([0.0, 1.0]), mask)
        persons = [self.a, b]
        features = np.stack([q.feat for q in persons])
        masks = [q.mask for q in persons]
        review = observe(
            [q.box for q in persons], [q.confidence for q in persons], features, masks
        )
        review["raw"][0]["track_id"] = self.a.tid
        v = SimpleNamespace(
            n_detected=2, scene_features=features, scene_masks39=masks,
            overlap_review=review,
        )
        r = dict(seq=1, stamp_ns=100000000, t_s=0.1, task=1, gap_ms=12.0)
        self.tgt.update(r, self.image, v, [self.a], cloud39(4.0, n=1), 0.1)
        self.link.inspect(r)
        self.assertEqual(r["identity_check"], "DISTINCT", r)
        self.assertEqual(r["people39"]["others"][0]["relation"], "NO_SEPARATE_DEPTH")

    def test_shared_pixels_not_double_counted(self):
        r,p=self.step(3.9,shared=True)
        self.assertEqual(r["people39"]["reason"],"NO_UNIQUE_TARGET")
        self.assertFalse(any(p["cmd"]))

    def test_identity_conflict(self):
        r,p=self.step(3.9,similar=True)
        self.assertEqual(p["why"],"REID_AMBIGUOUS")
        self.assertFalse(any(p["cmd"]))

    def test_same_depth_not_lateral(self):
        r,p=self.step(2.35,side=.29)
        self.assertEqual(r["people39"]["others"][0]["relation"],"UNRESOLVED")
        self.assertEqual(p["why"],"TARGET_OVERLAP")

    def test_confirmed_obstacle_still_blocks(self):
        r,p=self.step(3.9)
        self.assertEqual(r["identity_check"],"DISTINCT")
        p=self.follow.step(r,world((.40,0)))
        self.assertEqual(p["why"],"TRAJECTORY_BLOCKED")
        self.assertFalse(any(p["cmd"]))

    def test_mock_auto_session_while_people_pass(self):
        from tests29 import Session29
        mock=Session29()
        mock.setUp()
        for i in range(1,34):
            mock.t+=.1
            g=mock.g
            g.state(sample(mock.t))
            if mock.t-g.service.checked>.7:
                g.service.refresh("follow")
            z=.95 if 19<=i<22 else 3.9
            row,p=self.step(z,i,tracked=i>4,far=8<=i<=12)
            g.view(dict(p,t=mock.t-.04))
            g.auto_start(lambda: None, lambda: False)
            g.tick()
            if i==18:
                self.assertTrue(mock.client.commands)
                self.assertFalse(mock.client.stops)
                n=len(mock.client.commands)
            if 19<=i<22:
                self.assertEqual(len(mock.client.commands),n)
                self.assertEqual(g.auto_task,1)
                self.assertEqual(mock.client.stops,1)
        self.assertGreater(len(mock.client.commands),n)
        self.assertEqual(g.session,(1,1))
        self.assertIsNone(g.fault)
        g.stop("OPERATOR")

    def test_query_wait_no_motion(self):
        from tests29 import Session29
        mock=Session29()
        mock.setUp()
        for state in ("ASKING","RETRY_WAIT","ASKING"):
            mock.send(10,reason=state,tid=None)
            self.assertFalse(mock.client.commands)
            self.assertEqual(mock.g.auto_task,1)
        mock.send(12)
        self.assertTrue(mock.client.commands)
        mock.g.stop("OPERATOR")

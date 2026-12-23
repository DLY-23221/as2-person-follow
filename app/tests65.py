"""Synthetic passage tests. No SDK or network."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "app"), str(root / "core"), str(root)]
from grid50 import Scene, rot, wrap, rounded, M, N, D
from lattice50 import sweep
from nav50 import Local
from sim50 import grid, SCENES, simulate
from passage65 import openings
from passage_plan65 import connect


def scene(boxes, pose=(0., 0., 0.)):
    return Scene(grid(boxes, pose), np.ones((N,N), bool), pose[2])


def door(width=.7, length=.25):
    return [(1.,width/2,1.+length,1.4), (1.,-1.4,1.+length,-width/2)]


class PassageTests(unittest.TestCase):
    def test_delayed_last_turn_rechecks_entire_path(self):
        from lattice50 import dense, delayed_entry
        # Frame 1646. The last part of a pivot would clip the jamb at rest.
        s = scene([])
        s.hits = np.array([[-.38173,-.28525]])
        path = np.array([[0.,0.,2.31733],[0.,0.,1.9635],[0.,0.,1.5708],
                         [0.,0.,1.1781],[.06827,.11475,1.1781],[.4,.9,1.1781]])
        self.assertEqual(sweep(s,dense(path)), "COLLISION")
        fixed = delayed_entry(s,path)
        self.assertIsNotNone(fixed)
        np.testing.assert_array_equal(fixed[:3],path[:3])
        self.assertEqual(sweep(s,dense(fixed)), "CLEAR")
        s.hits = np.vstack((s.hits, [.4,.9]))
        self.assertIsNone(delayed_entry(s,path))
        self.assertIsNone(delayed_entry(s,path[2:]))

    def test_recorded_oblique_door_after_measured_retreat(self):
        """Frozen frame geometry, ideal motion and supported floor, no SDK."""
        from path6 import MID, N as SIZE
        data = json.loads((root/"tests/fixtures/passage_1270.json").read_text())
        yaw = data["yaw"]
        target = np.asarray(data["target"])
        live = np.asarray(data["live"])*D @ rot(yaw).T
        origin = np.array(data["offset"])
        p = np.array([0.,0.,yaw])

        def observed():
            shift = rounded(p[:2]-origin)
            occ = np.zeros((N,N),bool)
            indices = np.asarray(data["cells"])-shift+M
            indices = indices[((indices>=0) & (indices<N)).all(axis=1)]
            occ[tuple(indices.T)] = True
            s = Scene(occ, np.ones_like(occ),p[2],origin+shift*D-p[:2])
            cells = rounded((live-p[:2]) @ rot(p[2]))
            cells = cells[(abs(cells)<=MID).all(axis=1)]
            s.live_grid62 = dict(occ=cells.tolist(),weak=[],drops=[])
            s.occupied63 = np.zeros((SIZE,SIZE),bool)
            s.occupied63[tuple((cells+MID).T)] = True
            s.warning63 = np.zeros_like(s.occupied63)
            s.live60 = True
            return s

        first = observed()
        gap = openings(first,target)[0]
        self.assertAlmostEqual(gap.width,.648,delta=.01)
        self.assertIsNone(connect(first,gap,target))
        p[:2] -= .20*rot(yaw)[:,0]
        controller = Local(vmax=.60)
        twist = np.zeros(3)
        states = []
        for i in range(210):
            s = observed()
            out = controller.decide(s,p,i*.1,target-p[:2],np.zeros(2),
                                    np.empty((0,2)),twist,seq=i+1,applied_forward=twist[0])
            states.append(out.get("passage65",{}).get("state"))
            if states[-1] == "PASSAGE_EXIT":
                break
            twist = np.array(out["cmd"])
            xy = np.zeros(2)
            samples = []
            for _ in range(6):
                xy += rot(p[2]+twist[2]/120) @ twist[:2]/60
                p[2] = wrap(p[2]+twist[2]/60)
                samples.append([*xy,p[2]])
            self.assertEqual(sweep(s,np.array(samples)),"CLEAR")
            p[:2] += xy
        self.assertIn("PASSAGE_CROSSING",states)
        self.assertEqual(states[-1],"PASSAGE_EXIT")

    def test_new_obstacle_invalidates_latched_waypoints(self):
        from passage_control65 import PassageController
        tracker = PassageController()
        target = np.array([3.,0.])
        self.assertIsNotNone(tracker.guide(scene(door()), np.zeros(3), target, {}))
        blocked = scene(door()+[(.9,-.20,1.,.20)])
        out = {}
        self.assertIsNone(tracker.guide(blocked,np.zeros(3),target,out))
        self.assertIsNone(tracker.world)
        self.assertEqual(out["passage65"]["reason"],"ROUTE_CHANGED")

    def test_pivot_cannot_carry_an_acceleration_rounding_residue(self):
        local = Local()
        local.prev[:] = [.06507,-.4]
        o = local.decide(scene([]), np.zeros(3),.1,np.array([1.41,-.606]),
                         np.zeros(2),np.empty((0,2)),np.zeros(3))
        self.assertEqual(o["mode"],"PIVOT")
        self.assertEqual(o["cmd"][:2], [0.,0.])

    def test_opening_uses_cell_faces_and_finite_jambs(self):
        s = scene(door())
        person = np.array([3., .25])
        gap = openings(s, person)[0]
        self.assertAlmostEqual(gap.width, .65, places=3)
        self.assertAlmostEqual(gap.center[1], 0, places=3)
        self.assertAlmostEqual(gap.center[0], 1., delta=.1)
        self.assertLess(abs(gap.angle), .05)
        self.assertGreaterEqual(gap.depth, .24)
        self.assertIsNotNone(connect(s, gap, person))
        self.assertFalse(openings(scene(door(.4)), person))
        self.assertFalse(openings(scene(door()[:1]), person))
        self.assertFalse(openings(scene(door()), np.array([.7,0.])))

    def test_centering_mirror_and_tail_clearance(self):
        for sign in (-1,1):
            boxes = door(.70)
            with patch.dict(SCENES, {"test65":(boxes,(3.,sign*.55))}):
                result, log = simulate("test65", 220)
            self.assertEqual(result["result"], "AT_DISTANCE")
            states = {x.get("passage65",{}).get("state") for x in log}
            self.assertIn("PASSAGE_CROSSING",states)
            self.assertIn("PASSAGE_EXIT",states)
            crossing = [r for r in log if 1.0 <= r["pose"][0] <= 1.64]
            self.assertTrue(crossing)
            self.assertTrue(all(abs(r["pose"][1]) < .06 for r in crossing))
            self.assertTrue(all(r["cmd"][0] > 0 for r in crossing))
            self.assertTrue(all(r.get("aim62") != "PERSON" for r in crossing))

    def test_unknown_and_live_obstruction_do_not_authorize_crossing(self):
        from path6 import N as SIZE, MID
        person = np.array([3.,0.])
        s = scene(door())
        g = openings(s,person)[0]
        s.occupied63 = np.zeros((SIZE,SIZE),bool)
        s.warning63 = np.zeros_like(s.occupied63)
        s.warning63[MID+20,MID] = True
        self.assertIsNone(connect(s,g,person))
        s.warning63.fill(False)
        s.known[:] = False
        self.assertIsNone(connect(s,g,person))
        self.assertFalse(openings(scene(door()+[(1.,-.36,1.25,.36)]),person))

    def test_first_collision_reaches_mapped_retreat_only_if_supported(self):
        for allowed in (True,False):
            s = scene([(.45,.19,.52,.3)])
            s.live60 = True
            s.rear = False
            path = np.array([[0.,0.,0.],[.10,0.,0.],[1.,0.,0.]])
            rear = Mock(return_value=allowed)
            with patch("nav50.search",return_value=(path,"FOUND",15)):
                out = Local().decide(s,np.zeros(3),1.,np.array([2.55,0.]),np.zeros(2),
                                     np.empty((0,2)),np.zeros(3),seq=1,check_rear=rear)
            rear.assert_called_once_with(None)
            self.assertEqual(out["attempt60"]["trigger"], "BLOCKED_ENTRY")
            self.assertEqual(out["mode"]=="PREPARE_BACKUP",allowed)
            if not allowed:
                self.assertEqual(out["cmd"], [0.,0.,0.])


if __name__ == "__main__":
    unittest.main()

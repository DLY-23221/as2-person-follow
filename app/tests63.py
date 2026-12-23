"""Hardware-free regression for R6.63 guidance: follow the person, not the trail."""

import json, subprocess, sys, unittest
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
root = base.parent
sys.path[:0] = [str(base), str(root / "core"), str(root)]
from grid50 import Scene, N, M, D
from lattice50 import guidance

GAP = 0.5


class Continuity64(unittest.TestCase):
    def test_keep_clear_until_tail_passes_last_jamb(self):
        from sim50 import simulate
        for name in ("corner", "mirror", "slit"):
            with self.subTest(name=name):
                result, log = simulate(name)
                self.assertNotIn("CONTACT", result["actions"])
                self.assertEqual(result["result"], "AT_DISTANCE")
                self.assertTrue(any(item.get("passage64") for item in log))
                if name == "slit":
                    self.assertTrue(any(.95 <= o["pose"][0] <= 1.4 and o["pose"][1] < -.9
                                        for o in log))

    def test_oblique_door_requires_a_mapped_exit_and_a_clear_turn(self):
        from nav50 import door_line
        from grid50 import rot
        from path6 import MID, N as SIZE
        for sign in (-1, 1):
            s = build_scene([])
            s.yaw = sign*2.488
            points = np.array([[.411,-.279],[.48,-.29],[.63,-.237],[.67,-.206],
                               [.749,-.145],[.789,-.115],[.899,-.094],[.494,.352],
                               [.564,.343],[.603,.373],[.399,.471]])
            s.hits = points*[1,sign] @ rot(s.yaw).T
            s.occ[tuple(s.cells(s.hits).T)] = True
            s.history63 = np.zeros((SIZE,SIZE),bool)
            s.occupied63 = np.zeros_like(s.history63)
            s.warning63 = np.zeros_like(s.history63)
            target = rot(s.yaw) @ [2.,sign*.916]
            self.assertIsNone(door_line(s,target,retreat=True))
            s.history63[MID-17:MID+1,MID-17:MID+18] = True
            # No return straight behind. A diagonal strip has coverage.
            s.history63[MID-17:MID-9,MID-1:MID+2] = False
            proposal = door_line(s,target,retreat=True)
            self.assertIsNotNone(proposal)
            turn, heading = proposal
            self.assertGreater(sign*turn, 0)
            self.assertLess(abs(heading), abs(turn))
            s.warning63[MID+6,MID+5*sign] = True
            self.assertIsNone(door_line(s,target,retreat=True))
            s.warning63.fill(False)
            # The actual heading after backing must still allow re-alignment.
            s.hits += .20 * rot(s.yaw+turn)[:,0]
            s.yaw += turn
            s.occ[:] = False
            s.occ[tuple(s.cells(s.hits).T)] = True
            self.assertIsNotNone(door_line(s, target+.20*rot(s.yaw)[:,0]))

    def test_door_turn_never_authorizes_a_reverse_by_itself(self):
        from nav50 import Local
        from unittest.mock import Mock
        from grid50 import rot
        for covered in (True,False):
            local = Local()
            scene = build_scene([])
            scene.rear = scene.reverse_hold63 = False
            scene.live60 = True
            scene.live_grid62 = dict(occ=[], weak=[], drops=[])
            scene.yaw = .45
            local.door_turn = (np.zeros(3), .9, .34)
            rear = Mock(return_value=covered)
            def decide():
                return local.decide(scene,np.array([0.,0.,scene.yaw]),1.,np.array([2.,.9]),
                                    np.zeros(2),np.empty((0,2)),np.zeros(3),
                                    check_rear=rear,seq=5)
            self.assertEqual(decide()["mode"],"PIVOT")
            rear.assert_not_called()
            scene.yaw = .9
            result = decide()
            rear.assert_called_once_with(None)
            if not covered:
                self.assertEqual(result["cmd"],[0.,0.,0.])
                self.assertIsNone(local.back)
                continue
            self.assertEqual(result["mode"],"PREPARE_BACKUP")
            self.assertAlmostEqual(local.back.length,.20)
            np.testing.assert_allclose(local.back.direction,-rot(.9)[:,0])

    def test_offset_door_closed_loop(self):
        from sim50 import SCENES, simulate
        from unittest.mock import patch
        for sign in (-1, 1):
            boxes = [(1., .325, 1.35, 1.5), (1., -1.5, 1.35, -.325)]
            with patch.dict(SCENES, {"door":(boxes,(3.,sign*.4))}):
                result, log = simulate("door", 120)
            self.assertGreater(result["end"][0], 1.8)
            self.assertNotIn("CONTACT", result["actions"])
            self.assertTrue(any(n.get("passage64") for n in log))
            self.assertTrue(all(n["cmd"][0] > 0 for n in log if .7 < n["pose"][0] < 1.7))

    def test_passage_uses_shallow_arc_and_preserves_sweeps(self):
        from nav50 import Local
        from grid50 import rot
        from lattice50 import sweep
        from follow17 import LIMIT
        from sweep16 import trajectory
        for sign in (1., -1.):
            scene = Scene(np.zeros((N,N),bool), np.ones((N,N),bool), yaw=sign*.48)
            # Offset jambs. A straight probe and a sharp turn both hit.
            points = np.array([[.26,.279],[.28,.32],[.36,-.39],[.7,-.29],
                               [.81,-.29],[.85,-.20],[.88,-.16],[.92,-.18]])
            scene.hits = (points * [1.,sign]) @ rot(scene.yaw).T
            scene.occ[tuple(scene.cells(scene.hits).T)] = True
            target = rot(scene.yaw) @ np.array([3.28,sign*.98])
            def run():
                return Local().decide(scene, np.zeros(3), .1, target, np.zeros(2),
                                      target[None,:], [0.,0.,0.])
            out = run()
            self.assertEqual(out.get("aim62"), "PASSAGE", out)
            v, _, w = out["cmd"]
            self.assertTrue(all(type(q) is float for q in out["cmd"]))
            self.assertGreater(v, 0)
            self.assertGreater(sign*w, 0.)
            poses = trajectory(out["cmd"], LIMIT, .56)[0]
            poses[:,:2] = poses[:,:2] @ rot(scene.yaw).T
            poses[:,2] += scene.yaw
            self.assertEqual(sweep(scene, poses, True), "CLEAR")
            # At cruising speed the range cap (computed from a NumPy norm)
            # can be the active limit. The command verifier accepts native scalars.
            local = Local(vmax=.60)
            local.prev[:] = [.25, sign*.1]
            close = target * (1.72 / np.linalg.norm(target))
            limited = local.decide(scene, np.zeros(3), .1, close, np.zeros(2),
                                   close[None,:], [0.,0.,0.])
            self.assertEqual(limited.get("aim62"), "PASSAGE", limited)
            self.assertTrue(all(type(q) is float for q in limited["cmd"]))
            # A farther partition across the passage requires global replanning.
            old = scene.occ.copy()
            wall = np.linspace([1.4,-1.], [1.4,1.], 121) @ rot(scene.yaw).T
            scene.occ[tuple(scene.cells(wall).T)] = True
            scene.hits = np.vstack((scene.hits, wall))
            self.assertNotEqual(run().get("aim62"), "PASSAGE")
            scene.occ[:] = old
            scene.hits = scene.hits[:-len(wall)]
            scene.hits = np.vstack((scene.hits, rot(scene.yaw) @ [.56,0.]))
            self.assertNotEqual(run().get("aim62"), "PASSAGE")

    def test_identity_distinguishes_persistent_lower_side_box(self):
        from tests60 import subject
        from edge60 import EdgeReview
        def check(score=.04, relation="NO_SEPARATE_DEPTH", support=0, center=False):
            review = EdgeReview()
            for i in range(1,4):
                r = subject()
                r.update(seq=i, t_s=i*.1, x_m=1.98, y_m=.82, status="OK", track_ids=[7,51])
                r["identity"]["trajectory40"] = dict(reason="NO_PREVIOUS")
                q = r["overlap_review"]["raw"][1]
                q.update(track_id=51, box=[135,410,410 if center else 321,613],
                         confidence=.44, target_cos=score, score=score)
                r["identity"]["candidates"].append(dict(id=51, box=q["box"], combined_cos=score))
                r["people39"] = dict(target=dict(support=450), others=[
                    dict(index=1, track=51, status="INSUFFICIENT_UNIQUE", support=support,
                         relation=relation)])
                review.apply(r)
            return r["identity_check"]
        self.assertEqual(check(), "DISTINCT")
        for change in (dict(score=.52),dict(relation="FOREGROUND"),dict(center=True),
                       dict(support=52)):
            self.assertEqual(check(**change), "TARGET_OVERLAP")

    def test_overlap_geometry_rejects_nearer_or_competing_person(self):
        from tests60 import subject
        from edge60 import EdgeReview
        def check(extended=False, lo=3.50, side=-.28, rival=.15, inside=.56):
            review = EdgeReview()
            for i in (1, 2):
                r = subject()
                r.update(seq=i, t_s=i*.1, status="OK", x_m=3.6, y_m=0.)
                r["identity"]["trajectory40"] = dict(reason="CONTINUOUS", used=True,
                                                     track=7, continuation=True, iou=.91)
                r["identity"]["candidates"][0].update(
                    combined_cos=.95, anchor_cos=.95, recent_cos=.95)
                q = r["overlap_review"]["raw"][1]
                q.update(box=[448,240,582,612], confidence=.14, score=rival)
                r["people39"] = dict(target=dict(x_m=3.6, y_m=0., lo_m=3.45, hi_m=3.72, support=450),
                    others=[dict(index=1, status="OK", relation="UNRESOLVED", support=50,
                                 x_m=3.63, y_m=side, lo_m=lo, hi_m=3.8)])
                if extended:
                    r["people39"] = dict(reason="NO_UNIQUE_TARGET", others=[])
                    q.update(box=[249,100,502,1020], mask_inside64=inside, mask_iou63=.55,
                             target_cos=.42)
                review.apply(r)
            return r["identity_check"]
        self.assertEqual(check(), "DISTINCT")
        self.assertEqual(check(extended=True), "DISTINCT")
        for options in (dict(lo=2.7), dict(side=-.09), dict(rival=.80),
                        dict(extended=True, inside=.8), dict(extended=True, rival=.88)):
            self.assertEqual(check(**options), "TARGET_OVERLAP")

    def test_departure_reaches_final_command(self):
        from tests57 import scanframe, settings, make_row
        from follow56 import Follow
        def run(speed):
            follow = Follow(settings(), .86, max_forward=.60)
            for i in range(1, 22):
                row, world = scanframe(i)
                d = 2.10 + (speed-.20)*.1*(i-21)
                row.update(make_row(i, d=d))
                row.update(y_m=0., x_m=d, bearing_deg=0.)
                world.diag["odom30"] = row["path"]["odom30"] = [.02*i, 0., 0.]
                p = follow.step(row, world)
            return row["motion46"]["departing64"], p["cmd"][0]
        stationary, base = run(0.)
        receding, fast = run(.55)
        self.assertEqual(stationary, 0.)
        self.assertGreater(receding, .45)
        self.assertGreater(fast, base + .08)
        self.assertLessEqual(fast, .60)

    def test_review_requires_separate_evidence_for_each_box(self):
        from tests60 import subject
        from edge60 import EdgeReview
        def check(fragment, relation="NO_SEPARATE_DEPTH", step=1, rival=.1):
            review = EdgeReview()
            for i in (1, 1+step):
                r = subject()
                r.update(seq=i, t_s=i*.1, status="OK", x_m=2., y_m=0.)
                r["identity"]["trajectory40"] = dict(reason="NO_PREVIOUS")
                raw = r["overlap_review"]["raw"]
                if fragment:
                    raw[1].update(box=[230, 435, 311, 580], confidence=.20)
                    r["people39"] = dict(target=dict(support=820),
                                         others=[dict(index=1, status="SPARSE", relation=relation)])
                else:
                    r["detector_count"] = 3
                    raw[1].update(box=[10, 40, 115, 560], score=rival)
                    r["identity"]["candidates"][0].update(
                        combined_cos=.56, anchor_cos=.56, recent_cos=.56)
                    raw[0]["score"] = .56
                    raw.append(dict(box=[178,102,501,700], confidence=.19,
                                    mask_iou63=.88, target_cos=.92, score=.57))
                    r["people39"] = dict(reason="NO_UNIQUE_TARGET", others=[])
                review.apply(r)
            return r["identity_check"]
        for fragment in (True, False):
            self.assertEqual(check(fragment), "DISTINCT")
            self.assertEqual(check(fragment, step=2), "TARGET_OVERLAP")
        self.assertEqual(check(True, "FOREGROUND"), "TARGET_OVERLAP")
        self.assertEqual(check(False, rival=.55), "TARGET_OVERLAP")

    def test_integer_components_preserve_groups_and_order(self):
        from unittest.mock import patch
        import strict32
        if strict32._labels64 is None:
            self.skipTest("optional C++ acceleration unavailable")
        rng = np.random.default_rng(115528)
        for width in (50, 180, 300, 800, 3500):
            xyz = rng.integers(-width, width+1, (2500,3), dtype=np.int32)
            xs = np.array([-81,-41,0,40,81,122,162,203], dtype=np.int32)
            xyz[:len(xs)] = np.c_[xs, xs*0+4000, xs*0]
            points = np.c_[xyz, xyz[:,2], np.ones(len(xyz),np.int32)]
            points[100:120] = points[120:140]
            with patch.object(strict32,"_labels64",None):
                expected = list(strict32.components32(points))
            with patch.object(strict32,"voxel_labels",side_effect=AssertionError("fallback")):
                actual = list(strict32.components32(points))
            self.assertEqual([q.tobytes() for q in expected], [q.tobytes() for q in actual])

    def test_local_extent_and_fit_quantiles_are_equivalent(self):
        from terrain612 import finite_local
        from geometry42 import _percentiles64
        for dtype in (np.float32, np.float64):
            p = np.array([[2.61,0,0],[0,-2.61,0],[0,0,1.60],[0,0,np.inf],[0,np.nan,1],[1,1,1]], dtype)
            ref = np.isfinite(p).all(1) & (np.abs(p) < [2.61,2.61,1.60]).all(1)
            np.testing.assert_array_equal(finite_local(p),ref)
        for n in (100,101,1000,15001):
            a = np.random.default_rng(n).normal(size=n)
            levels = (2,5,95,98)
            np.testing.assert_array_equal(_percentiles64(a,*levels),np.percentile(a,levels))

    def test_wait_still_reports_the_actual_stop(self):
        from field56 import cue
        from tests50 import Integration56
        h = Integration56()
        h.setUp()
        h.send(12)
        h.guard.stop("FRAME_STALE", release=False)
        self.assertEqual(h.guard.settling_for64, "FRAME_STALE")
        state = dict(active=True, why=h.guard.reason(), settling_for64=h.guard.settling_for64)
        self.assertEqual(cue(dict(follow6=dict(why="NAV_DRIVE")), state)[0],
                         "WAIT STILL / FRAME_STALE")

    def test_bypass_settles_only_before_translation(self):
        from tests57 import scanframe, settings
        from recovery57 import Search
        from tune63 import BYPASS_SPEED

        r, g = scanframe(12, state="LOST")
        r.update(detector_count=0, identity={})
        scene = Scene(np.zeros((N,N), bool), np.ones((N,N), bool), rear=True)
        search = Search(settings(), step=True)
        g.diag["odom30"] = [0., 0., 0.]
        search.bypass = (np.zeros(2), 0., 1., .1, 1)
        diag = {}
        def step(gyro):
            g.twist = (.09, 0., gyro)
            return search.pass_obstacle(r, g, scene, diag)
        self.assertIsNone(step(.06))
        self.assertEqual(diag["phase"], "BYPASS_SETTLE")
        self.assertIsNone(step(.06))
        self.assertEqual(step(.01)[0], "BYPASS")
        self.assertEqual(step(.06)[1], [BYPASS_SPEED, 0., 0.])
        g.diag["odom30"][2] = .09
        self.assertIsNone(step(.06))
        self.assertEqual(diag["phase"], "BYPASS_DEVIATION")

    def test_rejected_tighter_curve_keeps_previous_clear_tangent(self):
        from nav50 import gentler_turn
        self.assertAlmostEqual(gentler_turn(.18, .09, lambda w: w <= .095), .09)
        self.assertEqual(gentler_turn(.18, .09, lambda w: False), 0.)
        self.assertEqual(gentler_turn(.18, -.09, lambda w: True), 0.)
        self.assertEqual(gentler_turn(-.18, -.09, lambda w: abs(w)<.06), 0.)

    def test_secondary_background_tail_uses_shared_torso(self):
        from depth43 import estimate
        mask = np.zeros((1080,1920), np.uint8)
        mask[245:545,930:1020] = 1
        d = np.r_[np.linspace(2.,2.15,500),np.linspace(2.17,3.,180)]
        pts = np.c_[d, d*.01, d*0]
        uv = np.c_[np.full(len(d),975),315+np.arange(len(d))%135]
        primary = uv.copy()
        primary[500:,0] = 920
        def check(prior):
            pair = np.arange(len(d)),pts,primary,uv
            return estimate(None, mask, prior37=prior, projected39=pair, review_wide=True)[0]
        self.assertEqual(check(None)["status"], "WIDE_DEPTH")
        self.assertEqual(check((2.,0.,.1))["status"], "OK")
        self.assertEqual(check((3.,0.,.1))["status"], "WIDE_DEPTH")
        pts[-1,0] = 1.1
        self.assertNotEqual(check((2.,0.,.1))["status"], "OK")

    def test_weak_upper_fragment_requires_mask_and_exclusive_depth(self):
        from tests60 import subject
        from edge60 import resolve_small, measure_duplicate_masks
        from copy import deepcopy
        r = subject()
        r.update(status="OK")
        r["identity"]["trajectory40"] = dict(used=True, continuation=True, track=7, iou=.9)
        q = r["overlap_review"]["raw"][1]
        q.update(box=[259,106,491,330], confidence=.25)
        r["people39"] = dict(target=dict(support=300), others=[
            dict(index=1, relation="NO_SEPARATE_DEPTH", status="INSUFFICIENT_UNIQUE", support=1)])
        self.assertFalse(resolve_small(deepcopy(r)))
        m = np.zeros((1080,1920), np.uint8)
        m[100:700,250:500] = 1
        other = np.zeros_like(m)
        other[106:330,259:491] = 1
        measure_duplicate_masks(r,[m,other])
        self.assertTrue(resolve_small(deepcopy(r)))
        for k,v in (("confidence",.5), ("score",.8), ("mask_inside64",.3)):
            bad = deepcopy(r)
            bad["overlap_review"]["raw"][1][k] = v
            self.assertFalse(resolve_small(bad))
        r["people39"]["others"][0]["relation"] = "FOREGROUND"
        self.assertFalse(resolve_small(r))


class Latency63(unittest.TestCase):
    def test_density_reuses_only_original_near_and_low_points(self):
        from follow17 import RecordedBank
        from core16 import static_scan
        from returns14 import keys
        from tests17 import fixture
        bank = RecordedBank()
        points = np.vstack([fixture(), np.tile([[.15, .0, .0], [.38, .08, .0]], (240,1))])
        *_, hot, idx, body, edges = static_scan(points, bank)
        self.assertTrue(np.array_equal(hot[idx], np.isin(keys(points[idx]), bank.excessive(points))))

    def test_clipped_edges_preserve_every_pixel(self):
        import cv2
        from preview50 import paint_edges63
        pixels = np.random.default_rng(63).integers(-5, 40, (100, 2), dtype=np.int32)
        old = np.zeros((30, 35, 3), dtype=np.uint8)
        new = old.copy()
        for x, y in pixels:
            cv2.rectangle(old, (x-1,y-1), (x+1,y+1), (23,45,209), -1)
        paint_edges63(new, pixels, (23,45,209))
        np.testing.assert_array_equal(old, new)

    def test_components_match_reference_on_sparse_and_dense_scans(self):
        from strict32 import pair_components
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        random = np.random.default_rng(63)
        for n, edges in [(50,0),(700,300),(800,820),(6000,6200),(2000,26000)]:
            pairs = random.integers(0,n,(edges,2))
            graph = csr_matrix((np.ones(edges, bool),pairs.T), shape=(n,n))
            count, labels = connected_components(graph, directed=False)
            actual, result = pair_components(n,pairs)
            self.assertEqual(actual, count)
            np.testing.assert_array_equal(labels, result)

    def test_expired_drive_only_keeps_checked_geometry(self):
        from follow56 import Follow
        from person6 import settings
        f = Follow(settings(), .86)
        s = Scene(np.zeros((N,N), bool), np.ones((N,N), bool))
        local = f.nav.local
        def drive(t, target):
            return local.decide(s, np.zeros(3), t, np.array(target), np.zeros(2),
                                np.empty((0, 2)), np.zeros(3))
        self.assertEqual(drive(.1, [2.,0.])["result"], "FOUND")
        def expire():
            p = dict(why="NAV_DRIVE", valid=True, cmd=[.20,0.,0.])
            f.expire63(p, pure=True)
            self.assertFalse(p["valid"])
            self.assertEqual(p["cmd"], [0.,0.,0.])
            self.assertEqual(p["why"], "PROCESS_STALE")
            self.assertFalse(local.prev.any())
        expire()
        self.assertEqual(drive(.2, [2.,0.])["result"], "REUSED")
        expire()
        self.assertEqual(drive(.3, [1.98,.35])["result"], "FOUND")
        expire()
        s.hits = np.array([[.78,.12]])
        self.assertNotEqual(drive(.4, [1.98,.35]).get("result"), "REUSED")
        local.route = np.zeros((3,3))
        f.expire63(dict(why="NAV_DRIVE",valid=True,cmd=[.2,0,0]), pure=False)
        self.assertIsNone(local.route)

    def test_display_load(self):
        from preview50 import compact_display63
        self.assertFalse(compact_display63(95, 3, 195))
        self.assertTrue(compact_display63(159, 32, 259))
        self.assertTrue(compact_display63(100, 30, 200))
        self.assertTrue(compact_display63(108, 5, 308))

    def test_detect_ahead_has_no_identity_side_effects(self):
        from vision45 import Vision45
        from unittest.mock import MagicMock
        v = Vision45.__new__(Vision45)
        v.cfg = dict(imgsz=640, min_conf=.1)
        v.device = "cpu"
        v.model, v.mot, v.encoder = MagicMock(), MagicMock(), MagicMock()
        result = v.model.predict.return_value[0]
        boxes = result.boxes.cpu.return_value.numpy.return_value
        boxes.cls = boxes.conf = np.empty(0)
        boxes.xyxy = []
        result.masks = None
        frame = np.zeros((6,6,3), np.uint8)
        ready = v.detect63(frame, 512)
        v.mot.update.assert_not_called()
        v.encoder.assert_not_called()
        v(frame, imgsz=512, detected63=ready)
        v.model.predict.assert_called_once()
        v.mot.update.assert_called_once()
        for image, size in [(frame.copy(),512),(frame,640)]:
            with self.assertRaisesRegex(ValueError, "MIXED_IMAGE"):
                v(image, imgsz=size, detected63=ready)
        v.mot.update.assert_called_once()


class SearchQwen63(unittest.TestCase):
    def setUp(self):
        from tests50 import VisualTests
        from unittest.mock import patch
        from types import SimpleNamespace
        self.v = VisualTests()
        self.v.setUp()
        self.addCleanup(self.v.doCleanups)
        self.t = self.v.t
        self.t.auto57 = True
        self.reply = ("select", 25)
        self.t.lock.client = SimpleNamespace(recover=lambda *args: self.reply)
        self.depth = patch("person53.estimate", side_effect=lambda *a: (self.v.metric.copy(),None,None))
        self.depth.start()
        self.addCleanup(self.depth.stop)
        self.v.push(2,309)
        self.push(3, None)

    def push(self, n, tid=25, cosine=.42):
        row = dict(seq=n, task=1, t_s=n/10, fresh_reid63=True)
        people = []
        if tid:
            p = self.v.person(309)
            p.tid = tid
            p.feat = np.array([cosine, (1-cosine**2)**.5])
            people.append(p)
        self.v.v.n_detected = len(people)
        self.t.update(row,self.v.image,self.v.v,people,np.empty((0,3)),n/10)
        return row

    def send(self):
        for n in (11,12,13):
            row = self.push(n)
        self.assertEqual(row['state'], 'LOST')
        self.assertEqual(row['qwen_requests'], 1)
        self.assertEqual(row['qwen_recover63']['result'], 'SENT')
        self.t.recovery63.pending.result(timeout=2)

    def test_low_recent_with_unique_match_needs_new_scan(self):
        self.send()
        row = self.push(14)
        self.assertEqual((row['state'],row['target_id'],row['status']),
                         ('REBOUND',25,'RECHECK_NEXT_SCAN'))
        self.assertNotIn('range_m',row)
        self.assertEqual(self.push(15)['state'],'TRACK')
        self.assertEqual(self.t.lock.calls,1)

    def test_changed_candidate_does_not_take_over(self):
        self.send()
        self.assertIsNone(self.push(14,26)['target_id'])
        self.assertEqual(self.t.lock.tid,1)

    def test_ambiguous_does_not_replace_target_or_repeat(self):
        self.reply = ('ambiguous',None)
        self.send()
        self.assertIsNone(self.push(14)['target_id'])
        for n in range(15,60):
            self.push(n)
        self.assertEqual(self.t.lock.calls,1)
        self.assertEqual(self.t.lock.tid,1)

    def test_none_is_not_permission_to_select_the_only_person(self):
        self.reply = ('none',None)
        self.send()
        row = self.push(14)
        self.assertIsNone(row['target_id'])
        self.assertEqual(row['qwen_recover63']['result'],'NONE')

    def test_multiple_candidates_require_distinct_live_match(self):
        a,b = self.v.person(309),self.v.person(309, x=240)
        a.tid,b.tid = 25,31
        a.feat = np.array([.42, np.sqrt(1-.42**2)])
        b.feat = a.feat.copy()
        self.v.v.n_detected = 2
        self.v.v.overlap_review = dict(raw=[
            dict(track_id=p.tid,box=list(p.box),confidence=.9) for p in [a,b]])
        for n in (11,12,13,14):
            row = dict(seq=n,task=1,t_s=n/10,fresh_reid63=True)
            self.t.update(row,self.v.image,self.v.v,[a,b],np.empty((0,3)),n/10)
            if n == 13:
                self.assertEqual(row['qwen_recover63']['ids'],[25,31])
                self.t.recovery63.pending.result(timeout=2)
        self.assertEqual(row['qwen_recover63']['result'],'SNAPSHOT_CONFLICT')
        self.assertIsNone(row['target_id'])

    def test_bad_depth_cannot_rebind(self):
        self.send()
        self.v.metric['status'] = 'NO_RANGE'
        self.assertIsNone(self.push(14)['target_id'])
        self.assertEqual(self.t.lock.tid,1)
        self.v.metric['status'] = 'OK'
        self.assertEqual(self.push(15)['state'],'REBOUND')
        self.assertEqual(self.t.lock.calls,1)

    def test_expired_response_is_not_a_new_target(self):
        self.send()
        self.t.recovery63.started -= 7.
        row = self.push(14)
        self.assertEqual(row['qwen_recover63']['result'],'STALE_REPLY')
        self.assertIsNone(row['target_id'])

    def test_reused_id_with_different_appearance_is_rejected(self):
        self.send()
        row = self.push(14,25,-.97)
        self.assertEqual(row['qwen_recover63']['result'],'SNAPSHOT_CONFLICT')
        self.assertEqual(self.t.lock.tid,1)

    def test_no_candidate_or_disabled_never_uploads(self):
        for n in range(4,20):
            self.push(n,None)
        self.t.qwen_recover = False
        for n in range(20,45):
            self.push(n)
        self.assertEqual(self.t.lock.calls,0)

    def test_new_task_discards_pending_reply_and_reference(self):
        self.send()
        self.t.clear("")
        self.assertIsNone(self.t.recovery63.reference)
        self.assertIsNone(self.t.recovery63.pending)
        self.assertEqual(self.push(14)['state'],'PAUSED')

    def test_recovery_request_sends_crops_and_strictly_parses_id(self):
        from unittest.mock import patch
        from follow.selection import Qwen
        import base64, cv2
        with patch.dict("os.environ", DASHSCOPE_API_KEY="offline",
                        DASHSCOPE_BASE_URL="https://example.invalid"), \
             patch("follow.selection.requests.post") as post:
            self.t.lock.client = Qwen(dict(model="test",timeout_s=6,base_url="https://example.invalid"))
            post.return_value.json.return_value = dict(choices=[dict(message=dict(
                content='{"status":"select","target_id":25}'))])
            self.send()
            content = post.call_args.kwargs['json']['messages'][0]['content']
            self.assertEqual([x["type"] for x in content],["image_url","image_url","text"])
            for part in content[:2]:
                jpg = base64.b64decode(part['image_url']['url'].split(',')[1])
                self.assertEqual(cv2.imdecode(np.frombuffer(jpg,np.uint8),1).shape[:2],(309,80))
            self.assertEqual(self.push(14)['state'],'REBOUND')
            post.return_value.json.return_value = dict(choices=[dict(message=dict(
                content='{"status":"select","target_id":77}'))])
            with self.assertRaises(ValueError):
                self.t.lock.client.recover("follow",self.v.image,{25:self.v.image})

    def test_late_reply_loses_to_local_confirmation(self):
        self.send()
        for n in range(14,17):
            row = self.push(n,26,.91)
        self.assertEqual(row['state'],'REBOUND')
        self.assertEqual(row['target_id'],26)
        self.assertIsNone(self.t.recovery63.pending)

    def test_timeout_does_not_stop_search(self):
        def fail(*args):
            raise TimeoutError()
        self.t.lock.client.recover = fail
        for n in range(11,14):
            self.push(n)
        with self.assertRaises(TimeoutError):
            self.t.recovery63.pending.result(timeout=2)
        row = self.push(14)
        self.assertEqual(row['state'],'LOST')
        self.assertEqual(row['qwen_recover63']['result'],'API_ERROR')
        self.assertIsNone(row['api_error'])

    def test_local_recovery_never_waits_for_qwen(self):
        for n in range(11,14):
            row = self.push(n,25,.50)
            if n < 13:
                self.assertEqual(row['state'],'CONFIRM')
        self.assertEqual(row['state'],'REBOUND')
        self.assertEqual(self.t.lock.calls,0)

    def test_fluctuating_score_can_still_request_review(self):
        for n, score in enumerate((.49,.51,.49),11):
            row = self.push(n,25,score)
        self.assertEqual(row['state'],'LOST')
        self.assertEqual(row['qwen_requests'],1)
        self.t.recovery63.pending.result(timeout=2)
        self.assertEqual(self.push(14)['state'],'REBOUND')


class RecentIdentity63(unittest.TestCase):
    def setUp(self):
        from tests50 import VisualTests
        self.v = VisualTests()
        self.v.setUp()
        self.addCleanup(self.v.doCleanups)
        self.lock = self.v.t.lock
        self.lock.status = "LOST"
        self.lock.anchor = np.array([0., 1.])
        self.lock.recent = np.array([1., 0.])

    def test_return_after_turn_uses_recent_then_rechecks(self):
        rows = [self.v.new_id(i, h=309) for i in range(91, 95)]
        self.assertEqual([r["state"] for r in rows], ["CONFIRM", "CONFIRM", "REBOUND", "TRACK"])
        self.assertEqual(rows[-1]["target_id"], 4)
        self.assertEqual(rows[-1]["identity"]["reference63"], "RECENT")
        self.assertEqual(rows[-1]["identity_check"], "SINGLE")
        self.assertEqual(rows[-1]["status"], "OK")

    def test_initial_match_cannot_promote_a_weak_recent_match(self):
        self.lock.anchor = np.array([1., 0.])
        self.lock.recent = np.array([.499, np.sqrt(1.-.499**2)])
        for i in range(91, 96):
            r = self.v.new_id(i, h=309)
            self.assertEqual(r["state"], "LOST")
            self.assertEqual(r["identity"]["reason"], "LOW_RECENT")
        self.assertEqual(self.lock.tid, 1)

    def test_close_recent_rival_resets_votes(self):
        a, b = self.v.person(309), self.v.person(309, x=400)
        a.tid, b.tid = 7, 9
        b.feat = np.array([.95, np.sqrt(1.-.95**2)])
        self.lock.step(self.v.image, [a], 9.)
        self.assertEqual(self.lock.status, "CONFIRM")
        self.lock.step(self.v.image, [a, b], 9.1)
        self.assertEqual(self.lock.status, "UNCERTAIN")
        self.assertEqual(self.lock.hits, 0)
        self.assertEqual(self.lock.tid, 1)
        self.assertTrue(np.array_equal(self.lock.recent, [1., 0.]))

    def test_full_return_uses_recent_even_in_legacy_trace(self):
        from recovery57 import plausible
        p = dict(id=7, gate="ELIGIBLE", confidence=.9, box=[500, 80, 800, 720],
                 anchor_cos=.439, recent_cos=.896, combined_cos=.69035)
        r = dict(identity=dict(candidates=[p]), detector_count=1)
        self.assertIs(plausible(r, p["box"], self.lock.cfg), p)
        r["identity"]["candidates"].append(dict(p, id=9, recent_cos=.85, combined_cos=.52))
        r["detector_count"] = 2
        self.assertIsNone(plausible(r, p["box"], self.lock.cfg))

    def test_recovery_can_bypass_feature_cache(self):
        from unittest.mock import MagicMock
        from vision45 import Vision45
        v = Vision45.__new__(Vision45)
        v.cfg = dict(imgsz=640, min_conf=.1, reid_every=3)
        v.device = "cpu"
        v.model = MagicMock()
        result = v.model.predict.return_value[0]
        boxes = result.boxes.cpu.return_value.numpy.return_value
        boxes.__len__.return_value = 1
        boxes.cls = np.array([0])
        boxes.conf = np.array([.9])
        boxes.xyxy = [[0, 0, 5, 5]]
        boxes.__getitem__.return_value = boxes
        result.masks.data.cpu.return_value.numpy.return_value = np.ones((1, 6, 6))
        result.names = {0: "person"}
        v.encoder = MagicMock(return_value=np.zeros(256))
        v.mot = MagicMock()
        for force in (False, False, True, True, True):
            v(np.zeros((6, 6, 3)), force_reid=force)
        self.assertEqual(v.encoder.call_count, 4)
        self.assertEqual(v.single_raw64, dict(box=[0,0,5,5], confidence=.9))
        # Two proposals now match only the first of the two cached crops.
        boxes.__len__.return_value = 2
        boxes.cls = np.array([0,0])
        boxes.conf = np.array([.8,.2])
        boxes.xyxy = [[0,0,5,5], [0,0,5,5]]
        result.masks.data.cpu.return_value.numpy.return_value = np.ones((2,6,6))
        v._prev_boxes = [(0,0,5,5), (4,4,6,6)]
        v._prev_feat = np.ones((2,256))
        v(np.zeros((6,6,3)))
        self.assertEqual(v.encoder.call_count, 6)
        self.assertIsNone(v.single_raw64)


class ReferenceMap63(unittest.TestCase):
    def test_raw_surface_still_reaches_obstacle_map_after_ten_scans(self):
        import struct, tempfile
        from unittest.mock import patch
        from tests17 import fixture, packet, sample
        from follow17 import Perception
        from reference63 import HeadCheck
        from map47 import Rolling
        points = fixture()
        y, z = np.meshgrid(np.linspace(-.08, .08, 40), np.linspace(-.04, .12, 40))
        surface = np.c_[np.full(y.size, .525), y.ravel(), z.ravel()]
        with tempfile.TemporaryDirectory() as tmp, patch("time.monotonic") as clock:
            proc = Perception(Path(tmp))
            proc.bank.head_check63 = HeadCheck(proc.bank)
            proc.ground.online = Rolling(pose_only=True)
            with proc.states.path.open("w") as log:
                for i in range(20):
                    cloud = points if i < 10 else np.vstack((points, surface))
                    buf = packet(cloud, np.linspace(-.1, 0., len(cloud)), seconds=50+i//10)
                    buf = buf[:8] + struct.pack("<I", (i%10)*100000000) + buf[12:]
                    t = 20 + i*.1
                    clock.return_value = t + .04
                    for k in range(-23 if not i else -1, 4, 2):
                        print(json.dumps(sample(t+.01*k)), file=log)
                    log.flush()
                    args = (buf, 50000000000+i*100000000, t, [])
                    if i < 9:
                        with self.assertRaisesRegex(ValueError, "WAIT_STILL_REF"):
                            proc.frame(*args, seq=i+1)
                        continue
                    proc.capture_walls63 = i >= 10
                    env = proc.frame(*args, seq=i+1)
                    self.assertEqual(hasattr(env,"wall_input63"), i >= 10)
                    d = env.diag
                    self.assertNotIn("_points32", d)
                    if i == 19:
                        from wall_samples63 import WallSamples
                        capture = WallSamples(Path(tmp)/"report",live=False)
                        capture.add(env,i+1,t)
                        with np.load(next(capture.folder.glob("*.npz"))) as data:
                            np.testing.assert_array_equal(data["points"], env.wall_input63)
                            self.assertEqual(np.asarray(data["plane"]).shape,(3,))
                            self.assertEqual(data["cdr"].tobytes(),buf)
                            self.assertEqual(len(data["ring"]),len(data["points"]))
                            np.testing.assert_allclose(data["timestamp"],np.linspace(-.1,0.,len(cloud))[data["source"]])
                            self.assertEqual(data["origin"].shape,(len(data["points"]),3))
                            np.testing.assert_array_equal(data["occupied"],env.occupied)
                    self.assertEqual(d["map47"]["epoch"], 1)
                    if i >= 10:
                        self.assertLess(d["anchor_match"], .8)
                        self.assertTrue(d["anchor_review63"]["accepted"])
                        self.assertEqual(bool(d["evidence19"]["confirmed"]), i == 19)

    def test_frozen_display_uses_only_old_layers_and_shows_stop(self):
        from layers60 import DisplayMap
        from preview50 import draw_map
        from tests57 import scanframe
        from field56 import cue
        r, g = scanframe(3, state="LOST")
        r["nav50"] = dict(edges=[[1., .5]], route=[[0., 0.], [2., 0.]])
        display = DisplayMap()
        self.assertIsNone(display.update(r))
        lost = dict(seq=5, task=1, t_s=r["t_s"]+.2, state="LOST",
                    follow6=dict(why="SELF_REF_UNCERTAIN"),
                    path=dict(status="SELF_REF_UNCERTAIN", registered=False),
                    nav50=dict(mode="SELF_REF_UNCERTAIN", cmd=[0., 0., 0.]))
        last = display.update(lost)
        self.assertEqual(last["seq"], 3)
        self.assertNotIn("nav50", last)
        self.assertNotIn("map17", lost)
        hud = np.zeros((720, 1280, 3), np.uint8)
        draw_map(hud, lost, last)
        panel = hud[313:647, 12:346]
        self.assertGreater(np.count_nonzero((panel == [84, 94, 23]).all(2)), 1000)
        self.assertFalse((panel == [133, 237, 46]).all(2).any())
        self.assertIn("SELF CHECK", cue(lost, dict(why="LOST"))[0])
        self.assertIsNone(display.update(dict(lost, task=2)))

    def test_extra_returns_are_not_self_and_missing_reference_still_stops(self):
        from tests17 import fixture
        from follow17 import RecordedBank
        from core16 import before_motion, FixedSupport, static_scan
        from reference63 import HeadCheck
        bank, fixed = RecordedBank(), FixedSupport()
        raw = fixture()
        # Dense non-reference surface in the old rectangular anchor window.
        block = np.tile([.525, .015, .065], (1800, 1))
        def scan(xyz):
            prep = static_scan(xyz, bank)
            return before_motion(xyz, None, 0., [], bank, fixed, prepared=prep)
        mixed = np.vstack((raw, block))
        self.assertFalse(scan(mixed)[3]["registered"])
        bank.head_check63 = HeadCheck(bank)
        own, _, _, note = scan(mixed)
        self.assertTrue(note["registered"], note)
        self.assertLess(note["anchor_match"], .80)
        self.assertFalse(own[-len(block):].any())
        self.assertFalse(scan(block)[3]["registered"])
        # A large count concentrated on one matched ray is insufficient.
        narrow = np.tile(raw[0], (2000, 1))
        self.assertFalse(scan(np.vstack((narrow, block)))[3]["registered"])

    def test_unverified_map_pose_only_does_not_write_or_authorize(self):
        from tests57 import scanframe, settings
        from follow56 import Follow
        from recovery57 import Search
        from reference63 import hold_pose
        from ground21 import GroundMemory
        from map47 import Rolling
        from tests17 import sample
        online = GroundMemory()
        online.online = Rolling(pose_only=True)
        controller = Follow(settings(), .86)
        search = Search(settings())
        for k in range(1, 4):
            r, g = scanframe(k, state="LOST")
            g.diag["state_t"] = r["t_s"]
            online.online.update(g, np.zeros(3), r["t_s"], k)
            controller.step(r, g, search=search)
        nav = controller.nav
        stamps = nav.grid.stamps.copy()
        self.assertTrue(np.isfinite(stamps).any())
        for k in range(4, 274):
            r, g = scanframe(k, state="LOST")
            t = r["t_s"]
            pose = hold_pose(online, sample(t), .01, k, t, r["stamp_ns"])
            self.assertEqual(pose["map47"]["epoch"], 1)
            r["path"] = dict(status="SELF_REF_UNCERTAIN", registered=False, pose_only63=pose)
            r.pop("map17")
            p = controller.step(r, None, "SELF_REF_UNCERTAIN", search=search)
            self.assertEqual(p["why"], "SELF_REF_UNCERTAIN")
            self.assertFalse(p["valid"] or any(p["cmd"]))
            self.assertIsNone(nav.scene56)
            self.assertNotIn("rear58", r)
        np.testing.assert_array_equal(nav.grid.stamps, stamps)
        r, g = scanframe(274, state="LOST")
        r["map17"]["floor"] = []
        controller.step(r, g, search=search)
        self.assertTrue(nav.scene56.history63.any())
        r, g = scanframe(275, state="LOST")
        r["path"]["map47"] = dict(epoch=2, reset="POSE_JUMP")
        r["map17"]["floor"] = []
        controller.step(r, g, search=search)
        self.assertFalse(nav.scene56.history63.any())

    def test_pose_gap_or_invalid_imu_cannot_bridge(self):
        from reference63 import hold_pose
        from ground21 import GroundMemory
        from map47 import Rolling
        from tests17 import sample
        memory = GroundMemory()
        memory.online = Rolling(pose_only=True)
        hold_pose(memory, sample(1.), .01, 1, 1., 1000000000)
        self.assertIsNone(hold_pose(memory, sample(1.1), .07, 2, 1.1, 1100000000))
        p = hold_pose(memory, sample(2.), .01, 3, 2., 2000000000)
        self.assertEqual(p["map47"]["reset"], "TIME_GAP")


class EnvironmentMap(unittest.TestCase):
    def setUp(self):
        from grid50 import Map
        self.grid = Map()

    def scan(self, t, x=0., floor=(), weak=(), reset=False, yaw=0.):
        empty = np.empty((0, 2))
        return self.grid.update(np.array([x, 0., yaw]), t, empty,
                                np.asarray(floor, float).reshape(-1, 2), empty, reset,
                                guard=np.asarray(weak, float).reshape(-1, 2))

    def test_ground_moves_from_front_to_rear_and_back_without_travel_cutoff(self):
        from path6 import MID
        strip = [(a * D, b * D) for a in range(15, 24) for b in range(-6, 7)]
        self.scan(1., floor=strip)
        self.scan(1.1, floor=strip)
        for i in range(1, 31):
            s = self.scan(1.1 + .1*i, x=i*D)
        from trail58 import Trail
        for x in (1.5, 1.3):
            s = self.scan(6.-x, x=x)
            self.assertTrue(s.known[M-10, M])
            self.assertTrue(s.floor63[MID-10, MID])
        s = self.scan(5., x=1.5)
        audit = {}
        self.assertTrue(Trail.coverage(s.history63, audit))
        self.assertEqual((audit['required_m'], audit['covered']), (.31, 88))
        s = self.scan(7., x=1.5, yaw=np.pi)
        self.assertTrue(s.floor63[MID+10, MID])
        self.assertTrue(s.history63[MID+10, MID])
        self.assertFalse(self.scan(92., x=1.5).history63.any())

    def test_revisit_outside_window_and_clear_epoch(self):
        self.scan(1., floor=[[0., 0.]])
        old = self.scan(1.1, floor=[[0., 0.]])
        for i in range(1, 66):
            self.scan(1.1+i/10, x=i*.1)
        self.assertTrue(self.scan(16.).history63.any())
        self.assertFalse(self.scan(17., reset=True).history63.any())
        self.assertTrue(old.history63.any())

    def test_warning_erases_votes_until_two_fresh_scans(self):
        floor = [[.5, 0.], [.51, 0.]]
        self.assertFalse(self.scan(1., floor=floor).history63.any())
        self.assertTrue(self.scan(1.1, floor=floor).history63.any())
        self.scan(1.2, floor=floor, weak=[[.55, 0.]])
        self.assertFalse(self.scan(1.3).floor63.any())
        self.assertFalse(self.scan(1.4, floor=floor).history63.any())
        self.assertTrue(self.scan(1.5, floor=floor).history63.any())

    def test_pose_validation_only_in_unified_mode(self):
        from map47 import Rolling
        from tests17 import world
        monitor = Rolling(pose_only=True)
        for i, x in enumerate((0., 0., .4), 1):
            g = world()
            g.diag.update(scan_ns=i*100000000)
            monitor.update(g, np.array([x, 0., 0.]), .1*i, i)
            self.assertNotIn("rear", g.diag["map47"])
        self.assertEqual(g.diag["map47"]["reset"], "POSE_JUMP")

    @staticmethod
    def full_scan(row, world):
        from fast59 import grid_record
        from follow17 import cells
        row["map17"] = grid_record(world, cells)
        row["path"]["map47"].pop("rear")

    def test_reverse_from_front_scans_only_and_same_recorded_layer(self):
        from tests58 import Checks58
        from layers60 import cells
        from path6 import MID
        from drive56 import verified
        h = Checks58()
        h.setUp()
        for i in range(-38, 1):
            h.feed(i*D, blocked=False, mut=self.full_scan)
            self.assertNotIn("rear58", h.r)
        p = h.feed(mut=self.full_scan)
        self.assertTrue(verified(p))
        self.assertEqual(p["why"], "BACKUP57")
        self.assertEqual(p["proof57"]["remaining"], .20)
        self.assertEqual(h.r["rear58"]["covered"], 88)
        s = h.h.controller.nav.scene56
        np.testing.assert_array_equal(cells(h.r)[3], np.argwhere(s.history63)-MID)
        self.assertFalse(s.history63.flags.writeable)
        self.assertFalse(s.floor63.flags.writeable)
        self.assertFalse(h.feed(mut=self.full_scan, weak=True)["valid"])
        self.assertEqual(h.r["rear58"]["reason"], "REAR_WEAK")

    def test_old_archive_and_replay_overlay_cannot_supply_blind_rear(self):
        from tests58 import Checks58
        h = Checks58()
        h.setUp()
        def old(row, world):
            self.full_scan(row, world)
            row["place57"] = dict(name="saved", epoch=1, walls=[],
                                  floor=[[i,j] for i in range(-16,0) for j in range(-8,9)])
            row["history63"] = "ignored"
        for _ in range(4):
            p = h.feed(mut=old)
        self.assertFalse(p["valid"])
        self.assertEqual(h.r["rear58"]["reason"], "NO_MAP_SUPPORT")
        self.assertEqual(h.r["usage57"]["rear_history"], 0)

    def test_perception_skips_duplicate_floor_caches(self):
        from tests47 import scan
        from map47 import Rolling
        from ground21 import GroundMemory
        memory = GroundMemory(online=True)
        memory.online = Rolling(pose_only=True)
        for i in range(1, 5):
            g = scan(memory, i)
        self.assertFalse(memory.rear30 or memory.past)
        self.assertTrue(g.diag["support21"]["pivot"])
        self.assertNotIn("rear", g.diag["map47"])


def cell(x, y):
    return (int(round(x / D)) + M, int(round(y / D)) + M)


def wall_rect(x0, x1, y0, y1, step=0.05):
    pts = []
    x = x0
    while x <= x1 + 1e-6:
        y = y0
        while y <= y1 + 1e-6:
            pts.append((x, y))
            y += step
        x += step
    return pts


def build_scene(walls):
    occ = np.zeros((N, N), bool)
    for x, y in walls:
        i, j = cell(x, y)
        if 0 <= i < N and 0 <= j < N:
            occ[i, j] = True
    return Scene(occ, np.ones((N, N), bool), yaw=0.0, rear=True)


class Guidance63(unittest.TestCase):
    def test_close_flank_preempts_turn_into_column(self):
        from boundary62 import approach
        from nav50 import Local

        for side in (-1, 1):
            scene = build_scene([])
            before = scene.occ.copy()
            group = dict(points=3800, count=3, sign=1, centre_mm=[600, side*450, 300],
                         cells=[[forward, side*lateral] for forward, lateral in
                                [(7, 5), (7, 6), (8, 6), (8, 7), (9, 7)]])
            approach(scene, {"path": {"evidence19": {"clusters": [group]}}})
            controller = Local()
            controller.prev[:] = [0.24, side*0.18]
            result = controller.decide(scene, np.zeros(3), 0.1,
                                       np.array([2.35, side*0.33]), np.zeros(2),
                                       np.empty((0, 2)), np.zeros(3))
            self.assertLess(side * result["cmd"][2], 0)
            np.testing.assert_array_equal(scene.occ, before)

    def test_person_detour_person_on_consecutive_scans(self):
        from nav50 import Local

        for side in (-1, 1):
            controller = Local()
            person = np.array([2.0, side * 0.65])
            pillar = [(forward, side * lateral) for forward, lateral in wall_rect(0.85, 1.15, 0.20, 1.30)]
            yaw = []
            for index, obstacles in enumerate(([], pillar, [])):
                result = controller.decide(
                    build_scene(obstacles), np.zeros(3), index * 0.1, person,
                    np.zeros(2), np.empty((0, 2)), np.zeros(3),
                )
                self.assertEqual(result.get("aim62") == "PERSON", not obstacles)
                yaw.append(side * result["cmd"][2])
            self.assertGreater(yaw[0], 0)
            self.assertLessEqual(yaw[1], 0)
            self.assertGreater(yaw[2], 0)

    def test_goal_anchors_current_person_not_prediction(self):
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool), yaw=0.0, rear=True)
        person = np.array([1.5, 0.2], float)
        expected = person - person / np.linalg.norm(person) * GAP
        for v in (np.array([0.0, 0.0]), np.array([1.8, 0.0]), np.array([0.0, 1.5])):
            goal, _ = guidance(s, person, v, np.empty((0, 2)), GAP)
            self.assertTrue(np.allclose(goal, expected), (v, goal, expected))

    def test_history_does_not_bias_cost(self):
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool), yaw=0.0, rear=True)
        person = np.array([1.5, 0.2], float)
        history = np.array([[1.2, 0.1], [1.3, 0.15], [1.4, 0.18]])
        _, cost = guidance(s, person, np.zeros(2), history, GAP)
        self.assertTrue(np.all(cost == s.cost))




class Strict63(unittest.TestCase):
    def test_sorted_integer_triplets_preserve_first_inverse_and_counts(self):
        from strict32 import unique_xyz
        rng = np.random.default_rng(364)
        for dtype in (np.int32, np.int64, np.float64):
            p = rng.integers(-500, 501, size=(21000,3)).astype(dtype)
            p[5000:15000] = p[:10000].copy()
            p[0] = [-32768,32767,-32768]
            if dtype==np.float64:
                p[10,1] += .01
            for points in (p, np.vstack((p, [1,65536,-100000]))):
                _, first, inv, count = np.unique(points, axis=0, return_index=True,
                                                 return_inverse=True, return_counts=True)
                got = unique_xyz(points)
                for x,y in zip(got,(first,inv,count)):
                    np.testing.assert_array_equal(x.reshape(-1),y.reshape(-1))

    def test_corner_short_face_and_density_swap(self):
        from geometry42 import surfaces42, basis, fit42

        for short_step, long_step in ((5, 25), (25, 5)):
            cloud = [(axis, 400, high, high, 1) for axis in range(200, 1001, long_step)
                     for high in range(100, 601, 25)]
            end = [(1000, side, high, high, 1) for side in range(400, 651, short_step)
                   for high in range(100, 601, 25)]
            self.assertIsNone(fit42(np.asarray(end), basis(None)))
            for order in (cloud + end, end + cloud):
                for axes in ([0, 1], [1, 0]):
                    points = np.array(order, float)
                    points[:, :2] = points[:, axes]
                    faces, residual = surfaces42(points, basis(None))
                    self.assertEqual(len(faces), 2)
                    self.assertEqual(len(residual), 0)

    def test_two_wall_corner_with_connected_outliers(self):
        corner = [(700, side, high, high, 1) for side in range(200, 1001, 20)
                  for high in range(100, 601, 25)]
        corner.extend((axis, 200, high, high, 1) for axis in range(700, 1501, 20)
                      for high in range(100, 601, 25))
        shelf = [(axis, side, 250, 250, 1) for axis in range(720, 1120, 20)
                 for side in range(220, 720, 20)]
        for returns in (corner, corner + shelf):
            occ, note = self.run10(np.asarray(returns, float))
            walls = [group for group in note["clusters"] if group["kind42"] == "WALL"]
            self.assertEqual(len(walls), 2)
            self.assertTrue(all(group["decision"] == "CONFIRMED" for group in walls))
            self.assertTrue(occ[self.cell32(0.7, 0.6)])
            self.assertTrue(occ[self.cell32(1.2, 0.2)])
            self.assertEqual(occ[self.cell32(0.9, 0.5)], len(returns) > len(corner))

    def test_sparse_tip_has_to_repeat_independently_of_dense_background(self):
        from strict32 import Strict32

        sensor = Strict32()
        core = np.array([(axis, 350, 180, 180, 1) for axis in range(500, 901, 2)])
        tip = np.array([(600 + offset, 320, 180, 180, 1) for offset in range(5)])
        for seq in range(1, 13):
            cloud = core if seq < 10 else np.vstack((core, tip))
            occ, _, note = sensor.scan(cloud, seq, seq * 0.1, seq * 100000000, (0, 0, 0))
            if seq >= 10:
                self.assertTrue(occ[self.cell32(0.6, 0.35)])
                self.assertEqual(occ[self.cell32(0.6, 0.30)], seq == 12)
            if seq == 10:
                self.assertIn([12, 6], note["clusters"][0]["fringe63"])

    def test_voxels_cannot_join_detached_returns_to_a_wall(self):
        from strict32 import components32

        for separation, expected in ((40.0, 1), (40.01, 2), (60.0, 2)):
            points = np.array([[offset, 0, height, height, 1]
                               for offset in (0, separation)
                               for height in range(100, 401, 2)])
            self.assertEqual(len(list(components32(points))), expected)

    def cell32(self, x, y):
        from path6 import MID as MID32
        return (int(round(x / 0.05)) + MID32, int(round(y / 0.05)) + MID32)

    def run10(self, pts, *, filter_body=False):
        from strict32 import Strict32
        g = Strict32(filter_body=filter_body)
        occ = None
        note = None
        for i in range(1, 11):
            occ, _, note = g.scan(
                pts, i, 10 + i / 10, 1_000_000_000 + 100_000_000 * i, (0, 0, 0)
            )
        return occ, note

    def test_round_pillar_is_hard_pole(self):
        rng = np.random.default_rng(7)
        pts = []
        for h in np.linspace(0.0, 600.0, 30):
            for k in range(10):
                a = rng.uniform(0, 2 * np.pi)
                r = rng.uniform(0, 40.0)
                pts.append((800.0 + r * np.cos(a), 200.0 + r * np.sin(a), h, h, 1.0))
        occ, note = self.run10(np.asarray(pts, float))
        kinds = {c["kind42"] for c in note["clusters"] if c["decision"] == "CONFIRMED"}
        self.assertIn("POLE", kinds)
        self.assertTrue(occ[self.cell32(0.80, 0.20)])

    def test_low_clutter_is_soft(self):
        rng = np.random.default_rng(9)
        pts = []
        for k in range(400):
            pts.append((rng.uniform(300, 1600), rng.uniform(-600, 600), 10.0, rng.uniform(0, 55), 1.0))
        occ, note = self.run10(np.asarray(pts, float))
        self.assertFalse(occ.any())
        self.assertLess(note["max_points"], 100)
        self.assertFalse(note["clusters"])
        connected = np.array([(600 + offset, 200, 10, 10, 1) for offset in range(150)])
        occ, note = self.run10(connected)
        self.assertFalse(occ.any())
        self.assertTrue(any(c.get("soft") and c["decision"] == "CONFIRMED" for c in note["clusters"]))

    def test_bulk_body_cells_do_not_block(self):
        rng = np.random.default_rng(11)
        pts = []
        for k in range(120):
            pts.append((400.0 + rng.uniform(-15, 15), 100.0 + rng.uniform(-15, 15), 250.0, 250.0, 1.0))
        for k in range(120):
            pts.append((1000.0 + rng.uniform(-15, 15), rng.uniform(-15, 15), 250.0, 250.0, 1.0))
        occ, note = self.run10(np.asarray(pts, float), filter_body=True)
        self.assertFalse(occ[self.cell32(0.40, 0.10)])
        self.assertTrue(occ[self.cell32(1.00, 0.00)])
        occ, _ = self.run10(np.asarray(pts, float))
        self.assertTrue(occ[self.cell32(0.40, 0.10)])

class BranchRun63(unittest.TestCase):
    def scan(self, x, mixed=False):
        near = []
        for dx in (260, 285, 310, 335):
            for dy in (195, 215, 235, 260, 290):
                p = [dx, dy, 100 + (dx-260)//5]
                near.append(p + p + [411, 411, round(dx/50), round(dy/50), 17])
        if mixed:
            near.append([300,200,40]*2 + [350,350,6,4,17])
        cells = sorted({tuple(v[8:10]) for v in near} | {(8,12), (6,11)})
        group = dict(kind42="BRANCH", centre_mm=[415,650,310], count=10,
                     plane42=0, sign=1, points=950, decision="CONFIRMED",
                     cells=[list(c) for c in cells])
        return dict(registered=True, odom30=[x,0.,0.], joint29=dict(applied=True),
                    near18_total=len(near), near18=near, near18_truncated=False,
                    evidence19=dict(clusters=[group], confirmed=group["cells"].copy(),
                        geometry42=dict(planes=[dict(normal_xyz=[0.,1.,0.], offset_mm=590.)])))

    def test_only_observed_body_fixed_fringe_separates(self):
        from echoes63 import EchoReview
        for motion, mixed, kind in ((0.,False,"BRANCH"),(.02,False,"BRANCH"),
                                    (.02,True,"BRANCH"),(.02,False,"POLE")):
            review = EchoReview()
            for i in range(21):
                p = self.scan(i*motion, mixed and i==20)
                p["evidence19"]["clusters"][0]["kind42"] = kind
                review.apply(p, i, i*.1)
            a = p["evidence19"]
            self.assertIn([8,12], a["confirmed"])
            self.assertEqual([6,4] in a["confirmed"], not motion or mixed or kind!="BRANCH")

    def test_gaps_masks_and_real_world_evidence_veto_removal(self):
        from echoes63 import EchoReview
        for bad in ("gap", "protected", "post", "drop", "missing", "world"):
            review = EchoReview()
            for i in range(21):
                p = self.scan(i*.02)
                a = p["evidence19"]
                if bad=="world" and i<10:
                    a["confirmed"].append([round((.7-i*.02)/.05),4])
                if i==20:
                    if bad=="protected":
                        p["near18"][5][-1] |= 4
                    if bad=="missing":
                        p["near18_truncated"] = True
                    if bad in ("post","drop"):
                        a["clusters"].append(dict(kind42=bad.upper(), decision="CONFIRMED",
                                                  cells=[[6,4]], sign=-1 if bad=="drop" else 1))
                review.apply(p, i + int(bad=="gap" and i==20), i*.1)
            self.assertIn([6,4], a["confirmed"],bad)


    def test_stationary_reference_survives_log_clipping_but_never_clears_partial_scan(self):
        from echoes63 import EchoReview
        review = EchoReview()
        for k in range(975):
            d = self.scan(min(k, 20)*.02)
            if 885 <= k <= 965:
                d["near18_truncated"] = True
                d["near18"] = d["near18"][:-1]
            changed = review.apply(d, k, k*.1)
            if 885 <= k <= 965:
                self.assertFalse(changed)
            if k in (884, 966, 974):
                self.assertIn((6,4), changed)
        self.assertFalse(review.apply(self.scan(.4, mixed=True), 975, 97.5))
        self.assertFalse(review.apply(self.scan(.4), 977, 97.7))

    def test_stationary_reference_expires_without_current_matches(self):
        from echoes63 import EchoReview
        review = EchoReview()
        for k in range(960):
            d = self.scan(min(k, 20)*.02)
            if k > 500:
                d["near18_truncated"] = True
            review.apply(d, k, k*.1)
        self.assertFalse(review.apply(self.scan(.4), 960, 96.))

    def test_match_inner_edge_only_with_close_motion_samples(self):
        from echoes63 import EchoReview
        for delta in (0, 12):
            review = EchoReview()
            for k in range(21):
                d = self.scan(k*.02)
                v = [310 + (delta if k == 20 else 0), 182, 102]
                d["near18"].append(v + v + [410,410,6,4,17])
                d["near18_total"] += 1
                changed = review.apply(d,k,k*.1)
            self.assertEqual((6,4) in changed, delta == 0)

    def test_low_angle_extension_needs_long_baseline_and_same_branch(self):
        from echoes63 import EchoReview
        for case in ("repeat", "short", "new", "column", "vertical", "fixed", "third_group"):
            review = EchoReview()
            for k in range(56):
                x = k*(.01 if case=="short" else .02)
                d = self.scan(x)
                a = d["evidence19"]
                if case=="fixed" and k < 10:
                    a["confirmed"].append([round((1.45-x)/.05),3])
                if k < 12 and case!="new" or k==55:
                    v = [364,165,105 if case=="vertical" else 80]
                    d["near18"].append(v+v+[390,390,7,3,17])
                    d["near18_total"] += 1
                    a["confirmed"].append([7,3])
                    a["clusters"][0]["cells"].append([7,3])
                    if case=="column" and k==55:
                        a["clusters"].append(dict(kind42="POLE", sign=1, cells=[[7,3]]))
                    if case=="third_group" and k==55:
                        a["clusters"][0]["cells"].pop()
                        a["clusters"].append(dict(a["clusters"][0], cells=[[7,3],[8,12]]))
                changed = review.apply(d,k,k*.1)
            self.assertEqual((7,3) in changed, case=="repeat",case)

    def test_quantized_cell_uses_all_strict32_votes(self):
        from echoes63 import EchoReview
        for protected in (False, True):
            review = EchoReview()
            for k in range(21):
                d = self.scan(k*.02)
                # 225 mm quantizes to index 4. Audit rounded the raw return to 5.
                v = [310,225,110]
                d["near18"].append(v + v + [410,410,6,5,21 if protected and k==20 else 17])
                d["near18_total"] += 1
                changed = review.apply(d,k,k*.1)
            self.assertEqual((6,4) in changed, not protected)

    def test_dense_cell_needs_prior_density_and_precise_shape(self):
        from echoes63 import EchoReview
        for case in ("same", "spike", "shift", "mixed"):
            review = EchoReview()
            for k in range(21):
                d = self.scan(.02*k)
                if k == 20 or case != "spike":
                    for j in range(9):
                        depth = 8 if case == "shift" and k == 20 else 0
                        height = 15 if case == "mixed" else 0
                        v = [280+4*j+depth, 200+2*j, 107+height]
                        d["near18"].append(v+v+[410,410,6,4,17])
                    d["near18_total"] += 9
                changed = review.apply(d,k,k*.1)
            self.assertEqual((6,4) in changed, case=="same",case)

    def test_clipped_log_retains_complete_echo_region_without_mutating_scan(self):
        from echoes63 import log_near
        d = self.scan(0.)
        region = d["near18"]
        d["near18"] = [[900,0,0]*2+[320,320,18,0,17]]*2500 + region
        d["near18_total"] = len(d["near18"])
        row = log_near(d)
        self.assertTrue(row["near18_truncated"])
        self.assertEqual(len(row["near18"]), 2048)
        self.assertEqual(row["echo_roi63"], region)
        self.assertFalse(d["near18_truncated"])
        self.assertEqual(len(d["near18"]), d["near18_total"])


class RangeImage64(unittest.TestCase):
    def test_reverse_parallax_distinguishes_body_streak_from_fixed_obstacle(self):
        from range64 import EdgeViews
        for mode in ("body","fixed","missing","still","parallel"):
            memory = EdgeViews()
            for k in range(10):
                x = 0 if mode=="still" else -.032*k
                nominal = .31-x if mode=="fixed" else .31
                xyz = np.array([[nominal,.246,.102]])
                if mode=="parallel":
                    xyz = np.vstack((xyz,[[.31-d,.246,.102] for d in np.arange(.03,.305,.03)]))
                mask = np.zeros(len(xyz),bool)
                mask[0] = True
                result = memory.update(k+(2 if k==8 and mode=="missing" else 0),k*.1,
                                       [x,0,0],xyz,xyz,mask)
            self.assertEqual(bool(result[0]),mode=="body",mode)

    def test_range_rows_keep_real_objects_next_to_corner_at_six_poses(self):
        from strict32 import Strict32
        from path6 import ROT32,TL32
        low = LayeredWalls63.layers()[0]
        leg = [(x,310,z) for x in range(705,736,5) for z in range(200,561,10)]
        box = [(x,310,z) for x in range(615,821,10) for z in range(200,491,10)]
        pole = [(720+10*np.cos(a),310+10*np.sin(a),z)
                for a in np.arange(0,6.2,.5) for z in range(200,641,15)]
        for obj in ([],leg,box,pole):
            for angle in (-20,0,20):
                for dx in (0,200):
                    a = np.deg2rad(angle)
                    rot = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
                    pts = np.vstack((low[:,:3],np.asarray(obj).reshape(-1,3))).astype(float)
                    pts[:,:2] = (pts[:,:2]+[dx,0])@rot.T
                    pts[:,2] -= 320
                    raw = (pts*.001-TL32)@ROT32.T
                    e = np.rad2deg(np.arctan2(raw[:,2],np.hypot(*raw[:,:2].T)))
                    rings = np.clip(np.rint((e+35)/.8),0,127).astype(np.uint16)
                    rays = dict(laser_xyz=raw,ring=rings,origin=np.tile(TL32,(len(raw),1)),
                                protected=np.zeros(len(raw),bool))
                    pts = np.rint(np.column_stack((pts,pts[:,2]+320,np.ones(len(pts))))).astype(np.int32)
                    sensor = Strict32(filter_body=True,corner_review=True)
                    for k in range(1,11):
                        _,_,audit = sensor.scan(pts,k,k*.1,k*10**8,(0.,0.,0.),rays=rays)
                    obj_cells = set(map(tuple,np.rint(pts[len(low):,:2]/50).astype(int)))
                    self.assertEqual(audit["geometry42"]["confirmed_corners63"],1)
                    self.assertTrue(obj_cells.issubset(set(map(tuple,audit["confirmed"]))))

    def test_slopes_cannot_reconnect_to_large_wall_but_real_patch_can_confirm(self):
        from strict32 import Strict32
        from unittest.mock import patch
        wall = LayeredWalls63.layers()[0]
        # Thin string of forty points physically connected to the wall.
        tail = np.array([(600,600-i*5,320,320,1) for i in range(1,41)])
        cloud = np.vstack((wall,tail))
        def cut(p,rays):
            return np.arange(len(p))>=len(wall),dict(source="fixture")
        with patch("range64.segment",cut):
            sensor = Strict32(corner_review=True)
            for k in range(1,14):
                _,_,audit = sensor.scan(cloud,k,k*.1,k*10**8,(0.,0.,0.))
            self.assertNotIn([12,8],audit["confirmed"])
            self.assertIn([12,8],audit["range64"]["EDGE_UNCERTAIN"])
            self.assertIn([12,12],audit["confirmed"])
            patch3d = np.array([(600,y,z,z,1) for y in range(380,420,2) for z in range(310,340,2)])
            for k in range(14,24):
                _,_,audit = sensor.scan(np.vstack((wall,patch3d)),k,k*.1,k*10**8,(0.,0.,0.))
                self.assertEqual([12,8] in audit["confirmed"],k==23)

    def test_near_envelopes_retain_measured_extent_and_mixed_cells(self):
        from geometry42 import near_bounds64,lookup42
        samples=np.array([[310,271,400],[313,271,405],[310,273,410],[311,272,415]])
        boxes=near_bounds64(samples,np.array([[6,5]]),np.zeros(4,int),np.array([True]))
        row=dict(kind42="BULK",decision="CONFIRMED",cells=[[6,5]],near_bounds64=boxes)
        audit=dict(clusters=[row])
        x,y,u,v=lookup42(audit)[6,5]
        self.assertLess(v-y,50)
        self.assertTrue(((samples[:,:2]>=[x,y]) & (samples[:,:2]<=[u,v])).all())
        for kind in ("POLE","DROP","BRANCH"):
            audit["clusters"]=[row,dict(kind42=kind,decision="CONFIRMED",cells=[[6,5]])]
            self.assertNotIn((6,5),lookup42(audit))
        audit.update(clusters=[row],range64=dict(EDGE_UNCERTAIN=[[6,5]],edge_cells=[[6,5]]))
        self.assertNotIn((6,5),lookup42(audit))

    def test_ray_clear_requires_two_rings_all_heights_and_repeated_free(self):
        from grid50 import Map, M
        from types import SimpleNamespace
        from path6 import TL32
        pose = np.zeros(3)
        empty = np.empty((0,2))
        def frame(k, points, groups=(), rings=None):
            audit = dict(clusters=groups, range64={})
            diag = dict(evidence19=audit, plane=[0.,0.,-.4], registered=True)
            data = np.array([[x,0,z-400,z,1] for x,z in points],int)
            # Synthetic sensor at 40 cm, same height as the tracked tip.
            scan = dict(origin=np.zeros((len(points),3)),ring=np.array(
                rings if rings is not None else range(len(points))))
            return SimpleNamespace(diag=diag,scan64=scan,points64=data,edge_points64=data[:0])
        for case in ("free","above","behind","same_ring","hit","mixed","gap","second_height","no_rays","retreat","yaw"):
            grid = Map()
            def advance(k,w,hit=False):
                xy = np.array([[.5,0.]]) if hit else empty
                return grid.update(pose,k*.1,xy,empty,xy,ray_world=w,reset=k==1)
            group = dict(kind42="BULK",points=1000,decision="CONFIRMED",sign=1,
                         cells=[[10,0],[10,8]],centre_mm=[500,450,400])
            groups = [group]
            if case=="mixed":
                groups.append(dict(group,kind42="WALL"))
            points = [(500,400)]*4
            if case=="second_height":
                points[-1] = (500,480)
            s = advance(1,frame(1,points,groups),True)
            self.assertTrue(s.occ[M+10,M])
            for k in (2,3,4):
                points = [(1100,400),(1000,400)]
                if case=="above":
                    points = [(1100,650),(1000,650)]
                if case=="behind":
                    points = [(350,400),(400,400)]
                if case=="hit":
                    points.append((500,400))
                w = frame(k,points,rings=[1,1] if case=="same_ring" else None)
                if case=="no_rays" or (case=="gap" and k==3):
                    w = None
                pose[:] = 0
                if case=="retreat":
                    pose[0] = -.2
                if case=="yaw":
                    pose[2] = .1
                s = advance(k,w)
                key = (M+14 if case=="retreat" else M+10, M)
                self.assertEqual(bool(s.occ[key]),case not in ("free","retreat") or k<4,(case,k))
            self.assertFalse(s.known[key])
            pose[:] = 0

    def test_actual_ring_ids_and_protected_returns(self):
        from range64 import segment
        from path6 import ROT32, TL32
        # Three nonadjacent IDs, physically adjacent rays. Plateau following
        # the depth slope belongs to the farther surface.
        a = np.deg2rad(np.arange(9)*.4)
        radius = np.array([.24,.27,.30,.33,.36,.39,.42,.42,.42])
        xyz = np.vstack([np.column_stack((np.cos(a)*radius, np.sin(a)*radius,
                                         np.zeros(len(a))+z)) for z in (.0,.003,.006)])
        points = np.rint((xyz@ROT32+TL32)*1000)
        pts = np.column_stack((points,points[:,2]+300,np.ones(len(points)))).astype(int)
        info = dict(laser_xyz=xyz,ring=np.repeat([107,5,42],9),protected=np.zeros(len(pts),bool))
        info["protected"][1] = True
        pts[2,4] = -1
        order = np.random.default_rng(72).permutation(len(pts))
        mask,log = segment(pts[order], {k:v[order] for k,v in info.items()})
        self.assertEqual(log["source"],"ring")
        flags = mask[np.argsort(order)].reshape(-1,9)
        self.assertTrue(flags[1:,:4].all())
        self.assertFalse(flags[0,1:3].any())
        self.assertFalse(flags[:,6:].any())

    def test_single_range_jump_never_erases_a_surface(self):
        from range64 import segment
        a = np.deg2rad(np.arange(14)*.4)
        r = np.where(a<.04,.45,1.1)
        xyz = np.column_stack((np.cos(a)*r,np.sin(a)*r,a*0))
        p = np.tile([700,200,100,400,1], (len(a),1))
        edges,_ = segment(p,dict(laser_xyz=xyz,ring=np.ones(len(a),int)))
        self.assertFalse(edges.any())

    def test_raw_channel_mapping_before_deskew(self):
        from motion612 import decode
        from tests17 import packet
        from path6 import ROT32, TL32
        points = np.ones((120,3),np.float32)
        t = np.linspace(-.1,0.,len(points))
        for be in (False,True):
            aux = {}
            base,dt,_ = decode(packet(points,t,be=be,seconds=50),50*10**9,channels=aux)
            np.testing.assert_allclose(aux["laser_xyz"]@ROT32+TL32,base)
            np.testing.assert_allclose(aux["timestamp"],t)
            self.assertEqual(aux["ring"].dtype.kind,"u")
            self.assertEqual(aux["intensity"].shape,(120,))


class CornerReview63(unittest.TestCase):
    def test_confirmed_corner_steers_around_obstacle_on_either_side(self):
        from tests58 import row
        from fast59 import grid_record
        from follow17 import cells
        from follow56 import Follow
        from person6 import settings
        from recovery57 import Search
        from echoes63 import JointStrict63
        from drive56 import verified
        for side in (-1,1):
            sensor = JointStrict63(filter_body=True,corner_review=True)
            follow = Follow(settings(),.86)
            search = Search(settings(),True)
            low = LayeredWalls63.layers()[0].copy()
            low[:,:2] += [500,-400]
            low[:,1] *= side
            for k in range(1,17):
                r,g = row(k,blocked=False)
                sensor.observe(g,low,k,k*.1,k*10**8)
                r["path"].update(g.diag)
                r["map17"] = grid_record(g,cells)
                p = follow.step(r,g,search=search)
                search.remember(r,p)
            self.assertEqual(g.diag["evidence19"]["geometry42"]["confirmed_corners63"],1)
            self.assertTrue(verified(dict(p,t=k*.1),auto_search=True))
            self.assertEqual(p["why"],"NAV_DRIVE")
            self.assertLess(side*p["cmd"][2],0)

    def test_live_corner_review_drives_scene_for_tracking_and_lost_search(self):
        import os
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from preview50 import parse, Tap
        from person6 import settings
        from tests58 import row
        from fast59 import grid_record
        from follow17 import cells
        from drive56 import verified

        command = ("--live --auto-follow --auto-low --auto-search --search-step "
                   "--allow-reverse --rear-trail --leg-filter "
                   "--front-gap 0.50 --width 720 --imgsz 640 --corner-review").split()
        with patch.object(sys, "argv", ["preview50.py", *command, "测试"]), \
             patch.object(sys.stdin, "isatty", return_value=True), \
             patch.dict(os.environ, DISPLAY=":0", DASHSCOPE_API_KEY="offline"):
            args = parse()
            for speed in ([], ["--max-forward", "0.30"], ["--max-forward", "0.90"]):
                with patch.object(sys, "argv", ["preview50.py", *command[:-1], *speed, "测试"]):
                    original = parse()
                with patch.object(sys, "argv", ["preview50.py", *command, *speed, "测试"]):
                    reviewed = parse()
                self.assertEqual(vars(reviewed), dict(vars(original), corner_review=True))
                self.assertEqual(reviewed.seconds, 0.0)
                self.assertFalse(reviewed.record_corners)
                self.assertEqual(reviewed.max_forward, float(speed[-1]) if speed else .90)
        self.assertTrue(args.live and args.corner_review and args.auto_follow)
        self.assertTrue(args.allow_reverse and args.rear_trail and args.search_step)
        with TemporaryDirectory() as temp, patch("preview50.Window"):
            out = Path(temp)/"report"
            out.mkdir()
            tap = Tap(args,settings(),None,None,None,None,out)
            self.addCleanup(tap.close47)
            self.assertTrue(tap.perception.strict32.corner_review)
            self.assertFalse(getattr(tap.perception, "capture_walls63", False))
            low,_,_ = LayeredWalls63.layers()
            plans = []
            for k in range(1,36):
                r,g = row(k,blocked=False)
                tap.perception.strict32.observe(g,low,k,k*.1,k*10**8)
                r["path"].update(g.diag)
                r["map17"] = grid_record(g,cells)
                if k > 15:
                    r.update(state="LOST", status="NO_TARGET", target_id=None,
                             identity_check="LOST", detector_count=0, track_ids=[],
                             identity=dict(candidates=[],prior_id=2))
                p = tap.planner.step(r,g,search=tap.search)
                tap.search.remember(r,p)
                if p["valid"]:
                    self.assertTrue(verified(dict(p,t=k*.1),auto_search=True,
                                             max_forward=args.max_forward))
                plans.append(p["why"])
                if k >= 10:
                    self.assertIn("review63",r["path"]["evidence19"]["geometry42"])
                    self.assertGreater(r["nav50"]["occupied"],0)
                    self.assertTrue(tap.planner.nav.scene56.occupied63.any())
            self.assertIn("NAV_DRIVE",plans[9:15])
            self.assertIn("SCAN57",plans[15:])

    @staticmethod
    def profile(levels=5, paired=True):
        from path6 import ROT32, TL32
        points = []
        for ring in range(levels):
            for sign in ((-1,1) if paired else (-1,)):
                for i, distance in enumerate([200,240,285,330,370,400,400,400,400]):
                    a, e = np.deg2rad([15+sign*(5+i*.4), 15+ring*1.5])
                    direction = np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
                    xyz = distance * direction @ ROT32 + 1000*TL32
                    points.append([*xyz,xyz[2]+310,1])
        return np.array(points)

    def test_multiple_paired_range_slopes_required_and_plateau_protected(self):
        from corner63 import paired_slopes
        for cloud in (self.profile(2), self.profile(paired=False)):
            self.assertFalse(paired_slopes(cloud).any())
        cloud = self.profile()
        result = paired_slopes(cloud).reshape(-1,9)
        self.assertTrue(result[:,:3].all())
        self.assertFalse(result[:,5:].any())
        order = np.random.default_rng(42).permutation(len(cloud))
        np.testing.assert_array_equal(paired_slopes(cloud[order]),result.ravel()[order])

    def test_wall_extension_returns_to_residual_without_disappearing(self):
        from corner63 import review
        from geometry42 import surfaces42, basis
        low,_,_ = LayeredWalls63.layers()
        tip = np.array([(400,350,z,z,1) for z in (230,260,290)])
        cloud = np.vstack((low,tip))
        faces,rest = surfaces42(cloud,basis(None))
        self.assertEqual(len(faces),2)
        faces,rest,log = review(faces,rest,basis(None))
        self.assertEqual(log["outside"],3)
        self.assertEqual(log["paired"],0)
        self.assertCountEqual(map(tuple,np.vstack([p for p,_ in faces]+[rest])),map(tuple,cloud))
        self.assertTrue(set(map(tuple,tip)) <= set(map(tuple,rest)))

    def test_subthreshold_bulk_returns_cannot_confirm_a_new_tip(self):
        from strict32 import Strict32
        scanner = Strict32(corner_review=True)
        core = np.array([(x,350,180,180,1) for x in range(500,901,2)])
        tip = np.array([(600+dx,320,180,180,1) for dx in range(5)])
        for k in range(1,13):
            cloud = np.vstack((core,tip[:1 if k<10 else 5]))
            occ,_,_ = scanner.scan(cloud,k,k*.1,k*10**8,(0,0,0))
            self.assertEqual(occ[Strict63().cell32(.6,.3)], k>=12,k)

    def test_review_keeps_attached_rail_post_and_drop(self):
        from strict32 import Strict32
        low,bridge,high = LayeredWalls63.layers()
        post = [(700,y,z,z,1) for y in range(270,301,5) for z in range(200,601,10)]
        rail = [(x,y,400,400,1) for x in range(700,721,5) for y in range(300,601,10)]
        drop = [(600,y,-150,-150,-1) for y in range(100,230)]
        cloud = np.vstack((low,bridge,high,post,rail,drop))
        sensor = Strict32(corner_review=True)
        for k in range(1,11):
            occ,down,a=sensor.scan(cloud,k,k*.1,k*10**8,(0,0,0))
        for x,y in ((.70,.3),(.70,.4),(.7,.5),(.4,.85),(1.,.6)):
            self.assertTrue(occ[Strict63().cell32(x,y)],(x,y))
        self.assertTrue(down[Strict63().cell32(.6,.15)])


class LayeredWalls63(unittest.TestCase):
    @staticmethod
    def layers():
        # A second object connects to the corner at only a few heights.
        low = [(x,600,z,z,1) for x in range(400,1201,20) for z in range(200,461,20)]
        low += [(400,y,z,z,1) for y in range(620,981,20) for z in range(200,461,20)]
        bridge = [(700,600,z,z,1) for z in range(485,560,25)]
        high = [(x,y,z,z,1) for x in range(650,751,15) for y in range(500,601,15)
                for z in range(560,821,15)]
        return np.asarray(low), np.asarray(bridge), np.asarray(high)

    def test_two_levels_do_not_compete_for_corner_support(self):
        from geometry42 import surfaces42, basis
        low, bridge, high = self.layers()
        for side in (1,-1):
            all_points = np.vstack((low,bridge,high))
            all_points[:,1] *= side
            raw = np.random.default_rng(454).permutation(all_points)
            faces, rest = surfaces42(raw,basis(None))
            self.assertEqual(len(faces),2)
            self.assertTrue(all('layer_cut_mm63' in m for _,m in faces))
            self.assertCountEqual(map(tuple,np.vstack([p for p,_ in faces]+[rest])),
                                  map(tuple,all_points))
            self.assertEqual(int((rest[:,3]>=560).sum()),len(high))

    def test_real_upper_obstacle_and_both_lower_walls_reach_the_grid(self):
        from strict32 import Strict32
        low, bridge, high = self.layers()
        scanner = Strict32()
        for i in range(1,15):
            cloud = np.vstack((low, bridge if i%2 else bridge[:0], high))
            occ,_,audit = scanner.scan(cloud,i,i*.1,i*10**8,(0.,0.,0.))
            self.assertEqual(audit['geometry42']['corners'],1)
            self.assertEqual(audit['geometry42']['confirmed_corners63'],int(i>=10))
            for x,y in ((.7,.5),(.4,.85),(1.,.6)):
                self.assertEqual(bool(occ[Strict63().cell32(x,y)]),i>=10,(x,y,i))

    def test_wall_track_uses_corner_with_variable_occlusion_and_resets_after_gap(self):
        from strict32 import Strict32
        scanner = Strict32()
        low,_,_ = self.layers()
        for i in range(1,15):
            # The far end moves in and out of view, the corner stays fixed.
            cloud = low if i%2 else low[low[:,0]<=880]
            if i == 12:
                cloud = cloud[:0]
            _,_,a = scanner.scan(cloud,i,.1*i,i*10**8,(0.,0.,0.))
            counts = sorted(g["count"] for g in a["clusters"] if g["kind42"]=="WALL")
            if i == 12:
                self.assertFalse(counts)
            else:
                self.assertEqual(counts,[min(i,10) if i<12 else i-12]*2)

    def test_wall_and_corner_fit_use_no_random_sampling(self):
        from unittest.mock import patch
        from geometry42 import surfaces42, basis
        low,bridge,high = self.layers()
        with patch("numpy.random.default_rng",side_effect=AssertionError("random sampling")):
            for cloud,count in ((low[low[:,1]==600],1),(low,2),(np.vstack([low,bridge,high]),2)):
                faces,_ = surfaces42(cloud,basis(None))
                self.assertEqual(len(faces),count)
                self.assertTrue(all(m["method63"]=="HOUGH_TLS" for _,m in faces))

    def test_perpendicular_faces_at_different_heights_are_not_a_corner(self):
        from geometry42 import surfaces42, basis
        low,bridge,_ = self.layers()
        high = low[low[:,0]==400].copy()
        high[:,2:4] += 360
        low = low[low[:,1]==600]
        f,_ = surfaces42(np.vstack((low, bridge, high)),basis(None))
        self.assertLess(len(f),2)


class CornerRun63(unittest.TestCase):
    def test_preview_marks_measured_walls_without_connecting_gaps(self):
        from preview50 import draw_map
        from copy import deepcopy
        wall = dict(kind42="WALL", cells=[[10,10],[15,10],[20,10]],decision="CONFIRMED")
        bulk = dict(kind42="BULK", cells=[[20,10]],decision="CONFIRMED")
        audit = dict(geometry42=dict(planes=[{}], corners=0), clusters=[wall,bulk])
        row = dict(path=dict(evidence19=audit),map17=dict(occ=wall["cells"]),nav50=dict(live56=False))
        before = deepcopy(row)
        hud = np.zeros((720,1280,3),np.uint8)
        draw_map(hud,row)
        panel = hud[313:647,12:346]
        self.assertEqual(tuple(panel[216,135]),(240,228,72))
        self.assertEqual(tuple(panel[184,135]),(54,81,230))
        self.assertEqual(tuple(panel[208,135]),(39,29,17))
        self.assertEqual(row,before)
        row["nav50"]["live56"] = True
        draw_map(hud,row)
        self.assertEqual(tuple(panel[216,135]),(54,81,230))
        audit["geometry42"]["review63"] = dict(outside=0,paired=0)
        draw_map(hud,row)
        self.assertEqual(tuple(panel[216,135]),(240,228,72))

    def test_continuous_samples_extend_past_preview_window_and_keep_source_immutable(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from wall_samples63 import SessionSamples
        with TemporaryDirectory() as temp:
            out = Path(temp)/"report"
            out.mkdir()
            log = SessionSamples(out)
            cloud = np.array([[500,300,200,200,1]], dtype=np.int32)
            world = SimpleNamespace(wall_input63=cloud,twist=[0.,0.,0.],
                diag=dict(plane=[0.,0.,-.4], scan_ns=10**8,
                          evidence19=dict(geometry42=dict(corners=0))))
            try:
                for n in range(151):
                    cloud[0,0] = 500+n
                    log.add(world,n,n*.1)
                    cloud[0,0] = 0
                    log.flush()
            finally:
                log.close()
            self.assertEqual((log.saved,log.failed,log.skipped),(151,0,0))
            with np.load(log.folder/"00000150.npz",allow_pickle=False) as sample:
                self.assertEqual(sample["points"][0,0],650)
            self.assertFalse(list(out.iterdir()))

    def test_session_sampler_full_queue_never_waits_for_writer(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from threading import Event
        from unittest.mock import patch
        from wall_samples63 import SessionSamples
        world = SimpleNamespace(wall_input63=np.array([[500,300,200,200,1]]),twist=[0.,0.,0.],
            diag=dict(plane=[0.,0.,-.4], scan_ns=10**8,
                      evidence19=dict(geometry42=dict(corners=0))))
        entered, release = Event(), Event()
        def blocked(*args, **kwargs):
            entered.set()
            release.wait(2.)
            raise OSError("disk error")
        with TemporaryDirectory() as temp, patch("wall_samples63.np.savez", blocked):
            log = SessionSamples(Path(temp)/"report")
            try:
                log.add(world,0,0.)
                self.assertTrue(entered.wait(1.))
                for n in range(1,10):
                    log.add(world,n,n*.1)
                self.assertEqual(log.skipped,1)
            finally:
                release.set()
                log.close()
            self.assertEqual(log.failed,9)
            self.assertFalse(list(log.folder.glob("*.npz")))

    def test_preview_wall_samples_round_trip_without_images(self):
        from wall_samples63 import WallSamples, replay
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        cloud = np.array([(x,400,z,z,1) for x in range(300,901,20) for z in range(100,501,20)]
                         + [(900,y,z,z,1) for y in range(420,950,20) for z in range(100,501,20)], np.int32)
        with TemporaryDirectory() as temp:
            out = Path(temp)/"report"
            out.mkdir()
            with self.assertRaises(ValueError):
                WallSamples(out, live=True)
            logger = WallSamples(out, live=False)
            for k in range(1,11):
                world = SimpleNamespace(wall_input63=cloud,twist=(0.,0.,0.),
                    diag=dict(plane=[0.,0.,-.4], scan_ns=k*10**8,
                              evidence19=dict(geometry42=dict(corners=0))))
                logger.add(world,k,k*.1)
            self.assertFalse(list(out.iterdir()))
            self.assertEqual(logger.saved,10)
            summary = replay(logger.folder)
            self.assertEqual(summary["frames"],10)
            self.assertEqual(summary["corner_frames"],10)
            self.assertEqual(summary["two_confirmed_walls"],1)
            self.assertEqual(summary["confirmed_corner_frames"],1)
            self.assertEqual(summary["layer_corner_frames"],0)
            self.assertEqual(summary["original_corner_frames"],0)

    def test_spatial_seeds_find_both_walls_around_dense_attached_clutter(self):
        from geometry42 import surfaces42, basis
        # A dense, short vertical patch wins the residual point vote but
        # is too short to be a wall. All points have vertical support.
        first = [(700, y, z, z, 1) for y in range(400, 1250, 10) for z in range(100, 501, 20)]
        second = [(x, 400, z, z, 1) for x in range(720, 1570, 30) for z in range(100, 501, 20)]
        patch = [(1080, y, z, z, 1) for y in range(430, 562, 3) for z in range(100, 501, 17)]
        for swap in (False, True):
            for side in (-1,1):
                xyz = np.array(first+second+patch,float)
                if swap:
                    xyz[:, :2] = xyz[:, 1::-1]
                xyz[:,1] *= side
                faces, rest = surfaces42(xyz, basis(None))
                self.assertEqual(len(faces),2)
                self.assertCountEqual(map(tuple,rest),map(tuple,xyz[-len(patch):]))
                self.assertEqual(sum(len(q) for q,_ in faces)+len(rest),len(xyz))
                # The direct Hough pair can now succeed before the equal-column retry.
                # Exercise that retry separately on the same measured points.
                from geometry42 import _spatial_corner
                _, column = np.unique(np.floor(xyz[:,:2]/40),axis=0,return_inverse=True)
                retry = _spatial_corner(xyz, np.eye(3), xyz[:,:3], column.ravel(),
                                        np.unique(column))
                self.assertIsNotNone(retry)
                self.assertTrue(all(m.get("spatial_refit63") for _,m in retry[0]))
                self.assertCountEqual(map(tuple,retry[1]),map(tuple,rest))
        occ, note = Strict63().run10(np.array(first+second+patch))
        self.assertTrue(occ[Strict63().cell32(1.10,.45)])
        self.assertEqual(note["geometry42"]["corners"],1)

    def test_dense_flat_clutter_does_not_make_a_second_wall(self):
        from geometry42 import surfaces42, basis
        first = [(700,y,z,z,1) for y in range(400,1250,10) for z in range(100,501,20)]
        second = [(x,y,200,200,1) for x in range(720,1570,10) for y in range(390,411,2)]
        faces, rest = surfaces42(np.array(first+second),basis(None))
        self.assertLess(len(faces),2)
        self.assertGreaterEqual(len(rest),len(second))

    def test_joint_corner_reclaims_short_face_without_absorbing_post(self):
        from geometry42 import surfaces42, basis
        wall = [(x,400,z,z,1) for x in range(300,900,10) for z in range(100,501,20)]
        short = [(900,y,z,z,1) for y in range(410,591,10) for z in range(100,501,20)]
        post = [(x,450,z,z,1) for x in range(835,871,5) for z in range(100,501,20)]
        for side in (-1,1):
            for axes in ([0,1],[1,0]):
                for data in (wall+short+post, short+wall+post):
                    cloud = np.asarray(data, float)
                    cloud[:,1] *= side
                    cloud[:,:2] = cloud[:,axes]
                    faces, rest = surfaces42(cloud, basis(None))
                    self.assertEqual(len(faces), 2)
                    self.assertCountEqual(map(tuple,rest), map(tuple,cloud[-len(post):]))
                    self.assertCountEqual(map(tuple,np.vstack([f[0] for f in faces] + [rest])),
                                          map(tuple,cloud))
                    for pts, model in faces:
                        self.assertGreaterEqual(model["span_mm"],180)
                        self.assertGreaterEqual(len(pts),100)
                        self.assertLessEqual(np.max(abs(pts[:,:3] @ model["normal_xyz"]
                                                        - model["offset_mm"])),12.01)
        occ, note = Strict63().run10(np.asarray(wall+short+post,float))
        self.assertEqual(note["geometry42"]["corners"],1)
        self.assertTrue(occ[Strict63().cell32(.85,.45)])
        self.assertTrue(any(c["kind42"] == "BRANCH" and c["decision"] == "CONFIRMED"
                            for c in note["clusters"]))

    def test_too_short_and_disconnected_faces_cannot_certify_corner(self):
        from geometry42 import surfaces42, basis
        wall = [(x,400,z,z,1) for x in range(300,900,10) for z in range(100,501,20)]
        for start,end in ((410,580), (520,900)):
            near = [(900,y,z,z,1) for y in range(start,end,10) for z in range(100,501,20)]
            pts = np.asarray(wall+near,float)
            faces, rest = surfaces42(pts,basis(None))
            self.assertLess(len(faces),2)
            self.assertEqual(len(rest)+sum(len(q) for q,_ in faces),len(pts))

    def test_non_right_corner_and_single_wall(self):
        from geometry42 import surfaces42, basis
        base = [(x,400,z,z,1) for x in range(300,901,10) for z in range(100,501,20)]
        for angle in (None, 75, 105):
            extra = []
            if angle:
                a = np.deg2rad(angle)
                extra = [(900+t*np.cos(a),400+t*np.sin(a),z,z,1)
                         for t in range(15,550,15) for z in range(100,501,20)]
            faces, rest = surfaces42(np.array(base+extra,float),basis(None))
            self.assertEqual(len(faces), 2 if angle else 1)
            self.assertEqual(len(rest), 0)

    def test_echo_removal_keeps_cell_height_alignment(self):
        from echoes63 import EchoReview
        review = EchoReview()
        for i in range(21):
            sample = BranchRun63().scan(i*.02)
            group = sample["evidence19"]["clusters"][0]
            group["cell_height_mm63"] = [x*10+y for x,y in group["cells"]]
            changed = review.apply(sample, i, i*.1)
        self.assertTrue(changed)
        self.assertEqual(group["cell_height_mm63"], [x*10+y for x,y in group["cells"]])

    def test_local_height_prevents_tall_cluster_confirming_a_new_low_tip(self):
        from grid50 import Observations
        from strict32 import Strict32
        sensor, obs = Strict32(), Observations()
        for k in range(1,21):
            core = [(x,500,300,300,1) for x in range(300,925,2)]
            tip = [(600,y,300,300,1) for y in range(300,500,2)]
            if k >= 10:
                tip = [(600,y,100,100,1) for y in range(300,500,2)]
                tip += [(600,500,z,z,1) for z in range(100,301,20)]
            _,_,note = sensor.scan(np.asarray(core+tip),k,.1*k,k*10**8,(0.,0.,0.))
            row = dict(seq=k,t_s=k*.1,path=dict(scan_ns=k*10**8,odom30=[0.,0.,0.],
                       map47=dict(epoch=1),evidence19=note))
            _,hits,_,_,_ = obs.update(row)
            if k in (10,19):
                self.assertIn([12,6], note["confirmed"])
                self.assertEqual(np.any(np.linalg.norm(hits - [.6,.3], axis=1)<.01), k==19)
                self.assertTrue(np.any(np.linalg.norm(hits - [.6,.5], axis=1)<.01))

    def test_reclassified_side_cluster_needs_previous_spatial_support(self):
        from boundary62 import approach
        from scipy.spatial import cKDTree
        cells = [[x, y] for x in range(7, 12) for y in range(5, 9)]
        g = dict(points=400, count=1, sign=1, kind42="BRANCH",
                 centre_mm=[400, 550, 300], cells=cells)
        row = dict(path=dict(odom30=[.05, 0., 0.], evidence19=dict(clusters=[g])))
        for sign, offset, enabled in ((1, .05, True), (-1, .05, False), (1, .7, False)):
            scene = build_scene([])
            old = scene.occ.copy()
            last = cKDTree([[i*.05+offset, j*.05, .5, sign] for i,j in cells])
            approach(scene, row, last)
            self.assertEqual(bool(getattr(scene, "flank62", 0)), enabled)
            np.testing.assert_array_equal(scene.occ, old)

    def test_flank_anticipates_speed_change_before_turn(self):
        from boundary62 import approach
        from nav50 import Local
        s = build_scene([])
        group = dict(points=2000, count=3, sign=1, centre_mm=[850, 550, 300],
                     cells=[[i, j] for i in range(15, 19) for j in range(10, 13)])
        approach(s, {"path": {"evidence19": {"clusters": [group]}}})
        local = Local(vmax=.9)
        local.prev[:] = [.7, 0.]
        o = local.decide(s, np.zeros(3), .1, np.array([3., 0.]), np.zeros(2),
                         np.empty((0, 2)), np.zeros(3))
        self.assertAlmostEqual(o["cmd"][0], .635)

    def test_map_uses_synchronised_velocity_majority_not_one_reversed_sample(self):
        from tests17 import world
        from map47 import Rolling

        for middle, delta, window, keep in (
            (.510, .0605, .098, True), (-.32, .0605, .098, False),
            (.510, .100, .098, False), (.510, .0605, .065, False),
        ):
            roll = Rolling()
            g = world(twist=(-.336, 0., 0.))
            g.diag.update(scan_ns=100000000, state_t=10.)
            roll.update(g, np.zeros(3), 1., 1)
            g.twist = (.553, 0., 0.)
            g.diag.update(scan_ns=200000000, state_t=10.098,
                          short31=dict(t=10.098, window_s=window,
                                       velocity=[[-.336, 0.], [middle, 0.], [.553, 0.]],
                                       net=[delta/.098, 0., 0.]))
            roll.update(g, np.array([delta, 0., 0.]), 1.094, 2)
            self.assertEqual(g.diag["map47"]["reset"] is None, keep)
            self.assertEqual(g.diag["map47"].get("velocity_vote63", False), keep)

    def test_two_faces_mixed_with_dense_shelf_remain_separate(self):
        from geometry42 import surfaces42, basis

        # An L with one short face, attached to a low-rise horizontal patch.
        points = [(x, 400, z, z, 1) for x in range(300, 901, 20) for z in range(100, 361, 20)]
        points += [(900, y, z, z, 1) for y in range(420, 661, 20) for z in range(100, 361, 20)]
        shelf = [(x, y, 220, 220, 1) for x in range(450, 850, 16) for y in range(422, 678, 16)]
        for axes in ([0, 1], [1, 0]):
            cloud = np.array(points + shelf, float)
            cloud[:, :2] = cloud[:, axes]
            faces, rest = surfaces42(cloud, basis(None))
            self.assertEqual(len(faces), 2)
            self.assertEqual(sorted(len(q) for q, _ in faces), [182, 434])
            self.assertCountEqual(map(tuple, rest), map(tuple, cloud[len(points):]))
            occ, note = Strict63().run10(cloud)
            self.assertEqual(note["geometry42"]["corner_retry63"], 1)
            self.assertTrue(occ[Strict63().cell32(*np.array([.60, .55])[axes])])

    def test_close_corner_does_not_switch_back_toward_same_obstacle(self):
        from boundary62 import approach
        from nav50 import Local

        for side in (-1, 1):
            local = Local(vmax=.9)
            local.prev[:] = [.36, .13*side]
            for i, angle in enumerate((.10, .21, .19, .23)):
                scene = build_scene([])
                group = dict(points=4000, count=3, sign=1, centre_mm=[480, side*650, 390],
                             cells=[[x, side*y] for x in range(7, 11) for y in range(5, 9)])
                approach(scene, {"path": {"evidence19": {"clusters": [group]}}})
                o = local.decide(scene, np.zeros(3), .1*i, np.array([2.4, side*2.4*angle]),
                                 np.zeros(2), np.empty((0, 2)), np.zeros(3))
                self.assertEqual(o.get("aim62"), "AVOID")
                self.assertLess(o["cmd"][2]*side, 0)
                self.assertGreater(o["cmd"][0], .30)
                if i == 0:
                    self.assertLessEqual(abs(o["cmd"][2]), .03675)


class December21(unittest.TestCase):
    def test_expiry_during_stale_or_slow_settling(self):
        from tests50 import Integration56
        from tests17 import sample

        for reason, bad in (("PROCESS_STALE", 11), ("UNKNOWN_GROUND", 1)):
            with self.subTest(reason=reason):
                h = Integration56()
                h.setUp()
                p = h.send(13)
                g = h.guard
                self.assertTrue(g.need_stop)
                for i in range(12):
                    h.t += .1
                    h.seq += 1
                    g.state(sample(h.t, .10 if reason == "UNKNOWN_GROUND" and i < 8 else 0.))
                    if h.t - g.service.checked > .7:
                        g.service.refresh("follow")
                    q = dict(p, t=h.t-.04, seq=h.seq, stamp=h.seq*100000000)
                    q["corridor38"] = dict(p["corridor38"], seq=q["seq"], stamp=q["stamp"])
                    if i < bad:
                        q.update(valid=False, why=reason, cmd=[0., 0., 0.], resume_eligible=True)
                    g.view(q)
                    for _ in range(4):
                        g.tick()
                    if i < 11:
                        self.assertFalse(g.need_stop)
                h.send(5)
                self.assertTrue(g.need_stop, h.events[-4:])
                self.assertEqual(h.client.stops, 1)
                self.assertEqual(sum(e.get("event") == "RECHECK_EXPIRED" for e in h.events), 1)
                self.assertEqual(sum(e.get("event") == "RESUME" for e in h.events), 1)

    def test_operator_cancels_extended_recheck(self):
        from tests50 import Integration56

        h = Integration56()
        h.setUp()
        h.send(13)
        g = h.guard
        g.stop("UNKNOWN_GROUND", release=False)
        g.resume_by = h.t
        g.tick()
        self.assertTrue(g.rechecking)
        g.stop("OPERATOR")
        n = len(h.client.commands)
        h.send(15)
        self.assertFalse(g.rechecking)
        self.assertIsNone(g.auto_task)
        self.assertEqual(len(h.client.commands), n)

    def test_live_map_backoff_keeps_recording(self):
        import tempfile
        from unittest.mock import patch
        from tests57 import scanframe
        from maps57 import Catalogue

        with tempfile.TemporaryDirectory() as out, patch("maps57.time.monotonic") as clock:
            c = Catalogue(out, None, "run")
            c.matcher62 = object()
            _, g = scanframe(1)
            g.place_features = np.moveaxis(np.mgrid[-10:11, -10:11], 0, -1).reshape(-1, 2)
            g.floor[:] = False
            clock.return_value = 10.
            for _ in range(45):
                c.add(g)
            self.assertEqual(c.count, 45)
            self.assertEqual(len(c.audit60), 1)
            self.assertEqual(c.deferred63, 2)
            clock.return_value = 19.
            for _ in range(15):
                c.add(g)
            self.assertEqual(len(c.audit60), 2)
            c.hyp = ("pending", None, None)
            for _ in range(15):
                c.add(g)
            self.assertEqual(len(c.audit60), 3)

    def test_present_completed_render_before_input(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        from collections import Counter
        from unittest.mock import Mock, patch
        from preview50 import Tap

        tap = Tap.__new__(Tap)
        tap.task, tap.done, tap.metrics = 1, False, Counter()
        tap.window = Mock(stale=False)
        tap.bg = SimpleNamespace(draw=None)
        with patch("time.monotonic", return_value=10.), patch("sys.stdin.isatty", return_value=False):
            for i, (task, age) in enumerate([(1, .17), (2, .16), (1, .31)]):
                seen = dict(seq=i, task=task, t=10.-age)
                tap.panel = SimpleNamespace(displayed=seen)
                tap.bg.draw = Future()
                tap.bg.draw.set_result(("hud", seen, {}))
                tap.input()
                self.assertIsNone(tap.bg.draw)
        self.assertEqual(tap.window.show.call_count, 1)
        self.assertEqual(tap.window.method_calls[0][0], "show")

    def test_render_finishing_during_processing_and_genuine_outage(self):
        from collections import Counter
        from concurrent.futures import Future
        from types import SimpleNamespace
        from unittest.mock import patch
        from preview50 import Tap, Window

        tap = Tap.__new__(Tap)
        tap.task, tap.done, tap.metrics = 1, False, Counter()
        tap.window = Window.__new__(Window)
        tap.window.stale, tap.window.mode = False, "follow"
        tap.window.down = tap.window.seen = None
        tap.bg = SimpleNamespace(draw=None)
        with patch("time.monotonic") as clock, patch("sys.stdin.isatty", return_value=False), \
             patch("cv2.imshow"), patch("cv2.waitKeyEx", return_value=-1), \
             patch("cv2.getWindowProperty", return_value=1):
            for i in range(100):
                seen = dict(seq=i, task=1, t=i * .1)
                tap.panel = SimpleNamespace(displayed=seen)
                tap.bg.draw = Future()
                clock.return_value = seen["t"] + .12
                tap.input()  # busy renderer at start of next poll
                tap.bg.draw.set_result(("hud", seen, {}))
                clock.return_value = seen["t"] + .218
                tap.input()  # just before the next push
            self.assertEqual(tap.metrics["hud_shown63"], 100)
            self.assertEqual(tap.metrics["display_expired62"], 0)
            clock.return_value = seen["t"] + .301
            tap.input()
            self.assertTrue(tap.window.stale)
            self.assertIsNone(tap.window.seen)
            self.assertEqual(tap.metrics["display_expired62"], 1)

    def test_detour_ramp_uses_checked_curvature(self):
        from copy import deepcopy
        from tests50 import Integration56
        from tests17 import sample
        from drive56 import verified

        for detour, width, yaw_rate in ((True, .55, .075), (True, .46, .045), (False, .55, .045)):
            h = Integration56()
            h.setUp()
            g = h.guard
            g.max_forward = .9
            p = deepcopy(h.send(23))
            h.t += .10
            cmd = [.30, 0., -.15]
            p.update(t=h.t-.04, seq=h.seq+1, stamp=p["stamp"]+100000000, cmd=cmd, checked=cmd)
            p["corridor38"].update(detour63=detour, width_m=width, scale=1.,
                                   proposal=cmd, cmd=cmd, seq=p["seq"], stamp=p["stamp"])
            self.assertTrue(verified(p, max_forward=.9))
            g.state(sample(h.t))
            g.view(p)
            g.tick()
            self.assertAlmostEqual(g.last[2], -yaw_rate, msg=h.events[-2:])
            self.assertAlmostEqual(g.last[0], 2 * yaw_rate)

    def test_open_detour_is_faster_but_width_limited(self):
        from unittest.mock import patch
        from tests57 import scanframe, settings, make_row
        from follow56 import Follow
        from drive56 import verified

        with patch("nav50.direct_clear", return_value=False):
            for width, cap in ((.60, .45), (.50, .36), (.46, .30)):
                controller = Follow(settings(), .86, max_forward=.9)
                with patch("nav50.corridor56", return_value=width):
                    for i in range(1, 23):
                        row, world = scanframe(i)
                        row.update(make_row(i, d=3., px=0))
                        row.update(y_m=0., x_m=3., bearing_deg=0.)
                        packet = controller.step(row, world)
                        packet["t"] = row["t_s"]
                    self.assertEqual(packet["cmd"][0], cap)
                    self.assertTrue(verified(packet, max_forward=.9))
                    if cap > .3:
                        packet["corridor38"]["width_m"] = .46
                        self.assertFalse(verified(packet, max_forward=.9))


class FieldIssues63(unittest.TestCase):
    def test_lost_prefers_short_turn_on_departure_side_before_reversing(self):
        from recovery57 import Search
        from tests57 import scanframe, settings
        from unittest.mock import patch
        for sign in (-1, 1):
            s = Search(settings(), step=True)
            r, g = scanframe(843, 0., "LOST")
            s.task = r["task"]
            s.start = s.first = r["t_s"] - 3.9
            s.pass_checked = True
            s.direction = sign
            def check(scene, path):
                return "COLLISION" if path[-1, 2] * sign > .11 else "CLEAR"
            with patch("recovery57.assess", side_effect=check), patch(
                    "recovery57.precise_scan", return_value=False):
                result = s.inspect57(r, g, build_scene([]))
            self.assertIsNotNone(result, r["seek57"])
            self.assertAlmostEqual(result[1][2], sign*.22)
            self.assertFalse(s.reversed)
            self.assertEqual(s.direction, sign)

    def test_source_expiry_is_independent_inside_same_occupied_bin(self):
        from grid50 import Map
        m = Map()
        empty = np.empty((0,2))
        for t, x, count in ((1., .433, 1), (2., .45, 2), (11., .45, 2), (13.1, .45, 1)):
            hits = np.array([[x, 0.]])
            s = m.update(np.zeros(3), t, hits, empty, hits, bulk=hits, other=empty,
                         fringe62=np.zeros(1, bool), source62=np.ones(1, bool))
            key = tuple(s.cells(hits)[0])
            self.assertTrue(s.occ[key])
            self.assertEqual(len(s.scan_sources63[key][0]), count)
        self.assertEqual(s.scan_sources63[key][0], [(.45, 0., 0.)])

    def test_fresh_successor_replaces_old_frame_without_retroactive_stop(self):
        from tests50 import Integration56
        h = Integration56()
        h.setUp()
        h.send(14)
        self.assertTrue(h.guard.need_stop)
        h.guard.frame["t"] = h.t - .15
        stops = h.client.stops
        h.send()
        self.assertEqual(h.client.stops, stops)
        self.assertTrue(h.guard.need_stop)

    def test_lost_can_recover_after_first_reversal_with_expired_bearing(self):
        from tests57 import scanframe, settings
        from recovery57 import Search
        from unittest.mock import patch
        search = Search(settings(), step=True)
        scene = build_scene([])
        r, g = scanframe(85, 0., "LOST")
        search.task = r["task"]
        search.start = search.first = r["t_s"] - 8.
        search.direction, search.reversed = -1, True
        search.extent, search.progress = [0., 1.64], 1.61
        r["identity"].update(prior_id=4, candidates=[
            dict(id=4, gate="ELIGIBLE", box=[1600.,10.,1800.,480.])])
        r["detector_count"] = 1
        with patch("recovery57.assess", return_value="COLLISION"), patch(
                "recovery57.precise_scan", side_effect=lambda s, a: 0 < a <= .065):
            self.assertIsNone(search.inspect57(r, g, scene))
            r["t_s"] += .8
            self.assertIsNone(search.inspect57(r, g, scene))
            self.assertEqual(r["seek57"]["phase"], "REVERSE_SCAN")
            r["t_s"] += .6
            action, cmd, _ = search.inspect57(r, g, scene)
            self.assertEqual(action, "SCAN")
            self.assertEqual(cmd[:2], [0., 0.])
            self.assertGreater(cmd[2], 0)
            self.assertLessEqual(cmd[2] * (.4 + cmd[2]/3), .065)
            self.assertLess(r["seek57"]["covered"], 95)
        with patch("recovery57.assess", return_value="COLLISION"), patch(
                "recovery57.precise_scan", return_value=False):
            self.assertIsNone(search.inspect57(r, g, scene))
            self.assertEqual(r["seek57"]["phase"], "SWEEP_COLLISION")

    def test_search_budget_is_not_obstacle_evidence(self):
        from nav50 import Local
        from unittest.mock import patch, Mock
        rear = Mock(return_value=True)
        scene = build_scene([])
        scene.live60 = True
        scene.rear = False
        with patch("nav50.search", return_value=([], "BUDGET", 6200)):
            out = Local().decide(scene, np.zeros(3), 1., np.array([2.,0.]), np.zeros(2),
                                 np.empty((0,2)), np.zeros(3), seq=1, check_rear=rear)
        rear.assert_not_called()
        self.assertEqual(out["cmd"], [0.,0.,0.])
        self.assertEqual(out["mode"], "REPLAN_BUDGET")

    def test_budget_with_a_real_front_obstacle_can_turn_without_reverse(self):
        from nav50 import Local
        from unittest.mock import patch, Mock
        rear = Mock(return_value=True)
        scene = build_scene([(.55,0.), (.65,.0), (.35,.45)])
        scene.rear = False
        scene.live60 = True
        scene.live_grid62 = dict(occ=[[11,0],[13,0],[7,9]], weak=[], drops=[])
        with patch("nav50.search", return_value=([], "BUDGET", 6200)):
            out = Local().decide(scene, np.zeros(3), 1., np.array([2.2,.65]), np.zeros(2),
                                 np.empty((0,2)), np.zeros(3), seq=1, check_rear=rear)
        rear.assert_not_called()
        self.assertEqual(out["mode"], "PIVOT")
        self.assertEqual(out["cmd"][:2], [0.,0.])
        self.assertLess(out["cmd"][2],0.)

    def test_precise_scan_rejects_live_conflict_and_unknown_source(self):
        from recovery57 import precise_scan
        scene = build_scene([(.40,0.)])
        key = cell(.40,0.)
        scene.pose62 = np.zeros(3)
        scene.live_grid62 = dict(occ=[[9,0]], weak=[], drops=[])
        scene.scan_sources63 = {key: ([(.45,0.,0.)], False, 0.)}
        self.assertTrue(precise_scan(scene, .105))
        for field in ("weak","drops","occ"):
            scene.live_grid62[field].append([-8, 0])
            self.assertFalse(precise_scan(scene, .105))
            scene.live_grid62[field].pop()
        scene.scan_sources63[key][0].append((.40,.01,0.))
        self.assertFalse(precise_scan(scene, .105))
        scene.scan_sources63.clear()
        self.assertFalse(precise_scan(scene, .105))

    def test_follow_range_curve(self):
        from tune63 import follow_speed, forward_cap
        for top in (.30, .60, .90):
            for goal in (.86, 1.15, 1.49):
                distances = np.arange(goal, 4.1, .001)
                caps = np.array([follow_speed(goal, d, top) for d in distances])
                self.assertAlmostEqual(caps[0], 0.)
                self.assertAlmostEqual(caps[-1], top)
                self.assertTrue(np.all(np.diff(caps) >= -1e-8))
                self.assertLess(np.diff(caps).max(), .002)
                self.assertTrue(all(c <= forward_cap(goal,d) for c,d in zip(caps,distances)))
            self.assertLess(follow_speed(.86, 1.1, top), follow_speed(.86, 1.5, top))
            self.assertLess(follow_speed(.86, 1.7, top), follow_speed(.86, 3., top))

    def test_lost_search_checks_sensor_cells_when_grid_rounds_into_nose(self):
        from tests57 import scanframe, settings
        from recovery57 import Search
        from follow56 import Follow
        from drive56 import verified
        from path6 import MID
        for danger in (False, True):
            controller = Follow(settings(), .86)
            search = Search(settings(), step=True)
            search.direction = -1
            for k in range(1, 22):
                yaw = -.385 * min(k-1, 3) / 3
                row, world = scanframe(k, yaw, "LOST")
                row["map17"].update(occ=[], weak=[], drops=[])
                if k <= 3:
                    controller.step(row, world, search=search)
                    search.direction = -1
                    continue
                cells = [[9,0], [9,1], [9,2]]
                if danger:
                    cells.append([8,0])
                row["map17"]["occ"] = cells
                world.occupied[tuple((np.array(cells)+MID).T)] = True
                world.diag["evidence19"].update(confirmed=cells, clusters=[
                    dict(decision="CONFIRMED", count=10, points=145, cells=cells,
                         kind42="BULK", sign=1, centre_mm=[433,57,381])])
                packet = controller.step(row, world, search=search)
            if danger:
                self.assertFalse(packet["valid"])
            else:
                self.assertEqual(packet["why"], "SCAN57", row["seek57"])
                # The shorter right arc clears these sensor cells. A larger
                # left arc must not win just because its rate is faster.
                self.assertEqual(packet["cmd"][2], -.22)
                self.assertEqual(row["seek57"]["probe_rad63"], .105)
                self.assertEqual(packet["cmd"][:2], [0., 0.])
                packet["t"] = row["t_s"]
                self.assertTrue(verified(packet, auto_search=True))
                # A single unconfirmed person must not disable geometric
                # refinement or authorize translation / target selection.
                row, world = scanframe(22, yaw, "LOST")
                row["map17"].update(occ=cells, weak=[], drops=[])
                row["identity"].update(prior_id=4, candidates=[
                    dict(id=4, gate="ELIGIBLE", box=[110.,25.,300.,500.])])
                row["detector_count"] = 1
                world.occupied[tuple((np.array(cells)+MID).T)] = True
                world.diag["evidence19"].update(confirmed=cells, clusters=[
                    dict(decision="CONFIRMED", count=10, points=145, cells=cells,
                         kind42="BULK", sign=1, centre_mm=[433,57,381])])
                packet = controller.step(row, world, search=search)
                self.assertEqual(packet["why"], "SCAN57", row["seek57"])
                self.assertEqual(packet["cmd"][:2], [0.,0.])
                self.assertIsNone(packet["track"])

    def test_depth_hold_with_failed_zero_command_requests_stop(self):
        from tests50 import Integration56

        harness = Integration56()
        harness.setUp()
        harness.send(12)
        harness.client.code = -1
        harness.guard.soft_hold("WIDE_DEPTH")
        self.assertEqual(harness.client.stops, 1)
        self.assertFalse(harness.guard.need_stop)

    def test_wide_primary_with_shared_foreground(self):
        from depth43 import estimate

        mask = np.zeros((1080, 1920), np.uint8)
        mask[245:545, 930:1020] = 1
        depth = np.r_[np.linspace(3.59, 3.74, 810), np.linspace(3.76, 4.50, 280)]
        points = np.c_[depth, depth * 0.01, depth * 0]
        uv = np.c_[np.full(len(depth), 975), 315 + np.arange(len(depth)) % 135]
        alt = uv.copy()
        alt[810:, 0] = 920
        pair = np.arange(len(depth)), points, uv, alt
        def metric(prior):
            return estimate(None, mask, prior37=prior, projected39=pair, review_wide=True)
        self.assertEqual(metric(None)[0]["status"], "WIDE_DEPTH")
        self.assertEqual(metric((2., 0., .1))[0]["status"], "WIDE_DEPTH")
        result, ids, _ = metric((3.6, 0., .1))
        self.assertEqual(result["status"], "OK")
        self.assertEqual(len(ids), 810)
        self.assertLess(result["x_m"], 3.74)
        points[-1, 0] = 2.1
        self.assertNotEqual(metric((3.6, 0., .1))[0]["status"], "OK")

    def test_fast_profile_and_verified_horizon(self):
        from tests57 import scanframe, settings, make_row
        from follow56 import Follow
        from drive56 import verified
        from path6 import MID
        from copy import deepcopy

        controller = Follow(settings(), .86, max_forward=.9)
        for i in range(1, 44):
            row, world = scanframe(i)
            row.update(make_row(i, d=4., px=0))
            row.update(y_m=0., x_m=4., bearing_deg=0.)
            if i == 43:
                world.weak[MID + 34, MID] = True
            packet = controller.step(row, world)
            packet["t"] = row["t_s"]
            if i == 42:
                self.assertEqual(packet["cmd"][0], .9, packet)
                self.assertGreaterEqual(packet["reach"], 1.676)
                self.assertTrue(verified(packet, max_forward=.9))
                self.assertFalse(verified(packet))
                forged = deepcopy(packet)
                forged["reach"] = forged["corridor38"]["probe_m"] = .56
                self.assertFalse(verified(forged, max_forward=.9))
        self.assertLessEqual(packet["cmd"][0], .3)

    def test_speed_reaches_guard_then_tapers_with_distance(self):
        from tests57 import scanframe, settings, make_row, sample
        from tests17 import MockClient
        from follow56 import Follow
        from drive56 import Guard
        from service54 import Service

        controller = Follow(settings(), .86, max_forward=.9)
        client = MockClient()
        now = 10.
        guard = Guard(client, lambda event: None, lambda: now, short_goal=.86,
                      auto_follow=True, max_forward=.9)
        guard.service = Service(guard, {}, True, lambda: now)
        position = 0.
        for i in range(1, 101):
            now += .1
            position += .1 * guard.last[0]
            distance = max(1.2, 4. - .07 * max(0, i - 50))
            row, world = scanframe(i)
            row.update(make_row(i, d=distance))
            row.update(y_m=0., x_m=distance, bearing_deg=0.)
            world.diag["odom30"] = row["path"]["odom30"] = [position, 0., 0.]
            world.twist = row["path"]["twist"] = list(guard.last)
            packet = controller.step(row, world)
            packet["t"] = now - .04
            feedback = sample(now, speed=guard.last[0])
            feedback["position"][0] = position
            guard.state(feedback)
            if now - guard.service.checked > .7:
                guard.service.refresh("follow")
            guard.view(packet)
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
            self.assertIsNone(guard.fault)
            if i == 48:
                self.assertEqual(guard.last[0], .90, packet)
        self.assertGreater(guard.last[0], 0.)
        self.assertLessEqual(guard.last[0], .16)

    def test_wide_recovery_restarts_after_missing_scan(self):
        from unittest.mock import patch
        from tests50 import VisualTests
        from depth43 import estimate

        visual = VisualTests()
        self.addCleanup(visual.doCleanups)
        visual.setUp()
        depth = np.r_[np.linspace(3.59, 3.74, 810), np.linspace(3.76, 4.50, 280)]
        points = np.c_[depth, depth * 0.01, depth * 0]
        uv = np.c_[np.full(len(depth), 975), 315 + np.arange(len(depth)) % 135]
        alt = uv.copy()
        alt[810:, 0] = 920
        pair = np.arange(len(depth)), points, uv, alt
        with patch("person6.estimate", new=estimate), patch("depth43.project_pair", return_value=pair):
            visual.t.previous37 = None
            self.assertEqual(visual.push(2, 309)["status"], "WIDE_DEPTH")
            for i in range(3, 11):
                row = visual.push(i, 309)
                self.assertEqual(row["status"], "OK", row.get("review63"))
                self.assertEqual(row["review63"], "SHARED_TORSO")
                self.assertEqual(row["support"], 810)

    def test_search_aborts_translation_on_person_or_drop(self):
        from tests57 import scanframe, settings
        from recovery57 import Search
        from path6 import MID

        for hazard in ("person", "drop", "no_floor"):
            search = Search(settings(), step=True)
            search.task = 1
            search.pass_checked = True
            search.start = search.first = .1
            search.pass_moving = True
            search.bypass = (np.zeros(2), 0., 1., .1, 1)
            row, world = scanframe(12, state="LOST")
            if hazard == "person":
                row["detector_count"] = 1
            elif hazard == "drop":
                world.down[MID + 10, MID] = True
            else:
                world.floor[:] = False
            self.assertIsNone(search.inspect57(row, world, build_scene([])))
            self.assertIsNone(search.bypass)

    def test_bypass_interrupted_before_translation_is_replanned(self):
        from tests57 import scanframe, settings
        from recovery57 import Search
        from unittest.mock import patch
        search = Search(settings(), step=True)
        search.remember(dict(state="TRACK", identity_check="SINGLE", status="OK",
                             box=[730,200,870,600], task=1, target_id=1, t_s=0.), {})
        search.start = search.first = .1
        scene = build_scene([])
        with patch("recovery57.bypass_route", side_effect=[None, (.42, 1.), (-.42, 1.)]):
            for k in (12,13,14,15,22):
                row, world = scanframe(k, state="LOST")
                if k == 14:
                    row["detector_count"] = 1
                action = search.inspect57(row, world, scene)
                if k == 13:
                    self.assertEqual(row["seek57"]["phase"], "BYPASS_TURN")
                if k == 14:
                    self.assertIsNone(action)
            self.assertEqual(row["seek57"]["phase"], "BYPASS_TURN")
            self.assertLess(action[1][2], 0.)

    def test_lost_bypass_then_scan(self):
        from tests57 import scanframe, settings, sample
        from tests50 import Integration56
        from recovery57 import Search
        from drive56 import verified
        from path6 import MID
        from grid50 import rot
        import copy

        harness = Integration56()
        harness.setUp()
        guard = harness.guard
        guard.scan_enabled = guard.step57 = True
        controller = harness.controller
        search = Search(settings(), step=True)
        search.remember(dict(state="TRACK", identity_check="SINGLE", status="OK",
                             box=[730, 200, 870, 600], task=1, target_id=1, t_s=0.,
                             x_m=2., y_m=.3), dict(goal=.86))
        position = np.zeros(2)
        yaw = 0.
        bypass = False
        for i in range(1, 210):
            row, world = scanframe(i, yaw, "LOST")
            world.diag["odom30"] = row["path"]["odom30"] = [*position, yaw]
            point = (np.array([.75, 0.]) - position) @ rot(yaw)
            cell = np.rint(point / .05).astype(int)
            world.occupied[tuple(cell + MID)] = True
            cells = [cell.tolist()]
            row["map17"].update(occ=cells, weak=[], drops=[])
            world.diag["evidence19"].update(confirmed=cells, clusters=[
                dict(decision="CONFIRMED", points=350, count=10, cells=cells,
                     centre_mm=[*(point * 1000).astype(int).tolist(), 300], kind42="BULK", sign=1)])
            world.twist = row["path"]["twist"] = list(guard.last)
            packet = controller.step(row, world, search=search)
            harness.t += .1
            packet["t"] = harness.t - .04
            feedback = sample(harness.t, speed=guard.last[0], w=guard.last[2])
            feedback.update(position=[*position.tolist(), 0.], heading=float(yaw))
            guard.state(feedback)
            if harness.t - guard.service.checked > .7:
                guard.service.refresh("follow")
            guard.view(packet)
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
            self.assertIsNone(guard.fault)
            if packet["valid"]:
                self.assertTrue(verified(packet, auto_search=True), packet)
            if packet["cmd"][0]:
                self.assertEqual(packet["why"], "BYPASS57")
                self.assertLessEqual(packet["cmd"][0], .12)
                self.assertFalse(verified(packet))
                forged = copy.deepcopy(packet)
                forged["proof57"]["detectors"] = 1
                self.assertFalse(verified(forged, auto_search=True))
                bypass |= guard.last[0] > 0
            if bypass and packet["why"] == "SCAN57" and guard.last[2]:
                break
            position += rot(yaw)[:, 0] * guard.last[0] * .1
            yaw += guard.last[2] * .1
        self.assertTrue(bypass, row["seek57"])
        self.assertGreater(position[0], .75)
        self.assertEqual(packet["why"], "SCAN57")
        self.assertLess(row["seek57"]["covered"], 5.)

    def test_near_loss_scans_then_stops_after_one_turn(self):
        import math
        from tests57 import scanframe, settings
        from recovery57 import Search
        from follow56 import Follow
        from drive56 import verified

        controller = Follow(settings(), .86)
        search = Search(settings(), step=True)
        search.remember(dict(state="TRACK", identity_check="SINGLE", status="OK",
                             box=[0, 100, 420, 980], task=1, target_id=1, t_s=0.,
                             x_m=.82, y_m=.77), dict(goal=.86))
        yaw = 0.
        for i in range(1, 251):
            row, world = scanframe(i, math.remainder(yaw, math.tau), "LOST")
            packet = controller.step(row, world, search=search)
            packet["t"] = row["t_s"]
            if packet["valid"]:
                self.assertTrue(verified(packet, auto_search=True))
                self.assertEqual(packet["cmd"][0], 0)
            yaw += packet["cmd"][2] * .1
        self.assertAlmostEqual(yaw, math.tau, delta=.04)
        self.assertFalse(packet["valid"])
        self.assertEqual(row["seek57"]["phase"], "SCAN_DONE")


class StopRecovery63(unittest.TestCase):
    """Exercise the live supervisor and planner with a disconnected SDK double."""
    def setUp(self):
        from tests57 import Tests
        self.scan = Tests()
        self.scan.setUp()
        self.h = self.scan.h
        self.g = self.h.guard
        self.g.scan_enabled = True
        self.h.send(12)
        self.assertTrue(self.g.need_stop)

    def search(self, count):
        from tests17 import sample
        for _ in range(count):
            self.h.t += .1
            self.h.seq += 1
            p = self.scan.plan(self.h.seq, state="LOST")
            self.g.state(sample(self.h.t))
            self.g.view(p)
            self.g.auto_start(lambda: None, lambda: False)
            self.g.tick()
            self.g.service.poll()

    def disconnect(self, send, failures=3, code=3104):
        h = self.h
        def stop():
            h.client.stops += 1
            if h.client.stops <= first + failures:
                h.t += .080
                return code
            return 0
        first = h.client.stops
        h.client.StopMove = stop
        original = h.client.Move
        def timeout(*args):
            original(*args)
            h.t += .080
            return 3104
        h.client.Move = timeout
        send(1)
        h.client.Move = original
        self.n = self.g.moves
        self.assertFalse(self.g.active)
        self.assertFalse(any(self.g.last))

    def test_search_timeout_then_standstill_and_fresh_scan(self):
        self.search(20)
        self.assertEqual(self.g.session, (1, None))
        self.assertNotEqual(self.g.last[2], 0.)
        self.disconnect(self.search, failures=4)
        self.assertEqual(self.g.auto_task, 1)
        self.assertIsNone(self.g.fault)
        self.assertEqual(self.g.reason(), "STOP_ACK_WAIT")
        self.search(7)
        self.assertEqual(self.g.moves, self.n)
        self.search(10)
        self.assertGreater(self.g.moves, self.n)
        self.assertEqual(self.g.session, (1, None))
        self.assertNotEqual(self.g.last[2], 0.)
        events = self.h.events
        ack = next(e for e in events if e["event"] == "STOP_RETRY" and e["acknowledged"])
        quiet = next(e for e in events if e["event"] == "QUIET" and e["t"] > ack["t"])
        restart = next(e for e in events if e["event"] == "FRESH_BACK" and e["t"] > quiet["t"])
        self.assertGreaterEqual(restart["seq"] - quiet["seq"], 3)
        self.assertTrue(any(e["event"] == "SERVICE" and e["source"] == "start"
                            and quiet["t"] < e["t"] <= restart["t"] for e in events))

    def test_missing_ack_cannot_be_replaced_by_quiet_feedback(self):
        self.disconnect(self.h.send, failures=100)
        self.h.send(8)
        self.assertGreater(self.g.stops, 3)
        self.assertEqual(self.g.moves, self.n)
        self.h.send(20)
        self.assertEqual(self.g.fault, "STOP_NOT_ACKNOWLEDGED")
        self.assertIsNone(self.g.auto_task)
        self.assertEqual(self.g.moves, self.n)

    def test_cancel_during_retry_prevents_restart(self):
        self.disconnect(self.h.send)
        self.g.stop("OPERATOR")
        self.h.send(18)
        self.assertGreater(self.g.stops, 3)
        self.assertIsNone(self.g.auto_task)
        self.assertFalse(self.g.active)
        self.assertEqual(self.g.moves, self.n)

    def test_non_timeout_failure_remains_fatal(self):
        self.disconnect(self.h.send, code=3102)
        self.assertEqual(self.g.fault, "STOP_NOT_ACKNOWLEDGED")
        self.h.send(12)
        self.assertEqual(self.g.moves, self.n)

    def test_ack_without_post_ack_feedback_remains_stopped(self):
        self.disconnect(self.h.send)
        for _ in range(28):
            self.h.t += .1
            self.g.tick()
        self.assertEqual(self.g.fault, "STOP_UNVERIFIED")
        self.assertEqual(self.g.moves, self.n)

    def test_new_route_required_after_stop_recovery(self):
        self.disconnect(self.h.send)
        self.h.send(12, danger=True)
        self.assertEqual(self.g.moves, self.n)
        self.h.send(15)
        self.assertGreater(self.g.moves, self.n)
        self.assertEqual(self.g.session, (1, 1))

    def test_early_ack_still_requires_three_plans_after_quiet(self):
        self.disconnect(self.h.send, failures=2)
        self.h.send(15)
        quiet = next(e for e in self.h.events if e["event"] == "QUIET")
        restart = next(e for e in self.h.events if e["event"] == "FRESH_BACK")
        self.assertGreaterEqual(restart["seq"] - quiet["seq"], 3)

    def test_unavailable_service_cannot_resume_even_after_ack(self):
        self.disconnect(self.h.send)
        original = self.h.client.GetState
        self.h.client.GetState = lambda data: 3104
        self.h.send(15)
        self.assertEqual(self.g.moves, self.n)
        self.assertFalse(self.g.active)
        self.h.client.GetState = original
        self.h.send(15)
        self.assertGreater(self.g.moves, self.n)

    def test_non_timeout_during_retry_latches_immediately(self):
        self.disconnect(self.h.send)
        self.h.client.StopMove = lambda: 3102
        self.h.send(4)
        self.assertEqual(self.g.fault, "STOP_NOT_ACKNOWLEDGED")
        self.assertIsNone(self.g.auto_task)
        self.assertEqual(self.g.moves, self.n)

    def test_pending_recovery_cue_precedes_scan_plan(self):
        from field56 import cue
        r = dict(state="LOST", follow6=dict(why="SCAN57"))
        self.assertEqual(cue(r, dict(why="STOP_ACK_WAIT"))[0], "STOP / RETRY")
        waiting = dict(why="CHECKING_STOP", waiting35=True, auto_task=1)
        self.assertEqual(cue(r, waiting)[0], "AUTO / STOP CHECK")
        self.assertEqual(cue(r, dict(waiting, why="WAIT_FRESH"))[0], "AUTO / RECHECK")


class ReverseFeedback63(unittest.TestCase):
    def test_restart_progress_is_relative_to_this_start_and_bounded(self):
        from drive56 import ReverseProgress
        w = ReverseProgress(1, (0., 0.), 0.)
        w.sent(0., -.20, -.45)
        w.pause(.5)
        w.check(1., (.022, 0.))
        w.sent(1., -.20, -.45)
        w.check(1.4, (.011, 0.))
        self.assertIsNone(w.check(1.51, (-.004, 0.)))
        self.assertAlmostEqual(w.stats()["burst_m"], .026)
        self.assertEqual(w.check(1.85, (-.004, 0.)), "RESTART_NO_PROGRESS")

    def test_old_progress_does_not_excuse_a_stalled_restart(self):
        from drive56 import ReverseProgress
        w = ReverseProgress(1, (0., 0.), 0.)
        w.sent(0., -.20, -.45)
        w.pause(.5)
        w.check(1., (.022, 0.))
        w.sent(1., -.20, -.45)
        for i in range(1, 6):
            w.check(1. + i * .09, (0., 0.))
        self.assertEqual(w.check(1.51, (0., 0.)), "RESTART_NO_PROGRESS")

    def test_five_interrupted_starts_are_not_continuous_motion(self):
        from drive56 import ReverseProgress
        w = ReverseProgress(1, (0., 0.), 0.)
        t = 0.
        for duration in (.112, .481, .222, .416, .271):
            w.sent(t, -.08, -.45)
            self.assertIsNone(w.check(t + duration, (0., 0.)))
            w.pause(t + duration)
            t += duration + 2.
        self.assertEqual(w.starts, 5)
        self.assertAlmostEqual(w.commanded_s, 1.502)
        self.assertAlmostEqual(w.ramp_s, 1.502)
        self.assertAlmostEqual(w.continuous_s, .271)
        self.assertAlmostEqual(w.commanded_m, .12016)
        w.sent(t, -.2, -.45)
        self.assertEqual(w.check(t + .41, (0., 0.)), "RESTART_NO_PROGRESS")

    def test_continuous_motion_and_body_axis(self):
        from drive56 import ReverseProgress
        w = ReverseProgress(1, (0., 0.), np.pi/2)
        w.sent(0., -.2, -.2)
        self.assertIsNone(w.check(1.49, (0., 0.)))
        self.assertEqual(w.check(1.51, (0., 0.)), "CONTINUOUS_NO_PROGRESS")
        self.assertEqual(w.check(1.52, (0., .04)), "WRONG_DIRECTION")
        self.assertIsNone(w.check(1.53, (0., -.011)))
        self.assertEqual(w.ramp_s, 0.)


class RetreatContinuity63(unittest.TestCase):
    def test_overlap_pause_preserves_endpoint_without_authorizing_motion(self):
        h = self.h
        first = h.feed()
        leg = first["proof57"]["leg_seq"]
        def overlap(r, g):
            r.update(identity_check="TARGET_OVERLAP", detector_count=2, track_ids=[1,51])
        for _ in range(3):
            paused = h.feed(-.04, mut=overlap)
            self.assertFalse(paused["valid"])
            self.assertEqual(paused["cmd"], [0.,0.,0.])
        resumed = h.feed(-.055)
        self.assertEqual(resumed["proof57"]["leg_seq"], leg)
        self.assertAlmostEqual(resumed["proof57"]["remaining"], .145)
        h.feed(-.06, mut=overlap)
        self.assertFalse(h.feed(-.065, weak=True)["valid"])

    def setUp(self):
        from tests58 import Checks58
        self.h = Checks58()
        self.h.setUp()
        self.h.warm()

    @staticmethod
    def visual(state, confidence=.33, tid=1):
        def modify(r, g):
            r.update(conf=confidence, detector_count=1, track_ids=[tid])
            r["identity"].update(prior_id=tid, candidates=[dict(id=tid, confidence=confidence)])
            if state != "TRACK":
                r.update(state=state, identity_check=state)
                if state != "REBOUND":
                    r.update(target_id=None, status="NO_TARGET", x_m=None, y_m=None)
        return modify

    def test_threshold_and_no_start_on_weak_observation(self):
        from person53 import Target
        from person6 import settings
        cfg = settings()
        original = cfg["perception"]["eligible_conf"]
        target = Target(cfg, "跟随穿黄色鞋子的人", client=object(), preview=True)
        self.assertEqual(target.lock.detect["eligible_conf"], .4)
        self.assertEqual(cfg["perception"]["eligible_conf"], original)
        self.assertEqual(self.h.feed(mut=self.visual("TRACK", .399))["why"], "WEAK_TARGET")
        self.assertEqual(self.h.feed(mut=self.visual("TRACK", .4))["why"], "BACKUP57")

    def test_one_leg_despite_visual_interruptions(self):
        from drive56 import verified
        from copy import deepcopy
        h = self.h
        for _ in range(8):
            first = h.feed(run=True)
        self.assertLess(h.guard.last[0], 0.)
        leg = first["proof57"]["leg_seq"]
        stops = h.guard.stops
        for i, state in enumerate(("LOST", "LOST", "CONFIRM", "REBOUND", "TRACK", "TRACK"), 1):
            p = h.feed(-i*.012, mut=self.visual(state, .45 if i==6 else .33), run=True)
            self.assertEqual(p["why"], "BACKUP57", h.r["nav50"])
            self.assertEqual(p["proof57"]["leg_seq"], leg)
            self.assertAlmostEqual(p["proof57"]["remaining"], .2-i*.012)
            self.assertEqual(h.r["rear58"]["queried_cells"], 0)
            self.assertLess(h.guard.last[0], 0.)
            self.assertEqual(h.guard.stops, stops)
            self.assertTrue(verified(p))
            if i == 1:
                self.assertIsNone(p["track"])
                forged = deepcopy(p)
                forged["proof57"]["trail58"]["epoch"] += 1
                self.assertFalse(h.guard.accepts(forged))
        p = h.feed(-.09, weak=True, mut=self.visual("LOST"), run=True)
        self.assertFalse(p["valid"])
        self.assertFalse(h.guard.need_stop)
        self.assertEqual(h.r["rear58"]["reason"], "REAR_WEAK")

    def test_no_unstarted_or_changed_identity_motion(self):
        self.h.feed()
        packet = self.h.feed(mut=self.visual("LOST"))
        self.assertFalse(self.h.guard.accepts(packet))
        self.assertFalse(self.h.feed(mut=self.visual("LOST", tid=4))["valid"])

    def test_acceleration_through_visual_dip_to_original_endpoint(self):
        h = self.h
        for _ in range(8):
            p = h.feed(run=True)
        leg = p["proof57"]["leg_seq"]
        stops = h.guard.stops
        x = 0.
        for i in range(30):
            self.assertLess(h.guard.last[0], 0.)
            x += .1*h.guard.last[0]
            state = ("LOST", "LOST", "CONFIRM", "REBOUND", "TRACK")[min(i, 4)]
            p = h.feed(x, mut=self.visual(state, .4469 if i >= 4 else .383), run=True)
            if h.r["nav50"].get("leg62"):
                break
            self.assertEqual(h.guard.stops, stops)
            self.assertEqual(p["proof57"]["leg_seq"], leg)
        self.assertAlmostEqual(h.r["nav50"]["backed_m"], .20, delta=.0051)
        self.assertGreaterEqual(h.guard.last[0], 0.)
        self.assertTrue(any(ev["event"] == "BACKUP_PROGRESS" for ev in h.h.events))

    def test_braking_cause_takes_priority_over_visual_loss(self):
        for _ in range(8):
            self.h.feed(run=True)
        def drift(r, g):
            self.visual("LOST")(r, g)
            g.twist = r["path"]["twist"] = [.15, 0., 0.]
        p = self.h.feed(mut=drift, run=True)
        self.assertEqual(self.h.r["nav50"]["mode"], "BACKUP_BRAKE")
        self.assertEqual(p["why"], "PATH_BLOCKED")
        self.assertEqual(self.h.r["sweep17"]["blocked_stage"], "BACKUP_BRAKE")
        self.assertFalse(self.h.guard.need_stop)


class LostRetreat63(unittest.TestCase):
    def test_acknowledged_scan_ends_previous_reverse_reference(self):
        from drive56 import ReverseProgress
        guard = self.h.guard
        old = ReverseProgress(1, (-.10, 0.), 0.)
        old.sent(0., -.18, -.45)
        old.pause(.044)
        guard.reverse_watch = old
        guard.walk57 = ((1, "BACKUP", 1), [-.10, 0.], 0., 0., 0.)
        for _ in range(19):
            self.frame(obstacle=None, run=True)
        self.assertNotEqual(guard.last[2], 0.)
        self.assertIsNone(guard.reverse_watch)
        self.assertIsNone(guard.walk57)
        for _ in range(15):
            self.frame(obstacle=.40, run=True)
            if guard.last[0] < 0:
                break
        self.assertLess(guard.last[0], 0.)
        self.assertEqual(guard.reverse_watch.xy, (0., 0.))
        self.assertEqual(guard.reverse_watch.starts, 1)
        self.assertEqual(guard.reverse_watch.heading, guard.feedback["heading"])
        self.assertFalse(any(e["event"] == "BACKUP_STALLED" for e in self.h.events))

    def setUp(self):
        from tests57 import settings
        from tests50 import Integration56
        from recovery57 import Search
        self.h = Integration56()
        self.h.setUp()
        guard = self.h.guard
        guard.scan_enabled = guard.step57 = guard.reverse57 = guard.retrace58 = True
        self.search = Search(settings(), step=True)
        self.search.remember(dict(task=1, state="TRACK", status="OK", target_id=2,
                                  identity_check="SINGLE", box=[400, 30, 500, 800], t_s=0.), {})
        self.k = 0

    def frame(self, x=0., obstacle=.45, *, people=0, epoch=1, weak=False, run=False,
              found=False, review=False, lateral=0, extra=None, visual=None):
        from tests58 import row
        from tests17 import sample
        from path6 import MID
        from drive56 import verified
        self.k += 1
        h = self.h
        h.t += .1
        guard = h.guard
        r, g = row(self.k, x, blocked=False, weak=weak, epoch=epoch)
        if guard.frame and guard.frame.get("why") == "BACKUP_NOT_ACTIVE":
            r["inactive_leg63"] = guard.frame["proof57"]["leg_seq"]
        r.update(state="LOST", status="NO_TARGET", target_id=None, detector_count=people,
                 identity_check="LOST", identity=dict(candidates=[], prior_id=2))
        if found:
            r["identity"].update(reason="ACCEPTED")
            r.update(state="TRACK", status="OK", target_id=2, track_ids=[2],
                     detector_count=1, identity_check="SINGLE")
        if review:
            r.update(state="REVIEW", status="NO_CURRENT_FIX", target_id=2, track_ids=[2],
                     detector_count=people or 1, identity_check="REVIEW",
                     visual53=dict(id=2, result="FULL_REVIEW", depth_status="OK",
                                   source="MASK_NOW", measured_m=2.18))
            r["identity"]["candidates"] = [dict(id=2, gate="ELIGIBLE", box=[1064, 0, 1322, 641])]
            if extra is not None:
                r.update(detector_count=2, box=[975, 97, 1138, 602],
                         overlap_review=dict(raw=[dict(box=[975, 97, 1138, 602],
                                                       confidence=.89, track_id=2), extra]))
        g.twist = r["path"]["twist"] = list(guard.last)
        if obstacle is not None:
            i = round((obstacle-x)/D)
            g.occupied[MID+i, MID+lateral] = True
            cells = [[i, lateral]]
            r["map17"]["occ"] = cells
            r["path"]["evidence19"].update(confirmed=cells, clusters=[
                dict(decision="CONFIRMED", points=350, count=10, cells=cells,
                     centre_mm=[50*i, 50*lateral, 300], kind42="BULK", sign=1)])
        if visual:
            visual(r)
        self.r = r
        p = h.controller.step(r, g, search=self.search)
        p["t"] = h.t - .04
        if p["valid"]:
            self.assertTrue(verified(p, auto_search=True), p)
        if run:
            f = sample(h.t, speed=guard.last[0], w=guard.last[2])
            f["position"] = [x, 0., 0.]
            guard.state(f)
            if h.t - guard.service.checked > .7:
                guard.service.refresh("follow")
            guard.view(p)
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
            self.assertIsNone(guard.fault)
        return p

    def test_search_does_not_restart_reverse_on_small_unrelated_boxes(self):
        from drive56 import verified
        from copy import deepcopy
        def raw(r):
            r.update(track_ids=[], single_raw64=dict(box=[705,702,766,785], confidence=.19))
            r["identity"]["reason"] = "NO_TRACK"
        def other(r):
            r.update(track_ids=[56])
            r["identity"].update(reason="LOW_RECENT", candidates=[dict(
                id=56, confidence=.44, box=[705,702,766,785], gate="ELIGIBLE", recent_cos=-.09)])
        self.assertFalse(self.frame(people=1, visual=other)["valid"])
        for _ in range(8):
            first = self.frame(run=True)
        self.assertLess(self.h.guard.last[0], 0)
        leg = first["proof57"]["leg_seq"]
        for visual in (raw, other):
            p = self.frame(-.025, people=1, run=True, visual=visual)
            self.assertEqual(p["proof57"]["leg_seq"], leg)
            self.assertLess(self.h.guard.last[0], 0)
        bad = deepcopy(p)
        bad["proof57"]["continuation63"]["other64"]["recent_cos"] = .8
        self.assertFalse(verified(bad, auto_search=True))
        self.assertFalse(self.frame(-.04, people=1, run=True)["valid"])
        self.assertEqual(self.r["seek57"]["phase"], "BACKUP_WAIT_VISION")
        resumed = self.frame(-.04, run=True)
        self.assertEqual(resumed["proof57"]["leg_seq"], leg)

    def test_lost_weak_boxes_allow_only_verified_reverse(self):
        from tests58 import row
        from drive56 import verified
        from path6 import MID
        from copy import deepcopy
        seq = 0
        for confidence in (.21, .55):
            seq += 1
            r,g = row(seq,blocked=False)
            raw = [dict(confidence=confidence, box=[640,390,740,512]),
                   dict(confidence=.11, box=[646,410,740,515])]
            r.update(state="LOST", identity_check="LOST", status="NO_TARGET", target_id=None,
                     track_ids=[], identity=dict(prior_id=2, reason="NO_TRACK", candidates=[]),
                     detector_count=2, overlap_review=dict(raw=raw))
            g.occupied[MID+8, MID] = True
            r["map17"]["occ"] = [[8,0]]
            g.diag["evidence19"].update(confirmed=[[8,0]], clusters=[
                dict(decision="CONFIRMED", points=200, count=10, cells=[[8,0]],
                     centre_mm=[400,0,300], kind42="BULK", sign=1)])
            p = self.h.controller.step(r,g,search=self.search)
            p["t"] = r["t_s"]
            if confidence < .4:
                self.assertEqual(p["why"], "BACKUP57")
                self.assertTrue(verified(p, auto_search=True))
                bad = deepcopy(p)
                bad["proof57"]["weak_boxes63"][0]["confidence"] = .6
                self.assertFalse(verified(bad, auto_search=True))
            else:
                self.assertFalse(p["valid"])

    def test_failed_rear_check_still_evaluates_clear_turn(self):
        for _ in range(12):
            p = self.frame(obstacle=.50, weak=True)
        self.assertEqual(self.r["rear58"]["reason"], "REAR_WEAK")
        self.assertEqual(p["why"], "SCAN57", self.r["seek57"])
        self.assertEqual(p["cmd"][:2], [0.,0.])

    def test_lost_scan_rate_and_guard(self):
        from copy import deepcopy
        for _ in range(19):
            p = self.frame(obstacle=None, run=True)
        self.assertEqual(abs(p["cmd"][2]), .30)
        self.assertEqual(abs(self.h.guard.last[2]), .30)
        old = deepcopy(p)
        old["checked"] = old["cmd"] = old["proof57"]["cmd"] = [0., 0., .40]
        self.assertFalse(self.h.guard.accepts(old))

    def test_visible_review_to_scan_keeps_authorization(self):
        for _ in range(12):
            self.frame(obstacle=None, run=True, found=True)
        self.assertEqual(self.h.guard.session, (1, 2))
        for _ in range(17):
            p = self.frame(obstacle=None, run=True, review=True)
        self.assertEqual(p["why"], "SCAN57")
        self.assertEqual(abs(p["cmd"][2]), .20)
        self.assertEqual(self.h.guard.session, (1, None))
        self.assertNotEqual(self.h.guard.last[2], 0.)
        for _ in range(15):
            self.frame(obstacle=None, run=True, found=True)
        self.assertEqual(self.h.guard.session, (1, 2))
        self.assertGreater(self.h.guard.last[0], 0.)
        self.assertFalse(any(e["event"]=="AUTO_CANCEL" for e in self.h.events))

    def test_review_front_blocked_uses_one_mapped_leg(self):
        for _ in range(10):
            self.frame(obstacle=None, run=True, found=True)
        x = 0.
        for _ in range(45):
            p = self.frame(x, obstacle=.40, review=True, run=True)
            if self.r["nav50"].get("leg62"):
                break
            if p.get("action57") == "BACKUP":
                self.assertIsNone(p["track"])
                self.assertEqual(p["proof57"]["state"], "REVIEW")
                self.assertEqual(p["cmd"][1:], [0.,0.])
            x += self.h.guard.last[0]*.1
        self.assertAlmostEqual(x, -.20, delta=.0051)
        self.assertEqual(self.h.guard.auto_task, 1)

    def test_review_escape_requires_single_target_and_rear_clearance(self):
        self.assertFalse(self.frame(review=True, people=2, obstacle=.40)["valid"])
        self.assertNotIn("rear58", self.r)
        self.assertFalse(self.frame(review=True, weak=True, obstacle=.40)["valid"])
        self.assertIn("rear58", self.r)
        self.assertEqual(self.r["rear58"]["reason"], "REAR_WEAK")

    def test_review_reverse_keeps_endpoint_across_weak_peripheral_box(self):
        from copy import deepcopy
        extra = dict(box=[1131, 397, 1187, 505], confidence=.1875)
        for _ in range(8):
            first = self.frame(obstacle=.40, lateral=0, review=True, run=True)
        self.assertLess(self.h.guard.last[0], 0.)
        p = self.frame(-.04, obstacle=.40, review=True, run=True, extra=extra)
        self.assertEqual(p["why"], "BACKUP57")
        self.assertEqual(p["proof57"]["leg_seq"], first["proof57"]["leg_seq"])
        self.assertAlmostEqual(p["proof57"]["remaining"], .16)
        self.assertEqual(self.r["rear58"]["queried_cells"], 0)
        self.assertLess(self.h.guard.last[0], 0.)
        for delta in (dict(confidence=.4), dict(track_id=10), dict(box=[980, 100, 1190, 580])):
            forged = deepcopy(p)
            forged["proof57"]["review_boxes63"][1].update(delta)
            self.assertFalse(self.h.guard.accepts(forged))
        p = self.frame(-.05, obstacle=.40, review=True, run=True, extra=dict(extra, track_id=10))
        self.assertFalse(p["valid"])
        self.assertFalse(self.h.guard.need_stop)

    def test_review_retreat_rejects_mismatched_proof(self):
        from copy import deepcopy
        p = self.frame(obstacle=.40, review=True)
        self.assertEqual(p["why"], "BACKUP57")
        for delta in (dict(review_retreat_m63=.8), dict(lost_target63=None),
                      dict(detectors=2), dict(identity="LOST"), dict(state="LOST")):
            bad = deepcopy(p)
            bad["proof57"].update(delta)
            self.assertFalse(self.h.guard.accepts(bad))
        self.h.guard.step57 = False
        self.assertFalse(self.h.guard.accepts(p))

    def test_same_backup_action_across_review_preserves_task_and_leg(self):
        for _ in range(10):
            first = self.frame(obstacle=.40, found=True, run=True)
        guard = self.h.guard
        self.assertLess(guard.last[0], 0.)
        stops = guard.stops
        for i in range(1, 8):
            p = self.frame(-.01*i, obstacle=.40, review=i < 6, found=i >= 6, run=True)
            self.assertEqual(p["proof57"]["leg_seq"], first["proof57"]["leg_seq"])
            self.assertEqual(guard.auto_task, 1)
            self.assertLess(guard.last[0], 0.)
            self.assertEqual(guard.stops, stops)

    def test_peripheral_extras_cannot_start_a_stopped_guard(self):
        self.frame(obstacle=.40, review=True)
        p = self.frame(obstacle=.40, review=True,
                       extra=dict(box=[1131, 397, 1187, 505], confidence=.1875))
        self.assertFalse(self.h.guard.accepts(p))

    def test_new_review_leg_needs_both_turns_blocked(self):
        from unittest.mock import patch
        with patch("recovery57.assess", side_effect=["COLLISION", "CLEAR"]):
            self.frame(obstacle=.40, review=True)
        self.assertNotIn("rear58", self.r)

    def test_reacquisition_before_first_move_does_not_wait_for_continuation(self):
        first = self.frame(run=True)
        self.assertFalse(self.h.guard.need_stop)
        self.frame(run=True, found=True)
        self.assertEqual(self.h.guard.frame["why"], "BACKUP_NOT_ACTIVE")
        for _ in range(9):
            p = self.frame(run=True, found=True)
        self.assertEqual(p["proof57"]["leg_seq"], first["proof57"]["leg_seq"])
        self.assertNotIn("continuation63", p["proof57"])
        self.assertLess(self.h.guard.last[0], 0.)

    def test_same_person_returns_during_search_reverse(self):
        from copy import deepcopy
        for _ in range(8):
            first = self.frame(run=True)
        guard = self.h.guard
        self.assertLess(guard.last[0], 0.)
        stops = guard.stops
        p = self.frame(-.025, run=True, found=True)
        self.assertEqual(guard.stops, stops)
        self.assertLess(guard.last[0], 0.)
        self.assertEqual(p["proof57"]["leg_seq"], first["proof57"]["leg_seq"])
        self.assertAlmostEqual(p["proof57"]["remaining"], .175)
        self.assertEqual(p["track"], 2)
        wrong = deepcopy(p)
        wrong["proof57"]["continuation63"]["target"] = 3
        wrong["track"] = wrong["proof57"]["track"] = 3
        self.assertFalse(guard.accepts(wrong))

    def test_back_then_resume_scan_with_mock_drive(self):
        x = 0.
        queries = 0
        for _ in range(80):
            p = self.frame(x, run=True)
            queries += int(self.r.get("rear58", {}).get("coverage_query63", False))
            v, _, w = self.h.guard.last
            self.assertLessEqual(v, 0)
            x += v*.1
            if w:
                self.assertEqual(p["why"], "SCAN57")
                break
        self.assertNotEqual(w, 0., self.r["seek57"])
        self.assertAlmostEqual(x, -.20, delta=.005)
        self.assertEqual(queries, 1)

    def test_search_reverse_permissions_and_live_veto(self):
        import copy
        from drive56 import verified
        p = self.frame()
        self.assertEqual(p["why"], "BACKUP57")
        self.assertIsNone(p["track"])
        self.assertFalse(verified(p))
        self.assertTrue(self.h.guard.accepts(p))
        for key, value in (("state", "WAIT"), ("detectors", 1),
                           ("lost_retreat63", False), ("trail58", None)):
            bad = copy.deepcopy(p)
            bad["proof57"][key] = value
            self.assertFalse(verified(bad, auto_search=True))
        self.h.guard.step57 = False
        self.assertFalse(self.h.guard.accepts(p))
        self.assertFalse(self.frame(weak=True)["valid"])
        self.assertEqual(self.r["rear58"]["reason"], "REAR_WEAK")

    def test_finish_locked_leg_then_recheck_obstruction(self):
        self.assertEqual(self.frame()["why"], "BACKUP57")
        for i in range(1, 5):
            self.frame(-.05*i, obstacle=.45-.05*i)
        self.assertEqual(self.r["seek57"]["phase"], "REPLAN_AFTER_BACKUP")
        self.assertNotIn("rear58", self.r)
        p = self.frame(-.20, obstacle=.25)
        self.assertEqual(p["why"], "BACKUP57")
        self.assertEqual(p["proof57"]["leg_seq"], self.k)
        self.assertTrue(self.r["rear58"]["coverage_query63"])

    def test_obstacle_appears_mid_scan_and_epoch_is_not_completion(self):
        for _ in range(10):
            p = self.frame(obstacle=None)
        self.assertEqual(p["why"], "SCAN57")
        self.assertEqual(self.frame()["why"], "BACKUP57")
        self.frame(people=1)
        self.assertNotIn("rear58", self.r)
        for _ in range(10):
            p = self.frame(obstacle=None, epoch=2)
        self.assertEqual(p["why"], "SCAN57")
        self.assertFalse(self.search.done)

    def test_no_retreat_without_motion_opt_in_or_previous_target(self):
        self.search.step = False
        self.frame()
        self.assertNotIn("rear58", self.r)
        self.search.step = True
        self.search.ref = None
        self.frame()
        self.assertNotIn("rear58", self.r)


class Retreat63(unittest.TestCase):
    def sway_frame(self, vx, vy=0., x=0., **kw):
        def change(row, world):
            row["applied57"] = self.harness.guard.last[0]
            world.twist = row["path"]["twist"] = [vx, vy, 0.]
        return self.harness.feed(x, run=True, mut=change, **kw)

    def test_reverse_isolated_sway_still_sweeps_and_second_excess_brakes(self):
        h = self.harness
        for _ in range(9):
            self.sway_frame(0.)
        p = self.sway_frame(.11)
        self.assertTrue(p["valid"], p["why"])
        self.assertIn("sway63", h.r["nav50"])
        self.assertEqual(h.r["sweep17"]["tests"][0]["cmd"], [.11, 0., 0.])
        self.assertFalse(self.sway_frame(.11)["valid"])
        self.assertFalse(h.guard.need_stop)

    def test_real_drift_and_live_hazards_override_sway(self):
        for _ in range(9):
            self.sway_frame(0.)
        self.assertFalse(self.sway_frame(.11, x=.024)["valid"])
        for _ in range(9):
            self.sway_frame(0.)
        self.assertFalse(self.sway_frame(.11, obs=True)["valid"])

    def test_stall_waits_for_quiet_replans_once_then_latches(self):
        h = self.harness
        def status(row, world):
            hint = h.guard.reverse_replan()
            if hint:
                self.assertIsNone(h.guard.verify)
                row["reverse_replan63"] = hint
        moving = set()
        queried = set()
        for _ in range(65):
            p = h.feed(run=True, mut=status)
            if h.guard.last[0] < 0:
                moving.add(p["proof57"]["leg_seq"])
            if h.r.get("rear58", {}).get("coverage_query63"):
                queried.add(h.r["seq"])
        self.assertEqual(len(moving), 2)
        self.assertEqual(queried, moving)
        self.assertEqual(sum(e["event"] == "BACKUP_STALLED" for e in h.h.events), 2)
        self.assertFalse(h.guard.need_stop)
        self.assertIsNone(h.guard.reverse_replan())

    def after_stall(self, opening=False):
        h = self.harness
        for _ in range(32):
            h.feed(run=True, blocked=not (opening and h.guard.reverse_fault_task))
            if h.guard.reverse_replan():
                return
        self.fail("missing replan after verified stop")

    def report_retry(self, row, world):
        hint = self.harness.guard.reverse_replan()
        if hint:
            row["reverse_replan63"] = json.loads(json.dumps(hint))

    def test_stall_open_path_goes_forward_without_querying_rear(self):
        h = self.harness
        self.after_stall(opening=True)
        for _ in range(6):
            h.feed(run=True, blocked=False, mut=self.report_retry)
            self.assertNotIn("rear58", h.r)
        self.assertGreater(h.guard.last[0], 0.)
        self.assertIsNone(h.guard.reverse_retry)
        self.assertIsNone(h.guard.reverse_fault_task)

    def test_stall_retry_deducts_coast_and_moves_to_original_endpoint(self):
        h = self.harness
        self.after_stall()
        x = -.018
        for i in range(25):
            p = h.feed(x, run=True, mut=self.report_retry)
            if not i:
                self.assertAlmostEqual(p["proof57"]["remaining"], .182)
                self.assertTrue(h.r["rear58"]["coverage_query63"])
            if h.r["nav50"].get("leg62"):
                break
            x += .1 * h.guard.last[0]
        self.assertTrue(h.r["nav50"].get("leg62"))
        self.assertAlmostEqual(x, -.2, delta=.005)

    def test_stall_retry_cannot_use_old_map_or_ignore_new_obstacle(self):
        h = self.harness
        self.after_stall()
        for i in range(10):
            h.feed(run=True, mut=self.report_retry, obs=i<5, epoch=1 if i<5 else 2)
            self.assertFalse(h.guard.need_stop)
        self.assertFalse(any(e["event"] == "BACKUP_RETRY" for e in h.h.events))

    def test_stall_renumber_without_replan_cannot_restart(self):
        h = self.harness
        self.after_stall()
        h.h.controller.nav.local.cancel()
        for _ in range(6):
            h.feed(run=True)
            self.assertFalse(h.guard.need_stop)
        self.assertEqual(h.guard.reason(), "NO_REVERSE_FEEDBACK")
        # A pre-existing proposal must be discarded when the hint arrives.
        for _ in range(6):
            h.feed(run=True, mut=self.report_retry)
        self.assertLess(h.guard.last[0], 0.)

    def test_operator_cancel_discards_pending_retry(self):
        h = self.harness
        self.after_stall()
        h.guard.stop("OPERATOR")
        for _ in range(6):
            h.feed(run=True, mut=self.report_retry)
        self.assertIsNone(h.guard.reverse_replan())
        self.assertFalse(h.guard.need_stop)

    def test_reverse_hold_discards_stalled_leg_without_rear_query(self):
        h = self.harness
        self.after_stall()
        for _ in range(6):
            h.feed(run=True, mut=lambda r, g: r.update(reverse_hold63=True))
            self.assertNotIn("rear58", h.r)
            self.assertIsNone(h.h.controller.nav.local.back)
            self.assertGreaterEqual(h.guard.last[0], 0.)

    @staticmethod
    def extended_rear(row, world):
        row["path"]["map47"]["rear_brake63"] = [
            [i, j] for i in (-15, -14) for j in range(-5, 6)]

    def test_full_speed_reverse_contract_and_delivery(self):
        from drive56 import verified
        from copy import deepcopy
        from follow17 import LIMIT
        from sweep16 import trajectory
        h = self.harness
        # Simulate a slow gait startup. The existing acceleration ramp can
        # reach the requested speed before the stall timer expires.
        for _ in range(25):
            p = h.feed(run=True, mut=self.extended_rear)
            if h.guard.last[0] == -.45:
                break
        self.assertEqual(p["cmd"], [-.45, 0., 0.])
        self.assertEqual(p["proof57"]["remaining"], .2)
        self.assertTrue(verified(p))
        self.assertGreaterEqual(p["reach"], trajectory(p["cmd"], LIMIT)[2])
        self.assertIn((-.45, 0., 0.), list(map(tuple, h.h.client.commands)))
        for speed in (-.46, -.05, .45):
            wrong = deepcopy(p)
            wrong["cmd"] = wrong["checked"] = wrong["proof57"]["cmd"] = [speed, 0., 0.]
            self.assertFalse(verified(wrong))

    def test_rolling_map_exports_braking_rows_without_extending_step(self):
        from tests17 import world
        from map47 import Rolling
        from trail58 import Trail
        from path6 import MID
        rolling = Rolling()
        for i in range(1, 4):
            g = world()
            g.floor[:] = True
            g.diag.update(scan_ns=i*100000000)
            rolling.update(g, np.zeros(3), i/10, i)
        m = g.diag["map47"]
        self.assertEqual(min(x for x, _ in m["rear"]), -13)
        self.assertEqual(min(x for x, _ in m["rear_brake63"]), -15)
        audit = {}
        self.assertTrue(Trail.coverage(m, audit))
        self.assertEqual(audit["required_m"], .31)
        g.diag.update(scan_ns=400000000)
        g.down[MID-15, MID] = True
        rolling.update(g, np.zeros(3), .4, 4)
        self.assertNotIn([-15, 0], g.diag["map47"]["rear_brake63"])

    def test_reverse_speed_fits_available_braking_distance(self):
        from follow17 import LIMIT
        from sweep16 import trajectory
        from tune63 import reverse_vx, reverse_reach
        for checked in (.31, .22, .17, .12, .07):
            for remaining in np.linspace(.005, min(.20, checked-.02), 50):
                reach = reverse_reach(remaining, checked)
                vx = reverse_vx(remaining, reach)
                self.assertTrue(-.45 <= vx < 0)
                self.assertLessEqual(trajectory((vx, 0., 0.), LIMIT)[2], reach)
                self.assertLessEqual(-vx * .1, remaining + 1e-9)

    def test_existing_rear_map_still_executes_twenty_cm(self):
        from drive56 import verified
        from follow17 import LIMIT
        from sweep16 import trajectory
        p = self.harness.feed()
        self.assertTrue(verified(p))
        self.assertEqual(p["proof57"]["remaining"], .2)
        self.assertEqual(p["reach"], .22)
        self.assertLess(p["cmd"][0], -.3)
        self.assertLessEqual(trajectory(p["cmd"], LIMIT)[2], p["reach"])

    def test_incomplete_braking_rows_reuse_one_query_and_same_endpoint(self):
        from unittest.mock import patch
        from trail58 import Trail
        from drive56 import verified
        def sparse(row, world):
            row["path"]["map47"]["rear_brake63"] = [[-14, 0]]
        h = self.harness
        with patch.object(Trail, "coverage", wraps=Trail.coverage) as query:
            first = h.feed(mut=sparse)
            self.assertEqual(h.r["rear58"]["options58"], [
                dict(need=.31, map=False), dict(need=.22, map=True)])
            self.assertTrue(verified(first))
            self.assertEqual(first["proof57"]["remaining"], .20)
            # A wider map appearing mid-leg cannot move its locked endpoint.
            second = h.feed(-.08, mut=self.extended_rear)
            self.assertTrue(verified(second))
            self.assertAlmostEqual(second["proof57"]["remaining"], .12)
            self.assertAlmostEqual(second["reach"], .14)
            self.assertEqual(query.call_count, 1)

    def test_extended_strip_finishes_at_twenty_cm_then_replans(self):
        h = self.harness
        x = 0.
        for _ in range(45):
            p = h.feed(x, run=True, mut=self.extended_rear)
            if h.r["nav50"].get("leg62"):
                break
            self.assertEqual(p["why"], "BACKUP57")
            x += .1 * h.guard.last[0]
        self.assertAlmostEqual(h.r["nav50"]["backed_m"], .20, delta=.0051)
        self.assertGreaterEqual(h.guard.last[0], 0.)

    def test_front_overlap_uses_mapped_reverse_before_alternative_turn(self):
        from nav50 import Local
        from unittest.mock import Mock
        for covered in (True, False):
            s = build_scene([(.40, 0.)])
            s.live60, s.rear = True, False
            def rear(back):
                self.assertIsNone(back)
                s.trail58 = s.verified_tail58 = covered
                return covered
            turn = Mock(side_effect=lambda out: out.update(mode="PIVOT"))
            result = Local().decide(s, np.zeros(3), 1., np.array([2., 0.]),
                                    np.zeros(2), np.empty((0, 2)), np.zeros(3),
                                    try_pivot=turn, check_rear=rear, seq=1)
            if covered:
                turn.assert_not_called()
                self.assertLess(result["cmd"][0], 0.)
                self.assertEqual(result["remaining57"], .20)
            else:
                turn.assert_called_once()
                self.assertEqual(result["mode"], "PIVOT")

    def test_wrong_way_blocks_new_reverse_leg_on_same_task(self):
        h = self.harness
        for _ in range(8):
            h.feed(run=True)
        self.assertLess(h.guard.last[0], 0.)
        for _ in range(18):
            h.feed(.04, run=True)
        self.assertFalse(h.guard.need_stop)
        failures = [ev for ev in h.h.events if ev["event"] == "BACKUP_STALLED"]
        self.assertEqual(len(failures), 1)
        self.assertLess(failures[0]["back_m"], -.035)
        self.assertEqual(failures[0]["cause"], "WRONG_DIRECTION")
        self.assertIsNone(h.guard.reverse_replan())

    def test_far_row_gap_shortens_only_before_first_command(self):
        def gap(row, world):
            rear = row["path"]["map47"]["rear"]
            rear[:] = [cell for cell in rear if not (cell[0] <= -12 and -4 <= cell[1] <= -2)]

        harness = self.harness
        harness.feed(mut=gap)
        packet = harness.feed(mut=gap)
        self.assertEqual(packet["why"], "BACKUP57")
        self.assertEqual(packet["reach"], 0.17)
        self.assertEqual(packet["proof57"]["remaining"], 0.15)

    def test_sidestep_is_opt_in_and_rechecks_the_open_side(self):
        from drive56 import verified
        from path6 import MID
        from recovery57 import observe

        harness = self.harness
        def obstacle(row, world):
            self.corner(row, world)
            row["side63"] = True
            row["path"]["map47"]["side63"] = [[axis, -side] for axis in range(-8, 9)
                                                for side in range(5, 8)]
            row["strips57"] = observe(world, np.array([[0.3, -0.32, -0.4]]), sides=True)

        for _ in range(4):
            packet = harness.feed(blocked=False, mut=obstacle, yaw=0.04)
        self.assertEqual(packet["why"], "SIDESTEP57")
        self.assertTrue(verified(packet))
        self.assertFalse(harness.guard.accepts(packet))
        harness.guard.side63 = True
        for _ in range(6):
            packet = harness.feed(run=True, blocked=False, mut=obstacle, yaw=0.04)
        self.assertLess(harness.guard.last[1], 0)
        self.assertNotIn("rear58", harness.r)
        packet["proof57"]["strip"]["sign"] = 1
        self.assertFalse(verified(packet))

        def intrusion(row, world):
            obstacle(row, world)
            row["map17"]["weak"] = [[-6, -6]]
            world.weak[MID - 6, MID - 6] = True

        packet = harness.feed(run=True, blocked=False, mut=intrusion, yaw=0.04)
        self.assertFalse(packet["valid"])
        self.assertFalse(harness.guard.need_stop)

    def test_mirrored_side_requires_ground_and_stops_on_no_feedback(self):
        from path6 import MID
        from recovery57 import observe

        harness = self.harness
        harness.guard.side63 = True

        def mirrored(row, world):
            self.corner(row, world)
            world.occupied[MID + 8, MID + 5] = False
            world.occupied[MID + 8, MID - 5] = True
            row["map17"]["occ"][0][1] = -5
            row["path"]["evidence19"]["clusters"][0]["centre_mm"][1] = -250
            row["side63"] = True
            row["strips57"] = observe(world, np.array([[0.3, 0.32, -0.4]]), sides=True)
            if mapped:
                row["path"]["map47"]["side63"] = [
                    [axis, side] for axis in range(-8, 9) for side in range(5, 8)
                ]

        mapped = False
        packet = harness.feed(blocked=False, mut=mirrored, yaw=-0.04)
        self.assertEqual(harness.r["nav50"]["side63"]["reason"], "SIDE_GROUND")
        self.assertEqual(packet["cmd"][1], 0)
        harness.setUp()
        harness.warm()
        harness.guard.side63 = True
        mapped = True
        for _ in range(8):
            harness.feed(run=True, blocked=False, mut=mirrored, yaw=-0.04)
        self.assertGreater(harness.guard.last[1], 0)
        for _ in range(18):
            harness.feed(run=True, blocked=False, mut=mirrored, yaw=-0.04)
        self.assertIsNotNone(harness.guard.failed_side)
        self.assertEqual(harness.guard.last[1], 0)

    def test_short_verified_leg_never_requires_twenty_centimetre_floor(self):
        import tests58
        from drive56 import verified

        harness = tests58.Checks58()
        harness.setUp()
        for position in np.linspace(-0.174, 0, 12):
            harness.feed(float(position), blocked=False)

        def gap(row, world):
            rear = row["path"]["map47"]["rear"]
            rear[:] = [cell for cell in rear if not (cell[0] <= -12 and -4 <= cell[1] <= -2)]

        for _ in range(7):
            packet = harness.feed(run=True, mut=gap)
        self.assertEqual(packet["why"], "BACKUP57", harness.r.get("rear58"))
        self.assertEqual(packet["reach"], 0.17)
        self.assertEqual(packet["proof57"]["trail58"]["covered"], 55)
        self.assertTrue(verified(packet))
        self.assertLess(harness.guard.last[0], 0)
        packet["proof57"]["trail58"]["covered"] = 44
        self.assertFalse(verified(packet))

    def test_verified_straight_retreat_ignores_front_history_not_new_tail(self):
        from recovery57 import linear_exit, straight
        from follow17 import LIMIT, plan
        from path6 import N as size

        scene = build_scene([(0.35, 0.20)])
        scene.exit57 = scene.trail58 = scene.verified_tail58 = True
        scene.live_grid62 = dict(occ=[[9, 4]], weak=[], drops=[])
        path = straight(scene, -0.22)
        self.assertTrue(linear_exit(scene, path, True))
        scene.hits = np.array([[-0.55, 0.0]])
        self.assertFalse(linear_exit(scene, path, True))
        blank = np.zeros((size, size), bool)
        distances = np.ones_like(blank, float)
        for twist in ([0.032, 0.0, -0.066], [-0.05, 0, 0]):
            result = plan(blank, blank, twist, LIMIT, floor_d=distances,
                          rear_ground=True, verified_tail=True)
            self.assertEqual(result["status"], "CLEAR")
        result = plan(blank, blank, [-0.05, 0, 0], LIMIT, 0.4, distances,
                      rear_ground=True, verified_tail=True)
        self.assertEqual(result["status"], "UNKNOWN_GROUND")

    def test_isolated_tail_hole_allowed_but_adjacent_or_open_gap_stops(self):
        from drive56 import verified

        harness = self.harness
        def remove(centres):
            def mask(row, world):
                rear = row["path"]["map47"]["rear"]
                rear[:] = [[forward, side] for forward, side in rear if not any(
                    abs(forward - axis) <= 1 and abs(side - offset) <= 1
                    for axis, offset in centres)]
            return mask

        single = remove([(-11, 0)])
        for _ in range(7):
            packet = harness.feed(run=True, mut=single)
        self.assertTrue(verified(packet), harness.r["rear58"])
        self.assertEqual(packet["proof57"]["trail58"]["isolated58"], [[-11, 0]])
        self.assertLess(harness.guard.last[0], 0)
        self.assertFalse(harness.feed(run=True, mut=single, weak=True)["valid"])
        self.assertFalse(harness.guard.need_stop)
        from trail58 import Trail, REAR
        for centres in ([(-11, 0), (-10, 0)], [(-11, 0), (-10, 1)], [(-12, 5)]):
            row = {"path": {"map47": {"rear": REAR.tolist()}}}
            remove(centres)(row, None)
            audit = {}
            Trail.coverage(row["path"]["map47"], audit)
            self.assertEqual(audit["options58"][0], dict(need=.22, map=False))
        for centres in ([(-10, 0), (-9, 0)], [(-10, 0), (-9, 1)], [(-10, 5)]):
            self.assertFalse(harness.feed(mut=remove(centres))["valid"])
            self.assertEqual(harness.r["rear58"]["reason"], "MAP_GAP")

    def test_verified_tail_uses_same_map_cells_after_rotation(self):
        from recovery57 import linear_exit, straight
        from trail58 import REAR

        harness = self.harness
        def sparse(row, world):
            row["path"]["map47"]["rear"] = [
                [int(forward), int(side)] for forward, side in REAR
                if not (-13 <= forward <= -12 and -3 <= side <= -2)
            ]

        harness.feed(mut=sparse)
        scene = harness.h.controller.nav.scene56
        self.assertEqual(harness.r["rear58"]["covered"], 66)
        scene.unknown = np.array([[-0.6348, -0.1236]])
        scene.hits = np.empty((0, 2))
        self.assertTrue(linear_exit(scene, straight(scene, -0.22), True))

    def test_measured_sway_uses_source_cells_both_directions(self):
        from follow17 import LIMIT
        from recovery57 import braking_exit
        from tests62 import scene as flank_scene

        scene, key = flank_scene()
        scene.sources62[key] = ([(0.2676, 0.2484, 0.0)], False, 0.0)
        self.assertTrue(braking_exit(scene, [0.032, 0.0, -0.066], LIMIT, receding=True))
        self.assertFalse(braking_exit(scene, [0.0, 0.08, 0.066], LIMIT, receding=True))
        scene.sources62 = {}
        self.assertFalse(braking_exit(scene, [0.032, 0.0, -0.066], LIMIT, receding=True))

    def test_branch_has_original_measurement_bounds(self):
        from grid50 import Observations
        from tests50 import case

        for kind, expected in (("BRANCH", True), ("BULK", True), ("DROP", False)):
            row = case(1, kind=kind)
            evidence = row["path"]["evidence19"]
            group = evidence["clusters"][0]
            group.update(count=10, decision="CONFIRMED", cells=[[5, 5]],
                         sign=-1 if kind == "DROP" else 1)
            evidence["confirmed"] = group["cells"]
            obs = Observations()
            obs.update(row)
            self.assertEqual(obs.source62.tolist(), [expected])

    def test_no_reverse_feedback_does_not_rearm_same_leg(self):
        harness = self.harness
        for _ in range(42):
            harness.feed(run=True)
        failures = [ev for ev in harness.h.events if ev.get("event") == "DISARM"
                    and ev.get("why") == "NO_REVERSE_FEEDBACK"]
        self.assertEqual(len(failures), 1)
        self.assertFalse(harness.guard.need_stop)
        self.assertEqual(harness.guard.reason(), "NO_REVERSE_FEEDBACK")

    def test_stationary_pause_does_not_consume_reverse_timer(self):
        harness = self.harness
        for _ in range(7):
            packet = harness.feed(run=True)
        self.assertLess(harness.guard.last[0], 0)
        leg = packet["proof57"]["leg_seq"]

        for _ in range(15):
            packet = harness.feed()
            harness.guard.view(dict(packet, valid=False, cmd=[0., 0., 0.], why="PATH_BLOCKED"))
            harness.guard.tick()
        for _ in range(8):
            packet = harness.feed(run=True)
        self.assertEqual(packet["proof57"]["leg_seq"], leg)
        self.assertLess(harness.guard.last[0], 0)

    def setUp(self):
        import tests58

        self.harness = tests58.Checks58()
        self.harness.setUp()
        self.harness.warm()

    @staticmethod
    def corner(row, world):
        from path6 import MID

        cells = [[8, 5]]
        world.occupied[MID + 8, MID + 5] = True
        row["map17"]["occ"] = cells
        row["path"]["evidence19"].update(
            confirmed=cells,
            clusters=[dict(decision="CONFIRMED", points=300, count=10, cells=cells,
                           centre_mm=[400, 250, 300], kind42="BULK", sign=1)],
        )

    def test_corner_reaches_drive_and_new_rear_warning_stops_it(self):
        harness = self.harness
        for _ in range(10):
            packet = harness.feed(run=True, blocked=False, mut=self.corner, yaw=0.04)
        self.assertTrue(any(cmd[0] < 0 for cmd in harness.h.client.commands), packet)
        self.assertEqual(harness.r["nav50"]["attempt60"]["trigger"], "START_OVERLAP")
        packet = harness.feed(run=True, blocked=False, mut=self.corner, yaw=0.04, weak=True)
        self.assertFalse(packet["valid"])
        self.assertEqual(harness.r["rear58"]["reason"], "REAR_WEAK")
        self.assertFalse(harness.guard.need_stop)

    def test_reverse_braking_uses_original_flank_bounds_with_small_sway(self):
        harness = self.harness

        def moving(row, world):
            self.corner(row, world)
            world.twist = row["path"]["twist"] = [-0.05, 0.001, 0.002]

        for _ in range(5):
            harness.feed(run=True, blocked=False, mut=self.corner, yaw=0.04)
        packet = harness.feed(run=True, blocked=False, mut=moving, yaw=0.04)
        self.assertEqual(packet["why"], "BACKUP57")
        self.assertLess(harness.guard.last[0], 0)

    def test_receding_keeps_tail_and_live_hazards(self):
        from recovery57 import linear_exit, straight

        scene = build_scene([(-0.60, 0.0)])
        scene.exit57 = True
        path = straight(scene, -0.22)
        self.assertFalse(linear_exit(scene, path, True))
        scene = build_scene([])
        scene.exit57 = True
        for key in ("weak", "drops", "occ"):
            scene.live_grid62 = dict(weak=[], drops=[], occ=[])
            scene.live_grid62[key] = [[7, 4]]
            self.assertFalse(linear_exit(scene, path, True), key)

    def test_front_reserve_does_not_block_straight_exit(self):
        from recovery57 import linear_exit, straight
        from tests62 import scene as flank_scene

        scene, key = flank_scene()
        path = straight(scene, -0.22)
        scene.sources62[key] = ([(0.3415, 0.233, 0.012)], False, 2.798)
        scene.live_grid62["occ"] = [[6, 5], [7, 5]]
        self.assertFalse(linear_exit(scene, path))
        self.assertTrue(linear_exit(scene, path, True))
        self.assertFalse(linear_exit(scene, path, True, padding=0.015))
        scene.sources62[key] = ([(0.2588, 0.2375, 0.0), (0.25, 0.25, 0.0)], False, 0.0)
        scene.live_grid62["occ"] = [[5, 5]]
        self.assertTrue(linear_exit(scene, path, True))
        scene.live_grid62["occ"] = [[5, 4]]
        self.assertFalse(linear_exit(scene, path, True))
        scene.live_grid62["occ"] = []
        for point in [(0.3415, 0.210, 0), (-0.32, 0.233, 0)]:
            scene.sources62[key] = ([point], False, 1.0)
            self.assertFalse(linear_exit(scene, path, True))
        scene = build_scene([(0.40, 0.0)])
        scene.exit57 = True
        scene.live_grid62 = dict(occ=[[8, 0]], weak=[], drops=[])
        path = straight(scene, -0.22)
        self.assertTrue(linear_exit(scene, path, True))
        scene.live_grid62["drops"] = [[8, 0]]
        self.assertFalse(linear_exit(scene, path, True))

    def test_reverse_185605_corner_does_not_reapply_front_clearance(self):
        from drive56 import verified
        from path6 import MID
        h = self.harness
        for _ in range(7):
            p = h.feed(run=True, mut=self.extended_rear)
        leg = p["proof57"]["leg_seq"]
        for seq, twist in (
            (1194, [.009137, .049702, .036219]),
            (1214, [-.002914, .032508, .040480]),
            (1215, [-.029240, .061057, -.064981]),
        ):
            def flank(row, world):
                self.corner(row, world)
                cells = [[x, 5] for x in range(5, 9)]
                for x, y in cells:
                    world.occupied[MID+x, MID+y] = True
                ev = row["path"]["evidence19"]
                row["map17"]["occ"] = ev["confirmed"] = ev["clusters"][0]["cells"] = cells
                world.twist = row["path"]["twist"] = twist
            p = h.feed(run=True, blocked=False, mut=flank)
            self.assertEqual(p["why"], "BACKUP57", seq)
            self.assertEqual(p["proof57"]["leg_seq"], leg)
            self.assertTrue(verified(p))
            self.assertLess(h.guard.last[0], 0.)

    def test_reverse_startup_sway_checks_actual_sweep(self):
        harness = self.harness

        def sway(row, world):
            world.twist = row["path"]["twist"] = [-0.004, 0.030, 0.053]

        for _ in range(6):
            harness.feed(run=True)
        packet = harness.feed(run=True, mut=sway)
        self.assertEqual(packet["why"], "BACKUP57")
        self.assertLess(harness.guard.last[0], 0)

        def toward_column(row, world):
            # Sweep the physical front corner into the column, not just
            # the forward navigation margin around a retreating footprint.
            world.twist = row["path"]["twist"] = [.038, .095, -.01]
            self.corner(row, world)

        def margin_only(row, world):
            sway(row, world)
            self.corner(row, world)

        packet = harness.feed(run=True, blocked=False, mut=margin_only)
        self.assertEqual(packet["why"], "BACKUP57")
        packet = harness.feed(run=True, blocked=False, mut=toward_column)
        self.assertFalse(packet["valid"])
        self.assertEqual(packet["why"], "TRAJECTORY_BLOCKED")
        self.assertFalse(harness.guard.need_stop)

    def test_reverse_185605_yaw_pause_is_not_a_front_collision(self):
        from field56 import cue
        h = self.harness
        p = h.feed(mut=self.extended_rear)
        leg = p["proof57"]["leg_seq"]
        for yaw, twist in ((-.009498, [-.030701, .069534, -.196009]),
                           (-.015171, [-.018605, .026039, -.194943])):
            def drifting(row, world):
                self.corner(row, world)
                world.twist = row["path"]["twist"] = twist
            p = h.feed(yaw=yaw, blocked=False, mut=drifting)
            self.assertFalse(p["valid"])
            self.assertEqual(h.r["sweep17"]["tests"], [])
            self.assertEqual(h.r["nav50"]["brake63"]["cause"], "YAW")
            self.assertEqual(cue(h.r, {})[0], "BACKUP / YAW")
            self.assertEqual(h.feed()["proof57"]["leg_seq"], leg)

    def test_reverse_single_velocity_spike_preserves_leg_but_not_large_drift(self):
        h = self.harness
        for _ in range(8):
            p = h.feed(run=True)
        def sway(row, world):
            world.twist = row["path"]["twist"] = [.055, .0, .0]
        q = h.feed(-.016, run=True, mut=sway)
        self.assertEqual(q["why"], "BACKUP57")
        self.assertEqual(q["proof57"]["leg_seq"], p["proof57"]["leg_seq"])
        self.assertLess(h.guard.last[0], 0)
        self.assertFalse(h.feed(.045, run=True, mut=sway)["valid"])
        self.assertFalse(h.guard.need_stop)

    def test_renumbering_stalled_legs_cannot_reset_motion_feedback(self):
        h = self.harness
        for _ in range(60):
            if _ % 9 == 8:
                h.h.controller.nav.local.cancel()
            h.feed(run=True)
        self.assertEqual(h.guard.reason(), "NO_REVERSE_FEEDBACK")
        self.assertFalse(h.guard.need_stop)

    def test_reverse_projected_deviation_stops_but_keeps_endpoint(self):
        h = self.harness
        for _ in range(8):
            p = h.feed(run=True)
        def spike(row, world):
            world.twist = row["path"]["twist"] = [.11, .0, .0]
        self.assertFalse(h.feed(-.005, run=True, mut=spike)["valid"])
        self.assertFalse(h.guard.need_stop)
        q = h.feed(-.005)
        self.assertEqual(q["proof57"]["leg_seq"], p["proof57"]["leg_seq"])
        self.assertTrue(h.r["rear58"]["locked63"])
        self.assertEqual(h.r["rear58"]["queried_cells"], 0)

    def test_map_after_wait_still_requires_current_hazard_clearance(self):
        harness = self.harness
        for _ in range(130):
            harness.feed(blocked=False)
        for _ in range(7):
            packet = harness.feed(run=True)
        self.assertEqual(packet["proof57"]["trail58"]["source"], "ONLINE_MAP")
        self.assertLess(harness.guard.last[0], 0)
        self.assertFalse(harness.feed(run=True, obs=True)["valid"])
        self.assertFalse(harness.guard.need_stop)

    def test_map_is_checked_only_when_starting_the_leg(self):
        harness = self.harness
        for _ in range(7):
            harness.feed(run=True)
        self.assertLess(harness.guard.last[0], 0)
        def lose_far_row(row, world):
            rear = row["path"]["map47"]["rear"]
            rear[:] = [cell for cell in rear if cell[0] >= -11]
        packet = harness.feed(run=True, mut=lose_far_row)
        self.assertTrue(packet["valid"])
        self.assertTrue(harness.r["rear58"]["locked63"])
        self.assertLess(harness.guard.last[0], 0.)
        self.assertFalse(harness.feed(run=True, mut=lose_far_row, weak=True)["valid"])
        self.assertFalse(harness.guard.need_stop)

    def test_first_clear_reverse_frame_can_move_in_stopped_session(self):
        from drive56 import verified
        harness = self.harness
        for _ in range(12):
            harness.feed(run=True, blocked=False)
        harness.guard.stop("PATH_BLOCKED", release=False)
        for _ in range(7):
            harness.feed(run=True, weak=True)
        self.assertIsNone(harness.guard.verify)
        self.assertTrue(harness.guard.active)
        p = harness.feed(run=True)
        self.assertEqual(p["why"], "BACKUP57")
        self.assertEqual(p["proof57"]["leg_seq"], p["seq"])
        self.assertTrue(verified(p))
        self.assertLess(harness.guard.last[0], 0.)
        self.assertEqual(harness.guard.reason(), "BACKUP57")
        from tests17 import sample
        for age, moving in ((.19, True), (.245, False)):
            harness.h.t = p["t"] + age
            harness.guard.state(sample(harness.h.t))
            harness.guard.tick()
            self.assertEqual(harness.guard.need_stop, moving)

    def test_locked_leg_finishes_without_replanning_or_reading_rolling_floor(self):
        from unittest.mock import patch
        import nav50
        from trail58 import Trail
        from drive56 import verified

        h = self.harness
        for _ in range(8):
            packet = h.feed(run=True)
        start = packet["proof57"]["leg_seq"]
        self.assertLess(h.guard.last[0], 0.)

        def no_floor(row, world):
            row["path"]["map47"]["rear"] = []

        x = 0.
        with patch.object(Trail, "coverage", wraps=Trail.coverage) as query, patch.object(
                nav50, "guidance", wraps=nav50.guidance) as forward:
            for _ in range(45):
                x += .1 * h.guard.last[0]
                packet = h.feed(x, run=True, mut=no_floor)
                if h.r["nav50"].get("leg62"):
                    break
                self.assertEqual(query.call_count, 0)
                self.assertEqual(forward.call_count, 0)
                self.assertTrue(verified(packet))
                self.assertEqual(packet["proof57"]["leg_seq"], start)
                self.assertEqual(h.r["rear58"]["queried_cells"], 0)
                self.assertLess(h.guard.last[0], 0.)
            self.assertAlmostEqual(h.r["nav50"]["backed_m"], .20, delta=.0051)
            self.assertEqual(forward.call_count, 1)
        self.assertGreaterEqual(h.guard.last[0], 0.)

    def test_certificate_bound_to_the_selected_leg(self):
        from drive56 import verified
        from copy import deepcopy
        p = self.harness.feed()
        for locked in (False, True):
            self.assertTrue(verified(p))
            for key, value in (("locked63", not locked), ("coverage_seq63", p["seq"] + 1)):
                q = deepcopy(p)
                q["proof57"]["trail58"][key] = value
                self.assertFalse(verified(q))
            p = self.harness.feed()

    def test_waiting_for_motion_does_not_spend_the_leg(self):
        harness = self.harness
        p = harness.feed()
        leg = harness.h.controller.nav.local.back.seq
        for _ in range(60):
            p = harness.feed()
        self.assertEqual(p["why"], "BACKUP57")
        self.assertEqual(p["proof57"]["leg_seq"], leg)

    def test_forward_sway_does_not_request_rear_ground(self):
        def sway(row, world):
            world.twist = row["path"]["twist"] = [-0.149, 0.126, 0.144]

        packet = self.harness.feed(blocked=False, mut=sway)
        self.assertGreater(packet["cmd"][0], 0, packet)
        self.assertNotIn("rear58", self.harness.r)

    def test_sweep_checks_leading_side_and_reverse_tail(self):
        from lattice50 import sweep

        scene = build_scene([])
        forward = np.array([[0., 0., 0.], [0.04, -0.04, 0.]])
        scene.unknown = np.array([[-0.32, -0.23]])
        self.assertEqual(sweep(scene, forward, True), "CLEAR")
        scene.unknown = np.array([[0.32, -0.23]])
        self.assertEqual(sweep(scene, forward, True), "UNKNOWN_GROUND")
        scene.unknown = np.array([[-0.45, 0.]])
        reverse = np.array([[0., 0., 0.], [-0.1, 0., 0.]])
        self.assertEqual(sweep(scene, reverse, True), "UNKNOWN_GROUND")
        scene.hits = np.array([[-0.32, -0.23]])
        self.assertEqual(sweep(scene, forward, True), "COLLISION")

    def test_stance_skips_unknown_only_inside_current_footprint(self):
        from follow17 import LIMIT, plan
        from path6 import MID, N as size

        blank = np.zeros((size, size), bool)
        distances = np.zeros_like(blank, float)
        distances[MID - 8:MID + 9, MID - 4:MID + 5] = 1.0
        for speed in (0.1, -0.05):
            result = plan(blank, blank, [speed, 0, 0], LIMIT, 0.1, distances,
                          rear_ground=speed < 0)
            self.assertEqual(result["status"], "CLEAR")
        distances[MID + 9, MID] = 1.0
        result = plan(blank, blank, [0.1, 0, 0], LIMIT, 0.1, distances, rear_ground=False)
        self.assertEqual(result["status"], "UNKNOWN_GROUND")
        blank[MID + 3, MID] = True
        result = plan(blank, blank, [0.1, 0, 0], LIMIT, 0.1, distances, rear_ground=False)
        self.assertEqual(result["status"], "TRAJECTORY_BLOCKED")

    def test_pivot_does_not_call_trail_check(self):
        from unittest.mock import patch
        import maps57
        from tests17 import make_row

        harness = self.harness
        integrate = maps57.integrate

        def flank(scene, row):
            integrate(scene, row)
            scene.hits = np.array([[0.32, -0.241]])

        def turn(row, world):
            row.update(make_row(row["seq"], d=2.55, px=88))

        with patch.object(maps57, "integrate", flank), patch.object(
            harness.h.controller.nav.trail58, "check", side_effect=AssertionError("rear ground on pivot")
        ):
            packet = harness.feed(blocked=False, mut=turn)
        self.assertEqual(packet["why"], "NAV_PIVOT")

    def test_rear_strip_is_deferred_until_needed(self):
        from recovery57 import observe
        from path6 import MID

        harness = self.harness

        def scan(row, world):
            row["trail58"] = False
            world.floor[:] = True
            row["map17"]["floor"] = (np.argwhere(world.floor) - MID).tolist()
            row["strips57"] = observe(world, np.array([[-0.55, 0, -0.40]]), defer_rear=True)

        harness.feed(blocked=False, mut=scan)
        self.assertIsNone(harness.r["strips57"]["rear"]["max_gap"])
        self.assertNotIn("rear58", harness.r)
        harness.feed(mut=scan)
        packet = harness.feed(mut=scan)
        self.assertEqual(packet["why"], "BACKUP57")
        self.assertEqual(harness.r["rear58"]["source"], "DIRECT")

    def test_curved_approach_does_not_veto_verified_map(self):
        import tests58

        harness = tests58.Checks58()
        harness.setUp()
        for index in range(15):
            harness.feed(x=-0.02 * (14 - index), yaw=0.04 * index, blocked=False)
        harness.feed(yaw=0.56)
        self.assertEqual(harness.r["rear58"]["limit_m"], 0.20)
        self.assertEqual(harness.r["nav50"]["mode"], "PREPARE_BACKUP")

    def test_new_live_warning_cannot_be_cleared_by_map_only(self):
        harness = self.harness
        harness.feed()
        self.assertEqual(harness.feed()["why"], "BACKUP57")

        def warning(row, world):
            row["map17"]["weak"].append([7, 4])

        packet = harness.feed(mut=warning)
        self.assertFalse(packet["valid"])
        self.assertEqual(harness.r["nav50"]["edge62"]["exit"], "CURRENT_WEAK")

    def test_two_measured_legs_then_drive_without_a_third(self):
        import maps57
        import tests58
        from unittest.mock import patch

        harness = tests58.Checks58()
        harness.setUp()
        for position in np.linspace(-0.62, 0, 24):
            harness.feed(float(position), blocked=False)
        integrate = maps57.integrate
        position = 0.0
        starts = []

        def flank(scene, row):
            integrate(scene, row)
            if position > -0.39:
                scene.hits = np.array([[0.319, -0.241]])

        from trail58 import Trail
        with patch.object(maps57, "integrate", flank), patch.object(
                Trail, "coverage", wraps=Trail.coverage) as coverage:
            for _ in range(110):
                harness.feed(position, run=True, blocked=False)
                if harness.r["nav50"]["mode"] == "PREPARE_BACKUP":
                    starts.append(position)
                    self.assertEqual(harness.r["rear58"]["required_m"], 0.22)
                if harness.guard.last[0] > 0:
                    break
                position += harness.guard.last[0] * 0.1
        self.assertAlmostEqual(position, -0.40, delta=0.01)
        self.assertEqual(len(starts), 2)
        self.assertEqual(coverage.call_count, 2)
        self.assertAlmostEqual(starts[1], -0.20, delta=0.005)
        self.assertGreater(harness.guard.last[0], 0)
        self.assertNotIn("rear58", harness.r)
        self.assertFalse(any(event.get("why") == "STEP_LIMIT" for event in harness.h.events))


class Identity63(unittest.TestCase):
    def test_tracked_small_overlap_requires_continuity_and_no_foreground(self):
        from tests60 import subject, check
        from copy import deepcopy
        r = subject()
        r.update(status="OK", detector_count=3, track_ids=[7, 10])
        r["identity"]["trajectory40"] = dict(used=True, continuation=True, track=7, iou=.94)
        raw = r["overlap_review"]["raw"]
        raw[1].update(track_id=10, box=[422, 460, 479, 550], confidence=.3454)
        raw.append(dict(box=[422, 460, 512, 551], confidence=.2486, target_cos=.052, score=.04))
        r["identity"]["candidates"].append(dict(id=10, box=raw[1]["box"], gate="LOW_CONF",
                                                  combined_cos=.15))
        r["people39"] = dict(target=dict(support=2697), others=[
            dict(index=i, relation="NO_SEPARATE_DEPTH", status="INSUFFICIENT_UNIQUE", support=5-i)
            for i in (1, 2)])
        self.assertEqual(check(deepcopy(r)), "DISTINCT")
        for field, value in (("confidence", .4), ("score", .75), ("target_cos", .8)):
            bad = deepcopy(r)
            bad["overlap_review"]["raw"][1][field] = value
            self.assertEqual(check(bad), "TARGET_OVERLAP")
        for relation in ("FOREGROUND", "UNRESOLVED"):
            bad = deepcopy(r)
            bad["people39"]["others"][1]["relation"] = relation
            self.assertEqual(check(bad), "TARGET_OVERLAP")
        r["identity"]["trajectory40"]["used"] = False
        self.assertEqual(check(r), "TARGET_OVERLAP")

    def test_same_track_review_stops_once_without_disarming(self):
        import tests50

        harness = tests50.Integration56()
        harness.setUp()
        harness.send(13)
        packet = harness.send(2, identity="TARGET_OVERLAP")
        self.assertFalse(packet["valid"])
        self.assertEqual(harness.client.stops, 1)
        self.assertTrue(harness.guard.active)
        self.assertEqual(harness.guard.session, (1, 1))
        self.assertFalse(harness.guard.need_stop)
        harness.send(12)
        self.assertGreater(harness.guard.last[0], 0)

    def test_only_untracked_same_person_duplicate_can_be_merged(self):
        from tests60 import subject, check

        for changes, expected in [
            ({}, "DISTINCT"),
            (dict(track_id=8), "TARGET_OVERLAP"),
            (dict(target_cos=0.79), "TARGET_OVERLAP"),
            (dict(score=0.79), "TARGET_OVERLAP"),
            (dict(box=[0, 100, 500, 700]), "TARGET_OVERLAP"),
        ]:
            row = subject()
            row["identity"]["trajectory40"] = dict(used=True, continuation=True, track=7)
            row["detector_count"] = 3
            raw = row["overlap_review"]["raw"]
            raw.append(dict(box=[100, 100, 500, 700], confidence=0.35, target_cos=0.84, score=0.68))
            raw[-1].update(changes)
            self.assertEqual(check(row), expected, changes)


class Bearing63(unittest.TestCase):
    def test_in_frame_pixel_never_freezes_bearing(self):
        from bearing44 import ray

        # Seq 966 of the 20261219_222009 run: an in-frame torso pixel that R1's
        # Brown branch previously could not invert, producing RANGE_MISMATCH.
        deg = ray(338.0, 330.0)
        self.assertIsNotNone(deg)
        self.assertTrue(40.0 < deg < 60.0, deg)
        # Continuity at the fold: adjacent pixels stay monotone instead of jumping.
        self.assertGreater(ray(351.0, 325.0), ray(352.0, 325.0))
        # Far outside the imager still rejects.
        self.assertIsNone(ray(1e6, 0.0))


class Interruptions63(unittest.TestCase):
    def edge(self, cause, sign=1, *, blocked=False, auto=True, **extra):
        import tests58
        from follow56 import Follow
        from recovery57 import Search
        from person6 import settings
        f = Follow(settings(), .86)
        search = Search(settings()) if auto else None
        x = 210 if sign > 0 else 1710
        for k in range(1, 5):
            r, g = tests58.row(k, blocked=False)
            if blocked:
                from path6 import MID
                g.occupied[MID+7, MID+3] = True
                g.diag["evidence19"]["confirmed"] = r["map17"]["occ"] = [[7, 3]]
                g.diag["evidence19"]["clusters"] = [dict(
                    points=160, count=10, decision="CONFIRMED", cells=[[7,3]],
                    centre_mm=[350,150,350], kind42="POLE", sign=1)]
            r.update(status=cause, box=[x-90, 120, x+90, 570],
                     aim44=dict(source="TORSO", clipped=False, ray_deg=sign*52., u=x))
            for key in ("range_m", "support", "x_m", "y_m", "bearing_deg"):
                r.pop(key, None)
            r.update(extra)
            p = f.step(r, g, search=search)
            p["t"] = r["t_s"]
            if search:
                search.remember(r, p)
        return p

    def test_center_distinct_and_top_crop_without_range(self):
        from drive56 import verified
        for cause, count in (("EDGE_CROP", 2), ("SPARSE", 1), ("LOW_COVERAGE", 2)):
            args = dict(identity_check="DISTINCT" if count > 1 else "SINGLE",
                        detector_count=count, track_ids=list(range(1, count+1)),
                        box=[0,0,270,670], aim44=dict(source="TORSO", clipped=True,
                                                      ray_deg=53., u=110))
            p = self.edge(cause, **args)
            self.assertEqual(p["cmd"], [0., 0., .2], p)
            self.assertTrue(verified(p, auto_search=True))
            bad = dict(p["proof57"], detectors=3-count)
            self.assertFalse(verified(dict(p, proof57=bad), auto_search=True))
            for change in (dict(track_ids=[2,3]), dict(identity_check="REVIEW"),
                           dict(box=[0,0,270,1080])):
                self.assertFalse(self.edge(cause, **(args | change))["valid"])

    def test_missing_side_depth_turns_only_towards_current_mask(self):
        from drive56 import verified
        for cause, sign in (("LOW_COVERAGE", 1), ("SPARSE", -1)):
            p = self.edge(cause, sign)
            self.assertTrue(p["valid"], p)
            self.assertEqual(p["cmd"][:2], [0., 0.])
            self.assertGreater(sign*p["cmd"][2], 0)
            self.assertTrue(verified(p, auto_search=True))
            self.assertFalse(verified(p, auto_search=False))
            for bad in ([.1, 0., .2], [0., 0., -sign*.2]):
                self.assertFalse(verified(dict(p, cmd=bad, checked=bad,
                    proof57=dict(p["proof57"], cmd=bad)), auto_search=True))

    def test_edge_guard_can_turn_again_after_reacquiring_depth(self):
        import tests50, tests58
        from tests17 import sample, settings
        from recovery57 import Search
        h = tests50.Integration56()
        h.setUp()
        guard = h.guard
        guard.scan_enabled = True
        search = Search(settings())
        for k in range(1, 20):
            r, g = tests58.row(k, blocked=False)
            if k in (11, 12) or k > 14:
                sign = 1 if k < 13 else -1
                x = 960 - 750 * sign
                r.update(status="SPARSE", box=[x-90,120,x+90,570],
                         aim44=dict(source="TORSO", clipped=False, ray_deg=sign*52., u=x))
                for key in ("range_m", "support", "x_m", "y_m", "bearing_deg"):
                    r.pop(key, None)
            p = h.controller.step(r, g, search=search)
            search.remember(r, p)
            if k == 12:
                self.assertIsNotNone(search.center_origin)
            h.t += .1
            p["t"] = h.t-.04
            guard.state(sample(h.t))
            if h.t - guard.service.checked > .7:
                guard.service.refresh("follow")
            guard.view(p)
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
            if k in (12, 19):
                self.assertGreater(sign*guard.last[2], 0, (k, p["why"], h.events[-2:]))
                self.assertEqual(tuple(guard.last[:2]), (0.,0.))

    def test_no_search_on_conflict_or_missing_current_mask(self):
        for kw in (dict(blocked=True), dict(auto=False), dict(aim44=None), dict(conf=.2),
                   dict(identity_check="TARGET_OVERLAP"), dict(gap_ms=80),
                   dict(CAD_Z90=dict(front44=.4)), dict(detector_count=2)):
            self.assertFalse(self.edge("SPARSE", **kw)["valid"], kw)
        self.assertFalse(self.edge("TWO_LAYERS")["valid"])

    def test_disjoint_or_tiny_peripheral_box_does_not_veto_measured_target(self):
        from tests60 import subject, check
        from copy import deepcopy
        r = subject()
        r.update(status="OK")
        r["identity"]["trajectory40"] = dict(used=True, continuation=True, track=7, iou=.91)
        r["people39"] = dict(target=dict(support=120), others=[
            dict(index=1, relation="NO_SEPARATE_DEPTH", status="INSUFFICIENT_UNIQUE", support=2)])
        r["overlap_review"]["raw"][1].update(box=[160,240,286,445], confidence=.24)
        self.assertEqual(check(deepcopy(r)), "DISTINCT")
        for changes in (dict(score=.65), dict(confidence=.7), dict(box=[250,240,425,445])):
            bad = deepcopy(r)
            bad["overlap_review"]["raw"][1].update(changes)
            self.assertEqual(check(bad), "TARGET_OVERLAP")
        for relation in ("FOREGROUND", "UNRESOLVED"):
            bad = deepcopy(r)
            bad["people39"]["others"][0]["relation"] = relation
            self.assertEqual(check(bad), "TARGET_OVERLAP")

    def test_equal_score_duplicate_needs_matching_current_mask(self):
        from tests60 import subject, check
        from copy import deepcopy
        r = subject()
        r.update(status="OK", people39=dict(reason="NO_UNIQUE_TARGET", others=[]))
        r["identity"]["trajectory40"] = dict(used=True, continuation=True, track=7, iou=.88)
        raw = r["overlap_review"]["raw"]
        raw[1].update(box=[250, 102, 615, 700], confidence=.20, target_cos=.93, score=.80)
        self.assertEqual(check(deepcopy(r)), "TARGET_OVERLAP")
        raw[1]["mask_iou63"] = .94
        self.assertEqual(check(deepcopy(r)), "DISTINCT")
        raw[1]["track_id"] = 22
        self.assertEqual(check(r), "TARGET_OVERLAP")

    def test_mixed_corner_preserves_nonwall_points_on_both_sides(self):
        from geometry42 import surfaces42
        for sign in (-1, 1):
            wall = [[x, sign*600, z, z+300, 1] for x in range(350,1001,25) for z in range(0,401,25)]
            wall += [[1000, sign*y, z, z+300, 1] for y in range(100,600,25) for z in range(0,401,25)]
            flat = [[x, sign*y, 80, 380, 1] for x in range(395,975,15) for y in range(110,580,15)]
            faces, rest = surfaces42(np.array(wall+flat), np.eye(3))
            self.assertEqual(len(faces), 2)
            self.assertEqual(sorted(map(tuple,rest)), sorted(map(tuple,flat)))


    def test_side_bulk_requires_parallax_and_cell_specific_consensus(self):
        from echoes63 import EchoReview
        for bad in ("", "stationary", "post", "mixed", "drop", "covered", "missing"):
            e = EchoReview()
            for k in range(22):
                d = BranchRun63().scan(0. if bad == "stationary" else k*.02)
                a = d["evidence19"]
                g = a["clusters"][0]
                g.update(kind42="BULK", plane42=None, points=2500)
                a["geometry42"]["planes"] = []
                if bad == "covered" and k < 9:
                    a["confirmed"].append([round((.72 - k*.02)/.05), 5])
                if k == 21:
                    if bad == "mixed":
                        d["near18"].append([300,250,-85]*2+[220,220,6,5,17])
                        d["near18_total"] += 1
                    if bad == "missing":
                        d["near18_truncated"] = True
                    if bad in ("drop","post"):
                        a["clusters"].append(dict(kind42=bad.upper(), decision="CONFIRMED",
                                                 cells=[[6,5]], sign=-1 if bad=="drop" else 1))
                e.apply(d,k,k*.1)
            self.assertEqual([6,5] in a["confirmed"], bool(bad), bad)
            self.assertIn([8,12], a["confirmed"])

    def test_visible_torso_with_top_cropped_can_still_turn_at_edge(self):
        p = self.edge("EDGE_CROP", box=[1,2,301,761],
                      aim44=dict(source="TORSO", u=80., v=360., ray_deg=54., clipped=True))
        self.assertTrue(p["valid"])
        self.assertEqual(p["cmd"][:2], [0.,0.])

    def test_far_secondary_layer_can_only_center_never_advance(self):
        layer = dict(status="TWO_LAYERS", front44=1.73, nearer37=True)
        p = self.edge("LOW_COVERAGE", X_TEST=layer)
        self.assertTrue(p["valid"])
        self.assertEqual(p["cmd"][:2], [0.,0.])
        self.assertFalse(self.edge("LOW_COVERAGE", X_TEST=dict(layer, front44=.83))["valid"])

    def test_one_frame_overlap_zeroes_immediately_and_waits_for_fresh_plans(self):
        import tests50
        from tests17 import sample
        h = tests50.Integration56()
        h.setUp()
        h.send(13)
        h.seq += 1
        h.t += .1
        g = h.guard
        g.state(sample(h.t))
        p = dict(task=1, track=1, valid=False, cmd=[0.,0.,0.], why="IDENTITY_REVIEW",
                 t=h.t-.04, seq=h.seq, stamp=h.seq*10**8, overlap_hold63=True)
        g.view(p)
        g.tick()
        self.assertEqual(tuple(h.client.commands[-1]), (0.,0.,0.))
        self.assertEqual(h.client.stops, 0)
        self.assertEqual(g.session, (1,1))
        h.send(2)
        self.assertEqual(tuple(g.last),(0.,0.,0.))
        h.send()
        self.assertGreater(g.last[0], 0)
        self.assertEqual(h.client.stops, 0)

    def test_overlap_zero_needs_ack_and_stationary_feedback(self):
        import tests50
        from limits6 import FRAME_MAX
        from tests17 import sample
        for ack in (False, True):
            h = tests50.Integration56()
            h.setUp()
            h.send(13)
            g = h.guard
            if not ack:
                h.client.Move = lambda *args: 42
            g.soft_hold("IDENTITY_REVIEW", overlap=True)
            if ack:
                self.assertEqual(h.client.stops, 0)
                h.t += FRAME_MAX + .001
                g.state(sample(h.t, speed=.15))
                g.tick()
            self.assertGreater(h.client.stops, 0)
            self.assertIsNone(g.overlap_zero)

    def test_mask_overlap_is_computed_from_both_segmentations(self):
        from edge60 import measure_duplicate_masks
        from tests60 import subject
        r = subject()
        r.update(status="OK")
        r["overlap_review"]["raw"][1]["box"] = [250, 102, 615, 700]
        a = np.zeros((1080,1920), np.uint8)
        a[150:450,300:420] = 1
        b = a.copy()
        b[150:450,420:450] = 1
        measure_duplicate_masks(r, [a,b])
        self.assertAlmostEqual(r["overlap_review"]["raw"][1]["mask_iou63"], .8)


class WallScene(unittest.TestCase):
    def test_r663_goal_is_not_deeper_into_wall_than_r662(self):
        # Freeze the legacy result so this regression needs no second checkout.
        r662 = json.loads((root / "tests/fixtures/wall_r662.json").read_text())
        p = subprocess.run(
            [sys.executable, str(base / "compare_guidance.py"), str(base)],
            capture_output=True, text=True, cwd=root,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        r663 = json.loads(p.stdout)["wall_side_turn_right"]
        self.assertLessEqual(r663["goal"][1], r662["goal"][1])
        for row in (r662, r663):
            self.assertEqual(row["final_sweep"], "CLEAR")
            self.assertTrue(row["passage_ok"])
            self.assertGreaterEqual(row["corridor_width_m"], 0.42)
            self.assertGreaterEqual(row["min_wall_clearance_m"], 0.21)


if __name__ == "__main__":
    unittest.main()

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from eo_native import hard_negative, rectified, surface_curve
from train_eo_native import episodic_memo, epoch_rows, metrics, write_scores
from eo_ir_correspondence import layout_registration
from eo_sam_probe import from_mask
from eo_view_probe import decisions, tracks, peer_scores
from ir_prior_shift import expected_f1


class NativeEOTests(unittest.TestCase):
    def test_rectification_respects_trapezoid_and_two_corner_boxes(self):
        image = np.zeros((120,220,3), np.uint8)
        import cv2
        quad = np.float32([[40,10],[196,24],[161,100],[20,74]])
        cv2.fillConvexPoly(image, quad.astype(np.int32), (100,140,200))
        crop = rectified(image, quad)
        self.assertTrue(np.all(crop[25:-25,25:-25] == [100,140,200]))
        self.assertTrue((crop[0,0] == 0).all())
        self.assertEqual(rectified(image, [[20,20],[90,90]]).shape, (384,384,3))
        with self.assertRaises(ValueError):
            rectified(image, [[1,1],[2,2],[3,3],[4,4]])

    def test_augmentation_deterministic_and_preserves_input(self):
        img = np.full((80,80,3), 100, np.uint8)
        for fn in (surface_curve, hard_negative):
            a = fn(img, np.random.default_rng(77))
            np.testing.assert_array_equal(a, fn(img,np.random.default_rng(77)))
            self.assertTrue(np.any(a != img))
        self.assertTrue(np.all(img == 100))

    def test_training_preserves_every_real_defect_and_limits_pseudo(self):
        rows = [dict(frame=f"train_{i}.jpg", cause=c, positive=int(c!="normal"))
                for i,c in enumerate(["C_struct","C_struct","C_impact"]+["normal"]*8)]
        result = epoch_rows(rows, [], random.Random(0), 5, 6, "poisson")
        records = [r for r in result if r["cause"] != "normal"]
        self.assertEqual({r["frame"] for r in records}, {r["frame"] for r in rows[:3]})
        self.assertEqual(len(records),12)
        self.assertTrue(all(r["cause"] == "normal" for r in result if r.get("augment")))
        self.assertEqual(metrics(rows,np.array([1.,.8,.6]+[0.]*8))["ap"],1.)

    def test_peer_routing_requires_detector_support_for_gated_calls_and_demotion(self):
        normal={"label":"solar_panel","points":[[4,4],[44,44]]}
        weak=dict(normal,label="crack",score=.7)
        frames={"a":[normal,weak],"b":[normal]}
        p={("a",0):.82,("a",1):.01,("b",0):.84}
        peers=peer_scores([[( "a",0),("b",0)]],p)
        peers[("a",1)]=(.02,.06)
        gate={("a",0):.87}
        self.assertEqual(decisions(frames,p,peers,.9,proposals=gate),{("a",0):True,("a",1):False,("b",0):False})
        self.assertTrue(decisions(frames,p,peers,.9,proposals=gate,native={})["a",1])

    def test_registered_eo_tracks_use_eo_homography_and_disconnected_frames(self):
        frames={"a":[{"points":[[4,4],[44,44]]}],"b":[{"points":[[14,4],[54,44]]}],"c":[]}
        pairs=[{"a":"a","b":"b","H":None,"H_eo":[[1,0,10],[0,1,0],[0,0,1]]}]
        groups,scenes=tracks(frames,pairs)
        self.assertEqual(set(groups[0]),{("a",0),("b",0)})
        self.assertEqual(scenes["a"],scenes["b"])
        self.assertNotEqual(scenes["a"],scenes["c"])

    def test_class_blind_layout_and_prompt_mask(self):
        centers=[(35,35),(110,40),(200,80),(75,170),(212,202),(135,154)]
        obs=[{"points":[[x,y],[x+28,y],[x+28,y+46],[x,y+46]]} for x,y in centers]
        q=[{"points":(np.array(o["points"])*.8+[15,22]).tolist()} for o in obs]
        self.assertEqual({(i,j) for i,j,v in layout_registration(obs,q)},{(i,i) for i in range(len(q))})
        mask=np.zeros((300,300),np.uint8)
        mask[35:82,35:64]=1
        self.assertIsNotNone(from_mask(mask,obs[0]["points"]))
        self.assertIsNone(from_mask(mask,obs[-1]["points"]))

    def test_f1_boundary_includes_all_ties(self):
        np.testing.assert_array_equal(expected_f1(np.array([0.,.85,.85,.02])),[False,True,True,False])

    def test_score_export_preserves_empty_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            base,out=Path(tmp)/"base.json",Path(tmp)/"scores.json"
            base.write_text(json.dumps({"test/EO/image/a.jpg":[],"test/EO/image/b.jpg":[{}]}))
            write_scores(out,[{"frame":"b.jpg","index":0}],[.25],base)
            self.assertEqual(json.loads(out.read_bytes())["frames"],{"a.jpg":{},"b.jpg":{"0":.25}})

    def test_single_roi_memo_restores_parameters_and_grad_flags(self):
        import torch
        model=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.LayerNorm(4),torch.nn.Linear(4,2))
        for p in model.parameters():
            p.requires_grad_(False)
        original=[p.detach().clone() for p in model.parameters()]
        x=torch.rand(4,1,2,2)
        p=episodic_memo(model,x,"convnext",model[1],.01)
        self.assertGreaterEqual(p,0.)
        self.assertLessEqual(p,1.)
        self.assertTrue(all(torch.equal(a,b) and not b.requires_grad for a,b in zip(original,model.parameters())))

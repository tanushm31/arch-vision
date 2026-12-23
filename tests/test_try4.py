import unittest
import tempfile
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from try4_cameras import calibrate, project, rotation
from try4_refine import optimize, residual
from try4_planes import frame, peaks, junctions
from try4_segment import category, write_png, MOVABLE
from try4_review import load_layer, topics, overlaps
from scripts.try4_pixels import crop_transform, validity


class Pixels(unittest.TestCase):
    def test_portrait(self):
        m, size, offset = crop_transform((3000,4000),(1200,1600),(392,518))
        np.testing.assert_array_equal(size,[392,522])
        np.testing.assert_array_equal(offset,[0,2])
        np.testing.assert_allclose(m @ [1499.5,1999.5,1],[195.5,258.5,1])

    def test_landscape(self):
        m, size, offset = crop_transform((4000,3000),(1600,1200),(392,518))
        np.testing.assert_array_equal(size,[690,518])
        np.testing.assert_array_equal(offset,[149,0])
        self.assertLess((m @ [0,0,1])[0],0)
        np.testing.assert_allclose(m @ [1999.5,1499.5,1],[195.5,258.5,1])

    def test_missing_depth(self):
        p = np.array([[[0,0,0],[1,0,0],[1,np.nan,2],[1,2,3]]])
        np.testing.assert_array_equal(validity(p,np.array([[1,1,1,np.inf]])),[[0,1,0,0]])


class Segmentation(unittest.TestCase):
    def test_mixed_labels(self):
        self.assertEqual(topics("doorway door frame"),["Doors"])
        self.assertEqual(topics("window window"),["Windows"])
        self.assertEqual(topics("ceiling fan"),["Ceiling detail"])
        self.assertCountEqual(topics("tv cabinet bookshelf"),["Storage","TV wall"])
        a = np.eye(8,dtype=np.uint8)
        rows = [dict(category=k,score=s) for k,s in [("door",.4),("window",.6),("door",.7)]]
        match = overlaps([a,a,1-a],rows)
        self.assertEqual([(p["index"],p["other"]) for p in match],[(0,1)])

    def test_aliases(self):
        self.assertEqual(category("windowpane"),"window")
        self.assertEqual(category("blind"),"blinds")
        self.assertEqual(category("door frame"),"door frame")
        self.assertIn(category("bed "),MOVABLE)
        self.assertNotIn(category("door handle"),MOVABLE)

    def test_lossless_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            mask = np.zeros((8,5),np.uint8)
            mask[-1,-1] = 255
            info = write_png(path,"m/a.png",mask)
            np.testing.assert_array_equal(load_layer(path,info,(8,5)),mask)
            with self.assertRaises(ValueError):
                load_layer(path,info,(5,8))
            write_png(path,"m/a.png",mask*0)
            with self.assertRaises(ValueError):
                load_layer(path,info,(8,5))


class Planes(unittest.TestCase):
    def test_rotated_room(self):
        a = .63
        axes = np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])
        normals = np.repeat(np.vstack([axes,-axes]),50,axis=0)
        result,strength = frame(normals,np.array([[.04,0,1]]))
        self.assertGreater(strength,.99)
        np.testing.assert_allclose(abs(axes@result.T).max(axis=1),np.ones(3))
        votes = np.arange(len(normals))%2
        p = 2*normals@result.T
        found = peaks(p,normals@result.T,votes,np.zeros((2,3)),.05)
        self.assertEqual(len(found),6)
        self.assertFalse(any(c["shared_views"] for c in junctions(p,normals@result.T,votes,found,.05)))
        self.assertFalse(peaks(p,normals@result.T,votes*0,np.zeros((2,3)),.05))


class Cameras(unittest.TestCase):
    def test_pose_correction(self):
        xyz = np.random.default_rng(8).uniform([-1,-1,2],[1,1,4],(100,3))
        centers = np.array([[0.,0,0],[.35,0,0]])
        rotations = np.array([np.eye(3)]*2)
        K = np.array([np.diag([320.,320.,1.])]*2)
        u,v = [(xyz[:,:2]-[dx,0])*320/xyz[:,2:] for dx in (0,.25)]
        rows = [(0,1,xyz,xyz+[.1,0,0],u,v,np.arange(70),np.arange(70,100))]
        delta = optimize(rows,centers,rotations,K)
        err = residual(xyz[70:],v[70:],0,1,centers,rotations,K,delta)[0]
        self.assertLess(np.linalg.norm(err,axis=1).mean(),.2)

    def test_calibration(self):
        v,u = np.indices((48,64))
        depth = 1 + v / 20
        rays = np.stack([(u-31)/50,(v-24)/51,np.ones_like(v)],axis=-1)
        q = [0,.70710678,0,.70710678]
        np.testing.assert_allclose(rotation(q) @ [0,0,1],[1,0,0],atol=1e-6)
        points = (rays * depth[...,None]) @ rotation(q).T + [1,2,3]
        cam = calibrate(points,depth>0,dict(cam_trans=[1,2,3],cam_quats=q,filename="synthetic"))
        np.testing.assert_allclose(cam["K"],[[50,0,31],[0,51,24],[0,0,1]])
        np.testing.assert_allclose(project(points[12,10:11],cam),[[10,12]])

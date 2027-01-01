import unittest
from unittest.mock import patch
from io import BytesIO
import numpy as np
from PIL import Image
from retinq_ui import inference as m
from retinq_ui.preprocessing import validate
from retinq_ui.explainability import overlay

class Tests(unittest.TestCase):
    def test_all_pairs(self):
        for a in range(5):
            for b in range(5):
                grade,gap,status=m.combine(a,b)
                self.assertEqual((grade,gap),(max(a,b),abs(a-b)))
                self.assertEqual(status=="Views agree",a==b)

    def test_bad_grades(self):
        for bad in [-1,5,None,True,2.2]:
            with self.assertRaises(ValueError):
                m.combine(1,bad)

    def test_upload(self):
        for fmt in ["JPEG","PNG"]:
            f=BytesIO()
            Image.new("RGB",(48,48)).save(f,format=fmt)
            validate(f.getvalue())
        for raw in [b"",b"bad file"]:
            with self.assertRaises(ValueError):
                validate(raw)

    def test_cam(self):
        x=np.zeros((384,384,3),np.uint8)
        self.assertIsNone(overlay(x,np.zeros((12,12))))
        self.assertEqual(overlay(x,np.ones((12,12))).shape,x.shape)
        with self.assertRaises(ValueError):
            overlay(x,np.full((12,12),np.nan))

    def test_duplicate(self):
        with patch.object(m,"prepare",return_value=np.zeros(2)):
            with self.assertRaises(ValueError):
                m.predict(None,b"a",b"a")

    def test_workflow(self):
        with patch.object(m,"prepare",side_effect=[np.zeros(2),np.ones(2)]), patch.object(m,"view",side_effect=[dict(grade=3),dict(grade=0)]):
            r=m.predict(None,b"a",b"b")
            self.assertEqual((r["grade"],r["gap"]),(3,3))

if __name__=="__main__":
    unittest.main()

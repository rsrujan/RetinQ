import unittest,os,io
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
from .app import app,lab,LIMIT

class WebTest(unittest.TestCase):
    @patch.dict(os.environ,RETINQ_UPLOADS="0")
    def test_recorded(self):
        with patch.object(lab,"model") as load,patch.object(lab,"example") as example,TestClient(app) as c:
            self.assertEqual(c.get("/health").json()["mode"],"recorded")
            page=c.get("/").text
            self.assertIn("View recorded example",page)
            self.assertIn("Uploads off",page)
            self.assertNotIn("run(true)",page)
            self.assertTrue(c.get("/example.pdf").content.startswith(b"%PDF"))
            self.assertEqual(c.post("/predict").status_code,503)
            load.assert_not_called()
            example.assert_not_called()

    @patch.dict(os.environ,RETINQ_UPLOADS="1")
    def test_inference(self):
        with patch.object(lab,"model") as load,patch.object(lab,"analyze",return_value={"grades":[3,0]}) as run,TestClient(app) as c:
            load.assert_called_once()
            self.assertTrue(c.get("/health").json()["model_loaded"])
            self.assertNotIn("Uploads off",c.get("/").text)
            self.assertEqual(c.post("/predict").status_code,403)
            headers={"X-RetinQ":"local","X-First":"0"}
            self.assertEqual(c.post("/predict",headers=headers).status_code,400)
            headers["X-First"]=str(LIMIT+1)
            self.assertEqual(c.post("/predict",headers=headers,content=b"ab").status_code,413)
            headers["X-First"]="1"
            self.assertEqual(c.post("/predict",headers=headers,content=b"ab").status_code,422)
            run.assert_not_called()
            images=[]
            for color in ("red","blue"):
                f=io.BytesIO()
                Image.new("RGB",(64,64),color).save(f,"PNG")
                images.append(f.getvalue())
            headers["X-First"]=str(len(images[0]))
            data=b"".join(images)
            self.assertEqual(c.post("/predict",headers=headers,content=data).json()["grades"],[3,0])
            run.assert_called_once_with(data,len(images[0]))

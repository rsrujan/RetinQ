# RetinQ web adapter

Extract retinq_web beside retinq_lab_v2.py in the existing RetinQ checkout at development commit 277b27e. Use its activated Python 3.12 environment. This adds a server and leaves the desktop UI unchanged.

## Run on Windows

From D:/RetinQ run the following in PowerShell.

    $env:RETINQ_UPLOADS="1"
    python -m retinq_web

Open http://127.0.0.1:8512/ and /health. Run python -m retinq_web.verify_local in another activated terminal on the same computer to test the image endpoint with the local validation example. This optional check alone requires the raw validation data and cached predictions. The server treats this as an upload, so its response has no reference grade. The verifier checks the label locally. Stop the server with Ctrl+C.

## Modes

By default RETINQ_UPLOADS=0. The example shows recorded grades 3 and 0 with reference 4 and a PDF. No patient images or model access are needed. This is a recorded demonstration. The performance tab uses fixed aggregate results. The example always stays recorded, even with uploads enabled.

With RETINQ_UPLOADS=1 the app loads the verified checkpoint at models/resnet18-384/best.pt before accepting requests. Failure to load stops startup. Use only authorized de-identified images. This mode is for local testing. Only one comparison runs at a time per process. Keep one worker. The app does not write uploaded files to disk.

## Deployment preparation

Run python -m retinq_web from the project root. Default host 127.0.0.1, port 8512. A hosted recorded demo can set RETINQ_HOST=0.0.0.0 and PORT to the service port. Keep uploads off on a public host. Use /health for the mode and readiness. Review platform logs, access controls, rate limits, model permissions and handling of images before considering public uploads. Do not commit the checkpoint or raw data.

For a fresh environment use python -m pip install -r retinq_web/requirements.txt. The file inherits the project's CPU pins. Fresh Linux installation and system libraries still need verification. For the optional mocked tests use python -m unittest retinq_web.test_web -v with a compatible FastAPI TestClient transport installed. The UI adapter depends on the V2 page structure. Repeat the tests after editing that page.

# RetinQ on-device preview

This add-on targets the Windows development checkout at ad82a74. The browser receives a public ResNet18 model. Photos, predicted grades and selected PDFs stay in the tab. Use only authorized de-identified research photographs. The output is experimental and unsuitable for care or screening.

## Build on the original PC

Extract the retinq_browser folder beside retinq_web in D:\RetinQ. Use your existing training environment with PyTorch, the validation data and predictions, Microsoft Edge and the verified models/resnet18-384/best.pt. From PowerShell run

    cd D:\RetinQ
    .\venv\Scripts\Activate.ps1
    python -m pip install onnx==1.18.0 playwright==1.52.0
    python -m pip check
    python .\retinq_browser\build.py

Stop on any error. The builder checks the G checkpoint using the project's loader. It expects a 512-to-5 linear head after global average pooling. It recovers and checks the RGB normalization against the existing tensor function. For this architecture the positive class activation map from the classifier weights equals the normalized final-layer Grad-CAM map. The builder checks this against the original explain function before exporting. It retrieves the pinned ONNX Runtime Web package from npm, checks the registry integrity digest, then uses a temporary local web server and Edge to compare browser and Python predictions and maps. Raw validation images are supplied only in memory to the local test browser. Only a successful run promotes the files to public. No Git operations occur.

## Preview

After PASS run

    $env:RETINQ_UPLOADS="0"
    python -m uvicorn retinq_browser.app:app --host 127.0.0.1 --port 8513

Open http://127.0.0.1:8513/ and choose two photos. Try the overlay, PDF and recorded example. Inspect browser Network requests during comparison. Only static file reads should occur. Close the tab to release the images. Stop the preview with Ctrl+C. On Render HTTPS is required for browser digest checking.

## Release after review

Confirm rights to distribute the model. Keep Python weights, patient photos, validation tables and the dataset out of Git. Review the generated public directory. It should contain only index.html, g.onnx, the runtime JS, MJS and WASM and applicable licenses. Run these commands from the root after the preview passes.

    python .\retinq_browser\activate.py
    python check_recorded.py
    git add -- retinq_web/__main__.py retinq_browser/__init__.py retinq_browser/activate.py retinq_browser/app.py retinq_browser/build.py retinq_browser/policy.py retinq_browser/live.js retinq_browser/README.md
    git add -f -- retinq_browser/public/g.onnx retinq_browser/public/index.html retinq_browser/public/ort.wasm.min.js retinq_browser/public/ort-wasm-simd-threaded.mjs retinq_browser/public/ort-wasm-simd-threaded.wasm
    git add -- retinq_browser/public
    git diff --cached --stat

Only proceed if the staged changes match the list above and any license files. check_recorded verifies the fallback only. To test the new entry point use python -m retinq_web. Confirm /health returns mode browser. Then stop with Ctrl+C.

    git commit -m "Run two-view RetinQ inference locally in the browser"
    git push origin development

The existing Render configuration uses manual deployment. Select the new commit for retinq-recorded-demo-guze after the push. Keep RETINQ_UPLOADS=0. Check /health for mode browser, /recorded for the previous demo and / for live comparison. model_loaded=false means the server holds no model in memory. If necessary, roll back to ad82a74 or use python retinq_browser/activate.py --undo to revert just the local entry point and commit that change.

## Limits

Browser decoding, connected-component crop selection, rounding and heatmap interpolation can differ from OpenCV and Pillow. The page labels holdout metrics as Python results. Passing a single validation pair is a smoke test. Re-evaluate the complete validation split before claiming browser performance. No eye identity, image quality or retinal content check is provided. The public ONNX asset is downloadable. A visitor's first run requires bandwidth and enough device memory for the model and image processing.

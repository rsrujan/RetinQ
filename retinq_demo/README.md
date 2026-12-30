# RetinQ · experiments and research viewer

Extract into D:\RetinQ on development at e42d325. This folder imports the existing Step 28 cropper. Run PowerShell from the project root with venv active. The pilot works with the original environment.

## Visual checkpoint

    python -m retinq_demo.prepare --pilot
    Invoke-Item .\data\processed\previews\resize_pilot.png

Look at the center detail across all five interpolation methods. Compare the bottom row for geometric distortion and noise. For a 1736 by 1824 full frame the long side becomes 256 and width rounds to 244. Padding adds 6 columns on each side. Cropped sizes will vary. The baseline uses area resampling. Inspect dark images and the five flagged cases before trusting the crop. A pilot cannot establish an optimal resolution.

## Setup and preprocessing

    python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r retinq_demo/requirements-extra.txt
    python -m pip check
    python -m pytest -q
    python -m retinq_demo.prepare

The CPU command suits the Windows laptop. On an authorized GPU machine use a compatible CUDA PyTorch build instead. The script rechecks the original split sizes, patient separation, unique IDs and image lookup. Expect 1184 training and 400 validation records. Check training crop counts against Step 28. Keep the cache private. It uses approximately 297 MiB plus filesystem overhead. Rebuilding replaces this generated cache. No raw images are changed.

## Train and compare

    python -m retinq_demo.train --suite --epochs 12 --batch 16
    python -m retinq_demo.compare

Runs start from scratch and replace previous results under the same run name. Back up any earlier run you want to keep. Each checkpoint uses maximum validation macro F1 with early stopping after four unimproved epochs. Seed 42. For individual runs use --arch cnn or --arch resnet18 with --mode base, weighted, aug or clahe. Resume an interrupted suite by running only the outstanding experiments individually. ResNet18 needs an initial download of ImageNet weights. The default mode aug means weighted loss with random flips and brightness changes during training. CLAHE adds local contrast on luminance to this configuration. Weighted loss uses training counts only, N/(5 times class count). Normalization uses fixed ImageNet channel constants for both networks. Verify effects with repeated seeds before drawing firm conclusions.

Review models/comparison.csv, each metrics.json, history.csv and validation_predictions.csv. Confusion matrix rows are true grades. Revisit four central SSIM candidates using full-resolution originals. Shared patient IDs and exact duplicate checks alone cannot exclude leakage. Validation scores use individual images, with repeated views per patient and only 20 grade-4 validation images. Keep a separate untouched patient-level test set for independent evaluation. Confirm label definitions, image linkage, usage rights and overlap before using any challenge evaluation files. Do not claim clinical performance or deploy for patient use.

## Serve a reviewed checkpoint

    $env:RETINQ_MODEL = "models/cnn-aug/best.pt"
    python -m uvicorn retinq_demo.server:app --host 127.0.0.1 --port 8000 --no-access-log

Change the example path to the reviewed run. Restart after changing weights. Visit http://127.0.0.1:8000 and check /health returns ready true. Test a de-identified sample and an invalid file. POST /predict accepts raw JPEG or PNG bytes. Returned scores are uncalibrated. The overlay is positive Grad-CAM on padded input geometry. No positive signal yields no overlay. A heatmap cannot validate a prediction. Input checks do not recognize unrelated photos. Stop with Ctrl+C.

## Container rehearsal

    docker build -f retinq_demo/Dockerfile -t retinq-local .
    docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$((Resolve-Path .\models\cnn-aug).Path),target=/weights,readonly" retinq-local

The Dockerfile-specific ignore file restricts build inputs. Keep data, credentials and checkpoints out of Git. Mount a trusted best.pt privately at /weights/best.pt. Verify health and prediction after restart. Before any external release, confirm data and weight redistribution terms, restrict uploads, configure authentication, TLS, request size and rate limits, review hosting logs and retention, and test rollback. No cloud service is created by these commands.

## Interview checks

Why pad? A single scale keeps geometry intact while padding makes batches stackable.
Why train a baseline? It isolates the effect of weighting, augmentation and contrast.
Why report macro F1? Each class contributes equally, so common labels have less influence than in accuracy.
Why separate validation and test? Choosing a checkpoint uses validation information and can favor that set.

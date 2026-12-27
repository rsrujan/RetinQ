# RetinQ • Step 28
Extract into D:\RetinQ on development. The package adds files under src/data and tests. Run from the project root in the activated environment.

    python -m pytest -q tests/test_retina_crop.py
    python -m src.data.audit_retina_crop

The audit reads train_filtered.csv, cropping_report.csv and cropping_review.csv from data/splits and reads original training photos. It writes only data/splits/crop_policy_audit.csv, replacing that generated file on reruns. No photos are saved or altered. The comparison expects the earlier full-precision CSV values for thresholds 5 and 10 with margin 10.

## How to use the function
    from src.data.retina_crop import crop_rgb
    cropped_rgb, decision = crop_rgb(rgb)
    print(decision.reason, decision.bounds)

Pass an RGB uint8 array. Convert OpenCV's BGR output first. Bounds end at exclusive coordinates. Use the original frame for review cases and retain the reason. Unreadable input files stop the audit so missing data cannot silently pass.

## How to read the report
crop_t5 uses the rectangle at threshold 5 with a 10-pixel margin. unchanged means the rectangle already covers the full image. review_disagreement keeps the full image when more than 5% of the original frame belongs to exactly one rectangle. review_large_crop means either crop removes over 30%. review_no_contour means a detection was unavailable. The last case conflicts with the previous complete report, so the audit will stop if encountered.

If boxes are nested, disagreement equals the absolute difference in area reductions. The five previously flagged examples exceed 5 percentage points and should all keep their original dimensions. Shifted boxes may add new flags. Check these and some unflagged crops visually. Even identical boxes can omit the same dim boundary. Compare against a full-frame resize-and-pad baseline before drawing conclusions about model quality.

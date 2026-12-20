# Replaying analyses with restricted inputs

The public results are aggregate tables. Do not place restricted inputs or generated patient-level outputs inside a public checkout. The code accepts paths to an authorised local copy of the experiment artifacts.

- Primary training, checkpoint selection, and evaluation: use `notebooks/qims_training_evaluation.ipynb` with the restricted image ZIP. For comparison with the archived models, reference the hash of each checkpoint in `provenance/checkpoint_registry.json`.
- Joint-level binary replay: `python code/analyze_binary.py /path/to/authorised/results /path/to/private/output`. Training stability uses the same two positional arguments with `analyze_stability.py`. The source directory contains `image_manifest.csv` and run folders `YOLO26x_seed1` through `YOLO26x_seed5` and `DenseNet121_seed1` through `DenseNet121_seed5`, with `predictions_test.csv` in each.
- Reader agreement: `python code/analyse_readers.py --input /path/to/authorised/reader_workbook.xlsx --output /path/to/private/output`. The workbook must contain the `Ratings` sheet with columns `Case_ID`, `Cohort`, `M.P.`, `P.G.` and `Consensus`.
- Silhouette-only controls: `python code/run_shape_audit.py --help`. Use the authorised fixed-split dataset ZIP and original reference manifest. Extra dependencies are in `requirements-silhouette.txt`. See `results/silhouette/protocol_before_test.json` and `frozen_selection_before_test.json` for the design and validation selection.
- Geometry associations: `python code/analyze_geometry.py --analysis-root /path/to/authorised/bundle --output /path/to/private/output`. The bundle contains `qims_silhouette_controls/results/` (shape geometry, mask manifest and SVM test predictions), `qims_steps_1_3/binary_predictions.csv`, and `qims_training_stability/per_case_stability.csv`. The optional grade sensitivity script expects the generated joined table in a `results` directory next to the script.

The secondary scripts differ in library dependencies. Inspect the top-level imports and upstream package documentation before running them. The public audit uses no external libraries. Package versions in `provenance/observed_packages.txt` record the original main run rather than a cross-platform lock file.

## Scope of the notebook visualisation example

Cell 11 in the released notebook demonstrates Eigen-CAM, including single-image DenseNet inference. It is not the final map-generation cell. Its tolerance-based wrapper comparison is not the archived audit of the actual map-generating forward pass. Do not use the example to overwrite the original selection or audit files.

The archived records use the same set of 61 cases for each representative model: the union of errors (49 cases) plus seeded correct examples. YOLO26x seed 1 was evaluated one image at a time for the visualisation audit. DenseNet-121 seed 5 used the original ordered test batches (60 selected images in batches of 16, one in the last batch of 7). Batch starts and image offsets are zero-based; batch ends are exclusive. The recorded maximum probability differences were zero for both inference and the map-generating pass. This is a property of the archived runs, not a guarantee of bitwise agreement on other hardware.

## Selection log versus post-training predictions

The training log determines checkpoint selection. Descriptive validation statistics are calculated from the saved post-training predictions. For YOLO26x seed 2 the maximum logged top-1 accuracy corresponds to 98/113 correct; the saved predictions yield 97/113. This is a net difference of one correct classification. Its cause is not established. The representative models and all external test results are unaffected.

## Check restricted outputs without retraining

Run `python code/check_prediction_audit.py /path/to/authorised/results` with pandas installed. The script expects `training_summary.csv`, per-run `predictions_val.csv`, and the two representative runs' `predictions_test.csv` and `EigenCAM/selection_and_audit.csv` in the original result folders. It checks validation counts, representative selection, the selected image set, batch indices, layers, labels and recorded differences. It prints aggregate summaries only. It does not recompute maps or probabilities, and it does not read radiographs or checkpoints. The checks are specific to the archived study outputs, not newly trained models.

The verification script and these instructions are part of version 1.1.0. The training notebook, saved study results and public aggregate estimates are unchanged.

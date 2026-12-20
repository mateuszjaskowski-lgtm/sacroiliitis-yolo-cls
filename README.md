# Radiographic sacroiliitis grading: QIMS reproducibility materials

Companion software for **Deep learning grading of radiographic sacroiliitis: development and external multicenter validation of a YOLO-based model**.

[Study software v1.1.0 on Zenodo](https://doi.org/10.5281/zenodo.25458762) · [Model card](model_card.md) · [Reproduction notes](docs/restricted_replay.md)

This software accompanies a two-centre retrospective study of radiographic sacroiliitis in 754 adults investigated for suspected axial spondyloarthritis from January 2022 to January 2026. Two radiologists independently graded the same prepared image of one randomly selected sacroiliac joint per patient and resolved disagreements by consensus.

The development centre in Łódź provided 490 training and 113 validation images. An independent centre in Końskie provided 151 external test images. Age at radiography and recorded sex came from each centre’s radiology information system. They describe the cohorts and were not model inputs.

Both models grade structural changes from 0 to 4. YOLO26x-cls and DenseNet-121 were trained for 100 epochs per run with seeds 1–5. Checkpoint selection used only internal validation accuracy. The primary endpoint was mean external quadratic-weighted kappa (QWK) across the five YOLO26x runs.

## What you can run now

Run from the repository root with Python 3:

```sh
python code/recompute_public_metrics.py
```

The audit recomputes point estimates from the 20 validation and test confusion matrices and compares them with the archived analysis. It uses the Python standard library. The manuscript’s external mean QWK values are 0.924 (YOLO26x-cls) and 0.912 (DenseNet-121). Only the point estimates are recalculated: archived intervals used patient and training-run resampling. Confusion counts do not retain the paired case predictions or probabilities required to recalculate those intervals, AUC, calibration, or the geometry analyses.

| Location | Contents |
| --- | --- |
| `notebooks/` | Training, checkpoint selection, inference and primary statistics. The Eigen-CAM cell is an illustration, not an exact replay of the archived map audit. |
| `code/` | Scripts for the public audit and for the joint-level binary, stability, reader, silhouette and geometry analyses using authorised inputs. |
| `config/`, `training/`, `provenance/` | Effective configuration, 100-epoch histories, observed software, seed protocol, transforms and checkpoint SHA-256 hashes. |
| `results/` | Aggregate grade counts, confusion matrices, original metric summaries and secondary results. No row represents an individual patient. |

The confusion count columns are architecture, seed, partition (`val` or `test`), reference grade, predicted grade and count. Each matrix has the same reference grade totals within its partition. Seeds index distinct fitted models on a fixed split, so 755 predictions across five runs still represent 151 external patients per architecture.

## Validation and visualisation: replay scope

The training notebook uses a single image for DenseNet Eigen-CAM. The archived map audit instead retained the original DenseNet inference batches and checked probabilities from the map-generating forward pass. Use the [restricted replay notes](docs/restricted_replay.md) for the differences, the validation log versus saved predictions, and the script that checks archived records. No model or evaluation results have been replaced.

## Re-running the study with authorised inputs

Open `notebooks/qims_training_evaluation.ipynb` in Google Colab and choose a GPU. The notebook accepts an authorised ZIP organised into training, validation and test partitions with one folder per grade. Set the dataset path in its configuration cell, or use the notebook’s upload control. Leave the resume path empty for a fresh run. The original environment and the training-time and inference transforms are recorded under `provenance/` and `config/`. Different hardware and software may affect exact reproducibility.

The secondary scripts require the restricted input layout documented in [docs/restricted_replay.md](docs/restricted_replay.md). The public matrices and aggregate CSVs are sufficient for the point-estimate audit, but do not substitute for the case-level inputs required by those scripts.

## Data access and scope

Patient radiographs, derivative masks, case-level labels, predictions, reader ratings and model checkpoint binaries are not distributed. Those materials and the original protocol can be requested from the corresponding author, subject to institutional permission, confidentiality requirements and material availability. The code and public aggregates can be downloaded without requesting access. See the [model card](model_card.md) for intended use and limitations. This is research software and has not been validated for standalone clinical diagnosis.

## Attribution and citation

Mateusz Jaśkowski wrote the study manuscript. All four authors critically revised it and are responsible for final approval. The author list and affiliations are recorded in [CITATION.cff](CITATION.cff).

Cite [version 1.1.0 on Zenodo](https://doi.org/10.5281/zenodo.25458762) for the study software, aggregate results and verification script. The MIT license covers the original code; third-party terms are documented separately.

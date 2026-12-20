# Model card

**Task.** Five-grade ordinal classification (0–4) of structural sacroiliitis on a human-prepared radiographic image of an individual joint. Each case contributes one joint. The reference labels describe radiographic appearance, not a clinical diagnosis of axial spondyloarthritis.

**Study population.** Between January 2022 and January 2026, 764 consecutive adults with suspected axial spondyloarthritis were assessed at two centres. Ten radiographs were excluded for inadequate technical quality (seven in Łódź and three in Końskie). Each of the 754 included adults contributed one randomly selected joint from a Ferguson-view radiograph. Two radiologists independently graded each cutout without model outputs, then resolved disagreements by consensus.

**Demographic data.** Age at the time of radiography and recorded sex came from the radiology information system at each centre. Both were available for all 754 patients and were used only to describe the cohorts. The classifiers received images alone.

**Models.** YOLO26x-cls and DenseNet-121, both initialised from ImageNet weights. Each architecture was trained with seeds 1–5 with a common main budget and fixed split. All ten checkpoints were selected without external test data using internal validation accuracy. The validation-selected representative runs are YOLO26x seed 1 and DenseNet-121 seed 5.

**Evaluation.** Łódź: 490 training cases and 113 internal validation cases; Końskie: 151 external test cases. Mean external quadratic-weighted kappa across runs: YOLO26x 0.924 (95% CI 0.886–0.951); DenseNet-121 0.912 (0.873–0.940). The external confidence intervals condition on this development split and do not establish model superiority.

**Inputs and limitations.** The preparer outlined each joint without knowing its reference grade and surrounded the cutout with a white background to make a 640 × 640 PNG. Readers and classifiers evaluated the same cutouts. The archived software does not show equivalent performance on other imaging workflows, uncropped studies, or patient-level diagnosis. The external cohort contains only 11 grade-4 cases. Cutout geometry itself carries signal; the post hoc controls do not establish that networks ignore such cues. Eigen-CAM is qualitative, not an anatomical localisation benchmark.

**Use.** Intended for methodological research and reproducibility. Do not use as an autonomous diagnostic or treatment tool. No checkpoint binaries or case-level inputs are supplied with this release.

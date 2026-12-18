# Model card: steel defect segmentation, int8 (version 91d63e3cda96)

## What it does

Takes one 256x1600 RGB photo of a steel sheet surface and returns, for
each of four defect classes, a probability per pixel. The service turns
that into a mask per class, whether the sheet has any defect, and a grade.

## Model

- **Network:** U-Net with a ResNet18 encoder (segmentation_models_pytorch),
  ImageNet-pretrained encoder, 4 sigmoid outputs, full 256x1600 input.
- **Served file:** ONNX, static int8 quantisation (QDQ, per-channel,
  MinMax), calibrated on 64 training images, 14.5 MB.
- **Post-processing, fixed in the manifest:**
  - threshold 0.5,
  - per-class minimum mask area [0, 0, 2000, 2000] pixels, tuned on
    validation.

## Data

- **Source:** Severstal's labelled training set, 12,568 images (6,666 with
  at least one defect, 5,902 clean) and 7,095 labels. Class 3 dominates:
  class 1 has 897 labels, class 2 247, class 3 5,150 and class 4 801.
- **Split:** stratified on "has a defect", seed 42:
  - 10,054 train,
  - 1,257 validation,
  - 1,257 test.
- **Validation:** 0 problems found. Data fingerprint `2ee78c58ac6d...`
  (full value in `models/data_report.json`).

## Performance (test set, scored once)

| Metric | int8 | fp32 ONNX | PyTorch |
|---|---|---|---|
| Kaggle Dice (empty/empty pair scores 1) | 0.9280 | 0.9284 | 0.9283 |
| Defect Dice (pairs with a defect only) | 0.522 | 0.524 | 0.522 |
| Defect present: precision | 0.956 | 0.957 | 0.958 |
| Defect present: recall | 0.789 | 0.792 | 0.789 |

- Predicting no defects scores 0.858 Kaggle Dice on this test set.
- At the image level, the int8 model missed 141 of 667 defective sheets,
  and flagged 24 of 590 clean sheets.

## Known failure modes

- **Blur.** On out-of-focus images (Gaussian blur, sigma 3) recall falls
  to 0.016. The model reports "no defect" rather than failing visibly. The
  drift check catches this from image sharpness (PSI 8.3 against an alert
  level of 0.25).
- **Dark images.** On images darkened to 60%, recall falls from 0.789 to
  0.742. The drift check flags it (brightness PSI 3.1).
- **Class 3 false positives.** The README's example response marks 16%
  of a sheet labelled only class 4 as class 3. How often this happens
  across classes was not measured.
- **One source of data.** It is untested on other plants, cameras or
  steel grades.

## Intended use

A first-pass screen that flags sheets for a human inspector, with the
drift and defect-rate alerts watched. It is not suited to rejecting
sheets without review: recall of 0.79 means about 1 in 5 defective sheets
passes unflagged.

## Monitoring that ships with it

- PSI on brightness, contrast and sharpness over the last 200 images.
- Share of sheets called defective (44% on clean test images).
- Latency.
- The version serving.

Alert rules are in `deploy/prometheus/alerts.yml`.

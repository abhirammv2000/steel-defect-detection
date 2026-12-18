# Steel Defect Detection

[![CI](https://github.com/abhirammv2000/steel-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/abhirammv2000/steel-defect-detection/actions/workflows/ci.yml)

A U-Net that finds and outlines four kinds of surface defect on steel sheet
images ([Severstal](https://www.kaggle.com/competitions/severstal-steel-defect-detection),
12,568 images at 256x1600), plus the model lifecycle around it: data
checks, tracked training on a cloud GPU, int8 export for CPU and edge
devices, a model registry with a promotion gate and rollback, a served API
with drift monitoring and alerts, and an agent that updates edge devices
without ever leaving them without a working model.

**Live demo:** https://steel-defect-demo-634289062173.us-central1.run.app

Pick a held-out test image to see the label next to the model's mask, or
switch on a simulated out-of-focus camera to watch the model miss defects
with no error at all. It runs the served int8 model on Cloud Run, which
scales to zero, so the first request after a quiet spell takes a few
seconds.

Every number below was measured in this repo. The commands that produce
them are in [Reproducing](#reproducing).

## Results

Scored once on a held-out test set of 1,257 images (667 with defects, 590
clean). Post-processing (the smallest mask area kept per class) was tuned
on a separate validation set of 1,257 images. Both sets are held out from
Kaggle's labelled training images, so these are not leaderboard numbers.

| Model | Size | Kaggle Dice | Defect Dice | Defect present: precision | recall | CPU p50 / p95 |
|---|---|---|---|---|---|---|
| PyTorch (trained, bf16 on GPU) | 57.4 MB | 0.9283 | 0.522 | 0.958 | 0.789 | |
| ONNX fp32 | 57.3 MB | 0.9284 | 0.524 | 0.957 | 0.792 | 829 / 866 ms |
| **ONNX int8 (served)** | **14.5 MB** | **0.9280** | **0.522** | **0.956** | **0.789** | **424 / 462 ms** |

- **Kaggle Dice is generous.** It averages over every (image, class) pair
  and scores an empty prediction on an empty pair as 1. Predicting no
  defects at all scores **0.858** on this test set. Defect Dice averages
  only the pairs that have a defect, and is the harder number.
- **int8 costs almost nothing.** Static int8 quantisation (calibrated on
  64 training images) is 4x smaller and twice as fast on CPU, for -0.0004
  Kaggle Dice.
- **Post-processing helps.** Without the tuned minimum areas, the
  PyTorch model's test Kaggle Dice is 0.919 and precision 0.902 (recall
  0.868). Dropping small masks
  trades some recall for far fewer false alarms on clean sheets.
- **Latency.** CPU numbers are single images on an Intel Core Ultra 7
  155H laptop, 4 ONNX Runtime threads, on battery power. With all threads,
  the edge agent measured int8 p95 at 178 ms on the same machine.
- **Training.** 20 epochs on one NVIDIA L4 took 97 minutes. The best
  validation score came at the last epoch. The GPU VM cost about $1.80 in
  total, including setup and a first run that was stopped (see Bugs
  below).

## What happens when the camera degrades

Labels arrive late or never in production, so the useful question is
whether the system notices a problem from the images alone. I simulated
two camera faults on the test images: a darker image (pixels x0.6) and an
out-of-focus image (Gaussian blur, sigma 3). Post-processing stayed as
tuned on clean validation images.

| Test images | Kaggle Dice | Defect Dice | Recall | Defect images missed |
|---|---|---|---|---|
| Clean | 0.928 | 0.522 | 0.789 | 141 of 667 |
| Darker | 0.924 | 0.486 | 0.742 | 172 of 667 |
| Blurred | 0.859 | 0.006 | 0.016 | 656 of 667 |

Blur is the dangerous case. The model does not crash or return garbage. It
quietly reports "no defect" on almost every sheet, and its Kaggle Dice
(0.859) matches predicting nothing (0.858). A dashboard showing only that
score would look fine.

The drift check ([ops/drift.py](ops/drift.py)) compares each image's
brightness, contrast and sharpness with the training images, using the
population stability index (PSI) over ten bins. Above 0.25 is an alert.

| Test images (all 1,257) | Brightness PSI | Contrast PSI | Sharpness PSI | Alert |
|---|---|---|---|---|
| Clean | 0.009 | 0.005 | 0.013 | no |
| Darker | 3.15 | 1.78 | 1.85 | yes |
| Blurred | 0.009 | 0.054 | 8.28 | yes |

The statistic that moved also says what broke: blur leaves brightness alone
and moves sharpness.

In the service, the check runs over the last 200 images. In a 200-image
window, the alert fired once about 40 images were blurred, and somewhere
between 60 and 100 when darkened. The service also tracks the share of
sheets called defective. That dropped to 1% under blur, and has its own
alert.

**Run end to end.** I sent 200 clean test images through the running
stack, then 200 blurred ones. Clean traffic raised no alert. Blurred
traffic sent both InputDrift and DefectRateShift to pending in Prometheus
within one scrape, and InputDrift fired after its 10 minute hold.

## Serving

[app/main.py](app/main.py) is a FastAPI service running the int8 model on
ONNX Runtime. The Docker image is 448 MB because it has no PyTorch. It
runs read-only as a non-root user, and the model registry is mounted, so
promoting a model never needs a new image.

```
POST /predict        per-class masks summarised as area and confidence, defect_present, a grade, model_version
GET  /health         status and the version being served
GET  /drift          PSI per statistic over the last 200 images, and the recent defect rate
GET  /metrics        Prometheus
POST /admin/reload   load the registry's CURRENT version again; needs ADMIN_TOKEN, off when unset
GET  /               the demo page when DEMO_DIR is set (app/demo.py), else the API docs
```

At startup the service checks the model file's sha256 against its
manifest, and exits if they differ. CI checks that a damaged model stops
the container. Uploads over 5 MB get a 413, and files that are not images
get a 400.

A real response from the served model:

```json
{
  "model_version": "91d63e3cda96",
  "defect_present": true,
  "classes": [
    {"class_id": 1, "defect_present": false, "area_fraction": 0.0,     "max_confidence": 0.0},
    {"class_id": 2, "defect_present": false, "area_fraction": 0.0,     "max_confidence": 0.0},
    {"class_id": 3, "defect_present": true,  "area_fraction": 0.16012, "max_confidence": 0.9989},
    {"class_id": 4, "defect_present": true,  "area_fraction": 0.00942, "max_confidence": 0.9997}
  ],
  "grade": {"score": 100.0, "letter": "D", "total_area_fraction": 0.16954, "num_defect_classes_present": 2}
}
```

That image (test image `002af848d.jpg`) is labelled with class 4 only. The
model found the class 4 defect, and it also marked 16% of the sheet as
class 3, which is a false positive.

**Load test.** [ops/loadtest.py](ops/loadtest.py) sent 200 requests of
real test images, 4 at a time, to the container in Docker Desktop with 2
CPUs. It handled **6.5 requests a second** with p50 604 ms and p95 724 ms,
and no errors.

**Demo image.** [Dockerfile.demo](Dockerfile.demo) bakes one registry
version and six held-out test images into the serving image, because Cloud
Run has no registry folder to mount. The images are picked by fixed rules
in [scripts/pick_demo_samples.py](scripts/pick_demo_samples.py): the first
test image of each class, one with several classes, and one clean sheet.
They are Kaggle data, so they are not committed, and the script rebuilds
them. Demo requests are kept out of the drift window and the prediction
metrics, so the blur switch never sets off the drift alert.

## Model registry and rollout

[ops/registry.py](ops/registry.py) is a folder of versions, so it can live
on a file share or in a bucket. A version's name is the first 12
characters of the model file's sha256. Each version has a manifest with
its test scores, its tuned threshold and minimum areas, and the data
fingerprint. `CURRENT` and `HISTORY` are written atomically.

- **Gate.** `promote` refuses a model whose test Kaggle Dice or recall
  falls more than 0.005 below the current model's. `--force` skips the
  score check but never the checksum.
- **Rollback.** `rollback` points `CURRENT` back at the previous version.
- **Live swap.** I promoted the fp32 model, reloaded the running service
  and rolled back, all without restarting it. Each step was confirmed in
  `/health` ([models/logs/registry_swap.log](models/logs/registry_swap.log)).

### Edge devices

[ops/edge_agent.py](ops/edge_agent.py) runs on the device from cron or a
systemd timer. Each pass:

1. Reads `CURRENT` from the registry, over HTTP or from a folder.
2. Downloads into staging and checks the sha256.
3. Smoke-tests the model on sample images kept on the device. It must
   load, return finite values of the right shape, and stay under this
   device's latency budget.
4. Swaps the active pointer atomically, keeping the previous version on
   disk.
5. Reloads the local service and confirms the version. If that fails, it
   switches back.

Every pass is logged to `events.jsonl` on the device.

Run against the real registry served over HTTP
([models/logs/edge_agent.log](models/logs/edge_agent.log)):

| Pass | Result |
|---|---|
| 100 ms latency budget | rejected: "p95 187 ms over the 100 ms budget on this device", nothing installed |
| 1,500 ms budget | installed, p95 178 ms |
| Same again | nothing to do |
| Registry server stopped | kept serving the installed model, logged `registry_unreachable`, exit 1 |

## Monitoring

`docker compose up` starts the API, Prometheus and Grafana. The Grafana
dashboard is provisioned from
[deploy/grafana/dashboards/steel.json](deploy/grafana/dashboards/steel.json):
version serving, drift alert, PSI per statistic, defect rate, request rate
and latency, and defect rate per model version.

The alert rules in
[deploy/prometheus/alerts.yml](deploy/prometheus/alerts.yml) are tested in
CI with `promtool test rules`.

| Alert | Fires when |
|---|---|
| InputDrift | any PSI above 0.25 for 10 minutes |
| DefectRateShift | share of sheets called defective outside 20% to 80% for 30 minutes (clean test images: 44%) |
| SlowPredictions | p95 latency above 1 s for 10 minutes |
| ModelNotServing | no version reported, or the API is down, for 2 minutes |

## Training pipeline

```
validate -> split -> train -> evaluate -> export (fp32, int8) -> evaluate fp32 / int8
         -> bench -> drift reference -> register (gated) -> track in MLflow
```

`python -m ops.pipeline` runs every stage as its own process and stops at
the first failure. `--skip train evaluate` runs the rest on a CPU machine
once the weights come back from a GPU box. Each run is logged to MLflow:
parameters, per-epoch curves, all evaluations, the data fingerprint and
the int8 model.

- **Data validation** ([ops/validate_data.py](ops/validate_data.py))
  checks the CSV columns, class ids, duplicate rows, that every mask
  decodes inside the image, and that every image opens at 256x1600. It
  found 0 problems, and records a sha256 fingerprint of the labels and
  image list.
- **Split** ([training/split.py](training/split.py)) is stratified on
  whether an image has a defect, seed 42: 10,054 / 1,257 / 1,257.
- **Training** ([training/train.py](training/train.py)) uses a ResNet18
  U-Net at full 256x1600 with BCE plus Dice loss, AdamW with a cosine
  schedule, flips, and bf16 on the GPU. It keeps the epoch with the best
  validation score after post-processing is tuned.

## Bugs found along the way

- **The first GPU run was going nowhere.** Its validation Kaggle Dice
  fell every epoch (0.806, 0.768, 0.744) and the loss stalled near 0.94
  ([models/logs/train_run1.log](models/logs/train_run1.log)). The soft
  Dice term was computed per image and class with an epsilon of 1e-7, so
  on every pair with no defect (86% of them) it sat near 1 whatever the
  model predicted. The run also chose the best epoch by Dice before
  post-processing, which is not what gets served. I stopped it after 3
  epochs. Now Dice is computed per class over the whole batch, and the
  epoch is chosen after tuning post-processing on validation. Validation
  then rose steadily to 0.927.
- **Inference blocked the event loop.** Under load, `/health` took 1.1 to
  2.8 s, enough to fail health checks and Prometheus scrapes. Running
  inference in a worker thread brought it to 12 ms median. Throughput
  also went from 3.05 to 6.49 requests a second, because image decoding
  now overlaps with inference.
- **The drift check raised false alarms.** The service first reported
  drift after 50 images. On clean test images, 68% of random 50-image
  windows crossed 0.25, against 4% at 100 images and 0 of 300 at 200. It
  now waits for a full 200-image window.
- **The edge agent crashed on a network error.** An unreachable registry
  raised a traceback, with no event logged. It now logs the failure,
  keeps the current model and exits non-zero. A version with a missing
  file is rejected like a bad checksum.

## Reproducing

```bash
python -m venv venv
venv/Scripts/pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/pip install -r requirements.txt   # plus mlflow, for the tracking stage
# the Kaggle data goes under severstal-steel-defect-detection/

python -m ops.pipeline                          # everything (train on a GPU)
python -m ops.pipeline --skip train evaluate    # after copying models/steel_defect_unet.pt from the GPU box

# camera faults and drift
python -m training.evaluate --backend onnx --model models/export/unet_int8.onnx --perturb blur \
    --reuse-val models/eval_int8.json --out models/eval_int8_blur.json
python -m ops.drift check --split-part test --perturb blur

# serve and monitor
ADMIN_TOKEN=... docker compose up -d --build    # API :8020, Prometheus :9090, Grafana :3000
python -m ops.loadtest --concurrency 4 --requests 200
python -m ops.registry status | promote <version> | rollback
```

The weights, ONNX files and registry are not committed; the pipeline
rebuilds them. Results, logs and the split are in [models/](models/).

## Tests and CI

`python -m pytest`: 49 tests, using small random-weight ONNX models, so
no GPU is needed. 48 of them also need no dataset. The remaining one
checks RLE against a real Kaggle label row, and skips when the data is
not present, as in CI. The tests cover:

- RLE and the grading formula,
- metrics and post-processing,
- the registry gate and rollback,
- drift,
- the API, including oversize uploads, admin auth, and a reload that
  keeps the old model when the new one is damaged,
- the edge agent's failure paths.

CI also builds the Docker image and checks that:

- it starts read-only as uid 10001,
- it serves the registered version,
- `/predict` and `/metrics` respond,
- a damaged model stops it starting.

A second job validates the Prometheus config and runs the alert rule tests.

## Limits

- **Data.** One dataset from one steel plant, with one held-out split.
  The camera faults are simulated, not recorded.
- **Defect Dice.** 0.52 means the masks overlap the labelled regions only
  moderately. Class 3 dominates the data (5,150 of 7,095 labels).
  Per-class Kaggle Dice is in
  [models/eval_int8.json](models/eval_int8.json).
- **Grading.** The grade weights all classes equally
  ([app/grading.py](app/grading.py)). A plant would weight them by repair
  cost.
- **Edge.** The edge agent was run on this laptop against a local HTTP
  registry, not on real edge hardware.
- **Scale.** The service is one process. Throughput above was measured
  with 2 CPUs.

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for intended use and known
failure modes.

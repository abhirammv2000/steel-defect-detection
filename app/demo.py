"""A small demo page for the served model: held-out test images, their labels,
the model's masks, and a switch that blurs the image to show the failure the
drift check exists for.

It is on only when DEMO_DIR points at a folder made by
`python -m scripts.pick_demo_samples`. Demo requests are not counted in the
drift window or the prediction metrics, so flipping the blur switch does not
set off the drift alert.
"""
import base64
import json
import os
from functools import lru_cache

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from app.image import NUM_CLASSES, preprocess
from app.postprocess import masks_from_probs
from app.rle import rle_decode
from ops.drift import perturb

# one colour per defect class, RGB
COLOURS = [(230, 57, 70), (255, 183, 3), (33, 158, 188), (106, 190, 48)]
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def _demo_dir() -> str | None:
    path = os.environ.get("DEMO_DIR")
    return path if path and os.path.isfile(os.path.join(path, "samples.json")) else None


@lru_cache(maxsize=4)
def _samples(path: str) -> dict:
    return {s["name"]: s for s in json.load(open(os.path.join(path, "samples.json")))}


def _sample(name: str) -> tuple[str, dict]:
    path = _demo_dir()
    if path is None:
        raise HTTPException(status_code=404, detail="Demo is off")
    sample = _samples(path).get(name)
    if sample is None:  # only names from samples.json, so no path tricks
        raise HTTPException(status_code=404, detail="No such sample")
    return os.path.join(path, "samples", name), sample


def _jpeg_url(image_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def overlay(image_rgb: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Tint each class's pixels with its colour and outline them."""
    out = image_rgb.astype(np.float32)
    for c in range(NUM_CLASSES):
        m = masks[c].astype(bool)
        if m.any():
            out[m] = 0.55 * out[m] + 0.45 * np.array(COLOURS[c], np.float32)
    out = out.astype(np.uint8)
    for c in range(NUM_CLASSES):
        if masks[c].any():
            contours, _ = cv2.findContours(masks[c].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, COLOURS[c], 2)
    return out


def make_router(get_state) -> APIRouter:
    router = APIRouter()

    def run(image_rgb: np.ndarray, blur: bool, labels: list | None) -> dict:
        if image_rgb.shape[:2] != (256, 1600):
            image_rgb = cv2.resize(image_rgb, (1600, 256))
        if blur:
            image_rgb = perturb(image_rgb, "blur")
        s = get_state()
        probs = s["predictor"].predict(preprocess(image_rgb)[None])[0]
        masks = masks_from_probs(probs, s["manifest"]["threshold"], s["manifest"]["min_area"])
        total = masks.shape[1] * masks.shape[2]
        label_masks = None
        if labels is not None:
            label_masks = np.zeros_like(masks)
            for class_id, rle in labels:
                label_masks[class_id - 1] |= rle_decode(rle).astype(masks.dtype)
        classes = [{
            "class_id": c + 1,
            "labelled": None if label_masks is None else bool(label_masks[c].any()),
            "predicted": bool(masks[c].any()),
            "area_fraction": round(float(masks[c].sum()) / total, 4),
            "max_confidence": round(float(probs[c].max()), 4),
        } for c in range(NUM_CLASSES)]
        images = {"input": _jpeg_url(image_rgb), "prediction": _jpeg_url(overlay(image_rgb, masks))}
        if label_masks is not None:
            images["label"] = _jpeg_url(overlay(image_rgb, label_masks))
        return {"model_version": s["version"], "blur": blur, "defect_present": any(c["predicted"] for c in classes),
                "classes": classes, "images": images}

    @router.get("/", include_in_schema=False)
    def home():
        if _demo_dir() is None:
            return RedirectResponse("/docs")
        return HTMLResponse(PAGE)

    @router.get("/demo/samples")
    def samples():
        path = _demo_dir()
        if path is None:
            raise HTTPException(status_code=404, detail="Demo is off")
        return [{"name": s["name"], "kind": s["kind"]} for s in _samples(path).values()]

    @router.get("/demo/samples/{name}", include_in_schema=False)
    def sample_image(name: str):
        return FileResponse(_sample(name)[0], media_type="image/jpeg")

    @router.get("/demo/predict/{name}")
    def predict_sample(name: str, blur: bool = False):
        path, sample = _sample(name)
        image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return {"name": name, "kind": sample["kind"]} | run(image, blur, sample["labels"])

    @router.post("/demo/upload")
    def predict_upload(file: UploadFile = File(...), blur: bool = Form(False)):
        if _demo_dir() is None:
            raise HTTPException(status_code=404, detail="Demo is off")
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image larger than 5 MB")
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Could not decode image")
        return {"name": file.filename, "kind": "upload"} | run(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), blur, None)

    return router


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Steel defect detection: live demo</title>
<style>
  :root { --ink:#1d2433; --muted:#5b6476; --line:#e3e6ec; --bg:#f7f8fa; --accent:#2563eb; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
         color:var(--ink); background:var(--bg); }
  main { max-width:1100px; margin:0 auto; padding:28px 20px 60px; }
  h1 { font-size:24px; margin:0 0 6px; }
  p { margin:6px 0; color:var(--muted); }
  a { color:var(--accent); }
  .links a { margin-right:14px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px; margin-top:18px; }
  .samples { display:grid; grid-template-columns:repeat(auto-fill,minmax(160px,1fr)); gap:10px; }
  .samples button { border:2px solid var(--line); border-radius:8px; background:#fff; padding:6px;
                    cursor:pointer; text-align:left; font:inherit; }
  .samples button.on { border-color:var(--accent); }
  .samples img { width:100%; height:38px; object-fit:cover; display:block; border-radius:4px; }
  .samples span { font-size:13px; color:var(--muted); }
  .row { display:flex; gap:18px; align-items:center; flex-wrap:wrap; margin-top:12px; }
  label.switch { display:flex; gap:8px; align-items:center; font-weight:600; cursor:pointer; }
  figure { margin:12px 0 0; }
  figcaption { font-size:13px; font-weight:600; margin-bottom:4px; }
  figure img { width:100%; display:block; border-radius:6px; border:1px solid var(--line); }
  .legend span { display:inline-flex; align-items:center; gap:6px; margin-right:14px; font-size:13px; }
  .legend i { width:12px; height:12px; border-radius:3px; display:inline-block; }
  table { border-collapse:collapse; width:100%; margin-top:12px; font-size:14px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }
  .verdict { font-weight:700; margin-top:10px; }
  .warn { background:#fff7e6; border:1px solid #f5d48a; border-radius:8px; padding:10px 12px;
          margin-top:12px; color:#6b4e00; display:none; }
  .busy { opacity:.5; }
</style>
</head>
<body>
<main>
  <h1>Steel defect detection</h1>
  <p>A U-Net finds and outlines four kinds of surface defect on steel sheet photos. This page runs the served
     int8 ONNX model (14.5 MB) on CPU. On the held-out test set it scores Kaggle Dice 0.928 and finds
     79% of defective sheets with 96% precision.</p>
  <p class="links"><a href="https://github.com/abhirammv2000/steel-defect-detection">Code and results</a>
     <a href="/docs">API</a> <a href="/health">Health</a></p>

  <div class="card">
    <strong>1. Pick a test image</strong>
    <p>Held-out test images the model never trained on, picked by fixed rules (the first test image of each
       class, one with several classes and one clean sheet), not for how well the model does on them. It misses
       the class 1 and class 2 samples, the two rarest classes in the training data (897 and 247 labels against
       5,150 for class 3).</p>
    <div class="samples" id="samples"></div>
    <div class="row">
      <label class="switch"><input type="checkbox" id="blur"> Simulate an out-of-focus camera</label>
      <span>Or try your own 1600x256 image: <input type="file" id="upload" accept="image/*"></span>
    </div>
  </div>

  <div class="card" id="result" style="display:none">
    <div class="legend">
      <span><i style="background:rgb(230,57,70)"></i>Class 1</span>
      <span><i style="background:rgb(255,183,3)"></i>Class 2</span>
      <span><i style="background:rgb(33,158,188)"></i>Class 3</span>
      <span><i style="background:rgb(106,190,48)"></i>Class 4</span>
    </div>
    <div class="verdict" id="verdict"></div>
    <div class="warn" id="warn">Blurred input. On the full test set, blur made the model miss 656 of 667
      defective sheets with no error at all, which is why the service watches image sharpness for drift.</div>
    <figure id="labelFig"><figcaption>Label (what a person marked)</figcaption><img id="labelImg" alt="label"></figure>
    <figure><figcaption>Model prediction</figcaption><img id="predImg" alt="prediction"></figure>
    <table><thead><tr><th>Class</th><th>Labelled</th><th>Predicted</th><th>Area</th><th>Max confidence</th></tr></thead>
      <tbody id="rows"></tbody></table>
    <p id="meta"></p>
  </div>
</main>
<script>
let current = null;
const $ = id => document.getElementById(id);
function show(d) {
  $('result').style.display = 'block';
  $('result').classList.remove('busy');
  $('labelFig').style.display = d.images.label ? 'block' : 'none';
  if (d.images.label) $('labelImg').src = d.images.label;
  $('predImg').src = d.images.prediction;
  $('verdict').textContent = d.defect_present ? 'Defect found' : 'No defect found';
  $('warn').style.display = d.blur ? 'block' : 'none';
  $('rows').innerHTML = d.classes.map(c => `<tr><td>${c.class_id}</td>
    <td>${c.labelled === null ? '' : (c.labelled ? 'yes' : 'no')}</td><td>${c.predicted ? 'yes' : 'no'}</td>
    <td>${(c.area_fraction * 100).toFixed(2)}%</td><td>${c.max_confidence.toFixed(3)}</td></tr>`).join('');
  $('meta').textContent = `model version ${d.model_version}, ${d.name}`;
}
async function runSample(name) {
  current = name;
  document.querySelectorAll('.samples button').forEach(b => b.classList.toggle('on', b.dataset.name === name));
  $('result').classList.add('busy');
  const r = await fetch(`/demo/predict/${name}?blur=${$('blur').checked}`);
  show(await r.json());
}
async function runUpload(file) {
  current = null;
  document.querySelectorAll('.samples button').forEach(b => b.classList.remove('on'));
  const form = new FormData(); form.append('file', file); form.append('blur', $('blur').checked);
  $('result').classList.add('busy');
  const r = await fetch('/demo/upload', {method: 'POST', body: form});
  if (!r.ok) { alert((await r.json()).detail); $('result').classList.remove('busy'); return; }
  show(await r.json());
}
$('blur').addEventListener('change', () => { if (current) runSample(current); });
$('upload').addEventListener('change', e => { if (e.target.files[0]) runUpload(e.target.files[0]); });
fetch('/demo/samples').then(r => r.json()).then(list => {
  $('samples').innerHTML = list.map(s => `<button data-name="${s.name}">
    <img src="/demo/samples/${s.name}" alt=""><span>${s.kind}</span></button>`).join('');
  document.querySelectorAll('.samples button').forEach(b => b.onclick = () => runSample(b.dataset.name));
  // open on class 3, the most common defect; every sample is one click away
  const first = list.find(s => s.kind === 'class 3') || list[0];
  if (first) runSample(first.name);
});
</script>
</body>
</html>
"""

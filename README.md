# C-SCAN HQGAN Prototype

## Hostable website

### Vercel

The repository includes `vercel.json` and `api/index.py`. The React app is built
from `frontend/` and served as static output, while `/api/*` routes are handled
by the FastAPI serverless entry point.

Deploy:

```powershell
npx vercel
```

Or import the repository in Vercel and accept the detected build settings.
Serverless deployment does not support local filesystem persistence or large
PyTorch model deployments reliably. The API will respond honestly until a
hosted, separately accessible trained checkpoint and compatible server
runtime are configured.

The React frontend is built into `frontend/dist` and FastAPI serves the API and
website from the same origin.

Local host:

```powershell
# Run from the project directory (the folder containing run_host.ps1).
powershell -ExecutionPolicy Bypass -File .\run_host.ps1 -Port 8000
```

If your terminal is in the parent workspace folder instead, enter the project
folder first:

```powershell
Set-Location .\COMPOSITE-DAMAGE-ANALYSIS-main
powershell -ExecutionPolicy Bypass -File .\run_host.ps1 -Port 8000
```

Open `http://127.0.0.1:8000`.

To opt into the exploratory fold-0 checkpoint for a local software demo, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_host.ps1 -Port 8000 -UseExploratoryDemoModel
```

This checkpoint is not a validated deployment model and did not reliably beat
the mean baseline. The UI and report identify it as exploratory; do not use its
output as an inspection result. The demo checkpoint is not enabled by default.

The inspection interface streams backend stage events while inference runs.
Completed inspections save the uploaded image, generated CSV, C-scan, and PDF
report under `outputs/inspections/`; the history page and ZIP download use
those saved artifacts. This filesystem-backed history is suitable for local
hosting or a persistent container volume. Vercel serverless storage is
ephemeral, so durable history and report downloads there require external
object storage; no persistence is claimed for a serverless deployment.

Docker:

```powershell
docker compose up --build
```

Open `http://127.0.0.1:8000`. The health endpoint is
`http://127.0.0.1:8000/api/health`.

For cloud deployment, the Docker image can be deployed to any container
platform. `render.yaml` provides a Render Blueprint configuration for Render.
It mounts a 1 GB persistent disk at `/app/outputs` for inspection history and
explicitly enables the exploratory fold-0 checkpoint. The Docker image includes
only that checkpoint and installs CPU-only PyTorch; it excludes the local
dataset and generated outputs.

To deploy on Render:

1. Push the project to a GitHub repository. The working project folder must be
   added to a Git repository first if it does not already have one.
2. In Render, create a new Blueprint and connect that repository.
3. Review the `composite-damage-prediction` web service and its persistent disk,
   then deploy.

This deployment is a software demo, not an inspection system: fold 0 is an
exploratory checkpoint and its predictions are not validated for real use. The
checkpoint expects unknown material/thickness/layup/ply metadata, so those
entered values are recorded but are not used by the model. The disk preserves
files across restarts. The Blueprint is configuration only; the repository
still needs to be connected and deployed in Render.

This project follows the requested workflow:

```text
surface image + material + thickness + damage area/location
        -> conditioned inspection CSV
        -> predicted C-scan image
```

Raw CSV, PLY, image, and inspection assets remain under `data/` and
`DRAIT PLY DATA/`. The checkpoint `models/hqgan_generator.pt` is preserved.

## Current implementation status

The original HQGAN Generator class, preprocessing configuration, and training
script are not present in this repository. Those statements apply to the
separate legacy HQGAN route, not to the ResNet18/Transformer/CNN experiment
described below. The legacy `raw_reference` route finds the matching paired
`mV` and `dB` CSVs, preserves their millimetre coordinates, and renders
measurement heatmaps; it must not be described as a trained HQGAN prediction.

The `hqgan` model option fails explicitly until the original HQGAN source and
configuration are supplied.

## ResNet18 / Transformer / CNN training experiment

A distinct, offline training and inference path now follows the requested
ResNet18 feature tokenizer → Transformer Encoder → CNN Generator architecture.
The five-fold result is exploratory and did not reliably outperform the
training-mean CSV baseline. Verified material, specimen-thickness, layup, and
ply metadata were unavailable, so those UI values are recorded but are not
used by this checkpoint. See [TRAINING_REPORT.md](./TRAINING_REPORT.md) for the
dataset audit, exact metrics, per-plate results, limitations, and generated
artifacts.

Train/evaluate from the project directory (requires the PyTorch/torchvision
environment used for the run):

```powershell
python -m backend.model.train `
  --epochs 30 `
  --folds 5 `
  --output-dir models\checkpoints\composite_cv5_final
```

Run standalone inference with a fold checkpoint:

```powershell
python -m backend.model.inference `
  --checkpoint models\checkpoints\composite_cv5_final\fold_0\best.pt `
  --surface-image "path\to\surface.png" `
  --output-csv outputs\generated_csv\prediction.csv `
  --output-cscan outputs\generated_cscan\prediction.png
```

Inference saves a synthetic CSV using the checkpoint's physical coordinate
grid, then derives the C-scan from that CSV. The output is a model estimate,
not a real inspection. The cross-validation fold checkpoints are not a
validated production deployment model.

## Run

```powershell
cd "G:\COMPOSITE-DAMAGE-ANALYSIS-main\COMPOSITE-DAMAGE-ANALYSIS-main"
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py generate `
  --surface-image "path\to\plate.jpg" `
  --material CFRP `
  --thickness-mm 3.0 `
  --damage-width-mm 20 `
  --damage-height-mm 15 `
  --damage-location center `
  --output-dir outputs\demo
```

Outputs:

- `outputs/demo/measurement_mV.csv`
- `outputs/demo/measurement_dB.csv`
- `outputs/demo/predicted_mV.png`
- `outputs/demo/predicted_dB.png`
- `outputs/demo/inspection_report.json`

The default `raw_reference` mode is a faithful rendering of an existing raw
measurement pair. It is not a prediction for an unseen plate. Use
`--model baseline` only when you specifically need the old synthetic workflow.

## Run the browser interface

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py serve
```

Open `http://127.0.0.1:8000` in a browser. Upload the surface image and enter
the material, thickness, damage dimensions, and damage location. Each run is
saved under `outputs/web/`.

## Dataset index

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\build_dataset_index.py
```

## Preprocessing normalization contract

Before any larger model experiment, the retained dataset must follow a strict
normalization contract. The contract is enforced by
`configs/preprocessing_contract.json` and validated with:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\validate_preprocessing_contract.py `
  --manifest outputs\stage_run\preprocessing_manifest.json
```

Rules:

- paired `dB` and `mV` CSVs must exist for every accepted plate
- each pair must share the same native grid shape; no resizing is allowed
- all values must be finite numeric values; empty or NaN cells are rejected
- plate IDs are normalized by stripping `kHz` tokens, `mm` suffixes, and punctuation
- material/thickness/damage labels remain optional and are only accepted when directly evidenced by source naming; unknown values stay unknown instead of being invented
- accepted training shapes are restricted to the native retained set: `100x100`, `100x55`, `105x55`, and `200x129`
- all model inputs are treated as paired native-grid reconstruction samples, not as verified hidden-damage labels

This keeps preprocessing honest and prevents the project from silently upscaling, relabeling, or fabricating metadata before a supervised training contract exists.

## HQGAN compatibility scaffold (phase 4)

The repository retains the HQGAN checkpoint path but does not include the original
HQGAN generator class, preprocessing config, or trained weights. The safe path is
therefore a compatibility scaffold that preserves the expected conditioning and
training interfaces without claiming a trained model.

The implementation lives in `app/hqgan_pipeline.py` and the reproducible default
settings are in `configs/hqgan_training_config.json`. It includes:

- conditioning preparation for surface image, material, thickness, damage area,
  and damage location
- a minimal conditional GAN-style generator and discriminator interface
- output-to-CSV adaptation for generated inspection grids
- checkpoint save/load metadata for future real HQGAN weights
- plate-split validation for training and validation partitions
- smoke-test-only execution that verifies architecture, shapes, and finite values
  without launching a full training run

This is intentionally not a claimed HQGAN prediction system, and it stays
separate from the fail-fast `app/hqgan_adapter.py` boundary that refuses to run
without the original architecture.

## Plate-specific generation refinement

The compatibility generation path now supports a direct plate-level request using
the retained native-grid checkpoint. The generated inspection CSV follows an
explicit coordinate-based schema so it is easier to validate downstream:

```text
x_mm,y_mm,dB,mV
0,0,-52.3,9.1
1,0,-51.8,9.2
...
```

This preserves the spatial grid while recording the two model-generated
inspection channels with explicit coordinate values. The reconstruction stage
accepts either the legacy `signal` schema or the newer `x_mm,y_mm,dB,mV` schema,
and it can render the selected channel into a portable PNG with a JSON
sidecar. A direct CLI wrapper is available at `tools/generate_hqgan_prediction.py`:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\generate_hqgan_prediction.py `
  --surface-image "path\to\plate.png" `
  --material CFRP `
  --thickness-mm 3.0 `
  --damage-width-mm 20 `
  --damage-height-mm 15 `
  --damage-location center `
  --output-dir outputs\generated_csv
```

The script writes a unique CSV alongside a metadata JSON file, while preserving
what remains true: this is a compatibility-only HQGAN scaffold, not a recovered
original architecture or a verified damage-detection model.

To reconstruct a C-scan from the generated CSV directly:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\reconstruct_cscan.py `
  --csv outputs\generated_csv\plate_prediction_<id>.csv `
  --output outputs\generated_csv\plate_prediction_<id>_mV.png `
  --channel mV
```

This writes both the PNG and a matching JSON metadata sidecar with the grid
bounds, selected channel, and value range. The reconstruction remains an
exploratory compatibility visualization rather than a verified physical
inspection rendering.

For a presentation-ready plate view, export the generated inspection CSV to a
3D response-surface payload using the `mode_b` nominal plate view:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py plate-visualization `
  --source outputs\generated_csv\plate_prediction_<id>.csv `
  --output-dir outputs\generated_csv
```

This writes `plate_visualization.json` with the coordinate grid, selected channel,
and a nominal plate response-surface mapping. The structure keeps the layer
explicitly presentation-only: it is not a verified volumetric or internal
geometry reconstruction. The viewer supports a simple `mode_a` / `mode_b` /
`mode_c` fallback strategy and defaults to `mode_b` for the generated response
surface when the underlying geometry is not physically validated.

## HQGAN integration

Do not run `--model hqgan` yet. The preserved `.pt` file cannot be loaded
reliably without the original architecture.

## Variable-grid transformer

The transformer trainer now accepts native paired grid shapes in one dataset
(including 100×100, 105×55, and 200×129). It trains one sample at a time and
uses an adaptive spatial token grid, so targets are not silently resized to
55×100. It remains a paired-grid reconstruction experiment, not a validated
surface-image-to-hidden-damage predictor: verified image, material, thickness,
and damage labels are still required for that claim.

The default transformer is now deeper and wider: six encoder layers, 96
embedding dimensions, eight attention heads, GELU activation, dropout, and
post-encoder layer normalization. These settings are configurable and saved
inside each checkpoint, so inference reconstructs the exact trained
architecture.

Train it with:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\train_inspection_transformer.py `
  --input-dir "data\02-02-2026 COMP DATA\140khz_images_excel data\EXCEL DATA 140kHz" `
  --output models\inspection_transformer.pt `
  --epochs 30 `
  --layers 6 `
  --d-model 96 `
  --heads 8
```

The trainer uses CUDA automatically when `torch.cuda.is_available()` is true
and saves:

- `models/inspection_transformer.pt`
- `models/inspection_transformer.json`

Generate a chosen native output shape from the trained checkpoint:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\generate_with_transformer.py `
  --checkpoint models\inspection_transformer.pt `
  --surface-image "path\to\plate.jpg" `
  --material CFRP `
  --thickness-mm 3.0 `
  --damage-width-mm 20 `
  --damage-height-mm 15 `
  --damage-location center `
  --grid-height 100 `
  --grid-width 100 `
  --output-dir outputs\transformer_demo
```

The outputs are `generated_dB.csv`, `generated_mV.csv`, `predicted_dB.png`,
and `predicted_mV.png`. The generated conditioning fields are experimental
until verified labels are added.

## YOLO dent detector

The YOLO pipeline is configured as a one-class surface-photo detector (`dent`).
The current retained files are ultrasonic scan images and are not used as
surface-photo training examples. Human-annotated surface photos are required;
the project will not infer training boxes from filenames or ultrasound data.

Create the dataset structure:

```text
yolo_dataset/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Initialize it with:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\setup_yolo_dataset.py --dataset yolo_dataset
```

Put each labeled photo and its same-basename `.txt` file in matching image and
label split folders. Each dent box is one line in YOLO format:
`0 center_x center_y width height`, with normalized coordinates in `[0, 1]`;
class `0` is `dent`. Use an empty `.txt` file for a verified dent-free photo.
Make sure photos from the same physical plate do not appear in both train and
validation splits.

Validate labels and geometry before training:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\validate_yolo_dataset.py yolo_dataset
```

Train and run inference after adding labeled photos and installing Ultralytics:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\train_yolo.py --dataset yolo_dataset --model yolo11n.pt --epochs 100

& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  tools\infer_yolo.py --weights outputs\yolo\dent_detector\weights\best.pt `
  --source path\to\surface-photo.png --output outputs\dent_check --conf 0.25
```

The best trained checkpoint is saved at
`outputs/yolo/dent_detector/weights/best.pt`. Training cannot begin until those
labeled surface photos are supplied. The preserved `models/hqgan_generator.pt`
is unrelated and is never used as a YOLO checkpoint.

Inference is also available through the main CLI:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py detect-dents --weights path\to\best.pt `
  --source path\to\surface-photos --output-dir outputs\dent_check `
  --conf 0.25 --imgsz 640
```

The source may be one supported image or a directory of images (searched
recursively). Inference writes annotated images under `outputs/dent_check/images`
and per-image pixel-coordinate boxes, class names, and confidence scores to
`outputs/dent_check/detections.json`. A checkpoint must expose the class name
`dent`; unrelated generic YOLO weights are rejected. The output is a detector
result, not a validated engineering inspection decision.

### Without trained YOLO weights

For a quick visual review only, the app has two untrained image-anomaly
heuristics. The default local-contrast method prioritizes local detail; the
alternative `multiscale_dog` method looks for contrast structures persisting
across multiple image scales. Neither method confirms a dent:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py screen-dents --source path\to\surface-photo.png `
  --output-dir outputs\visual_screen --window-size 96 `
  --max-candidates 8 --minimum-score 8
```

Try the multiscale alternative with its lower, method-specific default cutoff:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py screen-dents --source path\to\surface-photo.png `
  --output-dir outputs\visual_screen_dog --window-size 96 `
  --max-candidates 8 --screen-method multiscale_dog
```

It saves marked images under `outputs/visual_screen/images/` and candidate
coordinates in `outputs/visual_screen/visual_candidates.json`, plus per-image
score maps under `outputs/visual_screen/scores/`. These are heuristic image-anomaly candidates,
not dent predictions. Texture, illumination, scratches, labels, and reflections
can produce false positives; use this only to prioritize human review while
labeled data and trained YOLO weights are unavailable. The DoG option is an
exploratory alternative, not a measured accuracy improvement.

Methods that need several controlled lighting directions (such as photometric
stereo) cannot be reconstructed from a single existing photograph. For stronger
surface geometry, collect photos under calibrated different light directions or
use a 3D profilometer/structured-light scan and register it to the plate. The
current photo and ultrasonic CSVs do not provide that calibration.

#### Research behind the next steps

- A 2024 *Applied Optics* study combines photometric-stereo normal,
  reflectance, and depth features for unsupervised surface-anomaly detection.
  This supports collecting multiple controlled-light views as a more useful
  surface-shape input; it does not validate this project's single-photo
  heuristic: [Optica article abstract](https://opg.optica.org/ao/abstract.cfm?uri=ao-63-24-6345).
- Wang et al. review ultrasonic testing methods for CFRP defects and explain
  how ultrasonic wave changes can support defect location and assessment. For
  this project, calibrated scans with known damage labels and acquisition
  details are a stronger path than treating the current paired dB/mV outlier
  score as ground truth:
  [DOI: 10.1155/2022/5462237](https://doi.org/10.1155/2022/5462237).

These papers motivate data collection and validation choices; their published
results are not performance claims for this prototype.

### Textured PLY surface-shape screening

For a textured triangular PLY mesh, the project fits a robust quadratic
reference surface to the vertices, measures each vertex's signed height
residual from that broad surface, and projects triangle residuals back into
the PLY's `TextureFile` using its per-face UV coordinates:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py analyze-ply `
  --source "data\02-02-2026 COMP DATA\V-1-214NC21\V-1-214NC21.ply" `
  --output-dir outputs\nc21_ply_surface --max-candidates 8
```

Candidate selection now happens on a spatial grid in the mesh's physical X/Y
coordinates, rather than on texture-atlas windows that can mix disconnected
mesh islands. `ply_surface_candidates.png` projects the selected regions onto
the matching texture through the mesh UVs; `ply_surface_physical_candidates.png`
shows their locations in the mesh coordinate plane. The command also saves
`ply_surface_residual.png`, `ply_surface_score.png`, and
`ply_surface_report.json`. If vertex normals establish an orientation, inward
residual regions are ranked as depression candidates; without usable normals,
both residual signs are screened. These remain review candidates, not confirmed
dents or measured accuracy improvements. The UV projection does not register
the PLY coordinates to ultrasonic CSV axes. The PLY must include triangular
faces, normalized per-face texture UVs, and a resolvable `TextureFile`; use
`--texture path\to\image.png` if the image is elsewhere. Coordinate units must
be independently verified because the PLY does not declare them.

### Same-plate ultrasonic reference overlay

If the photo has a matching retained dB/mV CSV pair, this command uses both
channels to rank unusual scan regions and draws those regions on the plate
photo. It also saves the separate C-scan views and four possible photo/scan
orientation overlays for manual comparison:

```powershell
& "C:\Users\rites\AppData\Local\Programs\Python\Python313\python.exe" `
  main.py scan-reference `
  --source "data\02-02-2026 COMP DATA\V-1-214NC21\V-1-214NC21.png" `
  --data-root data --output-dir outputs\nc21_scan_reference
```

Outputs include `reference_dB_cscan.png`, `reference_mV_cscan.png`,
`surface_scan_overlay_direct.png`, the three flipped orientation variants,
and `scan_reference_report.json`. Candidate scores rank joint dB/mV outliers;
they are not probabilities or confirmed dents. The photo-to-scan scale,
rotation, and axis registration have not been calibrated, so inspect the C-scan
and compare the four overlays before treating a location as physically aligned.

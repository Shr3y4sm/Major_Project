# NeuroVista: Brain Tumour MRI Review

NeuroVista is a research project for reviewing brain MRI studies with an
automated tumour segmentation. Upload four MRI sequences, run inference, and
inspect the result in volumetric, 3D, and multiplanar views.

**Research use only.** This software is not a medical device and must not be
used to diagnose or guide treatment. All results require review by a qualified
clinician.

## Screenshots

The screenshots below show the bundled BraTS example.

**Multiplanar (MPR) review**

![Axial, sagittal, and coronal MRI slices with segmentation overlays](docs/screenshots/mpr-viewer.png)

**Surgical review**

![Tumour measurements and illustrative 3D corridor view](docs/screenshots/surgical-review.png)

## What the project does

1. **Accepts a study:** four NIfTI volumes (`T1`, `T1ce`, `T2`, `FLAIR`) or a
   DICOM ZIP containing those four MRI series.
2. **Prepares the images:** validates the inputs and, by default, applies the
   BraTS-ifier workflow for alignment, resampling, bias correction, and
   provenance reporting.
3. **Runs segmentation:** uses a valid local project ONNX model when available,
   or the public pretrained MONAI BraTS model as a fallback.
4. **Presents results:** per-region tumour volumes and axial diameters,
   interactive 3D surfaces, and axial/sagittal/coronal slice views.
5. **Provides review exports:** segmentation, 3D meshes, quality/provenance
   files, and a pre-operative review with approximate geometric measurements.

The three reported tumour regions are necrotic core, peritumoral edema, and
enhancing tumour. The surgical corridor is an illustrative straight line to
the tumour centroid, **not a surgical plan or validated trajectory**.
Estimated brain-surface and midline distances are approximate; vessel and
other anatomy clearances require registered atlas data, which is not included.

## Run locally

Use Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the app from the repository root:

```bash
python app.py
```

The app listens at <http://127.0.0.1:7860> by default. In another terminal,
check that it responds and run the test suite:

```bash
curl -f http://127.0.0.1:7860/
python -m pytest -q
```

Set `APP_HOST` and `APP_PORT` to change the local bind address and port; `PORT`
takes precedence when deployed on Render. See [.env.example](.env.example) for
available settings.

### Model options

- A valid project ONNX model at `artifacts/best_unet.onnx` is selected
  automatically. Its external data file, if used, must remain beside it.
- The public MONAI BraTS 2018 model is used when the ONNX model is missing or
  marked as a placeholder. Set `MONAI_BRATS_MODEL_PATH` to its `model.pt` file.
- If the public model is not installed, download it once from the repository
  root:

  ```bash
  python -m monai.bundle download \
    --name brats_mri_segmentation \
    --version 0.4.8 \
    --bundle_dir artifacts/monai \
    --progress false
  ```

- To use the project ONNX model even when the public model is installed, set
  `USE_PRETRAINED_BRATS=0`.
- Export a trained checkpoint with
  `python -m src.export_onnx --checkpoint <checkpoint.pt> --output artifacts/best_unet.onnx`.
  A generated placeholder is not trained and must not be treated as a useful
  prediction.

The Phase 1 notebook documents model experiments. This repository does not
provide a turnkey training command.

## Deploy with Docker or Render

Docker builds include the pinned public MONAI model:

```bash
docker build -t neurovista .
docker run --rm -p 7860:7860 neurovista
```

Then open <http://127.0.0.1:7860>. For Render, connect the repository and
create a service from [render.yaml](render.yaml) using **New → Blueprint**.
Review the hosting provider's privacy and retention settings before uploading
any data.

## Project layout

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Analysis pipeline, model selection, measurements, and app entry point |
| [webapp.py](webapp.py) | FastAPI routes and browser interface |
| [src/](src/) | MRI ingestion, preprocessing, inference, exports, and planning utilities |
| [tests/](tests/) | Pipeline, geometry, and web API tests |
| [docs/](docs/) | Project documentation and screenshots |
| [braintumour-phase-1.ipynb](braintumour-phase-1.ipynb) | Early model and preprocessing experiments |

## Run tests

```bash
python -m pytest -q
```

## Privacy and limitations

Uploaded scans may contain sensitive health information. Prefer synthetic or
de-identified data for demos; do not upload patient data to a public deployment
unless its security and privacy controls are suitable and approved. The
application's research visualizations and measurements do not replace
clinical interpretation.

See [LICENSE](LICENSE) for the license and research-use disclaimer.

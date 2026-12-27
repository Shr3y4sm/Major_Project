from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from PIL import Image as PILImage
from fastapi.testclient import TestClient

import app as app_mod
import webapp
from webapp import _mpr_controls, create_app


class _Backend:
    def __init__(self, output_dir: Path, fail: bool = False) -> None:
        self.output_dir = output_dir
        self.fail = fail
        self.anonymized_path: Path | None = None
        self.mpr_arrays: dict[
            str, tuple[
                np.ndarray, np.ndarray, np.ndarray | None, float | None,
                dict[str, app_mod.AxialDiameter | None] | None,
                app_mod.SurgicalMeasurements | None,
                app_mod.SurgicalScene | None,
            ]
        ] = {}
        self.last_overlay: tuple[
            np.ndarray, np.ndarray, float, list[int],
            np.ndarray | None, float | None,
        ] | None = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.progress_stages: list[str] = []

    def anonymize_dicom_zip(self, path: str) -> str:
        self.anonymized_path = self.output_dir / "anonymized.zip"
        self.anonymized_path.write_bytes(b"anonymized")
        return str(self.anonymized_path)

    def _run_pipeline(self, source, *args, **kwargs):
        if isinstance(source, dict):
            assert all(Path(path).is_file() for path in source.values())
        else:
            assert Path(source).is_file()
        progress_callback = kwargs.get("progress_callback")
        if progress_callback is not None:
            self.progress_stages.append("preprocessing")
            progress_callback("preprocessing")
        self.started.set()
        if self.block and not self.release.wait(timeout=5):
            raise RuntimeError("test pipeline was not released")
        if self.fail:
            raise RuntimeError("synthetic pipeline failure")
        if progress_callback is not None:
            for stage in (
                "running the model", "postprocessing",
                "computing volumetry", "rendering",
            ):
                self.progress_stages.append(stage)
                progress_callback(stage)
        token = kwargs.get("mpr_token")
        if token is not None:
            self.mpr_arrays[token] = (
                np.arange(24, dtype=np.float32).reshape(2, 3, 4),
                np.zeros((2, 3, 4), dtype=np.uint8),
                None,
                None,
                None,
                app_mod.SurgicalMeasurements(
                    max_axial_diameter_mm=5.0,
                    brain_mask_volume_l=1.25,
                    brain_surface_distance_reliable=True,
                    minimum_brain_surface_distance_mm=2.0,
                    minimum_midline_distance_mm=3.0,
                    closest_tumour_voxel=(1, 1, 1),
                ),
                app_mod.SurgicalScene(
                    t1_volume=np.arange(64, dtype=np.float16).reshape(4, 4, 4),
                    brain_mask=np.ones((4, 4, 4), dtype=bool),
                    affine=np.eye(4),
                    axial_diameters={},
                ),
            )
        segmentation = self.output_dir / "segmentation.nii.gz"
        image = nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4))
        nib.save(image, segmentation)
        return (
            go.Figure(),
            go.Figure(),
            "metrics",
            "",
            None,
            [str(segmentation)],
            go.Figure(),
            "planning",
        )

    def get_mpr_arrays(self, token: str):
        return self.mpr_arrays.get(token)

    def _overlay_segmentation(
        self,
        scan_slice: np.ndarray,
        pred_slice: np.ndarray,
        opacity: float,
        show_classes: list[int],
        confidence_slice: np.ndarray | None = None,
        confidence_cutoff: float | None = None,
    ) -> np.ndarray:
        self.last_overlay = (
            scan_slice.copy(), pred_slice.copy(), opacity, show_classes.copy(),
            confidence_slice, confidence_cutoff,
        )
        return np.zeros((*scan_slice.shape, 3), dtype=np.uint8)


def _client(monkeypatch, tmp_path: Path, fail: bool = False):
    upload_dirs: list[Path] = []

    def make_upload_dir(prefix: str) -> str:
        path = tmp_path / f"{prefix}{len(upload_dirs)}"
        path.mkdir()
        upload_dirs.append(path)
        return str(path)

    monkeypatch.setattr(webapp.tempfile, "mkdtemp", make_upload_dir)
    backend = _Backend(tmp_path / "outputs", fail=fail)
    backend.output_dir.mkdir(exist_ok=True)
    return TestClient(create_app(backend)), upload_dirs, backend


def _analyse(client: TestClient):
    files = {
        modality: (f"{modality}.nii", b"synthetic upload")
        for modality in ("t1", "t1ce", "t2", "flair")
    }
    return client.post("/api/analyse", data={"mode": "nifti"}, files=files)


def test_page_includes_analysis_progress_bar_and_result_skeleton(monkeypatch, tmp_path):
    client, _, _ = _client(monkeypatch, tmp_path)

    page = client.get("/").text

    assert 'id="analysis-loading"' in page
    assert page.count('class="skeleton-pane"') == 3
    assert 'class="skeleton-table"' in page
    assert "@keyframes analysis-progress" in page
    assert "q('#analysis-loading').classList.remove('hidden')" in page
    assert "q('#analysis-loading').classList.add('hidden')" in page
    assert "function clearResults()" in page
    assert "Learning simulation" not in page
    assert (
        "Vessel, white-matter tract and functional-cortex clearance requires "
        "registered atlas layers, not included in this build."
    ) in page
    assert (
        ".surgical .clearance-note summary{color:#f5f5f7}" in page
    )


def test_page_renders_registration_details_as_a_collapsed_disclosure(
    monkeypatch, tmp_path,
):
    client, _, _ = _client(monkeypatch, tmp_path)

    page = client.get("/").text

    assert 'class="registration-detail"' in page
    assert "if(x==='</details>')" in page
    assert "l[i]!=='</details>'" in page


def _wait_for_job(client: TestClient, token: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get("/api/status", params={"token": token})
        assert response.status_code == 200
        status = response.json()
        if status["done"]:
            return status
        time.sleep(0.01)
    raise AssertionError("analysis job did not finish before timeout")


def test_uploads_are_cleaned_and_exports_remain_available(monkeypatch, tmp_path):
    client, upload_dirs, _ = _client(monkeypatch, tmp_path)

    started = _analyse(client)

    assert started.status_code == 202
    assert len(upload_dirs) == 1

    token = started.json()["token"]
    status = _wait_for_job(client, token)
    assert status["stage"] == "complete"
    assert status["error"] is None
    assert status["elapsed"] >= 0
    assert not upload_dirs[0].exists()
    response = client.get("/api/result", params={"token": token})
    assert response.status_code == 200
    result = response.json()
    assert "Tumour volume" in result["planning"]
    assert "Max axial diameter" in result["planning"]
    assert "Minimum distance to brain surface (approx.)" in result["planning"]
    assert "Estimated brain-mask volume" in result["planning"]
    assert "1.25 L" in result["planning"]
    assert "2.0 mm" in result["planning"]
    assert "Minimum distance to midline (approx.)" in result["planning"]
    assert "3.0 mm" in result["planning"]
    result_trace_names = {
        trace["name"] for trace in result["surgical"]["data"]
    }
    assert "Closest tumour point to brain boundary" in result_trace_names
    assert "Illustrative straight corridor" in result_trace_names
    assert "Necrotic core" in result_trace_names
    assert result["surgical"]["layout"]["scene"]["aspectmode"] == "data"
    assert result["mpr"] == {
        "axial": {"length": 4, "initial": 2},
        "sagittal": {"length": 2, "initial": 1},
        "coronal": {"length": 3, "initial": 1},
    }
    assert "preoperative_mapping_review.json" in {
        item["name"] for item in result["downloads"]
    }
    download = client.get(
        f"/api/download/{result['token']}/preoperative_mapping_review.json"
    )
    assert download.status_code == 200


def test_mpr_markup_uses_image_panes_without_changing_other_plots(monkeypatch, tmp_path):
    client, _, _ = _client(monkeypatch, tmp_path)

    page = client.get("/").text

    for axis in ("axial", "sagittal", "coronal"):
        assert f'id="mpr-{axis}"' in page
        assert f'id="slider-{axis}"' in page
        assert f'id="label-{axis}"' in page
    assert 'id="mpr-plot"' not in page
    assert "timer=setTimeout(update,80)" in page
    assert 'id="surface-plot"' in page
    assert 'id="planning-plot"' in page
    assert "/api/status?token=" in page
    assert "setTimeout(resolve,500)" in page
    assert "button.disabled=true" in page
    assert "status.done" in page
    assert "q('#results').classList.add('hidden')" in page


def test_page_uses_locally_served_plotly_bundle(monkeypatch, tmp_path):
    client, _, _ = _client(monkeypatch, tmp_path)

    page = client.get("/")
    script = client.get("/static/vendor/plotly.min.js")

    assert page.status_code == 200
    assert "/static/vendor/plotly.min.js" in page.text
    assert "cdn.plot.ly" not in page.text
    assert script.status_code == 200
    assert script.headers["content-type"].startswith("text/javascript")
    assert b"plotly.js v" in script.content[:100]


def test_uploads_are_cleaned_when_analysis_fails(monkeypatch, tmp_path):
    client, upload_dirs, _ = _client(monkeypatch, tmp_path, fail=True)

    started = _analyse(client)

    assert started.status_code == 202
    status = _wait_for_job(client, started.json()["token"])
    assert status["stage"] == "error"
    assert status["error"] == "synthetic pipeline failure"
    assert len(upload_dirs) == 1
    assert not upload_dirs[0].exists()


def test_anonymized_dicom_zip_is_cleaned(monkeypatch, tmp_path):
    client, upload_dirs, backend = _client(monkeypatch, tmp_path)

    started = client.post(
        "/api/analyse",
        data={"mode": "dicom", "anonymize": "true"},
        files={"dicom_zip": ("study.zip", b"synthetic upload")},
    )

    assert started.status_code == 202
    status = _wait_for_job(client, started.json()["token"])
    assert status["done"]
    assert status["error"] is None
    assert backend.anonymized_path is not None
    assert not backend.anonymized_path.exists()
    assert not upload_dirs[0].exists()


def test_mpr_slice_returns_clamped_png_for_result_token(monkeypatch, tmp_path):
    client, _, backend = _client(monkeypatch, tmp_path)

    started = _analyse(client)
    assert started.status_code == 202
    token = started.json()["token"]
    assert _wait_for_job(client, token)["done"]

    scan_volume = backend.mpr_arrays[token][0]
    cases = [
        ("axial", scan_volume[:, :, 3], (3, 2)),
        ("sagittal", scan_volume[1, :, :], (3, 4)),
        ("coronal", scan_volume[:, 2, :], (2, 4)),
    ]
    for axis, expected_slice, expected_size in cases:
        response = client.get(
            "/api/mpr_slice",
            params={"token": token, "axis": axis, "i": 99},
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.headers["cache-control"] == "private, max-age=300"
        with PILImage.open(io.BytesIO(response.content)) as image:
            assert image.size == expected_size
        (
            scan_slice, pred_slice, opacity, show_classes,
            confidence_slice, confidence_cutoff,
        ) = backend.last_overlay
        assert np.array_equal(scan_slice, expected_slice)
        assert np.count_nonzero(pred_slice) == 0
        assert opacity == 0.8
        assert show_classes == [1, 2, 3]
        assert confidence_slice is None
        assert confidence_cutoff is None

    confidence = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 24
    backend.mpr_arrays[token] = (
        scan_volume,
        np.ones_like(scan_volume, dtype=np.uint8),
        confidence,
        0.25,
        None,
        None,
        None,
    )
    response = client.get(
        "/api/mpr_slice",
        params={"token": token, "axis": "axial", "i": 3},
    )
    assert response.status_code == 200
    assert np.array_equal(backend.last_overlay[4], confidence[:, :, 3])
    assert backend.last_overlay[5] == 0.25

    scan_volume = np.zeros((120, 120, 4), dtype=np.float16)
    segmentation = np.ones((120, 120, 4), dtype=np.uint8)
    measurement = app_mod.AxialDiameter(
        slice_index=3,
        max_diameter_mm=80.0,
        perpendicular_diameter_mm=60.0,
        major_line=((20.0, 50.0), (100.0, 50.0)),
        perpendicular_line=((60.0, 20.0), (60.0, 80.0)),
    )
    backend.mpr_arrays[token] = (
        scan_volume,
        segmentation,
        None,
        None,
        {"Necrotic Core": measurement},
        None,
        None,
    )
    text_calls = []
    real_draw = webapp.PILImageDraw.Draw

    class _RecordingDraw:
        def __init__(self, image):
            self.draw = real_draw(image)

        def line(self, *args, **kwargs):
            self.draw.line(*args, **kwargs)

        def text(self, xy, text, *args, **kwargs):
            text_calls.append((xy, text))
            self.draw.text(xy, text, *args, **kwargs)

    monkeypatch.setattr(webapp.PILImageDraw, "Draw", _RecordingDraw)
    response = client.get(
        "/api/mpr_slice",
        params={"token": token, "axis": "axial", "i": 3},
    )
    with PILImage.open(io.BytesIO(response.content)) as image:
        pixels = np.asarray(image)
    assert response.status_code == 200
    assert np.any(np.all(pixels == (253, 224, 71), axis=-1))
    assert np.any(np.all(pixels == (103, 232, 249), axis=-1))
    assert [text for _, text in text_calls] == ["80.0", "60.0 mm"]
    assert np.allclose(
        [position for position, _ in text_calls],
        [(60.0, 58.0), (68.0, 50.0)],
    )

    missing = client.get(
        "/api/mpr_slice",
        params={"token": "unknown", "axis": "axial", "i": 0},
    )
    assert missing.status_code == 404

    invalid_axis = client.get(
        "/api/mpr_slice",
        params={"token": token, "axis": "oblique", "i": 0},
    )
    assert invalid_axis.status_code == 422


def test_analyse_returns_token_before_background_job_finishes(monkeypatch, tmp_path):
    client, _, backend = _client(monkeypatch, tmp_path)
    backend.block = True

    started = _analyse(client)

    assert started.status_code == 202
    token = started.json()["token"]
    assert backend.started.wait(timeout=2)
    status = client.get("/api/status", params={"token": token})
    assert status.status_code == 200
    assert status.json()["stage"] == "preprocessing"
    assert not status.json()["done"]
    assert client.get("/api/result", params={"token": token}).status_code == 409

    backend.release.set()
    assert _wait_for_job(client, token)["stage"] == "complete"
    assert backend.progress_stages == [
        "preprocessing", "running the model", "postprocessing",
        "computing volumetry", "rendering",
    ]


def test_mpr_controls_choose_maximum_tumour_slice_and_fallback_midpoint():
    pred = np.zeros((3, 4, 5), dtype=np.uint8)
    pred[2, 1, :] = 1
    pred[0, 0, 4] = 1
    pred[1, 0, 4] = 1
    pred[0, 2, 4] = 1

    assert _mpr_controls(pred) == {
        "axial": {"length": 5, "initial": 4},
        "sagittal": {"length": 3, "initial": 2},
        "coronal": {"length": 4, "initial": 1},
    }
    assert _mpr_controls(np.zeros((2, 4, 6), dtype=np.uint8)) == {
        "axial": {"length": 6, "initial": 3},
        "sagittal": {"length": 2, "initial": 1},
        "coronal": {"length": 4, "initial": 2},
    }

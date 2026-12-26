from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from fastapi.testclient import TestClient

import webapp
from webapp import create_app


class _Backend:
    def __init__(self, output_dir: Path, fail: bool = False) -> None:
        self.output_dir = output_dir
        self.fail = fail
        self.anonymized_path: Path | None = None

    def anonymize_dicom_zip(self, path: str) -> str:
        self.anonymized_path = self.output_dir / "anonymized.zip"
        self.anonymized_path.write_bytes(b"anonymized")
        return str(self.anonymized_path)

    def _run_pipeline(self, source, *args, **kwargs):
        if self.fail:
            raise RuntimeError("synthetic pipeline failure")

        if isinstance(source, dict):
            assert all(Path(path).is_file() for path in source.values())
        else:
            assert Path(source).is_file()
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


def test_uploads_are_cleaned_and_exports_remain_available(monkeypatch, tmp_path):
    client, upload_dirs, _ = _client(monkeypatch, tmp_path)

    response = _analyse(client)

    assert response.status_code == 200
    assert len(upload_dirs) == 1
    assert not upload_dirs[0].exists()

    result = response.json()
    assert "preoperative_mapping_review.json" in {
        item["name"] for item in result["downloads"]
    }
    download = client.get(
        f"/api/download/{result['token']}/preoperative_mapping_review.json"
    )
    assert download.status_code == 200


def test_uploads_are_cleaned_when_analysis_fails(monkeypatch, tmp_path):
    client, upload_dirs, _ = _client(monkeypatch, tmp_path, fail=True)

    response = _analyse(client)

    assert response.status_code == 400
    assert "synthetic pipeline failure" in response.json()["detail"]
    assert len(upload_dirs) == 1
    assert not upload_dirs[0].exists()


def test_anonymized_dicom_zip_is_cleaned(monkeypatch, tmp_path):
    client, upload_dirs, backend = _client(monkeypatch, tmp_path)

    response = client.post(
        "/api/analyse",
        data={"mode": "dicom", "anonymize": "true"},
        files={"dicom_zip": ("study.zip", b"synthetic upload")},
    )

    assert response.status_code == 200
    assert backend.anonymized_path is not None
    assert not backend.anonymized_path.exists()
    assert not upload_dirs[0].exists()

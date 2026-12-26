"""Research-only multimodal pre-operative planning primitives.

This module maps an existing tumour segmentation against *already derived*
critical-anatomy masks. It deliberately does not create an operative route,
infer vessels from routine MRI, or claim a navigation-ready registration.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from nibabel.processing import resample_from_to
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    label as connected_components,
)
from skimage import measure
from skimage.filters import threshold_otsu


LAYER_COLORS = {"Vessels": "#ef4444", "White-matter tracts": "#38bdf8",
                "Functional cortex": "#fbbf24"}


@dataclass(frozen=True)
class LayerReview:
    name: str
    supplied: bool
    status: str
    voxel_count: int = 0
    volume_cm3: float = 0.0
    minimum_clearance_mm: float | None = None
    overlaps_tumour: bool = False


@dataclass(frozen=True)
class SurgicalMeasurements:
    max_axial_diameter_mm: float | None = None
    brain_mask_volume_l: float | None = None
    brain_surface_distance_reliable: bool = False
    minimum_brain_surface_distance_mm: float | None = None
    minimum_midline_distance_mm: float | None = None
    closest_tumour_voxel: tuple[int, int, int] | None = None


def estimate_brain_mask(bias_corrected_t1: np.ndarray) -> np.ndarray:
    """Estimate a brain mask from T1 intensity; this is not a validated tool."""
    volume = np.asarray(bias_corrected_t1)
    if volume.ndim != 3:
        raise ValueError("T1 volume must be 3D")
    non_background = np.isfinite(volume) & (volume != 0)
    values = volume[np.isfinite(volume)]
    if values.size == 0 or float(np.ptp(values)) == 0:
        return np.zeros(volume.shape, dtype=bool)

    threshold = threshold_otsu(values)
    candidates = non_background & (volume > threshold)
    components, count = connected_components(candidates)
    if count == 0:
        return np.zeros(volume.shape, dtype=bool)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    brain = components == int(np.argmax(sizes))
    return np.asarray(binary_fill_holes(brain), dtype=bool)


def measure_tumour_clearances(
    tumour: np.ndarray,
    brain_mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    affine: np.ndarray,
) -> SurgicalMeasurements:
    """Measure approximate surface clearances in voxel and RAS coordinates."""
    tumour_mask = np.asarray(tumour, dtype=bool)
    brain = np.asarray(brain_mask, dtype=bool)
    if tumour_mask.ndim != 3 or brain.ndim != 3:
        raise ValueError("Tumour and brain masks must be 3D")
    if tumour_mask.shape != brain.shape:
        raise ValueError("Tumour and brain masks must have matching shapes")
    spacing = tuple(float(value) for value in spacing_mm)
    if len(spacing) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError("Voxel spacing must contain three positive finite values")
    transform = np.asarray(affine, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Affine must be a finite 4x4 matrix")

    brain_volume_l = float(brain.sum() * np.prod(spacing) / 1_000_000)
    brain_surface_distance_reliable = 0.8 <= brain_volume_l <= 2.0
    if not tumour_mask.any() or not brain.any():
        return SurgicalMeasurements(
            brain_mask_volume_l=brain_volume_l,
            brain_surface_distance_reliable=brain_surface_distance_reliable,
        )
    tumour_surface = tumour_mask & ~binary_erosion(tumour_mask, border_value=0)
    surface_voxels = np.argwhere(tumour_surface)
    brain_world_x_min = float("inf")
    brain_world_x_max = float("-inf")
    for axis0 in range(brain.shape[0]):
        in_slice = np.argwhere(brain[axis0])
        if not in_slice.size:
            continue
        world_x = (
            transform[0, 0] * axis0
            + transform[0, 1] * in_slice[:, 0]
            + transform[0, 2] * in_slice[:, 1]
            + transform[0, 3]
        )
        brain_world_x_min = min(brain_world_x_min, float(world_x.min()))
        brain_world_x_max = max(brain_world_x_max, float(world_x.max()))
    midline_world_x = (brain_world_x_min + brain_world_x_max) / 2
    tumour_world_x = surface_voxels @ transform[0, :3] + transform[0, 3]
    midline_distances = np.abs(tumour_world_x - midline_world_x)

    if not tumour_surface.any() or not brain_surface_distance_reliable:
        return SurgicalMeasurements(
            brain_mask_volume_l=brain_volume_l,
            brain_surface_distance_reliable=brain_surface_distance_reliable,
            minimum_midline_distance_mm=float(midline_distances.min()),
        )

    brain_with_tumour = np.asarray(
        binary_fill_holes(brain | tumour_mask), dtype=bool
    )
    brain_surface = brain_with_tumour & ~binary_erosion(
        brain_with_tumour, border_value=0
    )
    distances = distance_transform_edt(~brain_surface, sampling=spacing)
    surface_distances = distances[tuple(surface_voxels.T)]
    closest_index = int(np.argmin(surface_distances))

    return SurgicalMeasurements(
        brain_mask_volume_l=brain_volume_l,
        brain_surface_distance_reliable=True,
        minimum_brain_surface_distance_mm=float(surface_distances[closest_index]),
        minimum_midline_distance_mm=float(midline_distances.min()),
        closest_tumour_voxel=tuple(
            int(value) for value in surface_voxels[closest_index]
        ),
    )


@dataclass(frozen=True)
class PreoperativePlan:
    tumour_volume_cm3: float
    layers: tuple[LayerReview, ...]
    review_required: bool = True
    measurements: SurgicalMeasurements | None = None

    def markdown(self) -> str:
        measurements = self.measurements or SurgicalMeasurements()
        diameter = (
            f"{measurements.max_axial_diameter_mm:.1f} mm"
            if measurements.max_axial_diameter_mm is not None else "—"
        )
        brain_distance = (
            "Unreliable — estimated brain mask volume outside 0.8–2.0 L"
            if not measurements.brain_surface_distance_reliable
            and measurements.brain_mask_volume_l is not None else
            "Tumour abuts estimated brain surface"
            if measurements.minimum_brain_surface_distance_mm == 0 else
            f"{measurements.minimum_brain_surface_distance_mm:.1f} mm"
            if measurements.minimum_brain_surface_distance_mm is not None else "—"
        )
        midline_distance = (
            f"{measurements.minimum_midline_distance_mm:.1f} mm"
            if measurements.minimum_midline_distance_mm is not None else "—"
        )
        brain_volume = (
            f"{measurements.brain_mask_volume_l:.2f} L"
            if measurements.brain_mask_volume_l is not None else "—"
        )
        return (
            "### Tumour measurements\n\n"
            "| Measurement | Value |\n"
            "| --- | ---: |\n"
            f"| Tumour volume | {self.tumour_volume_cm3:.2f} cm³ |\n"
            f"| Max axial diameter | {diameter} |\n"
            f"| Estimated brain-mask volume | {brain_volume} |\n"
            f"| Minimum distance to brain surface (approx.) | {brain_distance} |\n"
            f"| Minimum distance to midline (approx.) | {midline_distance} |\n\n"
            "> Brain surface is estimated from image intensity, not segmented by a "
            "validated tool. Distances are approximate geometric review measurements, "
            "not safety margins or recommended surgical routes."
        )


def _mask_on_tumour_grid(path: str, tumour_img: nib.Nifti1Image) -> tuple[np.ndarray, str]:
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError(f"{Path(path).name}: expected a 3D mask, got {image.shape}")
    same_grid = image.shape == tumour_img.shape and np.allclose(image.affine, tumour_img.affine)
    if not same_grid:
        image = resample_from_to(image, (tumour_img.shape, tumour_img.affine), order=0)
        status = "resampled — registration QA required"
    else:
        status = "grid matched — registration QA required"
    return image.get_fdata() > 0, status


def build_preoperative_plan(tumour_segmentation: str,
                             layer_paths: dict[str, str | None],
                             report_path: str | None = None,
                             measurements: SurgicalMeasurements | None = None,
                             ) -> tuple[PreoperativePlan, dict[str, np.ndarray], go.Figure]:
    """Map supplied critical-anatomy masks onto the tumour grid.

    Input masks must have been produced and clinically reviewed upstream. Any
    geometric resampling is recorded as still requiring QA.
    """
    tumour_img = nib.load(tumour_segmentation)
    tumour = tumour_img.get_fdata() > 0
    if tumour.ndim != 3:
        raise ValueError("Tumour segmentation must be 3D")
    spacing = tuple(float(v) for v in nib.affines.voxel_sizes(tumour_img.affine)[:3])
    tumour_volume = float(tumour.sum() * np.prod(spacing) / 1000)
    layers: dict[str, np.ndarray] = {}
    reviews: list[LayerReview] = []
    # Distance from every voxel to the nearest tumour voxel, in physical mm.
    tumour_distance = distance_transform_edt(~tumour, sampling=spacing)
    for name in ("Vessels", "White-matter tracts", "Functional cortex"):
        path = layer_paths.get(name)
        if not path:
            reviews.append(LayerReview(name, False, "not supplied"))
            continue
        mask, status = _mask_on_tumour_grid(path, tumour_img)
        layers[name] = mask
        overlap = bool(np.any(mask & tumour))
        clearance = float(tumour_distance[mask].min()) if mask.any() else None
        reviews.append(LayerReview(
            name, True, status, int(mask.sum()),
            float(mask.sum() * np.prod(spacing) / 1000), clearance, overlap))
    plan = PreoperativePlan(
        tumour_volume, tuple(reviews), measurements=measurements
    )
    if report_path:
        payload = asdict(plan)
        Path(report_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return plan, layers, _planning_figure(
        tumour, layers, spacing,
        closest_tumour_voxel=(
            None if measurements is None else measurements.closest_tumour_voxel
        ),
    )


def _planning_figure(
    tumour: np.ndarray,
    layers: dict[str, np.ndarray],
    spacing: tuple[float, ...],
    closest_tumour_voxel: tuple[int, int, int] | None = None,
) -> go.Figure:
    fig = go.Figure()
    for name, mask, color, opacity in [("Tumour", tumour, "#a855f7", .72),
                                       *((n, m, LAYER_COLORS[n], .42) for n, m in layers.items())]:
        if not mask.any():
            continue
        try:
            verts, faces, _, _ = measure.marching_cubes(mask.astype(np.float32), .5, spacing=spacing)
            fig.add_trace(go.Mesh3d(x=verts[:, 2], y=verts[:, 1], z=verts[:, 0],
                                    i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                                    name=name, color=color, opacity=opacity))
        except ValueError:
            continue
    if closest_tumour_voxel is not None:
        x, y, z = closest_tumour_voxel
        fig.add_trace(go.Scatter3d(
            x=[z * spacing[2]], y=[y * spacing[1]], z=[x * spacing[0]],
            mode="markers",
            marker=dict(color="#fbbf24", size=7, symbol="diamond"),
            name="Closest tumour point to brain boundary",
            hovertemplate="Closest tumour-surface point<extra></extra>",
        ))
    fig.update_layout(title="Critical-anatomy review — draft", paper_bgcolor="#202023",
                      plot_bgcolor="#202023", font=dict(color="#f5f5f7"),
                      margin=dict(l=0, r=0, b=0, t=44), legend=dict(bgcolor="rgba(0,0,0,0)"),
                      scene=dict(bgcolor="#202023", aspectmode="data",
                                 xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)))
    return fig

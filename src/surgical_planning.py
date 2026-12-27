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
class AxialDiameter:
    slice_index: int
    max_diameter_mm: float
    perpendicular_diameter_mm: float
    major_line: tuple[tuple[float, float], tuple[float, float]]
    perpendicular_line: tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class SurgicalScene:
    t1_volume: np.ndarray
    brain_mask: np.ndarray
    affine: np.ndarray
    axial_diameters: dict[str, AxialDiameter | None]


@dataclass(frozen=True)
class SurgicalMeasurements:
    max_axial_diameter_mm: float | None = None
    brain_mask_volume_l: float | None = None
    brain_surface_distance_reliable: bool = False
    minimum_brain_surface_distance_mm: float | None = None
    minimum_midline_distance_mm: float | None = None
    closest_tumour_voxel: tuple[int, int, int] | None = None


_TUMOUR_CLASSES = (
    (1, "Necrotic core", "#FB7185"),
    (2, "Edema", "#FBBF24"),
    (3, "Enhancing tumour", "#38BDF8"),
)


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
                             scene: SurgicalScene | None = None,
                             ) -> tuple[PreoperativePlan, dict[str, np.ndarray], go.Figure]:
    """Map supplied critical-anatomy masks onto the tumour grid.

    Input masks must have been produced and clinically reviewed upstream. Any
    geometric resampling is recorded as still requiring QA.
    """
    tumour_img = nib.load(tumour_segmentation)
    tumour_labels = tumour_img.get_fdata()
    if tumour_labels.ndim != 3:
        raise ValueError("Tumour segmentation must be 3D")
    tumour = tumour_labels > 0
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
        tumour_labels, layers, tumour_img.affine, scene,
        closest_tumour_voxel=(
            None if measurements is None else measurements.closest_tumour_voxel
        ),
    )


def _planning_figure(
    tumour_labels: np.ndarray,
    layers: dict[str, np.ndarray],
    affine: np.ndarray,
    scene: SurgicalScene | None,
    closest_tumour_voxel: tuple[int, int, int] | None = None,
) -> go.Figure:
    tumour = tumour_labels > 0
    fig = go.Figure()
    transform = np.asarray(affine, dtype=float)
    brain_mask = (
        np.zeros(tumour.shape, dtype=bool)
        if scene is None else np.asarray(scene.brain_mask, dtype=bool)
    )
    t1_volume = (
        np.zeros(tumour.shape, dtype=np.float32)
        if scene is None else np.asarray(scene.t1_volume)
    )
    if brain_mask.shape != tumour.shape or t1_volume.shape != tumour.shape:
        raise ValueError("Surgical scene volumes must match the tumour grid")

    head_mask = _estimate_head_mask(t1_volume)
    brain_surface_mask = np.asarray(
        binary_fill_holes(brain_mask | tumour), dtype=bool
    )
    brain_mesh = _mesh_trace(
        _cut_camera_octant(brain_surface_mask, transform), transform,
        "Brain surface", "#CBD5E1", 0.12, 4,
    )
    if brain_mesh is not None:
        fig.add_trace(brain_mesh)

    for name, mask in layers.items():
        mesh = _mesh_trace(
            mask, transform, name, LAYER_COLORS[name], 0.35, 3
        )
        if mesh is not None:
            fig.add_trace(mesh)

    for class_id, name, color in _TUMOUR_CLASSES:
        class_mask = (
            np.isin(tumour_labels, (3, 4))
            if class_id == 3 else tumour_labels == class_id
        )
        mesh = _mesh_trace(class_mask, transform, name, color, 1.0, 1)
        if mesh is not None:
            mesh.showlegend = True
            mesh.legendgroup = "tumour"
            fig.add_trace(mesh)

    centroid_world = None
    if tumour.any():
        centroid_voxel = np.argwhere(tumour).mean(axis=0)
        centroid_world = _voxels_to_ras(centroid_voxel[None, :], transform)[0]
    if head_mask.any() and centroid_world is not None:
        try:
            full_head_vertices, _, _, _ = measure.marching_cubes(
                np.pad(head_mask.astype(np.float32), 1),
                level=0.5, step_size=5,
            )
            full_head_vertices -= 1
        except (ValueError, RuntimeError):
            try:
                full_head_vertices, _, _, _ = measure.marching_cubes(
                    np.pad(head_mask.astype(np.float32), 1),
                    level=0.5, step_size=1,
                )
                full_head_vertices -= 1
            except (ValueError, RuntimeError):
                full_head_vertices = np.empty((0, 3), dtype=float)
        if full_head_vertices.size:
            head_world = _voxels_to_ras(full_head_vertices, transform)
            entry_world = head_world[
                int(np.argmin(np.linalg.norm(head_world - centroid_world, axis=1)))
            ]
            corridor_depth_mm = float(np.linalg.norm(entry_world - centroid_world))
            fig.add_trace(go.Scatter3d(
                x=[entry_world[0], centroid_world[0]],
                y=[entry_world[1], centroid_world[1]],
                z=[entry_world[2], centroid_world[2]],
                mode="lines", name="Illustrative straight corridor",
                line=dict(color="#F8FAFC", width=4),
                hovertemplate="Illustrative straight corridor<extra></extra>",
            ))
            fig.add_trace(go.Scatter3d(
                x=[entry_world[0]], y=[entry_world[1]], z=[entry_world[2]],
                mode="markers", name="Estimated T1-mask surface point",
                marker=dict(color="#F8FAFC", size=6, symbol="diamond"),
                hovertemplate=(
                    "Nearest point on the estimated T1-mask surface<extra></extra>"
                ),
            ))
            corridor_midpoint = (entry_world + centroid_world) / 2
            fig.add_trace(go.Scatter3d(
                x=[corridor_midpoint[0]], y=[corridor_midpoint[1]],
                z=[corridor_midpoint[2] + 8.0], mode="text",
                text=[f"Depth {corridor_depth_mm:.1f} mm"],
                name="Corridor depth", showlegend=False,
                textfont=dict(size=16, color="#F8FAFC"),
            ))

    brain_voxels = np.argwhere(brain_mask)
    if brain_voxels.size and centroid_world is not None:
        brain_world = _voxels_to_ras(brain_voxels, transform)
        midline_x = (float(brain_world[:, 0].min())
                     + float(brain_world[:, 0].max())) / 2
        bounds_min = brain_world.min(axis=0)
        bounds_max = brain_world.max(axis=0)
        plane_vertices = np.array([
            [midline_x, bounds_min[1], bounds_min[2]],
            [midline_x, bounds_max[1], bounds_min[2]],
            [midline_x, bounds_max[1], bounds_max[2]],
            [midline_x, bounds_min[1], bounds_max[2]],
        ])
        fig.add_trace(go.Mesh3d(
            x=plane_vertices[:, 0], y=plane_vertices[:, 1],
            z=plane_vertices[:, 2], i=[0, 0], j=[1, 2], k=[2, 3],
            color="#94A3B8", opacity=0.08, name="Midline plane",
            hoverinfo="skip",
        ))
        midline_point = np.array([midline_x, centroid_world[1], centroid_world[2]])
        midline_distance = float(np.linalg.norm(centroid_world - midline_point))
        fig.add_trace(go.Scatter3d(
            x=[centroid_world[0], midline_point[0]],
            y=[centroid_world[1], midline_point[1]],
            z=[centroid_world[2], midline_point[2]],
            mode="lines", name="Centroid to midline",
            line=dict(color="#CBD5E1", width=2, dash="dash"),
        ))
        midpoint = (centroid_world + midline_point) / 2
        fig.add_trace(go.Scatter3d(
            x=[midpoint[0]], y=[midpoint[1]], z=[midpoint[2]],
            mode="text", text=[f"Midline {midline_distance:.1f} mm"],
            name="Midline distance", showlegend=False,
        ))
    if scene is not None:
        _add_diameter_annotations(fig, scene.axial_diameters, transform)

    if closest_tumour_voxel is not None:
        point = _voxels_to_ras(
            np.asarray(closest_tumour_voxel, dtype=float)[None, :], transform
        )[0]
        fig.add_trace(go.Scatter3d(
            x=[point[0]], y=[point[1]], z=[point[2]],
            mode="markers",
            marker=dict(color="#fbbf24", size=7, symbol="diamond"),
            name="Closest tumour point to brain boundary",
            hovertemplate="Closest tumour-surface point<extra></extra>",
        ))
    orientation_annotations = _orientation_triad_annotations(transform)
    fig.update_layout(
        title=dict(
            text="Surgical corridor review — illustrative only",
            x=0.5, xanchor="center",
        ),
        annotations=[
            dict(
                text=("Illustrative straight line to the tumour centroid—<br>"
                      "not a surgical plan or a validated trajectory."),
                x=0.5, y=-0.08, xref="paper", yref="paper",
                showarrow=False, align="center",
                font=dict(color="#CBD5E1", size=12),
            ),
            *orientation_annotations,
        ],
        paper_bgcolor="#202023", plot_bgcolor="#202023",
        font=dict(color="#f5f5f7"),
        margin=dict(l=0, r=0, b=56, t=44),
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        scene=dict(
            bgcolor="#202023", aspectmode="data",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
    )
    return fig


def build_surgical_corridor_figure(
    tumour_labels: np.ndarray,
    scene: SurgicalScene,
    layers: dict[str, np.ndarray] | None = None,
    closest_tumour_voxel: tuple[int, int, int] | None = None,
) -> go.Figure:
    """Build the draft corridor visualization on the supplied patient grid."""
    return _planning_figure(
        tumour_labels, layers or {}, scene.affine, scene,
        closest_tumour_voxel=closest_tumour_voxel,
    )


def _estimate_head_mask(t1_volume: np.ndarray) -> np.ndarray:
    finite_positive = np.isfinite(t1_volume) & (t1_volume > 0)
    values = t1_volume[finite_positive]
    if not values.size or float(np.ptp(values)) == 0:
        return np.zeros(t1_volume.shape, dtype=bool)
    candidates = finite_positive & (t1_volume > threshold_otsu(values))
    components, count = connected_components(candidates)
    if count == 0:
        return np.zeros(t1_volume.shape, dtype=bool)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    return np.asarray(
        binary_fill_holes(components == int(np.argmax(sizes))), dtype=bool
    )


def _cut_camera_octant(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    cut = np.asarray(mask, dtype=bool).copy()
    camera_world = np.array([1.5, 1.5, 0.8])
    camera_voxel = np.linalg.solve(affine[:3, :3], camera_world)
    octant = []
    for size, direction in zip(cut.shape, camera_voxel):
        midpoint = size // 2
        octant.append(
            slice(midpoint, size) if direction >= 0 else slice(0, midpoint)
        )
    cut[tuple(octant)] = False
    return cut


def _voxels_to_ras(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ affine[:3, :3].T + affine[:3, 3]


def _mesh_trace(
    mask: np.ndarray,
    affine: np.ndarray,
    name: str,
    color: str,
    opacity: float,
    step_size: int,
) -> go.Mesh3d | None:
    if not np.any(mask):
        return None
    padded_mask = np.pad(np.asarray(mask, dtype=np.float32), 1)
    try:
        vertices, faces, _, _ = measure.marching_cubes(
            padded_mask, level=0.5, step_size=step_size
        )
    except (ValueError, RuntimeError):
        if step_size == 1:
            return None
        try:
            vertices, faces, _, _ = measure.marching_cubes(
                padded_mask, level=0.5, step_size=1
            )
        except (ValueError, RuntimeError):
            return None
    vertices -= 1
    world = _voxels_to_ras(vertices, affine)
    return go.Mesh3d(
        x=world[:, 0], y=world[:, 1], z=world[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        name=name, color=color, opacity=opacity,
        lighting=dict(ambient=0.45, diffuse=0.8, specular=0.15, roughness=0.6),
        hoverinfo="skip" if opacity < 1 else "name",
    )


def _add_diameter_annotations(
    fig: go.Figure,
    diameters: dict[str, AxialDiameter | None],
    affine: np.ndarray,
) -> None:
    measurement = diameters.get("Total Whole Tumor")
    if measurement is None:
        return
    for index, (line, label, color) in enumerate((
        (measurement.major_line, measurement.max_diameter_mm, "#FDE047"),
        (measurement.perpendicular_line,
         measurement.perpendicular_diameter_mm, "#67E8F9"),
    )):
        voxels = np.array([
            [point[1], point[0], measurement.slice_index] for point in line
        ], dtype=float)
        world = _voxels_to_ras(voxels, affine)
        fig.add_trace(go.Scatter3d(
            x=world[:, 0], y=world[:, 1], z=world[:, 2],
            mode="lines", line=dict(color=color, width=5),
            name=f"Axial diameter {label:.1f} mm",
        ))
        midpoint = world.mean(axis=0)
        midpoint[2] += 6.0 if index == 0 else -6.0
        fig.add_trace(go.Scatter3d(
            x=[midpoint[0]], y=[midpoint[1]], z=[midpoint[2]],
            mode="text", text=[f"{label:.1f} mm"],
            name=f"Axial diameter label {label:.1f} mm", showlegend=False,
            textfont=dict(size=16, color=color),
        ))


def _orientation_triad_annotations(
    affine: np.ndarray,
) -> list[dict[str, object]]:
    axis_codes = nib.aff2axcodes(affine)
    specifications = (
        ({"R", "L"}, (0.065, 0.0), (1.0, 0.0), "#F87171"),
        ({"A", "P"}, (0.0, 0.065), (0.0, 1.0), "#60A5FA"),
        ({"S", "I"}, (0.05, 0.05), (0.707, 0.707), "#4ADE80"),
    )
    center_x, center_y = 0.10, 0.11
    annotations: list[dict[str, object]] = []
    for pair, (dx, dy), (unit_x, unit_y), color in specifications:
        positive = next((code for code in axis_codes if code in pair), None)
        if positive is None:
            continue
        sign = 1 if positive in {"R", "A", "S"} else -1
        end_x = center_x + sign * dx
        end_y = center_y + sign * dy
        negative = next(code for code in pair if code != positive)
        annotations.extend([
            dict(
                x=end_x, y=end_y, xref="paper", yref="paper",
                ax=-sign * 36 * unit_x, ay=-sign * 36 * unit_y,
                axref="pixel", ayref="pixel",
                text=positive, showarrow=True, arrowhead=2, arrowsize=1,
                arrowwidth=2, arrowcolor=color,
                font=dict(size=11, color=color),
            ),
            dict(
                x=center_x - sign * dx, y=center_y - sign * dy,
                xref="paper", yref="paper", text=negative,
                showarrow=False, font=dict(size=11, color=color),
            ),
        ])
    return annotations

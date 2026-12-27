import json

import nibabel as nib
import numpy as np

from src.surgical_planning import (
    PreoperativePlan,
    AxialDiameter,
    SurgicalMeasurements,
    SurgicalScene,
    build_preoperative_plan,
    build_surgical_corridor_figure,
    estimate_brain_mask,
    measure_tumour_clearances,
)


def test_plan_maps_layer_and_reports_geometric_clearance(tmp_path):
    affine = np.eye(4)
    tumour = np.zeros((12, 12, 12), dtype=np.uint8)
    tumour[4:6, 4:6, 4:6] = 1
    vessel = np.zeros_like(tumour)
    vessel[8, 4:6, 4:6] = 1
    seg_path, vessel_path, report = (tmp_path / "seg.nii.gz", tmp_path / "vessel.nii.gz", tmp_path / "plan.json")
    nib.save(nib.Nifti1Image(tumour, affine), seg_path)
    nib.save(nib.Nifti1Image(vessel, affine), vessel_path)
    measurements = SurgicalMeasurements(
        max_axial_diameter_mm=8.0,
        brain_mask_volume_l=1.2,
        brain_surface_distance_reliable=True,
        minimum_brain_surface_distance_mm=3.0,
        minimum_midline_distance_mm=4.5,
        closest_tumour_voxel=(4, 4, 4),
    )
    plan, masks, figure = build_preoperative_plan(
        str(seg_path), {"Vessels": str(vessel_path)}, str(report),
        measurements=measurements,
    )
    vessel_review = next(item for item in plan.layers if item.name == "Vessels")
    assert vessel_review.supplied is True
    assert vessel_review.minimum_clearance_mm == 3.0
    assert "White-matter tracts" not in masks
    trace_names = {trace.name for trace in figure.data}
    assert "Vessels" in trace_names
    assert "Necrotic core" in trace_names
    assert "Closest tumour point to brain boundary" in trace_names
    assert figure.layout.scene.aspectmode == "data"
    assert "not a surgical plan or a validated trajectory" in (
        figure.layout.annotations[0].text
    )
    markdown = plan.markdown()
    assert "max axial diameter" in markdown.lower()
    assert "Minimum distance to brain surface (approx.)" in markdown
    assert "Minimum distance to midline (approx.)" in markdown
    assert "not segmented by a validated tool" in markdown
    assert "Estimated brain-mask volume | 1.20 L" in markdown
    abut_measurements = SurgicalMeasurements(
        brain_mask_volume_l=1.2,
        brain_surface_distance_reliable=True,
        minimum_brain_surface_distance_mm=0.0,
    )
    assert "Tumour abuts estimated brain surface" in PreoperativePlan(
        1.0, (), measurements=abut_measurements
    ).markdown()
    report_data = json.loads(report.read_text())
    assert report_data["review_required"] is True
    assert report_data["measurements"]["max_axial_diameter_mm"] == 8.0


def test_estimated_brain_mask_keeps_largest_component_and_fills_holes():
    t1 = np.zeros((32, 32, 32), dtype=np.float32)
    t1[4:28, 4:28, 4:28] = 100
    t1[10:12, 10:12, 10:12] = 0
    t1[1:3, 1:3, 1:3] = 100

    brain = estimate_brain_mask(t1)

    assert brain[10, 10, 10]
    assert brain[4, 4, 4]
    assert not brain[1, 1, 1]
    assert int(brain.sum()) == 24**3


def test_sphere_clearance_to_brain_surface_is_within_one_mm():
    brain = np.zeros((120, 120, 120), dtype=bool)
    brain[10:110, 10:110, 10:110] = True
    x, y, z = np.ogrid[:120, :120, :120]
    tumour = (x - 20) ** 2 + (y - 60) ** 2 + (z - 60) ** 2 <= 3**2
    brain[tumour] = False

    measurements = measure_tumour_clearances(
        tumour, brain, spacing_mm=(1.0, 1.0, 1.0), affine=np.eye(4)
    )

    assert measurements.brain_surface_distance_reliable
    assert measurements.brain_mask_volume_l is not None
    assert abs(measurements.brain_mask_volume_l - 1.0) <= 0.001
    assert measurements.minimum_brain_surface_distance_mm is not None
    assert abs(measurements.minimum_brain_surface_distance_mm - 7.0) <= 1.0
    assert measurements.closest_tumour_voxel is not None
    assert tumour[measurements.closest_tumour_voxel]
    assert measurements.minimum_midline_distance_mm == 36.5


def test_small_brain_mask_volume_marks_surface_distance_unreliable():
    brain = np.zeros((60, 60, 60), dtype=bool)
    brain[10:50, 10:50, 10:50] = True
    tumour = np.zeros_like(brain)
    tumour[25:30, 25:30, 25:30] = True

    measurements = measure_tumour_clearances(
        tumour, brain, spacing_mm=(1.0, 1.0, 1.0), affine=np.eye(4)
    )

    assert not measurements.brain_surface_distance_reliable
    assert measurements.brain_mask_volume_l == 0.064
    assert measurements.minimum_brain_surface_distance_mm is None
    assert measurements.closest_tumour_voxel is None
    markdown = PreoperativePlan(1.0, (), measurements=measurements).markdown()
    assert "Unreliable" in markdown
    assert "0.06 L" in markdown


def test_corridor_figure_contains_planning_layers_annotations_and_orientation():
    shape = (56, 56, 48)
    t1 = np.zeros(shape, dtype=np.float32)
    t1[5:51, 5:51, 4:44] = np.broadcast_to(
        np.linspace(50, 150, 46)[:, None, None], (46, 46, 40)
    )
    brain = np.zeros(shape, dtype=bool)
    brain[10:46, 10:46, 8:40] = True
    x, y, z = np.ogrid[:56, :56, :48]
    tumour = (
        (x - 24) ** 2 + (y - 28) ** 2 + (z - 22) ** 2 <= 7**2
    )
    labels = np.zeros(shape, dtype=np.uint8)
    labels[tumour & (x < 23)] = 1
    labels[tumour & (x >= 23) & (y < 28)] = 2
    labels[tumour & (x >= 23) & (y >= 28)] = 3
    diameters = {
        "Total Whole Tumor": AxialDiameter(
            slice_index=22,
            max_diameter_mm=14.0,
            perpendicular_diameter_mm=12.0,
            major_line=((18.0, 24.0), (38.0, 24.0)),
            perpendicular_line=((28.0, 14.0), (28.0, 34.0)),
        )
    }
    figure = build_surgical_corridor_figure(
        labels,
        SurgicalScene(t1, brain, np.eye(4), diameters),
    )

    names = [trace.name for trace in figure.data]
    assert names[0] == "Brain surface"
    assert "Head surface" not in names
    assert figure.data[0].opacity == 0.12
    tumour_traces = {
        trace.name: trace for trace in figure.data
        if trace.name in {"Necrotic core", "Edema", "Enhancing tumour"}
    }
    assert set(tumour_traces) == {
        "Necrotic core", "Edema", "Enhancing tumour",
    }
    assert {
        name: trace.color for name, trace in tumour_traces.items()
    } == {
        "Necrotic core": "#FB7185",
        "Edema": "#FBBF24",
        "Enhancing tumour": "#38BDF8",
    }
    assert all(trace.showlegend for trace in tumour_traces.values())
    assert {
        "Illustrative straight corridor", "Estimated T1-mask surface point",
        "Corridor depth", "Midline plane", "Centroid to midline",
    } <= set(names)
    assert "Axial diameter 14.0 mm" in names
    assert "Axial diameter 12.0 mm" in names
    assert not any(name.startswith("Orientation ") for name in names)
    assert figure.layout.scene.xaxis.visible is False
    assert figure.layout.scene.yaxis.visible is False
    assert figure.layout.scene.zaxis.visible is False
    assert figure.layout.scene.aspectmode == "data"
    annotations = figure.layout.annotations
    arrows = [annotation for annotation in annotations if annotation.showarrow]
    assert len(arrows) == 3
    assert all(
        annotation.xref == "paper"
        and annotation.yref == "paper"
        and annotation.axref == "pixel"
        and annotation.ayref == "pixel"
        for annotation in arrows
    )
    assert {annotation.text for annotation in annotations[1:]} == {
        "R", "L", "A", "P", "S", "I",
    }
    assert all(
        trace.textfont.size >= 16
        for trace in figure.data
        if trace.name in {"Corridor depth",
                          "Axial diameter label 14.0 mm",
                          "Axial diameter label 12.0 mm"}
    )
    assert "not a surgical plan or a validated trajectory" in (
        figure.layout.annotations[0].text.replace("<br>", "")
    )
    assert len(figure.to_json().encode("utf-8")) < 15 * 1024 * 1024

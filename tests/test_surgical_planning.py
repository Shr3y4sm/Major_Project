import json

import nibabel as nib
import numpy as np

from src.surgical_planning import (
    PreoperativePlan,
    SurgicalMeasurements,
    build_preoperative_plan,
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
    assert len(figure.data) == 3
    assert figure.data[-1].name == "Closest tumour point to brain boundary"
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

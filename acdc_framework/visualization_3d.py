from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import binary_erosion

from .settings import LV_LABEL, MYO_LABEL, RV_LABEL, model_run_dir


LABEL_COLORS = {
    RV_LABEL: "rgb(0, 180, 240)",
    MYO_LABEL: "rgb(245, 140, 60)",
    LV_LABEL: "rgb(235, 40, 80)",
}


def _find_case(prediction_dir: Path, case_id: Optional[str]) -> Path:
    if case_id is not None:
        pred_path = prediction_dir / f"{case_id}.nii.gz"
        if pred_path.exists():
            return pred_path
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")

    candidates = sorted(prediction_dir.glob("*.nii.gz"))
    if not candidates:
        raise FileNotFoundError(f"No prediction files found in {prediction_dir}")
    return candidates[0]


def _load_bundle(prediction_dir: Path, pred_path: Path):
    case_id = pred_path.name.replace(".nii.gz", "")
    meta = json.loads((prediction_dir / f"{case_id}.json").read_text(encoding="utf-8"))
    image = np.asarray(nib.load(meta["image_path"]).get_fdata(), dtype=np.float32)
    gt = np.asarray(nib.load(meta["mask_path"]).get_fdata(), dtype=np.int16)
    pred = np.asarray(nib.load(pred_path).get_fdata(), dtype=np.int16)
    return case_id, image, gt, pred


def _normalize_image(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    min_value = float(image.min())
    max_value = float(image.max())
    if max_value - min_value < 1e-8:
        return np.zeros_like(image, dtype=np.float32)
    return (image - min_value) / (max_value - min_value)


def _surface_mask(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask
    eroded = binary_erosion(mask, iterations=1)
    return np.logical_and(mask, np.logical_not(eroded))


def create_3d_mesh_html(
    model_name: str,
    case_id: Optional[str] = None,
    split: str = "test",
    output_path: Optional[Path] = None,
) -> Dict[str, str]:
    run_dir = model_run_dir(model_name)
    prediction_dir = run_dir / "predictions" / split
    pred_path = _find_case(prediction_dir, case_id)
    resolved_case_id, _image, gt, pred = _load_bundle(prediction_dir, pred_path)

    fig = go.Figure()

    for label, name in [(RV_LABEL, "RV"), (MYO_LABEL, "MYO"), (LV_LABEL, "LV")]:
        for mask_name, mask_array, opacity in [
            ("GT", gt == label, 0.18),
            ("Pred", pred == label, 0.45),
        ]:
            coords = np.argwhere(_surface_mask(mask_array))
            if coords.size == 0:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=coords[:, 1],
                    y=coords[:, 0],
                    z=coords[:, 2],
                    mode="markers",
                    marker=dict(size=2.2, color=LABEL_COLORS[label], opacity=opacity),
                    name=f"{name} {mask_name}",
                )
            )

    fig.update_layout(
        title=f"3D Surface Scatter | {model_name.upper()} | {resolved_case_id}",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    if output_path is None:
        output_path = run_dir / "visualizations_3d" / f"{resolved_case_id}_mesh.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return {
        "model": model_name,
        "case_id": resolved_case_id,
        "output_path": str(output_path),
    }


def create_triplanar_html(
    model_name: str,
    case_id: Optional[str] = None,
    split: str = "test",
    output_path: Optional[Path] = None,
) -> Dict[str, str]:
    run_dir = model_run_dir(model_name)
    prediction_dir = run_dir / "predictions" / split
    pred_path = _find_case(prediction_dir, case_id)
    resolved_case_id, image, gt, pred = _load_bundle(prediction_dir, pred_path)

    image = _normalize_image(image)
    center = tuple(int(s // 2) for s in image.shape)

    axial_idx = center[2]
    coronal_idx = center[1]
    sagittal_idx = center[0]

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            "Axial MRI", "Coronal MRI", "Sagittal MRI",
            "Axial Prediction", "Coronal Prediction", "Sagittal Prediction",
        ),
    )

    fig.add_trace(go.Image(z=(image[:, :, axial_idx] * 255).astype(np.uint8)), row=1, col=1)
    fig.add_trace(go.Image(z=(image[:, coronal_idx, :] * 255).astype(np.uint8)), row=1, col=2)
    fig.add_trace(go.Image(z=(image[sagittal_idx, :, :] * 255).astype(np.uint8)), row=1, col=3)

    axial_pred = pred[:, :, axial_idx].astype(np.uint8)
    coronal_pred = pred[:, coronal_idx, :].astype(np.uint8)
    sagittal_pred = pred[sagittal_idx, :, :].astype(np.uint8)

    fig.add_trace(go.Image(z=axial_pred), row=2, col=1)
    fig.add_trace(go.Image(z=coronal_pred), row=2, col=2)
    fig.add_trace(go.Image(z=sagittal_pred), row=2, col=3)

    fig.update_layout(
        title=f"Tri-planar View | {model_name.upper()} | {resolved_case_id}",
        margin=dict(l=10, r=10, b=10, t=50),
    )

    if output_path is None:
        output_path = run_dir / "visualizations_3d" / f"{resolved_case_id}_triplanar.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return {
        "model": model_name,
        "case_id": resolved_case_id,
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["cnn", "transformer", "segmamba"])
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--mode", choices=["mesh", "triplanar"], default="mesh")
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "mesh":
        result = create_3d_mesh_html(
            model_name=args.model,
            case_id=args.case_id,
            split=args.split,
            output_path=args.output_path,
        )
    else:
        result = create_triplanar_html(
            model_name=args.model,
            case_id=args.case_id,
            split=args.split,
            output_path=args.output_path,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

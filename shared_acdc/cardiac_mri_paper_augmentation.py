"""
Cardiac MRI augmentation inspired by:
"Cardiac MRI Segmentation With a Dilated CNN Incorporating Domain-Specific
Constraints".

This module implements the augmentation strategy described in the paper:
1. Intensity augmentation that reduces contrast between myocardium and LV cavity
   based on the Bhattacharyya distance between their intensity distributions.
2. Random rotation in [0, pi].
3. Zoom-in augmentation for ES images only, with scale <= 1.3.
4. Fallback rotation in [pi/4, 3pi/4] when the ROI required for geometric
   transforms cannot be computed.

The implementation targets the ACDC dataset label convention:
- 0: background
- 1: right ventricle
- 2: myocardium
- 3: left ventricle
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import math
import re

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "This module requires numpy. Install it with `pip install numpy`."
    ) from exc

try:
    from scipy import ndimage
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "This module requires scipy. Install it with `pip install scipy`."
    ) from exc


LV_LABEL = 3
MYO_LABEL = 2


def parse_acdc_info_cfg(info_cfg_path: str | Path) -> Dict[str, str]:
    """Parse an ACDC Info.cfg file into a simple dict."""
    result: Dict[str, str] = {}
    for line in Path(info_cfg_path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        result[key.strip()] = value.strip()
    return result


def infer_acdc_phase(image_path: str | Path, info_cfg_path: str | Path) -> Optional[str]:
    """
    Infer whether an ACDC frame is ED or ES from its filename and Info.cfg.

    Returns:
        "ED", "ES", or None if the frame number cannot be matched.
    """
    image_path = Path(image_path)
    match = re.search(r"_frame(\d+)", image_path.stem)
    if match is None:
        return None

    frame_number = int(match.group(1))
    info = parse_acdc_info_cfg(info_cfg_path)
    ed_frame = int(info["ED"])
    es_frame = int(info["ES"])

    if frame_number == ed_frame:
        return "ED"
    if frame_number == es_frame:
        return "ES"
    return None


def estimate_pdf(
    values: np.ndarray,
    bins: int = 64,
    value_range: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate a normalized histogram-based PDF."""
    if values.size == 0:
        raise ValueError("Cannot estimate a PDF from an empty array.")

    values = values.astype(np.float32, copy=False)
    if value_range is None:
        min_value = float(values.min())
        max_value = float(values.max())
        if math.isclose(min_value, max_value):
            max_value = min_value + 1e-6
        value_range = (min_value, max_value)

    hist, bin_edges = np.histogram(values, bins=bins, range=value_range, density=False)
    pdf = hist.astype(np.float64)
    pdf_sum = pdf.sum()
    if pdf_sum == 0:
        raise ValueError("PDF estimation failed because the histogram sum is zero.")
    pdf /= pdf_sum
    return pdf, bin_edges


def bhattacharyya_distance_from_pdfs(pdf_a: np.ndarray, pdf_b: np.ndarray) -> float:
    """Compute the Bhattacharyya distance between two discrete PDFs."""
    if pdf_a.shape != pdf_b.shape:
        raise ValueError("Both PDFs must use the same histogram bins.")

    bc = float(np.sum(np.sqrt(pdf_a * pdf_b)))
    bc = float(np.clip(bc, 1e-12, 1.0))
    return float(-np.log(bc))


def bhattacharyya_distance_from_regions(
    image: np.ndarray,
    mask: np.ndarray,
    myo_label: int = MYO_LABEL,
    lv_label: int = LV_LABEL,
    bins: int = 64,
) -> float:
    """Estimate the Bhattacharyya distance between myocardium and LV intensities."""
    myo_values = image[mask == myo_label]
    lv_values = image[mask == lv_label]

    if myo_values.size == 0 or lv_values.size == 0:
        raise ValueError("Both myocardium and LV regions must be present.")

    global_min = float(min(myo_values.min(), lv_values.min()))
    global_max = float(max(myo_values.max(), lv_values.max()))
    if math.isclose(global_min, global_max):
        global_max = global_min + 1e-6

    shared_range = (global_min, global_max)
    pdf_myo, _ = estimate_pdf(myo_values, bins=bins, value_range=shared_range)
    pdf_lv, _ = estimate_pdf(lv_values, bins=bins, value_range=shared_range)
    return bhattacharyya_distance_from_pdfs(pdf_myo, pdf_lv)


def _bounding_box_center(binary_mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Return the center of the 2D foreground bounding box."""
    coords = np.argwhere(binary_mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    center = (mins + maxs) / 2.0
    return float(center[0]), float(center[1])


def _shift_to_center(
    image: np.ndarray,
    center: Tuple[float, float],
    order: int,
    cval: float,
) -> np.ndarray:
    image_center = (np.array(image.shape[-2:]) - 1.0) / 2.0
    shift = image_center - np.asarray(center, dtype=np.float32)
    return ndimage.shift(image, shift=tuple(shift), order=order, mode="constant", cval=cval)


def _zoom_keep_size(
    image: np.ndarray,
    scale: float,
    order: int,
    cval: float,
) -> np.ndarray:
    if math.isclose(scale, 1.0):
        return image.copy()

    zoomed = ndimage.zoom(image, zoom=scale, order=order)
    output_shape = np.array(image.shape[-2:], dtype=np.int32)
    zoomed_shape = np.array(zoomed.shape[-2:], dtype=np.int32)

    if np.all(zoomed_shape >= output_shape):
        start = ((zoomed_shape - output_shape) // 2).astype(np.int32)
        end = start + output_shape
        return zoomed[start[0] : end[0], start[1] : end[1]]

    result = np.full(tuple(output_shape), cval, dtype=zoomed.dtype)
    start = ((output_shape - zoomed_shape) // 2).astype(np.int32)
    end = start + zoomed_shape
    result[start[0] : end[0], start[1] : end[1]] = zoomed
    return result


def apply_geometric_transform(
    image: np.ndarray,
    mask: np.ndarray,
    angle_rad: float,
    scale: float = 1.0,
    roi_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply rotation and isotropic zoom while preserving image size.

    The transform is centered on the ROI bounding box center when available.
    """
    if image.shape != mask.shape:
        raise ValueError("Image and mask must have the same shape.")
    if image.ndim != 2:
        raise ValueError("This function expects 2D arrays.")

    roi = mask > 0 if roi_mask is None else roi_mask.astype(bool)
    roi_center = _bounding_box_center(roi)

    working_image = image.astype(np.float32, copy=True)
    working_mask = mask.astype(np.int16, copy=True)

    if roi_center is not None:
        working_image = _shift_to_center(working_image, roi_center, order=1, cval=float(image.min()))
        working_mask = _shift_to_center(working_mask, roi_center, order=0, cval=0)

    if not math.isclose(scale, 1.0):
        working_image = _zoom_keep_size(working_image, scale=scale, order=1, cval=float(image.min()))
        working_mask = _zoom_keep_size(working_mask, scale=scale, order=0, cval=0)

    angle_deg = math.degrees(angle_rad)
    rotated_image = ndimage.rotate(
        working_image,
        angle=angle_deg,
        reshape=False,
        order=1,
        mode="constant",
        cval=float(image.min()),
    )
    rotated_mask = ndimage.rotate(
        working_mask,
        angle=angle_deg,
        reshape=False,
        order=0,
        mode="constant",
        cval=0,
    )
    return rotated_image.astype(np.float32), rotated_mask.astype(mask.dtype)


@dataclass
class PaperAugmentationParams:
    hist_bins: int = 64
    v_mean: float = 0.1
    v_std: float = 0.02
    w_max: float = 0.05
    es_zoom_max: float = 1.3
    enable_noise: bool = True
    enable_rotation: bool = True
    enable_scale: bool = True
    myo_label: int = MYO_LABEL
    lv_label: int = LV_LABEL


class CardiacMRIPaperAugmentor:
    """Augmentor matching the paper's domain-specific cardiac MRI strategy."""

    def __init__(
        self,
        params: Optional[PaperAugmentationParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.params = params or PaperAugmentationParams()
        self.rng = np.random.default_rng(seed)

    def _sample_v(self) -> float:
        value = self.rng.normal(self.params.v_mean, self.params.v_std)
        return float(max(0.0, value))

    def _sample_w(self, size: int) -> np.ndarray:
        if not self.params.enable_noise:
            return np.zeros(size, dtype=np.float32)
        return self.rng.uniform(-self.params.w_max, self.params.w_max, size=size).astype(
            np.float32
        )

    def intensity_augment(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Reduce the contrast between myocardium and LV cavity intensities.

        LV pixels are multiplied by:
            (1 - d_B * V + W)
        MYO pixels are multiplied by:
            (1 + d_B * V + W)
        """
        if image.shape != mask.shape:
            raise ValueError("Image and mask must have the same shape.")
        if image.ndim != 2:
            raise ValueError("Intensity augmentation expects 2D arrays.")

        lv_region = mask == self.params.lv_label
        myo_region = mask == self.params.myo_label

        if lv_region.sum() == 0 or myo_region.sum() == 0:
            return image.astype(np.float32, copy=True), {
                "applied": 0.0,
                "bhattacharyya_distance": 0.0,
                "v": 0.0,
            }

        d_b = bhattacharyya_distance_from_regions(
            image=image,
            mask=mask,
            myo_label=self.params.myo_label,
            lv_label=self.params.lv_label,
            bins=self.params.hist_bins,
        )
        v = self._sample_v()

        augmented = image.astype(np.float32, copy=True)

        lv_noise = self._sample_w(int(lv_region.sum()))
        myo_noise = self._sample_w(int(myo_region.sum()))

        lv_scale = (1.0 - d_b * v) + lv_noise
        myo_scale = (1.0 + d_b * v) + myo_noise

        augmented[lv_region] = augmented[lv_region] * lv_scale
        augmented[myo_region] = augmented[myo_region] * myo_scale

        return augmented, {
            "applied": 1.0,
            "bhattacharyya_distance": float(d_b),
            "v": float(v),
        }

    def _choose_angle_and_scale(
        self,
        has_roi: bool,
        phase: Optional[str],
    ) -> Tuple[float, float]:
        if not has_roi:
            angle = float(self.rng.uniform(math.pi / 4.0, 3.0 * math.pi / 4.0))
            return angle, 1.0

        angle = float(self.rng.uniform(0.0, math.pi)) if self.params.enable_rotation else 0.0

        scale = 1.0
        if self.params.enable_scale and phase == "ES":
            scale = float(self.rng.uniform(1.0, self.params.es_zoom_max))
        return angle, scale

    def augment(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        phase: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Apply the complete augmentation pipeline to a 2D cardiac MR slice.

        Args:
            image: 2D image array.
            mask: 2D segmentation mask.
            phase: "ED", "ES", or None.
        """
        if image.shape != mask.shape:
            raise ValueError("Image and mask must have the same shape.")
        if image.ndim != 2:
            raise ValueError("This augmentor expects 2D slices.")

        augmented_image, stats = self.intensity_augment(image=image, mask=mask)

        roi_mask = mask > 0
        has_roi = bool(np.any(roi_mask))
        angle_rad, scale = self._choose_angle_and_scale(has_roi=has_roi, phase=phase)

        geometric_image, geometric_mask = apply_geometric_transform(
            image=augmented_image,
            mask=mask,
            angle_rad=angle_rad,
            scale=scale,
            roi_mask=roi_mask,
        )

        stats.update(
            {
                "angle_rad": float(angle_rad),
                "angle_deg": float(math.degrees(angle_rad)),
                "scale": float(scale),
                "phase_is_es": 1.0 if phase == "ES" else 0.0,
                "used_roi": 1.0 if has_roi else 0.0,
            }
        )
        return geometric_image, geometric_mask, stats


def augment_acdc_slice(
    image: np.ndarray,
    mask: np.ndarray,
    image_path: str | Path,
    info_cfg_path: str | Path,
    seed: Optional[int] = None,
    params: Optional[PaperAugmentationParams] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Convenience wrapper for a single ACDC slice."""
    phase = infer_acdc_phase(image_path=image_path, info_cfg_path=info_cfg_path)
    augmentor = CardiacMRIPaperAugmentor(params=params, seed=seed)
    return augmentor.augment(image=image, mask=mask, phase=phase)


__all__ = [
    "CardiacMRIPaperAugmentor",
    "LV_LABEL",
    "MYO_LABEL",
    "PaperAugmentationParams",
    "apply_geometric_transform",
    "augment_acdc_slice",
    "bhattacharyya_distance_from_pdfs",
    "bhattacharyya_distance_from_regions",
    "estimate_pdf",
    "infer_acdc_phase",
    "parse_acdc_info_cfg",
]

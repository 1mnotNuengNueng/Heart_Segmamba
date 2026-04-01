from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from shared_acdc.cardiac_mri_paper_augmentation import (
    CardiacMRIPaperAugmentor,
    PaperAugmentationParams,
)
from .settings import SHARED_PREPROCESSED_DIR


class PreprocessedACDCDataset(Dataset):
    def __init__(
        self,
        split: str,
        root_dir: Path = SHARED_PREPROCESSED_DIR,
        augment: bool = False,
        augmentation_params: Optional[PaperAugmentationParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.files: List[Path] = sorted((self.root_dir / split).glob("*.npz"))
        self.augment = augment
        self.seed = 0 if seed is None else seed
        self.augmentation_params = augmentation_params or PaperAugmentationParams()

    def _augment_volume(
        self,
        image: np.ndarray,
        label: np.ndarray,
        phase: Optional[str],
        index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        augmentor = CardiacMRIPaperAugmentor(
            params=self.augmentation_params,
            seed=self.seed + index,
        )

        image_3d = image[0]
        aug_image = np.empty_like(image_3d, dtype=np.float32)
        aug_label = np.empty_like(label, dtype=np.int64)

        for slice_idx in range(image_3d.shape[0]):
            img_slice = image_3d[slice_idx]
            lbl_slice = label[slice_idx]
            out_img, out_lbl, _ = augmentor.augment(
                image=img_slice,
                mask=lbl_slice,
                phase=phase,
            )
            aug_image[slice_idx] = out_img
            aug_label[slice_idx] = out_lbl

        return aug_image[None], aug_label

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, object]:
        npz_path = self.files[index]
        payload = np.load(npz_path)
        meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
        image_np = payload["image"].astype(np.float32)
        label_np = payload["label"].astype(np.int64)

        if self.augment:
            image_np, label_np = self._augment_volume(
                image=image_np,
                label=label_np,
                phase=meta.get("phase"),
                index=index,
            )

        image = torch.from_numpy(image_np)
        label = torch.from_numpy(label_np)
        return {
            "image": image,
            "label": label,
            "meta": meta,
        }


def create_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

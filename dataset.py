"""Dataset loaders and augmentations for LayerRef-OCTA.

Normalization convention:
  - CNN stream: 8-channel [0, 1] projection stack (3 depth slabs + ILM-BM).
  - DINO stream: per-slab 3-channel [0, 1] tensor [OCT, 1 - OCTA, avg].
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.transform import rotate
from torch.utils.data import Dataset

OCT_LAYER_DIRS = ['OCT_ILM_IPL', 'OCT_IPL_RPE', 'OCT_RPE_BM']
OCTA_LAYER_DIRS = ['OCTA_ILM_IPL', 'OCTA_IPL_RPE', 'OCTA_RPE_BM']
CNN_DIRS = [
    'OCT_ILM_IPL', 'OCT_IPL_RPE', 'OCT_RPE_BM', 'OCT_ILM_BM',
    'OCTA_ILM_IPL', 'OCTA_IPL_RPE', 'OCTA_RPE_BM', 'OCTA_ILM_BM',
]
GT_DIR = 'GT_MultiTask'
IMAGE_EXTS = ('.bmp', '.png', '.tif', '.tiff')

SLAB_CONFIGS = {
    2: {
        'oct_dirs': ['OCT_ILM_IPL', 'OCT_IPL_RPE'],
        'octa_dirs': ['OCTA_ILM_IPL', 'OCTA_IPL_RPE'],
        'cnn_dirs': ['OCT_ILM_IPL', 'OCT_IPL_RPE', 'OCTA_ILM_IPL', 'OCTA_IPL_RPE'],
        'dino_layers': 2,
        'cnn_channels': 4,
    },
    3: {
        'oct_dirs': ['OCT_ILM_IPL', 'OCT_IPL_RPE', 'OCT_RPE_BM'],
        'octa_dirs': ['OCTA_ILM_IPL', 'OCTA_IPL_RPE', 'OCTA_RPE_BM'],
        'cnn_dirs': [
            'OCT_ILM_IPL', 'OCT_IPL_RPE', 'OCT_RPE_BM',
            'OCTA_ILM_IPL', 'OCTA_IPL_RPE', 'OCTA_RPE_BM',
        ],
        'dino_layers': 3,
        'cnn_channels': 6,
    },
    4: {
        'oct_dirs': ['OCT_ILM_IPL', 'OCT_IPL_RPE', 'OCT_RPE_BM'],
        'octa_dirs': ['OCTA_ILM_IPL', 'OCTA_IPL_RPE', 'OCTA_RPE_BM'],
        'cnn_dirs': CNN_DIRS,
        'dino_layers': 3,
        'cnn_channels': 8,
    },
}


def build_dino_input(oct_01: np.ndarray, octa_01: np.ndarray) -> np.ndarray:
    """Build 3-channel DINO input [OCT, 1 - OCTA, (OCT + 1 - OCTA) / 2]."""
    inv = np.float32(1.0) - octa_01
    avg = np.float32(0.5) * (oct_01 + inv)
    return np.stack([oct_01, inv, avg], axis=0).astype(np.float32)


def build_dual_inputs(
    data01: np.ndarray, n_slabs: int = 4
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Convert normalized (C, H, W) array into (cnn_tensor, [x_1, ..., x_K])."""
    assert n_slabs in SLAB_CONFIGS, f'n_slabs must be in {list(SLAB_CONFIGS)}, got {n_slabs}'
    cfg = SLAB_CONFIGS[n_slabs]
    d01 = np.clip(np.asarray(data01, dtype=np.float32), 0.0, 1.0)
    xs = [
        torch.from_numpy(
            np.ascontiguousarray(build_dino_input(d01[k], d01[n_slabs + k]))
        ).float()
        for k in range(cfg['dino_layers'])
    ]
    cnn = torch.from_numpy(np.ascontiguousarray(d01)).float()
    return cnn, xs


def build_dual_inputs_u8(
    raw_255: np.ndarray, n_slabs: int = 4
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Convert uint8/0-255 (C, H, W) array into (cnn_tensor, [x_1, ..., x_K])."""
    return build_dual_inputs(np.asarray(raw_255, dtype=np.float32) / 255.0, n_slabs=n_slabs)


def _load_gray(path: str, size: int, is_label: bool = False) -> np.ndarray:
    img = None
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except Exception:
        pass
    if img is None:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Failed to read image: {path}')
    if img.shape != (size, size):
        interp = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
        img = cv2.resize(img, (size, size), interpolation=interp)
    return img.astype(np.float32)


def _scan_layer_root(root: str, layer_dirs: list[str]) -> dict[str, dict[str, str]]:
    """Return sorted sample stems present in every required layer directory."""
    per_dir: dict[str, dict[str, str]] = {}
    for d in layer_dirs:
        full_dir = os.path.join(root, d)
        if not os.path.isdir(full_dir):
            per_dir[d] = {}
            continue
        per_dir[d] = {
            os.path.splitext(f)[0]: os.path.join(full_dir, f)
            for f in sorted(os.listdir(full_dir))
            if f.lower().endswith(IMAGE_EXTS)
        }
    common_ids = set.intersection(*(set(v) for v in per_dir.values())) if per_dir else set()
    return {
        sid: {'id': sid, **{d: per_dir[d][sid] for d in layer_dirs}}
        for sid in sorted(common_ids)
    }


class PretrainDataset(Dataset):
    """Dataset for Stages 1 and 2 returning (x_1, ..., x_K, sample_id)."""

    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        train_count: int = 200,
        extra_unlabeled_dir: str | None = None,
        data_size: int = 400,
        oversample: int = 1,
        num_layers: int = 3,
    ):
        assert split in ('train', 'test'), f'split must be train or test, got {split}'
        assert num_layers in (2, 3), f'num_layers must be 2 or 3, got {num_layers}'
        self.data_size = data_size
        self.is_augment = split == 'train'
        self.oversample = oversample if self.is_augment else 1
        self.num_layers = num_layers
        self.oct_dirs = OCT_LAYER_DIRS[:num_layers]
        self.octa_dirs = OCTA_LAYER_DIRS[:num_layers]
        layer_dirs = self.oct_dirs + self.octa_dirs

        primary = _scan_layer_root(data_root, layer_dirs)
        all_ids = sorted(primary.keys())
        if split == 'train':
            selected = all_ids[:train_count]
            self.samples = [primary[sid] for sid in selected]
            self.n_primary = len(selected)
            self.n_extra = 0
            if extra_unlabeled_dir:
                extra = _scan_layer_root(extra_unlabeled_dir, layer_dirs)
                for sid in sorted(extra.keys()):
                    self.samples.append(extra[sid])
                self.n_extra = len(extra)
            print(
                f'PretrainDataset({num_layers} slabs) train: '
                f'primary={self.n_primary}, extra_unlabeled={self.n_extra}, '
                f'total={len(self.samples)}'
            )
        else:
            selected = all_ids[train_count:]
            self.samples = [primary[sid] for sid in selected]
            self.n_primary = len(selected)
            self.n_extra = 0
            print(f'PretrainDataset({num_layers} slabs) test: {len(self.samples)}')

    def __len__(self) -> int:
        return len(self.samples) * self.oversample

    def _augment(self, raw01: np.ndarray) -> np.ndarray:
        if np.random.random() < 0.5:
            raw01 = np.flip(raw01, axis=2).copy()
        if np.random.random() < 0.5:
            raw01 = np.flip(raw01, axis=1).copy()
        if np.random.random() < 0.3:
            sigma = np.random.uniform(1.0, 3.0) / 255.0
            raw01 = np.clip(raw01 + np.random.normal(0.0, sigma, raw01.shape), 0.0, 1.0)
        if np.random.random() < 0.3:
            raw01 = np.clip(raw01 * np.random.uniform(0.9, 1.1), 0.0, 1.0)
        return raw01.astype(np.float32)

    def __getitem__(self, index: int):
        sample = self.samples[index % len(self.samples)]
        num_slabs = self.num_layers
        raw01 = np.zeros((2 * num_slabs, self.data_size, self.data_size), np.float32)
        for k in range(num_slabs):
            raw01[k] = _load_gray(sample[self.oct_dirs[k]], self.data_size) / 255.0
            raw01[num_slabs + k] = _load_gray(sample[self.octa_dirs[k]], self.data_size) / 255.0
        if self.is_augment:
            raw01 = self._augment(raw01)
        inputs = [build_dino_input(raw01[k], raw01[num_slabs + k]) for k in range(num_slabs)]
        return tuple(torch.from_numpy(np.ascontiguousarray(x)).float() for x in inputs) + (
            sample['id'],
        )


class SegJointAugmentation:
    """Photometric jitter and synchronized geometric transforms for dual streams."""

    def __call__(
        self, data01: np.ndarray, label: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if np.random.random() < 0.4:
            data01 = np.clip(data01 * np.float32(np.random.uniform(0.8, 1.2)), 0.0, 1.0)
        if np.random.random() < 0.3:
            sigma = np.random.uniform(1.0, 5.0) / 255.0
            data01 = np.clip(
                data01 + np.random.normal(0.0, sigma, data01.shape).astype(np.float32),
                0.0,
                1.0,
            )

        cnn_01 = data01.astype(np.float32, copy=True)
        dino_01 = data01.astype(np.float32, copy=True)

        if np.random.random() < 0.5:
            angle = np.random.uniform(-20.0, 20.0)
            for c in range(cnn_01.shape[0]):
                cnn_01[c] = rotate(
                    cnn_01[c], angle, order=1, preserve_range=True,
                    mode='constant', cval=0.0, clip=False,
                )
                dino_01[c] = rotate(
                    dino_01[c], angle, order=1, preserve_range=True,
                    mode='reflect', clip=False,
                )
            label = rotate(
                label, angle, order=0, preserve_range=True,
                mode='constant', cval=0.0, clip=False,
            )
        if np.random.random() < 0.5:
            cnn_01 = np.flip(cnn_01, axis=2).copy()
            dino_01 = np.flip(dino_01, axis=2).copy()
            label = np.flip(label, axis=1).copy()
        if np.random.random() < 0.5:
            cnn_01 = np.flip(cnn_01, axis=1).copy()
            dino_01 = np.flip(dino_01, axis=1).copy()
            label = np.flip(label, axis=0).copy()
        if np.random.random() < 0.3:
            shear = np.random.uniform(-0.15, 0.15)
            h, w = cnn_01.shape[1], cnn_01.shape[2]
            mat = cv2.getAffineTransform(
                np.float32([[0, 0], [w, 0], [0, h]]),
                np.float32([[0, 0], [w, 0], [shear * w, h]]),
            )
            for c in range(cnn_01.shape[0]):
                cnn_01[c] = cv2.warpAffine(
                    cnn_01[c], mat, (w, h), flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                )
                dino_01[c] = cv2.warpAffine(
                    dino_01[c], mat, (w, h), flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            label = cv2.warpAffine(
                label, mat, (w, h), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        if np.random.random() < 0.3:
            h, w = cnn_01.shape[1], cnn_01.shape[2]
            dx = gaussian_filter(np.random.randn(h, w) * 50.0, 5.0)
            dy = gaussian_filter(np.random.randn(h, w) * 50.0, 5.0)
            y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            coords = [np.reshape(y + dy, (-1,)), np.reshape(x + dx, (-1,))]
            for c in range(cnn_01.shape[0]):
                cnn_01[c] = map_coordinates(
                    cnn_01[c], coords, order=1, mode='constant', cval=0.0
                ).reshape(h, w)
                dino_01[c] = map_coordinates(
                    dino_01[c], coords, order=1, mode='reflect'
                ).reshape(h, w)
            label = map_coordinates(
                label, coords, order=0, mode='constant', cval=0.0
            ).reshape(h, w)

        dino_01 = np.clip(dino_01, 0.0, 1.0)
        return cnn_01.astype(np.float32), dino_01.astype(np.float32), label.astype(np.int64)


class SegDataset(Dataset):
    """Labeled OCTA-500 segmentation dataset for Stage 3."""

    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        train_count: int = 200,
        data_size: int = 400,
        oversample: int = 3,
        n_slabs: int = 4,
    ):
        assert split in ('train', 'test'), f'split must be train or test, got {split}'
        assert n_slabs in SLAB_CONFIGS, f'n_slabs must be in {list(SLAB_CONFIGS)}, got {n_slabs}'
        cfg = SLAB_CONFIGS[n_slabs]
        self.n_slabs = n_slabs
        self.cnn_dirs = cfg['cnn_dirs']
        self.dino_layers = cfg['dino_layers']
        self.cnn_channels = cfg['cnn_channels']
        self.data_size = data_size
        self.is_augment = split == 'train'
        self.oversample = oversample if self.is_augment else 1

        gt_dir = os.path.join(data_root, GT_DIR)
        files = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(IMAGE_EXTS))
        files = files[:train_count] if split == 'train' else files[train_count:]
        self.samples = []
        for fname in files:
            paths = {d: os.path.join(data_root, d, fname) for d in self.cnn_dirs}
            if not all(os.path.exists(p) for p in paths.values()):
                continue
            paths[GT_DIR] = os.path.join(gt_dir, fname)
            self.samples.append(paths)
        self.augmentation = SegJointAugmentation() if self.is_augment else None
        print(f'SegDataset({n_slabs} slabs, {self.cnn_channels}ch) {split}: {len(self.samples)}')

    def __len__(self) -> int:
        return len(self.samples) * self.oversample

    def __getitem__(self, index: int):
        sample = self.samples[index % len(self.samples)]
        data01 = np.zeros((self.cnn_channels, self.data_size, self.data_size), np.float32)
        for i, d in enumerate(self.cnn_dirs):
            data01[i] = _load_gray(sample[d], self.data_size) / 255.0
        label = _load_gray(sample[GT_DIR], self.data_size, is_label=True)

        if self.is_augment and self.augmentation is not None:
            cnn_01, dino_01, label = self.augmentation(data01, label)
        else:
            cnn_01 = data01
            dino_01 = data01

        # Remap OCTA-500 GT_MultiTask classes:
        # 0: background, 1: capillary, 2/3: artery/vein -> 2 (merged AV), 4: FAZ -> 3
        label = label.copy()
        label[label == 3] = 2
        label[label == 4] = 3

        inputs = [
            build_dino_input(dino_01[k], dino_01[self.n_slabs + k])
            for k in range(self.dino_layers)
        ]
        cnn = torch.from_numpy(np.ascontiguousarray(cnn_01)).float()
        xs = [torch.from_numpy(np.ascontiguousarray(x)).float() for x in inputs]
        gt = torch.from_numpy(np.ascontiguousarray(label.astype(np.int64)))
        return (cnn,) + tuple(xs) + (gt,)

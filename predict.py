"""Single-pass inference script for LayerRef-OCTA."""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataset import CNN_DIRS, IMAGE_EXTS, build_dual_inputs
from model import LayerRefOCTA

COLOR_MAP = {
    0: (15, 32, 53),      # Background
    1: (171, 165, 143),   # Capillary
    2: (215, 25, 28),     # AV
    3: (166, 217, 106),   # FAZ
}


def _imread_gray(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Failed to read image: {path}')
    return img


def _find_by_stem(directory: str, stem: str) -> str:
    for ext in IMAGE_EXTS:
        cand = os.path.join(directory, f'{stem}{ext}')
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f'No image found for stem {stem!r} in {directory}')


def load_8ch_01(input_dir: str, stem: str, size: int = 400) -> np.ndarray:
    """Load an 8-channel OCT/OCTA stack normalized to [0, 1]."""
    arr = np.zeros((len(CNN_DIRS), size, size), dtype=np.float32)
    for i, subdir in enumerate(CNN_DIRS):
        img_path = _find_by_stem(os.path.join(input_dir, subdir), stem)
        img = _imread_gray(img_path)
        if img.shape != (size, size):
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        arr[i] = img.astype(np.float32) / 255.0
    return arr


def load_model(
    ckpt_path: str,
    dino_ckpt: str,
    device: torch.device,
    dinov3_repo: str | None = None,
) -> LayerRefOCTA:
    """Load LayerRef-OCTA checkpoint (no Stage 1 SharedAdapter required)."""
    for p in (ckpt_path, dino_ckpt):
        if not p or not os.path.isfile(p):
            raise FileNotFoundError(f'Missing checkpoint: {p!r}')
    model = LayerRefOCTA(
        dino_ckpt=dino_ckpt, stage2_ckpt=None, dinov3_repo=dinov3_repo
    )
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ck.get('model_state_dict', ck)
    model.load_state_dict_no_backbone(sd)
    return model.to(device).eval()


@torch.no_grad()
def predict_one(
    model: LayerRefOCTA,
    img01: np.ndarray,
    device: torch.device,
    out_size: int = 400,
) -> np.ndarray:
    """Run a single forward pass and return a uint8 class mask."""
    cnn, xs = build_dual_inputs(img01, n_slabs=4)
    logits = model(cnn.unsqueeze(0).to(device), *[x.unsqueeze(0).to(device) for x in xs])
    mask = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    if out_size != mask.shape[0]:
        mask = cv2.resize(mask, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    return mask


def save_outputs(mask: np.ndarray, stem: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    color = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, rgb in COLOR_MAP.items():
        color[mask == cls] = rgb
    ok1, buf1 = cv2.imencode('.png', mask)
    ok2, buf2 = cv2.imencode('.png', cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
    assert ok1 and ok2, f'Failed to encode outputs for {stem}'
    buf1.tofile(os.path.join(out_dir, f'{stem}_mask.png'))
    buf2.tofile(os.path.join(out_dir, f'{stem}_pred.png'))


def main() -> None:
    ap = argparse.ArgumentParser(description='Run single-pass LayerRef-OCTA inference.')
    ap.add_argument('--ckpt', required=True, help='Path to Stage 3 checkpoint.')
    ap.add_argument('--input_dir', required=True, help='Root with 8 OCT/OCTA subdirectories.')
    ap.add_argument('--output_dir', required=True, help='Directory to save mask PNGs.')
    ap.add_argument('--dino_ckpt', default=os.environ.get('DINO_CKPT', ''))
    ap.add_argument('--dinov3_repo', default=os.environ.get('DINOV3_REPO', None))
    ap.add_argument('--img_size', type=int, default=400)
    ap.add_argument('--out_size', type=int, default=400)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, args.dino_ckpt, device, dinov3_repo=args.dinov3_repo)

    anchor_dir = os.path.join(args.input_dir, 'OCTA_ILM_IPL')
    fnames = sorted(f for f in os.listdir(anchor_dir) if f.lower().endswith(IMAGE_EXTS))
    for i, fn in enumerate(fnames, 1):
        stem = os.path.splitext(fn)[0]
        img01 = load_8ch_01(args.input_dir, stem, size=args.img_size)
        mask = predict_one(model, img01, device, out_size=args.out_size)
        save_outputs(mask, stem, args.output_dir)
        if i % 20 == 0 or i == len(fnames):
            print(f'Predicted {i}/{len(fnames)}', flush=True)


if __name__ == '__main__':
    main()

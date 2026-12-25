# LayerRef-OCTA: Depth-Specific Representation Learning for Retinal Vessel Segmentation

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Task-OCTA%20Segmentation-blue" alt="Task">
  <img src="https://img.shields.io/badge/Backbone-DINOv3%20ViT--B%2F16-green" alt="Backbone">
</p>

Official PyTorch implementation of **LayerRef-OCTA**, a three-stage depth-specific representation disentanglement framework for four-class retinal vessel and FAZ segmentation (background, capillaries, merged artery/vein, and FAZ) from multi-depth stratified 2D OCT/OCTA projections.

### Key Highlights
- **Staged Shared–Specific Disentanglement**: Leverages within-eye cross-slab correspondence to anchor a depth-invariant shared reference ($\mathbf{Z}$) before distilling orthogonal, slab-discriminative depth-specific priors ($\mathbf{P}$) from a frozen DINOv3 ViT-B/16 encoder.
- **Depth-Prior-Guided Dual-Stream Fusion**: Discards $E_s$ and pretraining heads in Stage 3, integrating frozen priors via Seg Adapter, Multi-Scale Gated Residual Guidance (MSG), Adaptive Layer Fusion (ALF), and cross-attention into an `InstanceNorm2d` CNN.
- **Cross-Device Generalization**: Achieves strong zero-shot generalization on unseen scanners without clinical labels during segmentation training (97.27M total / 10.56M trainable parameters at inference).

---

## Dataset Showcase

Supplementary multi-dataset visualization (complementing the 10-page manuscript), showing **6 representative scans**—two each from **OCTA-500 6M**, **Dataset A**, and **Dataset B**—across all eight input projection channels (`OCT` and `OCTA` over `ILM-IPL`, `IPL-RPE`, `RPE-BM`, and `ILM-BM`).

<p align="center">
  <img src="assets/dataset_samples.png" width="100%" alt="Dataset showcase: two representative scans each from OCTA-500 6M, Dataset A, and Dataset B across eight OCT/OCTA projection channels.">
</p>

<p align="center">
  <em>Top to bottom: OCTA-500 6M (rows 1–2), Dataset A (rows 3–4), and Dataset B (rows 5–6). Left four columns: structural OCT projections; right four columns: angiographic OCTA projections.</em>
</p>

---

## Main Quantitative Results

Summary of **LayerRef-OCTA** performance across the three evaluation cohorts (pooled metrics, %):

| Cohort | mIoU | mDice | clDice | Cap Dice | AV Dice | FAZ Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OCTA-500 6M (100 test) | **79.15** | **88.20** | **86.68** | **80.91** | **88.79** | **91.27** |
| Dataset A (held-out) | **75.34** | **85.58** | **86.72** | **78.42** | **85.61** | **95.48** |
| Dataset B (external) | **84.48** | **91.52** | **90.24** | **87.13** | **92.48** | **91.99** |

---

## Requirements

```bash
pip install -r requirements.txt
```

Clone the official DINOv3 repository and download the `dinov3_vitb16_pretrain_lvd1689m` weights, then export:

```bash
export DINOV3_REPO=/path/to/dinov3
export DINO_CKPT=/path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
export OCTA500_ROOT="/path/to/OCTA_6mm/Projection Maps"
```

## Dataset Layout

`--data_root` should follow the standard OCTA-500 6M `Projection Maps` layout:

```text
Projection Maps/
├── OCT_ILM_IPL/
├── OCT_IPL_RPE/
├── OCT_RPE_BM/
├── OCT_ILM_BM/
├── OCTA_ILM_IPL/
├── OCTA_IPL_RPE/
├── OCTA_RPE_BM/
├── OCTA_ILM_BM/
└── GT_MultiTask/   # 0: BG, 1: Cap, 2/3: Artery/Vein (merged to 2), 4: FAZ (remapped to 3)
```

For Stages 1 and 2, an optional `--extra_unlabeled_dir` can be passed containing the six slab subdirectories (`OCT_ILM_IPL`, `OCT_IPL_RPE`, `OCT_RPE_BM`, `OCTA_ILM_IPL`, `OCTA_IPL_RPE`, `OCTA_RPE_BM`) with matching filename stems.

## Training

Runs the three-stage protocol (200 training / 100 test split, evaluated on the final checkpoint without early stopping on the test set):

```bash
python train.py \
  --data_root "$OCTA500_ROOT" \
  --dino_ckpt "$DINO_CKPT" \
  --dinov3_repo "$DINOV3_REPO" \
  --out_dir ./results \
  --seed 42
```

To include additional unlabeled 3-slab scans in Stages 1–2 pretraining:

```bash
python train.py \
  --data_root "$OCTA500_ROOT" \
  --extra_unlabeled_dir /path/to/extra_unlabeled \
  --dino_ckpt "$DINO_CKPT" \
  --dinov3_repo "$DINOV3_REPO" \
  --out_dir ./results \
  --seed 42
```

## Inference

Single-pass inference (no Stage 1 `SharedAdapter` required):

```bash
python predict.py \
  --ckpt ./results/stage3/layerref_octa_final.pth \
  --input_dir "$OCTA500_ROOT" \
  --output_dir ./preds \
  --dino_ckpt "$DINO_CKPT" \
  --dinov3_repo "$DINOV3_REPO"
```

## Code-to-Paper Mapping (Section III)

| Module / Function | Paper Symbol / Section |
| :--- | :--- |
| `DINOv3Encoder` | Frozen backbone $\mathcal{E}_{\mathrm{DINO}}$ |
| `SharedAdapter`, `SpecificAdapter` | $E_s$, $E_p$ (Eq. 1) |
| `CrossLayerPredictor`, `ReconDecoder`, `SlabClassifier` | $\psi$, $r$, $\phi$ (Eqs. 4–5; discarded in Stage 3) |
| `align_loss`, `pred_loss`, `var_reg`, `stage1_loss` | $\mathcal{J}_{\mathrm{align}}$, $\mathcal{J}_{\mathrm{pred}}$, $\mathcal{R}_{\mathrm{var}}$ (Eqs. 2–4) |
| `recon_loss`, `slab_ce_loss`, `orth_reg`, `div_reg`, `stage2_loss` | $\mathcal{D}_{\mathrm{rec}}$, $\mathcal{H}_{\mathrm{slab}}$, $\Omega_{\mathrm{orth}}$, $\Omega_{\mathrm{div}}$ (Eqs. 5–7) |
| `SegAdapter` | Seg Adapter (Eq. 8) |
| `MultiScaleGuidance` | MSG (Eq. 9) |
| `AdaptiveLayerFusion` | ALF (Eq. 10) |
| `CrossAttnFusion`, `EarlyDecoderFusion` | $25\times25$ cross-attention & $50\times50$ EDF |
| `dice_loss`, `gate_reg`, `stage3_loss` | $\mathcal{L}_{\mathrm{Dice}}$, $\Omega_{\mathrm{gate}}$, $\mathcal{L}_{\mathrm{s3}}$ (Eq. 11) |
| `LayerRefOCTA` | Full Stage 3 segmentation network (97.27M total / 10.56M trainable) |

## Citation

If you find this repository helpful, please cite our paper (BibTeX to be updated upon publication):

```bibtex
@article{layerref_octa,
  title   = {LayerRef-OCTA: Depth-Specific Representation Learning for Retinal Vessel Segmentation},
  author  = {Anonymous Authors},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026}
}
```

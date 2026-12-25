"""Three-stage training pipeline for LayerRef-OCTA (Stages 1 -> 2 -> 3).

Protocol aligned with Section IV of the paper:
  - OCTA-500 6M split: 200 training subjects / 100 test subjects.
  - Stage 1: 50 epochs, bs=4, AdamW lr 1e-4 -> 1e-6, wd=1e-4.
  - Stage 2: 50 epochs, bs=4, AdamW lr 1e-4 -> 1e-6, wd=1e-4 (SharedAdapter frozen).
  - Stage 3: 120 epochs, bs=2, AdamW lr 1e-3 -> 1e-5, wd=0.05 (DINOv3 & SpecificAdapter
    frozen; SharedAdapter discarded).
  - No early stopping or checkpoint selection on the test split.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataset import PretrainDataset, SegDataset
from loss import dice_loss, stage1_loss, stage2_loss, stage3_loss
from metrics import SegmentationMeter
from model import (
    CrossLayerPredictor,
    DINOv3Encoder,
    LayerRefOCTA,
    ReconDecoder,
    SharedAdapter,
    SlabClassifier,
    SpecificAdapter,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_backbone(dino_ckpt: str, dinov3_repo: str | None, device: str) -> DINOv3Encoder:
    if not dino_ckpt or not os.path.isfile(dino_ckpt):
        raise FileNotFoundError(
            f'DINOv3 checkpoint not found: {dino_ckpt!r}. Pass --dino_ckpt or set DINO_CKPT.'
        )
    backbone = DINOv3Encoder(768, 12, 12, dinov3_repo=dinov3_repo)
    backbone.load_pretrained(dino_ckpt)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone.to(device).eval()


@torch.no_grad()
def eval_stage1(backbone, shared_adapter, loader, device) -> dict[str, float]:
    shared_adapter.eval()
    zs_all = []
    for x1, x2, x3, _ in loader:
        zs = [
            F.normalize(
                shared_adapter(backbone.extract_tokens(x.to(device))).mean(dim=1), dim=-1
            )
            .float()
            .cpu()
            for x in (x1, x2, x3)
        ]
        zs_all.append(torch.stack(zs, dim=1))
    z_mat = torch.cat(zs_all, dim=0)
    num_samples = z_mat.shape[0]
    same = torch.cat(
        [
            (z_mat[:, 0] * z_mat[:, 1]).sum(-1),
            (z_mat[:, 0] * z_mat[:, 2]).sum(-1),
            (z_mat[:, 1] * z_mat[:, 2]).sum(-1),
        ]
    )
    non = torch.cat(
        [
            (z_mat[:, 0] * torch.roll(z_mat[:, 1], num_samples // 2, 0)).sum(-1),
            (z_mat[:, 0] * torch.roll(z_mat[:, 2], num_samples // 2, 0)).sum(-1),
            (z_mat[:, 1] * torch.roll(z_mat[:, 2], num_samples // 2, 0)).sum(-1),
        ]
    )
    sim = z_mat[:, 0] @ torch.cat([z_mat[:, 1], z_mat[:, 2]], dim=0).T
    r1 = float((sim.argmax(dim=1) % num_samples == torch.arange(num_samples)).float().mean())
    return {'same_cos': float(same.mean()), 'nonpair_cos': float(non.mean()), 'R@1': r1}


def train_stage1(args, out_dir: str, s1_ckpt: str, device: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    log = logging.getLogger('stage1')
    backbone = build_backbone(args.dino_ckpt, args.dinov3_repo, device)
    shared_adapter = SharedAdapter(768, 1024, 256).to(device)
    predictor = CrossLayerPredictor(256, 512, num_inputs=2).to(device)

    params = list(shared_adapter.parameters()) + list(predictor.parameters())
    optimizer = optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.s1_epochs, eta_min=1e-6)

    train_ds = PretrainDataset(
        data_root=args.data_root,
        split='train',
        train_count=args.train_count,
        extra_unlabeled_dir=args.extra_unlabeled_dir,
        oversample=args.s1_oversample,
    )
    test_ds = PretrainDataset(
        data_root=args.data_root, split='test', train_count=args.train_count
    )
    train_ld = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda'),
        drop_last=True,
    )
    test_ld = DataLoader(
        test_ds, batch_size=4, shuffle=False, num_workers=args.num_workers
    )
    log.info(
        f'Stage 1 train={len(train_ds)} (primary={train_ds.n_primary}, '
        f'extra_unlabeled={train_ds.n_extra}), test={len(test_ds)}, epochs={args.s1_epochs}'
    )

    with open(os.path.join(out_dir, 'train.csv'), 'w', newline='', encoding='utf-8') as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(['epoch', 'loss', 'j_align', 'j_pool', 'j_tok', 'j_pred', 'r_var', 'sec'])
        for epoch in range(1, args.s1_epochs + 1):
            t0 = time.time()
            shared_adapter.train()
            predictor.train()
            totals = {'loss': 0.0, 'j_align': 0.0, 'j_pool': 0.0, 'j_tok': 0.0, 'j_pred': 0.0, 'r_var': 0.0}
            steps = 0
            for bi, (x1, x2, x3, _) in enumerate(train_ld):
                optimizer.zero_grad()
                z_list = [
                    shared_adapter(backbone.extract_tokens(x.to(device)))
                    for x in (x1, x2, x3)
                ]
                loss, parts = stage1_loss(z_list, predictor)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()
                totals['loss'] += loss.item()
                for k, v in parts.items():
                    totals[k] += v
                steps += 1
                if args.dry_run and bi >= 2:
                    break
            scheduler.step()
            for k in totals:
                totals[k] /= max(steps, 1)
            elapsed = time.time() - t0
            log.info(
                f'Epoch {epoch}/{args.s1_epochs} ({elapsed:.1f}s) '
                f'loss={totals["loss"]:.4f} align={totals["j_align"]:.4f} '
                f'pred={totals["j_pred"]:.4f} var={totals["r_var"]:.4f}'
            )
            writer.writerow(
                [epoch]
                + [f'{totals[k]:.4f}' for k in ('loss', 'j_align', 'j_pool', 'j_tok', 'j_pred', 'r_var')]
                + [f'{elapsed:.1f}']
            )
            csv_f.flush()
            if args.dry_run:
                break

    metrics = {} if args.dry_run else eval_stage1(backbone, shared_adapter, test_ld, device)
    torch.save(
        {
            'epoch': 1 if args.dry_run else args.s1_epochs,
            'shared_adapter': shared_adapter.state_dict(),
            'predictor': predictor.state_dict(),
            'test_metrics': metrics,
        },
        s1_ckpt,
    )
    if metrics:
        log.info(
            f'Stage 1 final test diagnostics: same_cos={metrics["same_cos"]:.4f}, '
            f'nonpair_cos={metrics["nonpair_cos"]:.4f}, R@1={metrics["R@1"]:.4f}'
        )


@torch.no_grad()
def eval_stage2(backbone, shared_adapter, spec_adapter, recon, cls_head, loader, device) -> dict[str, float]:
    spec_adapter.eval()
    recon.eval()
    cls_head.eval()
    correct, total, orth_sum, div_sum, rec_sum, batches = 0, 0, 0.0, 0.0, 0.0, 0
    for x1, x2, x3, _ in loader:
        f_list = [backbone.extract_tokens(x.to(device)) for x in (x1, x2, x3)]
        z_list = [shared_adapter(f) for f in f_list]
        p_list = [spec_adapter(f) for f in f_list]
        f_hat = [recon(z_list[i], p_list[i]) for i in range(3)]
        logits = [cls_head(p_list[i]) for i in range(3)]
        for i in range(3):
            lab = torch.full(logits[i].shape[:2], i, device=device, dtype=torch.long)
            correct += int((logits[i].argmax(-1) == lab).sum().item())
            total += lab.numel()
            rec_sum += float(F.cosine_similarity(f_hat[i].float(), f_list[i].float(), dim=-1).mean())
        zn = [F.normalize(z.float(), dim=-1) for z in z_list]
        pn = [F.normalize(p.float(), dim=-1) for p in p_list]
        for i in range(3):
            orth_sum += float((zn[i] * pn[i]).sum(-1).abs().mean())
        for a, b in ((0, 1), (0, 2), (1, 2)):
            div_sum += float((pn[a] * pn[b]).sum(-1).abs().mean())
        batches += 1
    return {
        'layer_acc': correct / max(total, 1),
        'orth_cos': orth_sum / max(3 * batches, 1),
        'div_cos': div_sum / max(3 * batches, 1),
        'recon_cos': rec_sum / max(3 * batches, 1),
    }


def train_stage2(args, out_dir: str, s1_ckpt: str, s2_ckpt: str, device: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    log = logging.getLogger('stage2')
    backbone = build_backbone(args.dino_ckpt, args.dinov3_repo, device)

    shared_adapter = SharedAdapter(768, 1024, 256)
    ck1 = torch.load(s1_ckpt, map_location='cpu', weights_only=False)
    shared_adapter.load_state_dict(ck1['shared_adapter'])
    for p in shared_adapter.parameters():
        p.requires_grad = False
    shared_adapter = shared_adapter.to(device).eval()
    log.info(f'Loaded frozen SharedAdapter from {s1_ckpt}')

    spec_adapter = SpecificAdapter(768, 1024, 256).to(device)
    recon = ReconDecoder(512, 1024, 768).to(device)
    cls_head = SlabClassifier(256, 128, num_layers=3).to(device)

    params = list(spec_adapter.parameters()) + list(recon.parameters()) + list(cls_head.parameters())
    optimizer = optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.s2_epochs, eta_min=1e-6)

    train_ds = PretrainDataset(
        data_root=args.data_root,
        split='train',
        train_count=args.train_count,
        extra_unlabeled_dir=args.extra_unlabeled_dir,
        oversample=args.s1_oversample,
    )
    test_ds = PretrainDataset(
        data_root=args.data_root, split='test', train_count=args.train_count
    )
    train_ld = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda'),
        drop_last=True,
    )
    test_ld = DataLoader(
        test_ds, batch_size=4, shuffle=False, num_workers=args.num_workers
    )
    log.info(
        f'Stage 2 train={len(train_ds)} (primary={train_ds.n_primary}, '
        f'extra_unlabeled={train_ds.n_extra}), test={len(test_ds)}, epochs={args.s2_epochs}'
    )

    with open(os.path.join(out_dir, 'train.csv'), 'w', newline='', encoding='utf-8') as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(['epoch', 'loss', 'd_rec', 'h_slab', 'omega_orth', 'omega_div', 'sec'])
        for epoch in range(1, args.s2_epochs + 1):
            t0 = time.time()
            spec_adapter.train()
            recon.train()
            cls_head.train()
            totals = {'loss': 0.0, 'd_rec': 0.0, 'h_slab': 0.0, 'omega_orth': 0.0, 'omega_div': 0.0}
            steps = 0
            for bi, (x1, x2, x3, _) in enumerate(train_ld):
                optimizer.zero_grad()
                f_list = [backbone.extract_tokens(x.to(device)) for x in (x1, x2, x3)]
                with torch.no_grad():
                    z_list = [shared_adapter(f) for f in f_list]
                p_list = [spec_adapter(f) for f in f_list]
                f_hat = [recon(z_list[i], p_list[i]) for i in range(3)]
                logits = [cls_head(p_list[i]) for i in range(3)]
                loss, parts = stage2_loss(f_list, z_list, p_list, f_hat, logits)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()
                totals['loss'] += loss.item()
                for k, v in parts.items():
                    totals[k] += v
                steps += 1
                if args.dry_run and bi >= 2:
                    break
            scheduler.step()
            for k in totals:
                totals[k] /= max(steps, 1)
            elapsed = time.time() - t0
            log.info(
                f'Epoch {epoch}/{args.s2_epochs} ({elapsed:.1f}s) '
                f'loss={totals["loss"]:.4f} rec={totals["d_rec"]:.4f} '
                f'slab={totals["h_slab"]:.4f} orth={totals["omega_orth"]:.4f} '
                f'div={totals["omega_div"]:.4f}'
            )
            writer.writerow(
                [epoch]
                + [f'{totals[k]:.4f}' for k in ('loss', 'd_rec', 'h_slab', 'omega_orth', 'omega_div')]
                + [f'{elapsed:.1f}']
            )
            csv_f.flush()
            if args.dry_run:
                break

    metrics = (
        {}
        if args.dry_run
        else eval_stage2(backbone, shared_adapter, spec_adapter, recon, cls_head, test_ld, device)
    )
    torch.save(
        {
            'epoch': 1 if args.dry_run else args.s2_epochs,
            'specific_adapter': spec_adapter.state_dict(),
            'recon_decoder': recon.state_dict(),
            'slab_classifier': cls_head.state_dict(),
            'test_metrics': metrics,
        },
        s2_ckpt,
    )
    if metrics:
        log.info(
            f'Stage 2 final test diagnostics: layer_acc={metrics["layer_acc"]:.4f}, '
            f'orth_cos={metrics["orth_cos"]:.4f}, div_cos={metrics["div_cos"]:.4f}, '
            f'recon_cos={metrics["recon_cos"]:.4f}'
        )


@torch.no_grad()
def eval_stage3(model: LayerRefOCTA, loader, device: str) -> dict[str, float | list[float]]:
    model.eval()
    meter = SegmentationMeter(num_classes=4)
    total_loss, steps = 0.0, 0
    for cnn_in, x1, x2, x3, gt in loader:
        cnn_in = cnn_in.to(device)
        gt = gt.to(device).long()
        logits = model(cnn_in, x1.to(device), x2.to(device), x3.to(device))
        total_loss += (dice_loss(logits, gt, 4) + F.cross_entropy(logits, gt)).item()
        meter.update(logits.argmax(dim=1).cpu().numpy(), gt.cpu().numpy())
        steps += 1
    results = meter.compute()
    results['loss'] = total_loss / max(steps, 1)
    return results


def train_stage3(args, out_dir: str, s2_ckpt: str, s3_ckpt: str, device: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    log = logging.getLogger('stage3')
    model = LayerRefOCTA(
        dino_ckpt=args.dino_ckpt,
        stage2_ckpt=s2_ckpt,
        dinov3_repo=args.dinov3_repo,
    ).to(device)
    trainable, total = model.count_params()
    log.info(
        f'LayerRef-OCTA params: trainable={trainable/1e6:.2f}M, '
        f'total={total/1e6:.2f}M (SharedAdapter discarded)'
    )

    train_ds = SegDataset(
        data_root=args.data_root,
        split='train',
        train_count=args.train_count,
        oversample=args.s3_oversample,
        n_slabs=4,
    )
    test_ds = SegDataset(
        data_root=args.data_root,
        split='test',
        train_count=args.train_count,
        n_slabs=4,
    )
    train_ld = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda'),
        drop_last=True,
    )
    test_ld = DataLoader(
        test_ds, batch_size=2, shuffle=False, num_workers=args.num_workers
    )
    log.info(f'Stage 3 train={len(train_ds)}, test={len(test_ds)}, epochs={args.s3_epochs}')

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.s3_epochs, eta_min=1e-5)

    last_ckpt = os.path.join(out_dir, 'last_checkpoint.pth')
    csv_path = os.path.join(out_dir, 'train.csv')
    start_epoch = 1

    if args.resume and not args.dry_run and os.path.isfile(last_ckpt):
        ck = torch.load(last_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict_no_backbone(ck['model_state_dict'])
        start_epoch = int(ck['epoch']) + 1
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        log.info(f'Resumed Stage 3 from epoch {start_epoch - 1}')

    append_csv = args.resume and start_epoch > 1 and os.path.isfile(csv_path)
    with open(csv_path, 'a' if append_csv else 'w', newline='', encoding='utf-8') as csv_f:
        writer = csv.writer(csv_f)
        if not append_csv:
            writer.writerow(['epoch', 'loss', 'l_dice', 'l_ce', 'l_aux', 'omega_gate', 'lr', 'sec'])
        for epoch in range(start_epoch, args.s3_epochs + 1):
            t0 = time.time()
            model.train()
            totals = {'loss': 0.0, 'l_dice': 0.0, 'l_ce': 0.0, 'l_aux': 0.0, 'omega_gate': 0.0}
            steps = 0
            for bi, (cnn_in, x1, x2, x3, gt) in enumerate(train_ld):
                cnn_in = cnn_in.to(device)
                gt = gt.to(device).long()
                optimizer.zero_grad()
                logits = model(cnn_in, x1.to(device), x2.to(device), x3.to(device))
                loss, parts = stage3_loss(logits, model.last_aux_logits, model.last_w, gt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                totals['loss'] += loss.item()
                for k, v in parts.items():
                    totals[k] += v
                steps += 1
                if args.dry_run and bi >= 2:
                    break
            lr = optimizer.param_groups[0]['lr']
            scheduler.step()
            for k in totals:
                totals[k] /= max(steps, 1)
            elapsed = time.time() - t0
            log.info(
                f'Epoch {epoch}/{args.s3_epochs} ({elapsed:.1f}s) '
                f'loss={totals["loss"]:.4f} dice={totals["l_dice"]:.4f} '
                f'ce={totals["l_ce"]:.4f} aux={totals["l_aux"]:.4f} '
                f'gate={totals["omega_gate"]:.4f} lr={lr:.6f}'
            )
            writer.writerow(
                [epoch]
                + [f'{totals[k]:.4f}' for k in ('loss', 'l_dice', 'l_ce', 'l_aux', 'omega_gate')]
                + [f'{lr:.6f}', f'{elapsed:.1f}']
            )
            csv_f.flush()
            if not args.dry_run:
                torch.save(
                    {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict_no_backbone(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                    },
                    last_ckpt,
                )
            if args.dry_run:
                break

    final_metrics = {} if args.dry_run else eval_stage3(model, test_ld, device)
    torch.save(
        {
            'epoch': 1 if args.dry_run else args.s3_epochs,
            'model_state_dict': model.state_dict_no_backbone(),
            'test_metrics': final_metrics,
        },
        s3_ckpt,
    )
    if final_metrics:
        with open(os.path.join(out_dir, 'test_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(final_metrics, f, indent=2)
        piou = final_metrics['per_class_IoU']
        pdice = final_metrics['per_class_Dice']
        log.info(
            f'Final test ({len(test_ds)} subjects): '
            f'mIoU={final_metrics["mIoU"]:.4f}, mDice={final_metrics["mDice"]:.4f} | '
            f'Cap IoU/Dice={piou[1]:.4f}/{pdice[1]:.4f}, '
            f'AV={piou[2]:.4f}/{pdice[2]:.4f}, FAZ={piou[3]:.4f}/{pdice[3]:.4f}'
        )


def main() -> None:
    ap = argparse.ArgumentParser(description='Train LayerRef-OCTA (Stages 1-3).')
    ap.add_argument(
        '--data_root',
        default=os.environ.get('OCTA500_ROOT', ''),
        help='Path to OCTA-500 6M Projection Maps directory.',
    )
    ap.add_argument(
        '--extra_unlabeled_dir',
        default=None,
        help='Optional directory of additional unlabeled 3-slab OCT/OCTA scans for Stages 1-2.',
    )
    ap.add_argument(
        '--dino_ckpt',
        default=os.environ.get('DINO_CKPT', ''),
        help='Path to pretrained DINOv3 ViT-B/16 checkpoint.',
    )
    ap.add_argument(
        '--dinov3_repo',
        default=os.environ.get('DINOV3_REPO', None),
        help='Path to official DINOv3 repository.',
    )
    ap.add_argument('--out_dir', default=os.path.join(HERE, 'results'))
    ap.add_argument('--train_count', type=int, default=200)
    ap.add_argument('--s1_epochs', type=int, default=50)
    ap.add_argument('--s2_epochs', type=int, default=50)
    ap.add_argument('--s3_epochs', type=int, default=120)
    ap.add_argument('--s1_oversample', type=int, default=1)
    ap.add_argument('--s3_oversample', type=int, default=3)
    ap.add_argument('--s1_ckpt', default=None, help='Reuse an existing Stage 1 checkpoint.')
    ap.add_argument('--s2_ckpt', default=None, help='Reuse an existing Stage 2 checkpoint.')
    ap.add_argument('--num_workers', type=int, default=0)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--resume', action='store_true', help='Resume Stage 3 from last_checkpoint.pth.')
    ap.add_argument('--force', action='store_true', help='Retrain stages even if checkpoints exist.')
    ap.add_argument('--dry_run', action='store_true', help='Run 3 iterations per stage.')
    args = ap.parse_args()

    if not args.data_root or not os.path.isdir(args.data_root):
        raise FileNotFoundError(
            f'OCTA-500 data root not found: {args.data_root!r}. '
            'Pass --data_root or set OCTA500_ROOT.'
        )

    out_root = args.out_dir
    os.makedirs(out_root, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s: %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(out_root, 'train.log'), encoding='utf-8'),
        ],
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.seed is not None:
        set_seed(args.seed)

    s1_dir = os.path.join(out_root, 'stage1')
    s2_dir = os.path.join(out_root, 'stage2')
    s3_dir = os.path.join(out_root, 'stage3')
    s1_ckpt = args.s1_ckpt or os.path.join(s1_dir, 'shared_adapter_final.pth')
    s2_ckpt = args.s2_ckpt or os.path.join(s2_dir, 'specific_adapter_final.pth')
    s3_ckpt = os.path.join(s3_dir, 'layerref_octa_final.pth')

    meta = {
        'train_count': args.train_count,
        's1_epochs': args.s1_epochs,
        's2_epochs': args.s2_epochs,
        's3_epochs': args.s3_epochs,
        's1_oversample': args.s1_oversample,
        's3_oversample': args.s3_oversample,
        'extra_unlabeled_dir': args.extra_unlabeled_dir,
        'seed': args.seed,
        'dry_run': args.dry_run,
    }
    with open(os.path.join(out_root, 'run_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    if args.s1_ckpt is not None:
        assert os.path.isfile(s1_ckpt), f'--s1_ckpt not found: {s1_ckpt}'
        logging.info(f'===== Stage 1 reused ({s1_ckpt}) =====')
    elif args.dry_run or args.force or not os.path.isfile(s1_ckpt):
        logging.info('===== Stage 1 =====')
        train_stage1(args, s1_dir, s1_ckpt, device)
    else:
        logging.info(f'===== Stage 1 skipped ({s1_ckpt} exists) =====')

    if args.s2_ckpt is not None:
        assert os.path.isfile(s2_ckpt), f'--s2_ckpt not found: {s2_ckpt}'
        logging.info(f'===== Stage 2 reused ({s2_ckpt}) =====')
    elif args.dry_run or args.force or not os.path.isfile(s2_ckpt):
        logging.info('===== Stage 2 =====')
        train_stage2(args, s2_dir, s1_ckpt, s2_ckpt, device)
    else:
        logging.info(f'===== Stage 2 skipped ({s2_ckpt} exists) =====')

    if args.dry_run or args.force or args.resume or not os.path.isfile(s3_ckpt):
        logging.info('===== Stage 3 =====')
        train_stage3(args, s3_dir, s2_ckpt, s3_ckpt, device)
    else:
        logging.info(f'===== Stage 3 skipped ({s3_ckpt} exists) =====')

    logging.info('Done.')


if __name__ == '__main__':
    main()

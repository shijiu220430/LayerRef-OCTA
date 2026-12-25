"""Loss functions and regularizers aligned with Section III (Eqs. 2-7, 11)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ============================ Stage 1 (Eqs. 2-4) ============================


def infonce_pooled(za: torch.Tensor, zb: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Bidirectional InfoNCE on pooled slab descriptors."""
    bsz = za.shape[0]
    za = F.normalize(za.float(), dim=-1)
    zb = F.normalize(zb.float(), dim=-1)
    logits = (za @ zb.T) / tau
    labels = torch.arange(bsz, device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def infonce_token(za: torch.Tensor, zb: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Bidirectional coordinate-wise InfoNCE on patch tokens."""
    bsz, num_tokens, _ = za.shape
    za = F.normalize(za.float(), dim=-1)
    zb = F.normalize(zb.float(), dim=-1)
    logits_ab = torch.einsum('bnd,cnd->nbc', za, zb) / tau
    logits_ba = logits_ab.transpose(1, 2)
    labels = torch.arange(bsz, device=za.device).repeat(num_tokens)
    loss_ab = F.cross_entropy(logits_ab.reshape(-1, bsz), labels)
    loss_ba = F.cross_entropy(logits_ba.reshape(-1, bsz), labels)
    return 0.5 * (loss_ab + loss_ba)


def align_loss(
    z_list: list[torch.Tensor], tau: float = 0.1, alpha: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-granularity cross-slab alignment J_align (Eq. 3)."""
    num_slabs = len(z_list)
    pairs = [(i, j) for i in range(num_slabs) for j in range(i + 1, num_slabs)]
    z_pool = [z.mean(dim=1) for z in z_list]
    pool_loss = sum(infonce_pooled(z_pool[i], z_pool[j], tau) for i, j in pairs) / len(pairs)
    tok_loss = sum(infonce_token(z_list[i], z_list[j], tau) for i, j in pairs) / len(pairs)
    return pool_loss + alpha * tok_loss, pool_loss, tok_loss


def pred_loss(z_list: list[torch.Tensor], predictor) -> torch.Tensor:
    """Leave-one-slab-out predictive objective J_pred (Eq. 4)."""
    num_slabs = len(z_list)
    z_hat = [F.normalize(z.mean(dim=1).float(), dim=-1) for z in z_list]
    if num_slabs == 2:
        p12 = F.normalize(predictor(z_hat[0]).float(), dim=-1)
        p21 = F.normalize(predictor(z_hat[1]).float(), dim=-1)
        l12 = (1.0 - (p12 * z_hat[1].detach()).sum(dim=-1).clamp(-1.0, 1.0)).mean()
        l21 = (1.0 - (p21 * z_hat[0].detach()).sum(dim=-1).clamp(-1.0, 1.0)).mean()
        return 0.5 * (l12 + l21)

    target_idx = int(torch.randint(0, num_slabs, (1,)).item())
    target = z_hat[target_idx].detach()
    inputs = [z for idx, z in enumerate(z_hat) if idx != target_idx]
    pred = F.normalize(predictor(*inputs).float(), dim=-1)
    return (1.0 - (pred * target).sum(dim=-1).clamp(-1.0, 1.0)).mean()


def var_reg(
    z_list: list[torch.Tensor], gamma: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    """Empirical VICReg variance-floor regularizer R_var (Eq. 4)."""
    terms = []
    for z in z_list:
        zp = z.mean(dim=1).float() if z.dim() == 3 else z.float()
        std = torch.sqrt(zp.var(dim=0, unbiased=True) + eps)
        terms.append(F.relu(gamma - std).mean())
    return torch.stack(terms).mean()


def stage1_loss(
    z_list: list[torch.Tensor],
    predictor,
    tau: float = 0.1,
    alpha: float = 0.5,
    var_gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 1 shared reference anchoring objective (Eq. 2)."""
    j_align, j_pool, j_tok = align_loss(z_list, tau=tau, alpha=alpha)
    j_pred = pred_loss(z_list, predictor)
    r_var = var_reg(z_list, gamma=var_gamma, eps=eps)
    total = j_align + j_pred + r_var
    return total, {
        'j_align': j_align.item(),
        'j_pool': j_pool.item(),
        'j_tok': j_tok.item(),
        'j_pred': j_pred.item(),
        'r_var': r_var.item(),
    }


# ============================ Stage 2 (Eqs. 5-7) ============================


def recon_loss(f_hat_list: list[torch.Tensor], f_list: list[torch.Tensor]) -> torch.Tensor:
    """Magnitude- and direction-preserving reconstruction discrepancy D_rec (Eq. 6)."""
    terms = []
    for f_hat, f_tgt in zip(f_hat_list, f_list):
        tgt = f_tgt.detach().float()
        pred = f_hat.float()
        mse = F.mse_loss(pred, tgt)
        cos = (1.0 - F.cosine_similarity(pred, tgt, dim=-1, eps=1e-8)).mean()
        terms.append(0.5 * (mse + cos))
    return torch.stack(terms).mean()


def slab_ce_loss(logits_list: list[torch.Tensor]) -> torch.Tensor:
    """Token-wise slab classification cross-entropy H_slab (Eq. 6)."""
    num_slabs = len(logits_list)
    bsz, num_tokens, _ = logits_list[0].shape
    all_logits = torch.cat(logits_list, dim=1).reshape(-1, num_slabs)
    labels = (
        torch.arange(num_slabs, device=all_logits.device)
        .repeat_interleave(num_tokens)
        .repeat(bsz)
    )
    return F.cross_entropy(all_logits, labels)


def orth_reg(z_list: list[torch.Tensor], p_list: list[torch.Tensor]) -> torch.Tensor:
    """Shared-specific orthogonality regularizer Omega_orth (Eq. 7)."""
    terms = []
    for z, p in zip(z_list, p_list):
        zn = F.normalize(z.detach().float(), dim=-1)
        pn = F.normalize(p.float(), dim=-1)
        terms.append((zn * pn).sum(dim=-1).abs().mean())
    return torch.stack(terms).mean()


def div_reg(p_list: list[torch.Tensor]) -> torch.Tensor:
    """Inter-slab diversity regularizer Omega_div (Eq. 7)."""
    num_slabs = len(p_list)
    pairs = [(i, j) for i in range(num_slabs) for j in range(i + 1, num_slabs)]
    p_norm = [F.normalize(p.float(), dim=-1) for p in p_list]
    terms = [(p_norm[a] * p_norm[b]).sum(dim=-1).abs().mean() for a, b in pairs]
    return torch.stack(terms).mean()


def stage2_loss(
    f_list: list[torch.Tensor],
    z_list: list[torch.Tensor],
    p_list: list[torch.Tensor],
    f_hat_list: list[torch.Tensor],
    logits_list: list[torch.Tensor],
    lam_o: float = 0.3,
    lam_d: float = 0.3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 2 depth-specific disentanglement objective (Eq. 5)."""
    d_rec = recon_loss(f_hat_list, f_list)
    h_slab = slab_ce_loss(logits_list)
    omega_orth = orth_reg(z_list, p_list)
    omega_div = div_reg(p_list)
    total = d_rec + h_slab + lam_o * omega_orth + lam_d * omega_div
    return total, {
        'd_rec': d_rec.item(),
        'h_slab': h_slab.item(),
        'omega_orth': omega_orth.item(),
        'omega_div': omega_div.item(),
    }


# ============================ Stage 3 (Eq. 11) ============================


def dice_loss(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int = 4, eps: float = 1e-8
) -> torch.Tensor:
    """Multi-class soft Dice loss L_Dice."""
    probs = F.softmax(logits.float(), dim=1)
    one_hot = probs.new_zeros(probs.shape)
    one_hot.scatter_(1, target.unsqueeze(1), 1.0)
    total = probs.new_tensor(0.0)
    for cls in range(num_classes):
        inter = (probs[:, cls] * one_hot[:, cls]).sum()
        denom = probs[:, cls].sum() + one_hot[:, cls].sum()
        total = total + (1.0 - (2.0 * inter + eps) / (denom + eps))
    return total / num_classes


def gate_reg(
    weights: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 4,
    margin: float = 0.5,
) -> torch.Tensor:
    """Gate-profile separation regularizer Omega_gate (Eq. 11)."""
    grid = int(math.isqrt(weights.shape[1]))
    tgt_down = (
        F.interpolate(target.unsqueeze(1).float(), size=(grid, grid), mode='nearest')
        .squeeze(1)
        .long()
        .flatten(1)
    )
    means = []
    for cls in range(num_classes):
        mask = (tgt_down == cls).unsqueeze(-1).float()
        means.append((weights * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
    profiles = torch.stack(means, dim=1)
    pairs = [(a, b) for a in range(num_classes) for b in range(a + 1, num_classes)]
    return torch.stack(
        [F.relu(margin - (profiles[:, a] - profiles[:, b]).norm(dim=-1)) for a, b in pairs]
    ).mean()


def stage3_loss(
    logits: torch.Tensor,
    aux_logits: torch.Tensor,
    weights: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 4,
    lam_aux: float = 0.3,
    lam_gate: float = 0.1,
    margin: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 3 segmentation objective L_s3 (Eq. 11)."""
    l_dice = dice_loss(logits, target, num_classes=num_classes)
    l_ce = F.cross_entropy(logits, target)
    aux_up = F.interpolate(
        aux_logits, size=target.shape[-2:], mode='bilinear', align_corners=False
    )
    l_aux = F.cross_entropy(aux_up, target)
    omega_gate = gate_reg(weights, target, num_classes=num_classes, margin=margin)
    total = l_dice + l_ce + lam_aux * l_aux + lam_gate * omega_gate
    return total, {
        'l_dice': l_dice.item(),
        'l_ce': l_ce.item(),
        'l_aux': l_aux.item(),
        'omega_gate': omega_gate.item(),
    }

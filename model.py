"""LayerRef-OCTA model definitions for Stages 1, 2, and 3.

All convolutional layers in the segmentation stream use InstanceNorm2d.
DINOv3 ViT-B/16 serves as the frozen foundation encoder (Section III).
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def _in2d(ch: int) -> nn.InstanceNorm2d:
    return nn.InstanceNorm2d(ch, eps=1e-5, affine=True)


# ============================ Stage 1 / 2 ============================


class DINOv3Encoder(nn.Module):
    """Frozen DINOv3 ViT-B/16 encoder (paper symbol E_DINO)."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 16,
        num_register_tokens: int = 4,
        dinov3_repo: str | None = None,
    ):
        super().__init__()
        repo = dinov3_repo or os.environ.get('DINOV3_REPO')
        if repo and os.path.isdir(repo) and repo not in sys.path:
            sys.path.insert(0, repo)
        try:
            from dinov3.models.vision_transformer import vit_base
        except ImportError as exc:
            raise ImportError(
                'Could not import dinov3.models.vision_transformer.vit_base. '
                'Set --dinov3_repo or the DINOV3_REPO environment variable to '
                'the official DINOv3 repository path.'
            ) from exc

        self.embed_dim = embed_dim
        self.inner = vit_base(
            patch_size=patch_size,
            n_storage_tokens=num_register_tokens,
            mask_k_bias=True,
            layerscale_init=1e-6,
        )

    def load_pretrained(self, weights_path: str) -> None:
        sd = torch.load(weights_path, map_location='cpu', weights_only=False)
        missing, unexpected = self.inner.load_state_dict(sd, strict=False)
        print(f'Loaded DINOv3 weights: missing={len(missing)}, unexpected={len(unexpected)}')

    @torch.no_grad()
    def extract_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Extract final patch tokens: (B, 3, H, W) -> (B, N, C_0), symbol F_i."""
        out = self.inner.forward_features(x)
        return out['x_norm_patchtokens'].float()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cls_token, patch_tokens)."""
        out = self.inner.forward_features(x)
        return out['x_norm_clstoken'], out['x_norm_patchtokens']


class SharedAdapter(nn.Module):
    """Shared Adapter E_s mapping DINO tokens into shared subspace S (Eq. 1)."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 1024, out_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SpecificAdapter(nn.Module):
    """Specific Adapter E_p mapping DINO tokens into subspace V (Eq. 1)."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 1024, out_dim: int = 256):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)


class CrossLayerPredictor(nn.Module):
    """Leave-one-slab-out predictor psi used in Stage 1 only (Eq. 4)."""

    def __init__(self, in_dim: int = 256, hidden_dim: int = 512, num_inputs: int = 2):
        super().__init__()
        self.num_inputs = num_inputs
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * num_inputs, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, *zs: torch.Tensor) -> torch.Tensor:
        assert len(zs) == self.num_inputs, f'Expected {self.num_inputs} inputs, got {len(zs)}'
        return self.mlp(torch.cat(zs, dim=-1))


class ReconDecoder(nn.Module):
    """Token reconstruction decoder r used in Stage 2 only (Eq. 5)."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 1024, out_dim: int = 768):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, p], dim=-1))


class SlabClassifier(nn.Module):
    """Token-wise slab classifier phi used in Stage 2 only (Eq. 5)."""

    def __init__(self, in_dim: int = 256, hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_layers),
        )

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return self.classifier(p)


# ============================== Stage 3 ==============================


class CNNEncoder(nn.Module):
    """Five-stage InstanceNorm2d convolutional encoder."""

    def __init__(
        self,
        in_channels: int = 8,
        channels: tuple[int, ...] = (32, 64, 128, 256, 512),
    ):
        super().__init__()
        self.stages = nn.ModuleList()
        prev_ch = in_channels
        for idx, ch in enumerate(channels):
            stride = 1 if idx == 0 else 2
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(prev_ch, ch, kernel_size=3, stride=stride, padding=1, bias=True),
                    _in2d(ch),
                    nn.LeakyReLU(0.01, inplace=True),
                    nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=True),
                    _in2d(ch),
                    nn.LeakyReLU(0.01, inplace=True),
                )
            )
            prev_ch = ch

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return {'s200': skips[1], 's100': skips[2], 's50': skips[3], 's25': skips[4]}


class SegAdapter(nn.Module):
    """Bottleneck residual adapter bridging Stage 2 priors to segmentation (Eq. 8)."""

    def __init__(self, dim: int = 256, reduction: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, dim // reduction)
        self.w2 = nn.Linear(dim // reduction, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.w2(F.gelu(self.w1(self.norm(x))))


class SlabProj(nn.Module):
    """Zero-initialized linear projection of pooled slab tokens into CNN channels."""

    def __init__(self, vit_dim: int = 256, cnn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(vit_dim, cnn_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, vit_feat: torch.Tensor) -> torch.Tensor:
        return self.proj(vit_feat.mean(dim=1)).unsqueeze(-1).unsqueeze(-1)


class MultiScaleGuidance(nn.Module):
    """Multi-Scale Gated Residual Guidance (MSG, Eq. 9)."""

    def __init__(
        self,
        cnn_dim: int,
        vit_dim: int = 256,
        gamma_init: float = 0.1,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.projs = nn.ModuleList([SlabProj(vit_dim, cnn_dim) for _ in range(num_layers)])
        self.gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(cnn_dim, 1),
                    nn.Sigmoid(),
                )
                for _ in range(num_layers)
            ]
        )
        self.gamma = nn.Parameter(torch.tensor(gamma_init))

    def forward(self, cnn_feat: torch.Tensor, *ps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(ps) == self.num_layers, f'Expected {self.num_layers} slabs, got {len(ps)}'
        bsz = cnn_feat.shape[0]
        vs = [proj(p) for proj, p in zip(self.projs, ps)]
        gs = [gate(cnn_feat) for gate in self.gates]
        gates = torch.cat(gs, dim=-1)
        combined = sum(g.view(bsz, 1, 1, 1) * v for g, v in zip(gs, vs))
        return cnn_feat + self.gamma * combined, gates


class AdaptiveLayerFusion(nn.Module):
    """Position-wise Adaptive Layer Fusion (ALF, Eq. 10)."""

    def __init__(
        self,
        dim: int = 256,
        num_classes: int = 4,
        cnn_dim: int = 512,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.content_gate = nn.Sequential(
            nn.LayerNorm(dim * num_layers),
            nn.Linear(dim * num_layers, dim),
            nn.GELU(),
            nn.Linear(dim, num_layers),
        )
        self.aux_head = nn.Sequential(
            nn.Conv2d(cnn_dim, 128, kernel_size=3, padding=1),
            _in2d(128),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )
        self.affinity = nn.Parameter(torch.zeros(num_classes, num_layers))

    def forward(
        self, p_concat: torch.Tensor, cnn_25: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        content_logits = self.content_gate(p_concat)
        aux_logits = self.aux_head(cnn_25)
        probs = F.softmax(aux_logits.float(), dim=1)
        prior = probs.flatten(2).permute(0, 2, 1) @ self.affinity
        weights = torch.softmax(content_logits + prior, dim=-1)
        return weights, aux_logits


class CrossAttnFusion(nn.Module):
    """Bottleneck cross-attention (25x25, 8 heads): CNN queries fused priors."""

    def __init__(
        self,
        cnn_dim: int = 512,
        vit_dim: int = 768,
        out_dim: int = 256,
        num_heads: int = 8,
    ):
        super().__init__()
        self.vit_proj = nn.Conv2d(vit_dim, cnn_dim, 1)
        self.query_conv = nn.Conv2d(cnn_dim, cnn_dim, 1)
        self.key_conv = nn.Conv2d(cnn_dim, cnn_dim, 1)
        self.value_conv = nn.Conv2d(cnn_dim, cnn_dim, 1)
        self.attn = nn.MultiheadAttention(embed_dim=cnn_dim, num_heads=num_heads, batch_first=True)
        self.out_conv = nn.Conv2d(cnn_dim, out_dim, 1)
        self.norm = nn.LayerNorm(cnn_dim)

    def forward(self, cnn_feat: torch.Tensor, vit_feat: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = cnn_feat.shape
        vit_p = F.interpolate(
            self.vit_proj(vit_feat), size=(h, w), mode='bilinear', align_corners=False
        )
        q = self.query_conv(cnn_feat).view(bsz, ch, -1).permute(0, 2, 1)
        k = self.key_conv(vit_p).view(bsz, ch, -1).permute(0, 2, 1)
        v = self.value_conv(vit_p).view(bsz, ch, -1).permute(0, 2, 1)
        attn_out, _ = self.attn(q, k, v)
        attn_out = attn_out.permute(0, 2, 1).view(bsz, ch, h, w)
        fused = cnn_feat + attn_out
        fused = self.norm(fused.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.out_conv(fused)


class EarlyDecoderFusion(nn.Module):
    """Early Decoder Fusion (EDF, 50x50, 4 heads): decoder queries upsampled priors."""

    def __init__(self, dec_ch: int = 128, vit_ch: int = 768, num_heads: int = 4):
        super().__init__()
        self.vit_proj = nn.Conv2d(vit_ch, dec_ch, 1)
        self.q_proj = nn.Conv2d(dec_ch, dec_ch, 1)
        self.k_proj = nn.Conv2d(dec_ch, dec_ch, 1)
        self.v_proj = nn.Conv2d(dec_ch, dec_ch, 1)
        self.attn = nn.MultiheadAttention(embed_dim=dec_ch, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Conv2d(dec_ch, dec_ch, 1)
        self.norm = nn.LayerNorm(dec_ch)

    def forward(self, dec_feat: torch.Tensor, vit_feat: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = dec_feat.shape
        vit_p = F.interpolate(
            self.vit_proj(vit_feat), size=(h, w), mode='bilinear', align_corners=False
        )
        q = self.q_proj(dec_feat).view(bsz, ch, -1).permute(0, 2, 1)
        k = self.k_proj(vit_p).view(bsz, ch, -1).permute(0, 2, 1)
        v = self.v_proj(vit_p).view(bsz, ch, -1).permute(0, 2, 1)
        attn_out, _ = self.attn(q, k, v)
        attn_out = attn_out.permute(0, 2, 1).view(bsz, ch, h, w)
        fused = dec_feat + self.out_proj(attn_out)
        return self.norm(fused.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class AttentionGate(nn.Module):
    """Attention-gated skip connection with InstanceNorm2d."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), _in2d(inter_ch))
        self.w_x = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), _in2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=False), _in2d(1), nn.Sigmoid())
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        g = self.w_g(F.interpolate(gate, size=x.shape[2:], mode='bilinear', align_corners=False))
        attn = self.psi(self.act(g + self.w_x(x)))
        return x * attn


class DoubleConv(nn.Module):
    """Two 3x3 Conv-InstanceNorm2d-LeakyReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            _in2d(out_ch),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            _in2d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthGuidedDecoder(nn.Module):
    """Four-stage decoder with 50x50 EDF and three attention-gated skips."""

    def __init__(
        self,
        channels: tuple[int, int, int, int] = (64, 128, 256, 256),
        vit_ch: int = 768,
        num_classes: int = 4,
    ):
        super().__init__()
        ch_200, ch_100, ch_50, ch_25 = channels
        self.proj_25 = nn.Conv2d(ch_25, 256, 1)
        self.proj_50 = nn.Conv2d(ch_50, 128, 1)
        self.proj_100 = nn.Conv2d(ch_100, 64, 1)
        self.proj_200 = nn.Conv2d(ch_200, 32, 1)

        self.edf_50 = EarlyDecoderFusion(dec_ch=128, vit_ch=vit_ch, num_heads=4)
        self.ag_50 = AttentionGate(128, 128, 64)
        self.ag_100 = AttentionGate(64, 64, 32)
        self.ag_200 = AttentionGate(32, 32, 16)

        self.up_50 = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        self.up_100 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.up_200 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.up_400 = nn.ConvTranspose2d(32, 32, 4, 2, 1)

        self.conv_50 = DoubleConv(256, 128)
        self.conv_100 = DoubleConv(128, 64)
        self.conv_200 = DoubleConv(64, 32)
        self.conv_400 = DoubleConv(32, 32)

        self.seg_head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            _in2d(32),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(
        self, feats: dict[str, torch.Tensor], vit_fused: torch.Tensor
    ) -> torch.Tensor:
        f25 = self.proj_25(feats['s25'])
        f50 = self.proj_50(feats['s50'])
        f100 = self.proj_100(feats['s100'])
        f200 = self.proj_200(feats['s200'])

        x = self.up_50(f25)
        x = self.edf_50(x, vit_fused)
        x = self.conv_50(torch.cat([x, self.ag_50(f50, x)], dim=1))

        x = self.up_100(x)
        x = self.conv_100(torch.cat([x, self.ag_100(f100, x)], dim=1))

        x = self.up_200(x)
        x = self.conv_200(torch.cat([x, self.ag_200(f200, x)], dim=1))

        x = self.up_400(x)
        x = self.conv_400(x)
        return self.seg_head(x)


class LayerRefOCTA(nn.Module):
    """Full Stage 3 LayerRef-OCTA segmentation model.

    Per Section III-C, SharedAdapter (E_s) and auxiliary Stage 1/2 heads are
    discarded before Stage 3 training and inference.
    """

    def __init__(
        self,
        dino_ckpt: str | None = None,
        stage2_ckpt: str | None = None,
        dinov3_repo: str | None = None,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        feat_dim: int = 256,
        adapter_hidden: int = 1024,
        num_classes: int = 4,
        cnn_in_channels: int = 8,
        gamma_init: float = 0.1,
        num_dino_layers: int = 3,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_dino_layers = num_dino_layers

        self.backbone = DINOv3Encoder(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dinov3_repo=dinov3_repo,
        )
        if dino_ckpt:
            self.backbone.load_pretrained(dino_ckpt)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.specific_adapter = SpecificAdapter(embed_dim, adapter_hidden, feat_dim)
        if stage2_ckpt:
            ck2 = torch.load(stage2_ckpt, map_location='cpu', weights_only=False)
            sa_sd = ck2.get('specific_adapter') or ck2.get('state_dict')
            self.specific_adapter.load_state_dict(sa_sd)
        for p in self.specific_adapter.parameters():
            p.requires_grad = False
        self.specific_adapter.eval()

        self.seg_adapter = SegAdapter(feat_dim, reduction=4)
        self.cnn = CNNEncoder(in_channels=cnn_in_channels)

        self.guide_100 = MultiScaleGuidance(128, feat_dim, gamma_init, num_layers=num_dino_layers)
        self.guide_50 = MultiScaleGuidance(256, feat_dim, gamma_init, num_layers=num_dino_layers)
        self.guide_25 = MultiScaleGuidance(512, feat_dim, gamma_init, num_layers=num_dino_layers)

        self.alf = AdaptiveLayerFusion(
            dim=feat_dim,
            num_classes=num_classes,
            cnn_dim=512,
            num_layers=num_dino_layers,
        )
        self.vit_proj = nn.Conv2d(feat_dim, embed_dim, 1)
        self.bottleneck_attn = CrossAttnFusion(
            cnn_dim=512, vit_dim=embed_dim, out_dim=256, num_heads=8
        )

        self.skip_proj_200 = nn.Conv2d(64, 64, 1)
        self.skip_proj_100 = nn.Conv2d(128, 128, 1)
        self.skip_proj_50 = nn.Conv2d(256, 256, 1)
        self.decoder = DepthGuidedDecoder(
            channels=(64, 128, 256, 256), vit_ch=embed_dim, num_classes=num_classes
        )

        self.last_gates: dict[str, torch.Tensor] = {}
        self.last_w: torch.Tensor | None = None
        self.last_aux_logits: torch.Tensor | None = None

    @torch.no_grad()
    def extract_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.extract_tokens(x)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.specific_adapter.eval()
        return self

    def forward(self, cnn_input: torch.Tensor, *xs: torch.Tensor) -> torch.Tensor:
        assert len(xs) == self.num_dino_layers, (
            f'Expected {self.num_dino_layers} slab inputs, got {len(xs)}'
        )
        f_list = [self.extract_tokens(x) for x in xs]
        p_seg = [self.seg_adapter(self.specific_adapter(f)) for f in f_list]

        feats = self.cnn(cnn_input)
        c200 = feats['s200']
        c100, g100 = self.guide_100(feats['s100'], *p_seg)
        c50, g50 = self.guide_50(feats['s50'], *p_seg)
        c25, g25 = self.guide_25(feats['s25'], *p_seg)
        self.last_gates = {'100': g100.detach(), '50': g50.detach(), '25': g25.detach()}

        bsz, num_tokens, dim = p_seg[0].shape
        p_concat = torch.cat(p_seg, dim=-1)
        w, aux_logits = self.alf(p_concat, c25)
        self.last_w = w
        self.last_aux_logits = aux_logits

        p_fused = sum(w[:, :, k : k + 1] * p_seg[k] for k in range(self.num_dino_layers))
        grid = int(math.isqrt(num_tokens))
        vit_fused = self.vit_proj(p_fused.permute(0, 2, 1).reshape(bsz, dim, grid, grid))
        deep_fused = self.bottleneck_attn(c25, vit_fused)

        dec_feats = {
            's200': self.skip_proj_200(c200),
            's100': self.skip_proj_100(c100),
            's50': self.skip_proj_50(c50),
            's25': deep_fused,
        }
        return self.decoder(dec_feats, vit_fused)

    def state_dict_no_backbone(self) -> dict[str, torch.Tensor]:
        """Return trainable and specific-adapter weights without frozen DINOv3."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith('backbone.')}

    def load_state_dict_no_backbone(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Strictly load a checkpoint saved by state_dict_no_backbone()."""
        cleaned = {
            (k[7:] if k.startswith('module.') else k): v
            for k, v in state_dict.items()
            if not k.startswith('backbone.') and not k.startswith('module.backbone.')
        }
        expected = {
            k for k in self.state_dict().keys() if not k.startswith('backbone.')
        }
        missing = sorted(expected - set(cleaned.keys()))
        unexpected = sorted(set(cleaned.keys()) - expected)
        if missing or unexpected:
            raise RuntimeError(
                f'Checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}'
            )
        self.load_state_dict(cleaned, strict=False)

    def count_params(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

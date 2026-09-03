import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEGate(nn.Module):
    def __init__(self, channel: int, reduction: int = 4):
        super().__init__()
        hidden = max(channel // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class BandSharedMultiView(nn.Module):
    def __init__(
        self,
        num_bands: int = 5,
        num_views: int = 12,
        out_ch: int = 48,
        num_frames: int = 3,
        use_segate: bool = True,
        no_multiview: bool = False,
        depth: int = 1,
    ):
        super().__init__()
        self.num_bands = num_bands
        self.num_views = num_views
        self.num_frames = num_frames
        self.use_segate = bool(use_segate)
        self.no_multiview = bool(no_multiview)

        self.temporal_conv = nn.Sequential(
            nn.Conv2d(num_frames, num_frames, kernel_size=3, padding=1, groups=num_frames, bias=False),
            nn.Conv2d(num_frames, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.SiLU(),
        )

        if not self.no_multiview:
            self.branch1 = nn.Conv2d(1, 3, kernel_size=1, bias=False)
            self.branch2 = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=False)
            self.branch3 = nn.Conv2d(1, 3, kernel_size=5, padding=2, bias=False)
            self.branch4 = nn.Conv2d(1, 3, kernel_size=3, padding=3, dilation=3, bias=False)
            self.simple_conv = None
            self.isolated_se = SEGate(12) if self.use_segate else nn.Identity()
        else:
            self.branch1 = None
            self.branch2 = None
            self.branch3 = None
            self.branch4 = None
            self.simple_conv = nn.Sequential(
                nn.Conv2d(1, num_views, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(num_views, affine=True),
                nn.SiLU(),
            )
            self.isolated_se = nn.Identity()

        self.bn_shared = nn.InstanceNorm2d(num_bands * num_views, affine=True)
        self.act = nn.GELU()

        mixer_layers = []
        for i in range(depth):
            in_c = num_bands * num_views if i == 0 else out_ch
            mixer_layers.extend([
                nn.Conv2d(in_c, out_ch, kernel_size=1, bias=False),
                nn.InstanceNorm2d(out_ch, affine=True),
                nn.SiLU(),
            ])
            if i == depth - 1:
                mixer_layers.append(nn.Dropout2d(0.1))
        
        if self.use_segate:
            mixer_layers.append(SEGate(out_ch))
        self.mixer = nn.Sequential(*mixer_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x_seq = x.unsqueeze(1).expand(-1, self.num_frames, -1, -1, -1)
        else:
            if x.shape[1] != self.num_frames:
                raise AssertionError(f"Input frames {x.shape[1]} != Model frames {self.num_frames}")
            x_seq = x

        b, t, c, h, w = x_seq.shape
        x_reshaped = x_seq.permute(0, 2, 1, 3, 4).reshape(b * c, t, h, w)
        x_static = self.temporal_conv(x_reshaped)

        if not self.no_multiview:
            views = torch.cat(
                [
                    self.branch1(x_static),
                    self.branch2(x_static),
                    self.branch3(x_static),
                    self.branch4(x_static),
                ],
                dim=1,
            )
            views = self.isolated_se(views)
        else:
            views = self.simple_conv(x_static)

        views_flat = views.view(b, c * self.num_views, h, w)
        x_act = self.act(self.bn_shared(views_flat))
        x_act = F.normalize(x_act, p=2, dim=1)
        return self.mixer(x_act)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0, layer_scale_init_value: float = 1e-6, norm_type: str = "in"):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        if norm_type == "bn":
            self.norm = nn.BatchNorm2d(dim)
        else:
            self.norm = nn.InstanceNorm2d(dim, affine=True)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return residual + self.drop_path(x)


class AdvancedStack(nn.Module):
    def __init__(self, in_ch: int = 48, depth: int = 4, drop_path_rate: float = 0.1, norm_type: str = "in"):
        super().__init__()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(
            *[ConvNeXtBlock(dim=in_ch, drop_path=dp_rates[i], norm_type=norm_type) for i in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class EfficientTimeAttention(nn.Module):
    def __init__(self, in_ch: int = 48, num_heads: int = 8, head_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim

        self.to_q = nn.Conv1d(in_ch, inner_dim, kernel_size=1, bias=False)
        self.to_k = nn.Conv1d(in_ch, inner_dim, kernel_size=1, bias=False)
        self.to_v = nn.Conv1d(in_ch, inner_dim, kernel_size=1, bias=False)
        self.to_out = nn.Sequential(nn.Conv1d(inner_dim, in_ch, kernel_size=1), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t = x.shape
        q = self.to_q(x).view(b, self.num_heads, self.head_dim, t)
        k = self.to_k(x).view(b, self.num_heads, self.head_dim, t)
        v = self.to_v(x).view(b, self.num_heads, self.head_dim, t)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        out = torch.einsum("b h d n, b h d e -> b h e n", q, context)
        out = out.reshape(b, -1, t)
        return self.to_out(out) + x


class MultiScaleRawEncoder(nn.Module):
    def __init__(
        self,
        in_ch: int = 32,
        out_ch: int = 48,
        time_len: int = 128,
        no_multiscale: bool = False,
        no_time_attention: bool = False,
        depth: int = 1,
    ):
        super().__init__()
        del time_len
        self.no_multiscale = bool(no_multiscale)
        self.no_time_attention = bool(no_time_attention)

        if not self.no_multiscale:
            branch_dim = out_ch // 3
            
            def make_branch(k, p):
                layers = []
                for i in range(depth):
                    ic = in_ch if i == 0 else branch_dim
                    layers.extend([
                        nn.Conv1d(ic, branch_dim, kernel_size=k, padding=p),
                        nn.InstanceNorm1d(branch_dim, affine=True),
                        nn.GELU(),
                    ])
                return nn.Sequential(*layers)

            self.conv_small = make_branch(5, 2)
            self.conv_med = make_branch(15, 7)
            self.conv_large = make_branch(25, 12)
            self.conv_single = None
            self.fusion = nn.Conv1d(branch_dim * 3, out_ch, kernel_size=1)
        else:
            self.conv_small = None
            self.conv_med = None
            self.conv_large = None
            
            layers = []
            for i in range(depth):
                ic = in_ch if i == 0 else out_ch
                layers.extend([
                    nn.Conv1d(ic, out_ch, kernel_size=15, padding=7),
                    nn.InstanceNorm1d(out_ch, affine=True),
                    nn.GELU(),
                ])
            self.conv_single = nn.Sequential(*layers)
            self.fusion = nn.Identity()

        self.attn = nn.Identity() if self.no_time_attention else EfficientTimeAttention(in_ch=out_ch)
        self.proj_final = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=1),
            nn.InstanceNorm1d(out_ch, affine=True),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.no_multiscale:
            x1 = self.conv_small(x)
            x2 = self.conv_med(x)
            x3 = self.conv_large(x)
            x_feat = self.fusion(torch.cat([x1, x2, x3], dim=1))
        else:
            x_feat = self.conv_single(x)
        x_global = self.attn(x_feat)
        return self.proj_final(x_global)


class ECA2d(nn.Module):
    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(channels) / gamma) + b))
        k = t if t % 2 else t + 1
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gap(x).squeeze(-1).transpose(1, 2)
        y = self.conv(y)
        y = torch.sigmoid(y.transpose(1, 2).unsqueeze(-1))
        return y


class GatedFilmModulator(nn.Module):
    def __init__(self, c: int = 48, hid: int = 64):
        super().__init__()
        self.scale_gen = nn.Sequential(nn.Linear(c, hid), nn.GELU(), nn.Linear(hid, c))
        self.confidence_gate = nn.Sequential(
            nn.Linear(c, max(hid // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(hid // 2, 1), 1),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x_freq: torch.Tensor, g: torch.Tensor, disable: bool = False) -> torch.Tensor:
        if disable:
            return x_freq.unsqueeze(2)
        g_t = g.transpose(1, 2)
        raw_scale = torch.sigmoid(self.scale_gen(g_t)).transpose(1, 2)
        gate_score = self.confidence_gate(g_t).transpose(1, 2)
        final_scale = gate_score * raw_scale
        out = x_freq.unsqueeze(2) * (1.0 + self.alpha * final_scale.unsqueeze(-1).unsqueeze(-1))
        if not self.training:
            self.last_gate_score = gate_score.mean().item()
        return out


class FreqOnlyECAFiLM(nn.Module):
    def __init__(self, c_each: int = 48, hid: int = 64, use_eca: bool = True):
        super().__init__()
        self.use_eca = bool(use_eca)
        self.eca = ECA2d(channels=c_each) if self.use_eca else nn.Identity()
        self.film = GatedFilmModulator(c=c_each, hid=hid)
        self.att_conv = nn.Sequential(
            nn.Conv1d(c_each, max(c_each // 4, 1), kernel_size=3, padding=1),
            nn.BatchNorm1d(max(c_each // 4, 1)),
            nn.ReLU(inplace=True),
            nn.Conv1d(max(c_each // 4, 1), 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.stats: Dict[str, float] = {}

    def forward(self, x_freq: torch.Tensor, g: torch.Tensor, disable_eca: bool = False, disable_film: bool = False) -> torch.Tensor:
        w = torch.ones_like(x_freq[:, :1, :1, :1]) if disable_eca or not self.use_eca else self.eca(x_freq)
        x_freq_att = x_freq * w
        out_seq = self.film(x_freq_att, g, disable=disable_film)

        if not self.training and hasattr(self.film, "last_gate_score"):
            self.stats["gate_confidence"] = float(self.film.last_gate_score)

        if out_seq.size(2) == 1:
            return out_seq.squeeze(2)

        att_map = self.att_conv(g)
        att_expanded = att_map.view(att_map.size(0), 1, att_map.size(2), 1, 1)
        numerator = torch.sum(out_seq * att_expanded, dim=2)
        denominator = torch.sum(att_expanded, dim=2) + 1e-6
        return numerator / denominator


class LightMultiScaleHead(nn.Module):
    def __init__(self, in_ch: int = 48, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.pool2 = nn.AdaptiveAvgPool2d(8)
        total_features = in_ch * (1 + 8 * 8)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(total_features, num_classes))

    def forward(self, x: torch.Tensor):
        global_feat = self.pool1(x).view(x.size(0), -1)
        region_feat = self.pool2(x).view(x.size(0), -1)
        fused_feat = torch.cat([global_feat, region_feat], dim=1)
        fused_feat = F.normalize(fused_feat, p=2, dim=1)
        logits = self.fc(fused_feat)
        return logits, torch.softmax(logits, dim=1)


class EEGEmotionNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        ms_depth: int = 4,
        freq_ch: int = 5,
        time_in_ch: int = 32,
        time_len: int = 128,
        dropout: float = 0.5,
        num_frames: int = 3,
        film_hid: int = 64,
        ablate: str = "none",
        use_convnext_bn: bool = False,
        temporal_depth: int = 1,
        freq_depth: int = 1,
        **kwargs,
    ):
        super().__init__()
        del kwargs
        ablation = str(ablate or "none").strip().lower()
        self.ablation = ablation
        # Handle comma-separated ablation string
        if isinstance(ablation, str):
            ablate_set = set(ablation.split(','))
        else:
            ablate_set = {ablation}

        self.no_film = "no_film" in ablate_set
        self.no_time_multiscale = "no_time_multiscale" in ablate_set
        self.no_time_attention = "no_time_attention" in ablate_set
        self.no_freq_multiview = "no_freq_multiview" in ablate_set
        self.no_segate = "no_segate" in ablate_set or "nosegate" in ablate_set
        self.no_convnext = "no_convnext" in ablate_set
        self.no_time_branch = ablation in {"no_time_branch", "notime_branch", "time_branch_off"}
        self.convnext_norm = "bn" if use_convnext_bn or ablation == "convnext_bn" else "in"

        self.freq_scanner = BandSharedMultiView(
            num_bands=freq_ch,
            num_views=12,
            out_ch=48,
            num_frames=num_frames,
            use_segate=not self.no_segate,
            no_multiview=self.no_freq_multiview,
            depth=freq_depth,
        )

        if self.no_convnext:
            self.ms = nn.Sequential(
                nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.SiLU(),
                nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
            )
        else:
            self.ms = AdvancedStack(in_ch=48, depth=ms_depth, drop_path_rate=0.2, norm_type=self.convnext_norm)

        self.time_enc = None
        if not self.no_time_branch:
            self.time_enc = MultiScaleRawEncoder(
                in_ch=time_in_ch,
                out_ch=48,
                time_len=time_len,
                no_multiscale=self.no_time_multiscale,
                no_time_attention=self.no_time_attention,
                depth=temporal_depth,
            )

        self.fusion = FreqOnlyECAFiLM(c_each=48, hid=film_hid, use_eca=not self.no_segate)
        self.post_drop = nn.Dropout2d(p=dropout)
        self.projection_head = nn.Sequential(nn.Linear(48, 48), nn.ReLU(inplace=True), nn.Linear(48, 32))
        self.head_simple = LightMultiScaleHead(in_ch=48, num_classes=num_classes, dropout=dropout)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.InstanceNorm2d, nn.InstanceNorm1d, nn.BatchNorm2d, nn.BatchNorm1d)):
            if getattr(m, "weight", None) is not None:
                nn.init.constant_(m.weight, 1.0)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias, 0)

    def _broadcast_time_map(self, g: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        if g.dim() == 3:
            g = g.mean(dim=2)
        b, c = g.shape
        h, w = hw
        return g.view(b, c, 1, 1).expand(-1, -1, h, w)

    def forward(self, time_seq: torch.Tensor, freq_imgs: torch.Tensor):
        x = self.freq_scanner(freq_imgs)
        x_freq = self.ms(x)

        if self.no_time_branch:
            x_fused = x_freq
            x_time = torch.zeros_like(x_freq)
        else:
            g = self.time_enc(time_seq)
            g_pooled = g.mean(dim=2, keepdim=True) if g.dim() == 3 else g
            if self.no_film:
                g_map = self._broadcast_time_map(g_pooled, hw=(freq_imgs.shape[-2], freq_imgs.shape[-1]))
                x_fused = x_freq + g_map
            else:
                x_fused = self.fusion(x_freq, g_pooled, disable_eca=self.no_segate, disable_film=False)
            x_time = self._broadcast_time_map(g, hw=(freq_imgs.shape[-2], freq_imgs.shape[-1]))

        x_fused = self.post_drop(x_fused)
        logits, probs = self.head_simple(x_fused)

        feat_pooled = F.adaptive_avg_pool2d(x_fused, 1).flatten(1)
        proj_feat = F.normalize(self.projection_head(feat_pooled), dim=1)
        aux = {
            "X_freq36": x_freq,
            "X_time36": x_time,
            "X_fused36": x_fused,
            "proj_feat": proj_feat,
        }
        if not self.training and not self.no_time_branch:
            aux.update(self.fusion.stats)
        return logits, probs, aux


if __name__ == "__main__":
    model = EEGEmotionNet(num_classes=2, ms_depth=4, freq_ch=5, time_in_ch=32, time_len=128)
    x_seq = torch.randn(2, 32, 128)
    x_img = torch.randn(2, 5, 32, 32)
    logits, probs, aux = model(x_seq, x_img)
    print(logits.shape, probs.shape, aux["X_fused36"].shape)

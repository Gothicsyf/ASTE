import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Dict

# =============================================================================
# 1. 基础组件
# =============================================================================

class SEGate(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class BandSharedMultiView(nn.Module):
    """
    [v7 复刻版 - 混合尺度]
    恢复 v7 版本的配置：
    1. 输入: 3 帧 (内部复制)
    2. 分支: 1x1, 3x3, 5x5, Dilated-3 (RF 7x7)
    """
    def __init__(self, num_bands=5, num_views=12, out_ch=48, num_frames=3, use_segate=True, no_multiview=False):
        super().__init__()
        self.num_bands = num_bands
        self.num_views = num_views
        self.num_frames = num_frames
        self.use_segate = bool(use_segate)
        self.no_multiview = bool(no_multiview)

        # 1. 时空压缩
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(num_frames, num_frames, kernel_size=3, padding=1, groups=num_frames, bias=False),
            nn.Conv2d(num_frames, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.SiLU()
        )

        if not self.no_multiview:
            # 2. 多尺度分支 (Mixed Scales)
            self.branch1 = nn.Conv2d(1, 3, kernel_size=1, bias=False)
            self.branch2 = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=False)
            self.branch3 = nn.Conv2d(1, 3, kernel_size=5, padding=2, bias=False)
            self.branch4 = nn.Conv2d(1, 3, kernel_size=3, padding=3, dilation=3, bias=False)
            self.bn_shared = nn.BatchNorm2d(num_bands * num_views)
            self.act = nn.GELU()

            # 融合器
            mixer_modules = [
                nn.Conv2d(num_bands * num_views, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(),
                nn.Dropout2d(0.1),
            ]
            if self.use_segate:
                mixer_modules.append(SEGate(out_ch))
            self.mixer = nn.Sequential(*mixer_modules)

            self.isolated_se = SEGate(12) if self.use_segate else nn.Identity()
        else:
            # No multiview -> simple spatial conv path
            self.simple_conv = nn.Sequential(
                nn.Conv2d(1, num_views, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(num_views),
                nn.SiLU(),
            )
            self.bn_shared = nn.BatchNorm2d(num_bands * num_views)
            self.act = nn.GELU()
            self.mixer = nn.Sequential(
                nn.Conv2d(num_bands * num_views, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(),
            )
            self.isolated_se = nn.Identity()

        
        # 1. 时空压缩
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(num_frames, num_frames, kernel_size=3, padding=1, groups=num_frames, bias=False),
            nn.Conv2d(num_frames, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.SiLU()
        )
        
        # 2. 多尺度分支 (Mixed Scales)
        # Branch 1: 1x1 (Pixel-wise)
        self.branch1 = nn.Conv2d(1, 3, kernel_size=1, bias=False)
        
        # Branch 2: 3x3 (Standard Local)
        self.branch2 = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=False)
        
        # Branch 3: 5x5 (Dense Large Kernel)
        self.branch3 = nn.Conv2d(1, 3, kernel_size=5, padding=2, bias=False)
        
        # Branch 4: Dilated-3 (Rate=3, RF=7x7) - v7原版配置
        self.branch4 = nn.Conv2d(1, 3, kernel_size=3, padding=3, dilation=3, bias=False)
        
        # 归一化与激活
        self.bn_shared = nn.BatchNorm2d(num_bands * num_views) # 12 views
        self.act = nn.GELU()
        
        # 融合器
        self.mixer = nn.Sequential(
            nn.Conv2d(num_bands * num_views, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(),
            nn.Dropout2d(0.1),
            SEGate(out_ch)
        )
        self.isolated_se = SEGate(12)

    def forward(self, x):
        # x: [B, C, H, W] (静态) 或 [B, T, C, H, W] (动态)
        
        # [v7 逻辑] 强制构造时序维度
        # 单帧输入 -> 复制扩展为 3 帧
        if x.dim() == 4:
            x_seq = x.unsqueeze(1).expand(-1, self.num_frames, -1, -1, -1)
        else:
            # [关键修改] 如果已经是 [B, T, C, H, W]，直接使用
            # 确保 T 维度与 self.num_frames 一致，否则报错
            assert x.shape[1] == self.num_frames, f"Input frames {x.shape[1]} != Model frames {self.num_frames}"
            x_seq = x
            
        B, T, C, H, W = x_seq.shape
        
        # 1. 变形为 [B*C, T, H, W] 以进行 2D 卷积处理 (T视作通道)
        x_reshaped = x_seq.permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
        
        # 2. 执行时空轨迹提取
        x_static = self.temporal_conv(x_reshaped) # -> [B*C, 1, H, W]
        
        # 3. 多视角空间扫描或简化卷积
        if not self.no_multiview:
            v1 = self.branch1(x_static)
            v2 = self.branch2(x_static)
            v3 = self.branch3(x_static)
            v4 = self.branch4(x_static)
            views = torch.cat([v1, v2, v3, v4], dim=1)
            views = self.isolated_se(views)
            views_flat = views.view(B, C * self.num_views, H, W)
            x_act = self.act(self.bn_shared(views_flat))
            return self.mixer(x_act)
        else:
            views = self.simple_conv(x_static)
            views_flat = views.view(B, C * self.num_views, H, W)
            x_act = self.act(self.bn_shared(views_flat))
            return self.mixer(x_act)


# =============================================================================
# 2. 频域主干 (ConvNeXt-IN)
# =============================================================================

class ConvNeXtBlock_IN(nn.Module):
    """
    ConvNeXt Block with Instance / Batch Normalization
    解决跨被试差异 (IN) + 模拟 Transformer 视野 (7x7 Conv)
    """
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6, norm_type='in'):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        if norm_type == 'bn':
            self.norm = nn.BatchNorm2d(dim)
        else:
            self.norm = nn.InstanceNorm2d(dim, affine=True)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1) 
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x

class AdvancedStack(nn.Module):
    def __init__(self, in_ch=48, depth=4, drop_path_rate=0.1, norm_type='in'):
        super().__init__()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            ConvNeXtBlock_IN(dim=in_ch, drop_path=dp_rates[i], norm_type=norm_type)
            for i in range(depth)
        ])

    def forward(self, x):
        return self.blocks(x)

# =============================================================================
# 3. 时域主干 (Multi-Scale Parallel + Robust Output)
# =============================================================================

class EfficientTimeAttention(nn.Module):
    """
    Linear Attention O(T)
    """
    def __init__(self, in_ch=48, num_heads=8, head_dim=16, dropout=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim
        
        self.to_q = nn.Conv1d(in_ch, inner_dim, kernel_size=1, bias=False)
        self.to_k = nn.Conv1d(in_ch, inner_dim, kernel_size=1, bias=False)
        self.to_v = nn.Conv1d(in_ch, inner_dim, kernel_size=1, bias=False)
        
        self.to_out = nn.Sequential(
            nn.Conv1d(inner_dim, in_ch, kernel_size=1),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, C, T = x.shape
        q = self.to_q(x).view(B, self.num_heads, self.head_dim, T)
        k = self.to_k(x).view(B, self.num_heads, self.head_dim, T)
        v = self.to_v(x).view(B, self.num_heads, self.head_dim, T)
        
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d n, b h d e -> b h e n', q, context)
        
        out = out.reshape(B, -1, T)
        return self.to_out(out) + x

class MultiScaleRawEncoder(nn.Module):
    """
    [并行多尺度编码器]
    输出端包含 InstanceNorm + Tanh，确保指导向量 g 分布稳定
    """
    def __init__(self, in_ch=62, out_ch=48, time_len=200, no_multiscale=False, no_time_attention=False):
        super().__init__()
        self.no_multiscale = bool(no_multiscale)
        self.no_time_attention = bool(no_time_attention)

        if not self.no_multiscale:
            branch_dim = out_ch // 3
            self.conv_small = nn.Sequential(
                nn.Conv1d(in_ch, branch_dim, kernel_size=5, padding=2),
                nn.InstanceNorm1d(branch_dim, affine=True),
                nn.GELU()
            )
            self.conv_med = nn.Sequential(
                nn.Conv1d(in_ch, branch_dim, kernel_size=17, padding=8),
                nn.InstanceNorm1d(branch_dim, affine=True),
                nn.GELU()
            )
            self.conv_large = nn.Sequential(
                nn.Conv1d(in_ch, branch_dim, kernel_size=35, padding=17),
                nn.InstanceNorm1d(branch_dim, affine=True),
                nn.GELU()
            )
            self.fusion = nn.Conv1d(branch_dim * 3, out_ch, kernel_size=1)
        else:
            self.conv_single = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=17, padding=8),
                nn.InstanceNorm1d(out_ch, affine=True),
                nn.GELU(),
            )
            self.fusion = nn.Identity()

        if self.no_time_attention:
            self.attn = nn.Identity()
        else:
            self.attn = EfficientTimeAttention(in_ch=out_ch)
        # [修改] 移除 Pooling，保留 [B, C, T]
        # self.pool = nn.AdaptiveAvgPool1d(1)
        
        # 4. 稳健输出投影
        self.proj_final = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=1),
            nn.InstanceNorm1d(out_ch, affine=True), # [修改] 对齐频域分支的 IN
            nn.Tanh() # 强制限制数值在 [-1, 1]，防止指导信号过大
        )

    def forward(self, x):
        if not self.no_multiscale:
            x1 = self.conv_small(x)
            x2 = self.conv_med(x)
            x3 = self.conv_large(x)
            x_concat = torch.cat([x1, x2, x3], dim=1)
            x_feat = self.fusion(x_concat)
        else:
            x_feat = self.conv_single(x)

        x_global = self.attn(x_feat)
        g = x_global
        return self.proj_final(g)

# =============================================================================
# 4. 智能融合模块 (Gated-FiLM + 冗余修复)
# =============================================================================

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
    """
    [智能防御版 FiLM]
    引入"置信度门控 (Confidence Gate)"：
    模型不仅生成调制参数，还自己评估"这个调制靠不靠谱"。
    如果遇到离谱的测试样本，Gate 会自动关闭调制，防止Loss爆炸。
    """
    def __init__(self, c=48, hid=64):
        super().__init__()
        # 1. 生成调制参数 Scale
        self.scale_gen = nn.Sequential(
            nn.Linear(c, hid), nn.GELU(), nn.Linear(hid, c)
        )
        
        # 2. 生成置信度门控 Gate (输出 0~1 的标量)
        # 它看一眼指导向量 g，判断这是否是一个"正常"的信号
        self.confidence_gate = nn.Sequential(
            nn.Linear(c, hid // 2),
            nn.Tanh(), # Tanh 把特征压缩到 -1~1，方便判断分布
            nn.Linear(hid // 2, 1),
            nn.Sigmoid() # 输出 0(不可信) ~ 1(可信)
        )
        
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, Xf, g, disable=False):
        """
        Xf: [B, 48, 32, 32]
        g:  [B, 48, 1]
        """
        if disable: return Xf
        
        g_t = g.transpose(1, 2) # [B, 1, 48]
        
        # A. 计算原始调制系数 (Scale)
        raw_scale = torch.sigmoid(self.scale_gen(g_t)).transpose(1, 2) # [B, 48, 1]
        
        # B. 计算置信度 (Confidence Score)
        # 如果 g 的数值分布很奇怪，Gate 网络有能力学到输出 0
        gate_score = self.confidence_gate(g_t).transpose(1, 2) # [B, 1, 1]
        self.last_gate_score_per_sample = gate_score.mean(dim=-1).squeeze(1)
        
        # C. 加权调制
        # 最终 Scale = Gate * Raw_Scale
        # 如果 Gate 是 0，final_scale 就是 0，意味着"不调制" (Xf * 1.0)
        final_scale = gate_score * raw_scale
        
        # D. 应用
        Y = Xf.unsqueeze(2) * (1.0 + self.alpha * final_scale.unsqueeze(-1).unsqueeze(-1))
        
        # 记录 Gate 的均值，方便在验证/测试时监控
        if not self.training:
            self.last_gate_score = gate_score.mean().item()
            
        return Y

class FreqOnlyECAFiLM(nn.Module):
    """
    [核心模块 - 修复版] 融合模块
    修复：T=1 时跳过冗余计算；使用 GatedFilmModulator
    """
    def __init__(self, c_each=48, hid=64, use_shift=False, use_eca=True):
        super().__init__()
        self.use_eca = bool(use_eca)
        self.eca = ECA2d(channels=c_each) if self.use_eca else nn.Identity()
        
        # 使用 GatedFilmModulator 进行智能调制
        self.film = GatedFilmModulator(c=c_each, hid=hid)
        
        # 仅在 T > 1 时使用，兼容保留
        self.att_conv = nn.Sequential(
            nn.Conv1d(c_each, c_each // 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(c_each // 4),
            nn.ReLU(),
            nn.Conv1d(c_each // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.stats = {}

    def forward(self, Xf, g36, disable_eca=False, disable_film=False):
        # 1. ECA 通道自注意力
        if self.use_eca:
            w = self.eca(Xf)
            Xf_att = Xf * w
        else:
            Xf_att = Xf
        
        # 2. Gated FiLM 时域调制
        out_seq = self.film(Xf_att, g36, disable=disable_film)
        
        # 记录 Gate 状态用于调试
        if not self.training and hasattr(self.film, 'last_gate_score'):
            self.stats['gate_confidence'] = self.film.last_gate_score
            if hasattr(self.film, "last_gate_score_per_sample"):
                self.stats['gate_confidence_per_sample'] = self.film.last_gate_score_per_sample.detach()

        if disable_film:
            if out_seq.size(2) == 1: return out_seq.squeeze(2)
            return out_seq
        
        # [修复] 冗余计算判定：如果时间维度 T=1，直接降维返回
        if out_seq.size(2) == 1:
            return out_seq.squeeze(2) # -> [B, 48, H, W]
        
        # 3. 动态聚合 (仅当 T > 1 时执行)
        att_map = self.att_conv(g36) 
        att_expanded = att_map.view(att_map.size(0), 1, att_map.size(2), 1, 1)
        
        numerator = torch.sum(out_seq * att_expanded, dim=2)
        denominator = torch.sum(att_expanded, dim=2) + 1e-6
        out = numerator / denominator
        return out

class LightMultiScaleHead(nn.Module):
    def __init__(self, in_ch=48, num_classes=3, dropout=0.5):
        super().__init__()
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.pool2 = nn.AdaptiveAvgPool2d(8)
        total_features = in_ch * (1 + 8 * 8)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_features, num_classes)
        )

    def forward(self, x):
        global_feat = self.pool1(x).view(x.size(0), -1)
        region_feat = self.pool2(x).view(x.size(0), -1)
        fused_feat = torch.cat([global_feat, region_feat], dim=1)
        fused_feat = F.normalize(fused_feat, p=2, dim=1) # L2 Norm
        logits = self.fc(fused_feat)
        return logits, torch.softmax(logits, dim=1)

# =============================================================================
# 5. 主网络
# =============================================================================

class EEGEmotionNet(nn.Module):
    def __init__(
            self,
            num_classes: int = 3,
            ms_depth: int = 4,
            freq_ch: int = 5,
            dropout: float = 0.5,
            ablate: str = "none",
            use_convnext_bn: bool = False,
            time_pooling: str = "mean",
            disable_time_branch: bool = False,
            **kwargs
    ):
        super().__init__()

        ablation = str(ablate or "none").strip().lower()
        self.ablation = ablation
        self.no_film = ablation in ("no_film", "nofilm", "no_filmmod", "no_filmmodulator")
        self.no_time_multiscale = ablation in ("no_time_multiscale", "notime_multiscale")
        self.no_time_attention = ablation in ("no_time_attention", "notime_attention")
        self.no_freq_multiview = ablation in ("no_freq_multiview", "nofreq_multiview")
        self.no_segate = ablation in ("no_segate", "nosegate")
        self.no_convnext = ablation in ("no_convnext", "convnext_off", "convnext_no")
        self.disable_time_branch = bool(disable_time_branch)
        self.time_pooling = str(time_pooling or "mean").strip().lower()
        if self.time_pooling not in ("mean", "mean_std"):
            raise ValueError(f"time_pooling 仅支持 'mean' 或 'mean_std'，收到 {self.time_pooling}")
        # convnext not fully removed: BN variant if requested
        self.convnext_norm = 'bn' if use_convnext_bn or ablation == 'convnext_bn' else 'in'

        # 1. 频域分支 (Spatial / Energy)
        self.freq_scanner = BandSharedMultiView(
            num_bands=freq_ch,
            num_views=12,  # 4 branches * 3 channels = 12
            out_ch=48,
            num_frames=3,
            use_segate=not self.no_segate,
            no_multiview=self.no_freq_multiview,
        )

        # 频域主干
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

        # 2. 时域分支 (Micro-Texture)
        self.time_enc = MultiScaleRawEncoder(
            in_ch=62, out_ch=48, time_len=200,
            no_multiscale=self.no_time_multiscale,
            no_time_attention=self.no_time_attention,
        )
        self.time_stats_proj = nn.Linear(96, 48) if self.time_pooling == "mean_std" else None

        # 3. 融合模块 (Gated FiLM)
        self.fusion = FreqOnlyECAFiLM(c_each=48, hid=64, use_shift=False, use_eca=not self.no_segate)
        self.post_drop = nn.Dropout2d(p=dropout)

        # 4. 投影头 (Projection Head for Contrastive Learning)
        # 结构: Linear -> ReLU -> Linear
        self.projection_head = nn.Sequential(
            nn.Linear(48, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 32) # Project to 32-dim space
        )

        # 5. 分类头
        self.head_simple = LightMultiScaleHead(in_ch=48, num_classes=num_classes, dropout=dropout)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.InstanceNorm2d, nn.InstanceNorm1d)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def set_ablation(self, ablate: str):
        ablation = str(ablate or "none").strip().lower()
        self.ablation = ablation
        self.no_film = ablation in ("no_film", "nofilm", "no_filmmod", "no_filmmodulator")
        self.no_time_multiscale = ablation in ("no_time_multiscale", "notime_multiscale")
        self.no_time_attention = ablation in ("no_time_attention", "notime_attention")
        self.no_freq_multiview = ablation in ("no_freq_multiview", "nofreq_multiview")
        self.no_segate = ablation in ("no_segate", "nosegate")
        self.no_convnext = ablation in ("no_convnext", "convnext_off", "convnext_no")

        self.freq_scanner.no_multiview = self.no_freq_multiview
        self.freq_scanner.use_segate = (not self.no_segate)
        self.freq_scanner.isolated_se = SEGate(12) if not self.no_segate else nn.Identity()

        if self.no_convnext:
            self.ms = nn.Sequential(
                nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.SiLU(),
                nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
            )

        self.time_enc.no_multiscale = self.no_time_multiscale
        self.time_enc.no_time_attention = self.no_time_attention
        self.fusion.use_eca = not self.no_segate
        self.fusion.eca = ECA2d(channels=48) if not self.no_segate else nn.Identity()

    def _broadcast_time_map(self, g36: torch.Tensor, hw: Tuple[int, int] = (32, 32)) -> torch.Tensor:
        # [修改] 允许保留时间维度进行广播
        # g36: [B, C, T] -> [B, C, T, 1, 1] -> [B, C, T, H, W]
        # 或者如果需要降维到静态图：
        if g36.dim() == 3:
             # 如果上层需要静态特征图，这里可以 mean，但对于辅助损失，我们可能希望保留
             # 暂时保持 mean 以兼容后续的 4D 处理，或者修改 head
             # 这里先不动，因为下面的 head_simple 是 2D 的
            g36 = g36.mean(dim=2)
            
        B, C = g36.shape
        H, W = hw
        return g36.view(B, C, 1, 1).expand(-1, -1, H, W)

    def _pool_time_features(self, g48: torch.Tensor):
        if g48.dim() != 3:
            return g48

        if self.time_pooling == "mean_std":
            time_mean = g48.mean(dim=2)
            time_std = g48.std(dim=2, unbiased=False)
            time_query = torch.cat([time_mean, time_std], dim=1)
            time_proj = self.time_stats_proj(time_query)
            return time_proj.unsqueeze(-1)

        return g48.mean(dim=2, keepdim=True)

    def forward(self, freq_imgs: torch.Tensor, time_seq: torch.Tensor):
        # 1. 频域流
        # [B, T, C, H, W] -> BandSharedMultiView -> [B, 48, H, W] (这里被压缩了！)
        # BandSharedMultiView 的 temporal_conv 把 T 维度融合成了 1
        # 所以 X_freq48 实际上已经是静态图 [B, 48, H, W]
        x = self.freq_scanner(freq_imgs) 
        X_freq48 = self.ms(x)            

        # 2. 时域流
        # g48: [B, 48, T_time] (注意：这个 T_time 是 time_seq 的长度压缩后的，比如 200 -> 1)
        # 之前的代码里移除了 Pooling，所以现在 g48 是 [B, 48, T_feat]
        g48 = self.time_enc(time_seq)    
        
        # [关键修复] 维度对齐
        # 频域特征已经是静态的 [B, 48, 32, 32]，因为它经过了 temporal_conv (3->1)
        # 时域特征 g48 如果是 [B, 48, T]，我们需要决定如何融合
        # 频域分支最终是静态图，因此时域侧在融合前也压缩成 [B, 48, 1]
        g48_pooled = self._pool_time_features(g48)

        # 3. 融合
        if self.disable_time_branch:
            X_fused48 = X_freq48
        elif self.no_film:
            # 简单的 Add 方案（或基础的 Concat+1x1）
            g_map = self._broadcast_time_map(g48_pooled, hw=(freq_imgs.shape[-2], freq_imgs.shape[-1]))
            X_fused48 = X_freq48 + g_map
        else:
            X_fused48 = self.fusion(X_freq48, g48_pooled)

        # 4. 正则与分类
        X_fused48 = self.post_drop(X_fused48)
        logits, probs = self.head_simple(X_fused48)

        # 辅助输出
        X_time48 = self._broadcast_time_map(g48, hw=(freq_imgs.shape[-2], freq_imgs.shape[-1]))
        
        # 计算投影特征 (Pooling -> Projection -> Normalize)
        # Global Average Pooling [B, 48, H, W] -> [B, 48]
        feat_pooled = F.adaptive_avg_pool2d(X_fused48, 1).flatten(1)
        proj_feat = self.projection_head(feat_pooled)
        proj_feat = F.normalize(proj_feat, dim=1)

        aux = {
            "X_freq36": X_freq48, 
            "X_time36": X_time48,
            "X_fused36": X_fused48,
            "proj_feat": proj_feat, # for SupConLoss
        }
        if not self.training:
            # 记录门控平均置信度，用于观察模型在测试集上是否"缺乏信心"
            aux.update(self.fusion.stats)
            
        return logits, probs, aux

if __name__ == "__main__":
    freq_data = torch.randn(2, 5, 32, 32)
    time_seq = torch.randn(2, 62, 600)
    model = EEGEmotionNet(num_classes=3, freq_ch=5, time_pooling="mean_std")
    logits, probs, aux = model(freq_data, time_seq)
    
    print("-" * 40)
    print("Dual-Stream Gated-FiLM EEGNet Output Check:")
    print(f"Logits: {logits.shape}")
    print(f"Features: {aux['X_fused36'].shape}")
    
    if 'gate_confidence' in aux:
        print(f"Gate Confidence: {aux['gate_confidence']:.4f}")
        
    print(f"Total Params: {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 40)

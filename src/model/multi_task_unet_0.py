# Copyright 2022 CircuitNet. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from torch.nn.init import kaiming_normal_, constant_

# 极简版MultiTaskUNet：移除冗余层，确保通道100%匹配
class MultiTaskUNet(nn.Module):
    def __init__(self, 
                 in_channels=11,
                 out_channels=2,
                 encoder_channels=[64, 128, 256, 512],
                 decoder_channels=[256, 128, 64, 32],
                 dropout=0.1,
                 use_std_attn=True,
                 use_cross_task=True,
                 input_size=(256, 256)):
        super().__init__()
        self.in_channels = in_channels
        self.input_size = input_size
        
        # ========== 编码器（极简版，通道严格传递） ==========
        self.enc0 = nn.Sequential(  # 11→64, 256×256
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.PReLU()
        )
        self.enc1 = nn.Sequential(  # 64→128, 128×128
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.PReLU(),
            ResBlock(128, 128) if use_std_attn else nn.Identity(),
            nn.Dropout(dropout)
        )
        self.enc2 = nn.Sequential(  # 128→256, 64×64
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.PReLU(),
            ResBlock(256, 256) if use_std_attn else nn.Identity(),
            nn.Dropout(dropout)
        )
        self.enc3 = nn.Sequential(  # 256→512, 32×32
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.PReLU(),
            ResBlock(512, 512) if use_std_attn else nn.Identity(),
            nn.Dropout(dropout)
        )

        # ========== 瓶颈层 ==========
        self.bottleneck = nn.Sequential(
            ResBlock(512, 512),
            nn.BatchNorm2d(512),
            nn.Dropout(dropout)
        )

        # ========== 解码器（Congestion+DRC，通道严格匹配） ==========
        # Congestion解码器
        self.dec_cong0 = DecoderBlock(512+256, 256)  # 32→64
        self.dec_cong1 = DecoderBlock(256+128, 128)  # 64→128
        self.dec_cong2 = DecoderBlock(128+64, 64)    # 128→256
        self.dec_cong3 = DecoderBlock(64+64, 32)     # 256→256
        self.out_cong = nn.Conv2d(32, 1, 1)

        # DRC解码器（与Congestion结构完全一致）
        self.dec_drc0 = DecoderBlock(512+256, 256)
        self.dec_drc1 = DecoderBlock(256+128, 128)
        self.dec_drc2 = DecoderBlock(128+64, 64)
        self.dec_drc3 = DecoderBlock(64+64, 32)
        self.out_drc = nn.Conv2d(32, 1, 1)

        # 跨任务交互（简化版）
        self.cross_task = nn.Conv2d(32, 32, 1) if use_cross_task else nn.Identity()
        self.cross_weight = 0.3

        # 初始化所有参数（强制重置，清除旧缓存）
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """强制初始化所有层参数，清除旧缓存"""
        if isinstance(m, nn.Conv2d):
            kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            if m.bias is not None:
                constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            constant_(m.weight, 1)
            constant_(m.bias, 0)
            # 强制重置running_mean/running_var
            m.running_mean = torch.zeros(m.num_features)
            m.running_var = torch.ones(m.num_features)

    def forward(self, x):
        # ========== 编码器：提取跳连特征 ==========
        e0 = self.enc0(x)  # [B,64,256,256]
        e1 = self.enc1(e0)  # [B,128,128,128]
        e2 = self.enc2(e1)  # [B,256,64,64]
        e3 = self.enc3(e2)  # [B,512,32,32]

        # ========== 瓶颈层 ==========
        b = self.bottleneck(e3)  # [B,512,32,32]

        # ========== Congestion解码器 ==========
        d0_cong = self.dec_cong0(b, e2)  # [B,256,64,64]
        d1_cong = self.dec_cong1(d0_cong, e1)  # [B,128,128,128]
        d2_cong = self.dec_cong2(d1_cong, e0)  # [B,64,256,256]
        d3_cong = self.dec_cong3(d2_cong, e0)  # [B,32,256,256]
        out_cong = self.out_cong(d3_cong)

        # ========== DRC解码器 ==========
        d0_drc = self.dec_drc0(b, e2)
        d1_drc = self.dec_drc1(d0_drc, e1)
        d2_drc = self.dec_drc2(d1_drc, e0)
        d3_drc = self.dec_drc3(d2_drc, e0)
        
        # 跨任务交互
        d3_drc = d3_drc + self.cross_weight * self.cross_task(d3_cong)
        out_drc = self.out_drc(d3_drc)

        return out_cong, out_drc

# ========== 极简辅助模块（确保通道100%匹配） ==========
class ResBlock(nn.Module):
    def __init__(self, channels, channels_out=None):
        super().__init__()
        channels_out = channels_out or channels
        self.conv1 = nn.Conv2d(channels, channels_out, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels_out)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels_out)
        self.prelu = nn.PReLU()
        self.shortcut = nn.Identity() if channels == channels_out else nn.Conv2d(channels, channels_out, 1)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.prelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.prelu(out + residual)

class DecoderBlock(nn.Module):
    """极简解码器块：上采样+拼接+卷积，通道严格匹配"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),  # 通道=out_channels，100%匹配
            nn.PReLU(),
            ResBlock(out_channels)
        )

    def forward(self, x, skip):
        x = self.upsample(x) if x.shape[-1] != skip.shape[-1] else x
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

# ========== 模型构建函数（确保无参数缓存） ==========
def build_model(cfg):
    # 强制使用极简版参数配置，避免通道冲突
    model = MultiTaskUNet(
        in_channels=cfg.in_channels,
        encoder_channels=[64, 128, 256, 512],
        decoder_channels=[256, 128, 64, 32],
        use_std_attn=cfg.use_std_attn,
        use_cross_task=cfg.use_cross_task
    )
    
    # 清空可能的预训练权重缓存
    if hasattr(cfg, 'pretrained') and cfg.pretrained:
        print("⚠️  禁用预训练权重加载，避免通道不匹配！")
    
    print(f"✅ 极简版模型构建完成！参数总数：{sum(p.numel() for p in model.parameters()):,}")
    print(f"✅ 核心配置：StdAttention={cfg.use_std_attn}, CrossTask={cfg.use_cross_task}")
    return model
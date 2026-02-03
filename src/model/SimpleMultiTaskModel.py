# Copyright 2022 CircuitNet. All rights reserved.
import torch
import torch.nn as nn
import os


class SimpleMultiTaskModel(nn.Module):
    def __init__(self, in_channels=11, out_channels=2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 共享编码器（极简：2卷积+池化）
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.PReLU(),
            nn.MaxPool2d(2),  # [B,32,128,128]
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.PReLU(),
            nn.MaxPool2d(2)   # [B,64,64,64]
        )

        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.PReLU()
        )

        # 双任务解码器（完全一致，极简无跳连）
        self.decoder_cong = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),  # [B,128,256,256]
            nn.Conv2d(128, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.PReLU(),
            nn.Conv2d(32, 1, 1)  # 输出[B,1,256,256]
        )

        self.decoder_drc = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.PReLU(),
            nn.Conv2d(32, 1, 1)
        )

        # 权重初始化（核心修复：nonlinearity='leaky_relu'替代'prelu'）
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 修复：PReLU用leaky_relu替代，PyTorch不支持nonlinearity='prelu'
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 前向传播：输入→编码器→瓶颈层→双解码器
        feat = self.encoder(x)
        feat = self.bottleneck(feat)
        cong_pred = self.decoder_cong(feat)
        drc_pred = self.decoder_drc(feat)
        return cong_pred, drc_pred


def build_model(cfg):
    """兼容argparse.Namespace和dict两种参数格式"""
    # 解析输入/输出通道数
    if hasattr(cfg, 'in_channels'):
        in_channels = cfg.in_channels
        out_channels = cfg.out_channels
    else:
        in_channels = cfg.get('in_channels', 11)
        out_channels = cfg.get('out_channels', 2)

    # 初始化模型
    model = SimpleMultiTaskModel(
        in_channels=in_channels,
        out_channels=out_channels
    )

    # 可选加载预训练权重（极简模型无需）
    if (hasattr(cfg, 'pretrained') and cfg.pretrained is not None and os.path.exists(cfg.pretrained)) or \
       (isinstance(cfg, dict) and cfg.get('pretrained') and os.path.exists(cfg['pretrained'])):
        print("⚠️ Simple model doesn't need pretrained weights, skipping load.")
    
    return model
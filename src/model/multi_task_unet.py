# Copyright 2022 CircuitNet. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, skip_channels, out_channels, bilinear=True):
        super().__init__()
        self.in_channels = in_channels
        self.skip_channels = skip_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # After concatenation: in_channels + skip_channels -> out_channels
            self.conv = DoubleConv(in_channels + skip_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
            # After upsampling: in_channels -> in_channels, then concatenate with skip_channels
            self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class StdAttention(nn.Module):
    """Standard deviation attention module"""
    def __init__(self, in_channels, reduction=4):
        super(StdAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        b, c, _, _ = x.size()
        std = x.view(b, c, -1).std(dim=2, keepdim=False)
        std = std.view(b, c, 1, 1)
        y = self.avg_pool(std)
        y = self.fc(y.view(b, c)).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CrossTaskInteraction(nn.Module):
    """Cross-task interaction module - 确保混合精度兼容性"""
    def __init__(self, task1_channels, task2_channels, reduction=4):
        super(CrossTaskInteraction, self).__init__()
        self.task1_channels = task1_channels
        self.task2_channels = task2_channels
        
        # Task-specific processing
        self.task1_conv = nn.Conv2d(task1_channels, task1_channels, kernel_size=1)
        self.task2_conv = nn.Conv2d(task2_channels, task2_channels, kernel_size=1)
        
        # Cross-task attention
        total_channels = task1_channels + task2_channels
        
        # 确保reduction不会导致0通道
        reduced_channels = max(1, total_channels // reduction)
        
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(total_channels, reduced_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, total_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, task1_feat, task2_feat):
        # Concatenate features from both tasks
        combined_feat = torch.cat([task1_feat, task2_feat], dim=1)
        
        # 在某些操作中确保使用适当的精度
        with torch.cuda.amp.autocast(enabled=False):  # 在注意力计算中禁用自动混合精度
            attention_weights = self.attention(combined_feat.float())  # 确保使用float32
        
        # Split attention weights back to individual tasks
        task1_att, task2_att = torch.split(attention_weights, 
                                          [self.task1_channels, self.task2_channels], 
                                          dim=1)
        
        # Apply attention to respective features
        attended_task1 = task1_feat * task1_att
        attended_task2 = task2_feat * task2_att
        
        return attended_task1, attended_task2


class MultiTaskUNet(nn.Module):
    def __init__(self, 
                 in_channels=11, 
                 task1_out_channels=1,  # Congestion prediction
                 task2_out_channels=1,  # DRC prediction
                 encoder_channels=[64, 128, 256, 512],
                 decoder_channels=[256, 128, 64, 32],
                 dropout=0.1,
                 use_std_attn=True,
                 use_cross_task=True,
                 activation='ReLU',
                 bilinear=True):
        super(MultiTaskUNet, self).__init__()
        
        self.n_channels = in_channels
        self.task1_out_channels = task1_out_channels
        self.task2_out_channels = task2_out_channels
        self.bilinear = bilinear
        self.use_std_attn = use_std_attn
        self.use_cross_task = use_cross_task
        
        # Activation function
        if activation == 'PReLU':
            self.activation = nn.PReLU()
        else:
            self.activation = nn.ReLU(inplace=True)
        
        # Initial convolution
        self.inc = DoubleConv(in_channels, encoder_channels[0])
        
        # Encoder (downsampling path)
        self.enc_layers = nn.ModuleList()
        prev_enc_ch = encoder_channels[0]
        for i in range(1, len(encoder_channels)):
            self.enc_layers.append(Down(prev_enc_ch, encoder_channels[i]))
            prev_enc_ch = encoder_channels[i]
        
        # Bottleneck - 增加一些容量
        self.bottom = nn.Sequential(
            DoubleConv(encoder_channels[-1], encoder_channels[-1]),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            DoubleConv(encoder_channels[-1], encoder_channels[-1])
        )
        
        # Standard deviation attention modules (if enabled)
        if self.use_std_attn:
            self.std_attention_layers = nn.ModuleList([
                StdAttention(ch) for ch in encoder_channels
            ])
            self.std_attention_bottom = StdAttention(encoder_channels[-1])
        
        # Decoder (upsampling path) - 使用更平滑的通道过渡
        self.dec_layers = nn.ModuleList()
        # Start decoding from bottleneck output
        prev_dec_ch = encoder_channels[-1]  # 512 (bottleneck output)
        
        for i, dec_ch in enumerate(decoder_channels):
            # Get skip connection channel from corresponding encoder layer
            skip_ch_idx = -(i+2) if i < len(encoder_channels)-1 else 0
            skip_ch = encoder_channels[skip_ch_idx] if skip_ch_idx != 0 else encoder_channels[0]
            
            # Create Up module with correct channels
            up_layer = Up(prev_dec_ch, skip_ch, dec_ch, bilinear)
            self.dec_layers.append(up_layer)
            
            # Update prev_dec_ch for next iteration
            prev_dec_ch = dec_ch
        
        # Task-specific heads - 增加一些容量
        final_channels = decoder_channels[-1]
        self.task1_head = nn.Sequential(
            DoubleConv(final_channels, final_channels),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            DoubleConv(final_channels, final_channels // 2),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            OutConv(final_channels // 2, task1_out_channels)
        )
        
        self.task2_head = nn.Sequential(
            DoubleConv(final_channels, final_channels),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            DoubleConv(final_channels, final_channels // 2),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            OutConv(final_channels // 2, task2_out_channels)
        )
        
        # Cross-task interaction module (if enabled)
        if self.use_cross_task:
            self.cross_task_interaction = CrossTaskInteraction(
                task1_out_channels, task2_out_channels
            )
    
    def forward(self, x):
        # Encoder path - store intermediate results for skip connections
        enc_outputs = []
        
        x = self.inc(x)
        if self.use_std_attn:
            x = self.std_attention_layers[0](x)
        enc_outputs.append(x)
        
        for i, enc_layer in enumerate(self.enc_layers):
            x = enc_layer(enc_outputs[-1])
            if self.use_std_attn and i+1 < len(self.std_attention_layers):
                x = self.std_attention_layers[i+1](x)
            enc_outputs.append(x)
        
        # Bottleneck
        x = self.bottom(enc_outputs[-1])
        if self.use_std_attn:
            x = self.std_attention_bottom(x)
        
        # Decoder path - use skip connections from encoder
        for i, dec_layer in enumerate(self.dec_layers):
            # Get skip connection from corresponding encoder layer
            # dec[0] connects to enc[-2], dec[1] to enc[-3], etc.
            skip_idx = -(i+2)
            if abs(skip_idx) > len(enc_outputs):
                skip_feature = enc_outputs[0]  # fallback
            else:
                skip_feature = enc_outputs[skip_idx]
            
            x = dec_layer(x, skip_feature)
        
        # Apply activation
        x = self.activation(x)
        
        # Generate outputs for both tasks
        task1_out = self.task1_head(x)
        task2_out = self.task2_head(x)
        
        # Apply cross-task interaction if enabled
        if self.use_cross_task:
            task1_out, task2_out = self.cross_task_interaction(task1_out, task2_out)
        
        # Apply sigmoid to ensure outputs are in [0, 1] range
        task1_out = torch.sigmoid(task1_out)
        task2_out = torch.sigmoid(task2_out)
        
        return task1_out, task2_out


def build_model(cfg):
    """Build model from config"""
    return MultiTaskUNet(
        in_channels=cfg.in_channels,
        task1_out_channels=1,
        task2_out_channels=1,
        encoder_channels=cfg.encoder_channels,
        decoder_channels=cfg.decoder_channels,
        dropout=cfg.dropout,
        use_std_attn=cfg.use_std_attn,
        use_cross_task=cfg.use_cross_task,
        activation=cfg.activation
    )


if __name__ == "__main__":
    # Test the model
    model = MultiTaskUNet(
        in_channels=11,
        task1_out_channels=1,
        task2_out_channels=1,
        encoder_channels=[64, 128, 256, 512],
        decoder_channels=[256, 128, 64, 32],
        use_std_attn=True,
        use_cross_task=True,
        activation='PReLU'
    )
    
    # Create dummy input
    x = torch.randn(2, 11, 256, 256)
    
    # Forward pass
    task1_out, task2_out = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Task 1 output shape: {task1_out.shape}")
    print(f"Task 2 output shape: {task2_out.shape}")
    print("✅ Model test passed!")
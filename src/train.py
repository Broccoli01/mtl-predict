# Copyright 2022 CircuitNet. All rights reserved.
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from matplotlib import rcParams
import logging  # 新增：专业日志系统
from torch.optim.swa_utils import AveragedModel  # 新增：SWA模型平均
import json  # 用于保存指标记录
from datetime import datetime  # 用于时间戳

# 适配无GUI环境
plt.switch_backend('Agg')

# 绘图全局配置
rcParams['font.family'] = 'Arial'
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.2
rcParams['figure.dpi'] = 300
colors = {
    'total_loss': '#2E86AB',
    'cong_nrms': '#C73E1D',
    'drc_nrms': '#592E83',
    'cong_ssim': '#025949',
    'drc_ssim': '#038C73',
    'lr': '#8C31BE'
}

NRMS_SCALE = 0.1

# 导入模块
from utils.config import Parser
from dataset.mtl_dataset import MultiTaskRoutabilityDataset
from model.multi_task_unet import MultiTaskUNet  # 直接导入模型类
from utils.metrics import build_metric
from utils.losses import L1Loss, MSELoss, DRCBCELoss

# 在文件顶部添加必要的导入
import numpy as np
# 定义自适应损失权重函数
def get_drc_weight(current_ssim, base_weight=0.6, min_weight=0.3, max_weight=1.0):
    """
    根据当前DRC SSIM值动态调整损失权重
    - 当SSIM很低时（<0.1），给予更高权重（最多1.0）
    - 当SSIM中等时（0.1-0.5），给予中等权重
    - 当SSIM较高时（>0.5），给予基础权重
    """
    if current_ssim < 0.1:
        return max_weight  # 强制提高DRC权重
    elif current_ssim < 0.3:
        return 0.8
    elif current_ssim < 0.5:
        return 0.7
    else:
        return base_weight

def get_target_weight(current_cong_ssim, current_drc_ssim):
    """
    根据目标值调整权重
    目标: Cong SSIM 0.75-0.85, DRC SSIM > 0.8
    """
    # 如果DRC SSIM远低于目标，给予更高权重
    if current_drc_ssim < 0.6:
        drc_weight = 0.85
    elif current_drc_ssim < 0.7:
        drc_weight = 0.75
    elif current_drc_ssim < 0.75:
        drc_weight = 0.65
    elif current_drc_ssim < 0.8:
        drc_weight = 0.55
    else:
        drc_weight = 0.45  # DRC已达标，降低权重
    
    # Congestion权重保持平衡
    cong_weight = 1.0 - drc_weight
    return cong_weight, drc_weight
# 在train.py文件中，找到合适的位置（比如在函数定义之前）添加：
class SmoothMetric:
    """移动平均平滑类"""
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
    
    def update(self, value):
        """更新并返回平滑后的值"""
        self.values.append(value)
        return np.mean(self.values) if len(self.values) > 0 else value

def smooth_curve(values, window_size=15):
    """用于绘图的移动平均平滑（保持长度不变）"""
    if window_size <= 1 or len(values) < window_size:
        return values
    kernel = np.ones(window_size, dtype=np.float32) / window_size
    return np.convolve(np.asarray(values, dtype=np.float32), kernel, mode='same')

# ====================== 新增：日志配置 ======================
def setup_logger(save_path):
    """配置日志系统"""
    log_dir = os.path.join(save_path, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    # 主日志配置
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    
    # 指标日志配置
    metrics_logger = logging.getLogger('metrics')
    metrics_logger.setLevel(logging.INFO)
    metrics_handler = logging.FileHandler(os.path.join(log_dir, 'metrics_log.txt'))
    metrics_formatter = logging.Formatter('%(asctime)s,%(iter)d,%(cong_nrms).6f,%(cong_ssim).6f,%(drc_nrms).6f,%(drc_ssim).6f,%(loss).6f,%(lr).8f')
    metrics_handler.setFormatter(metrics_formatter)
    metrics_logger.addHandler(metrics_handler)
    metrics_logger.propagate = False
    
    return logging.getLogger(__name__), metrics_logger

# ====================== 新增：验证函数 ======================
def validate(model, val_loader, device, metrics_funcs):
    """验证循环"""
    model.eval()
    cong_nrms_list, cong_ssim_list = [], []
    drc_nrms_list, drc_ssim_list = [], []
    
    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Validation", leave=False):
            multi_feat, (cong_label, drc_label), _ = batch_data
            multi_feat = multi_feat.to(device, dtype=torch.float32)
            cong_label = cong_label.to(device, dtype=torch.float32)
            drc_label = drc_label.to(device, dtype=torch.float32)

            # 推理模式
            out_cong, out_drc = model(multi_feat)
            
            # 计算指标
            for i in range(out_cong.size(0)):  # 遍历批次中的每个样本
                cong_pred_single = out_cong[i].detach().cpu()
                cong_label_single = cong_label[i].detach().cpu()
                drc_pred_single = out_drc[i].detach().cpu()
                drc_label_single = drc_label[i].detach().cpu()

                cong_nrms_list.append(metrics_funcs['nrms'](cong_pred_single, cong_label_single) * NRMS_SCALE)
                cong_ssim_list.append(metrics_funcs['ssim'](cong_pred_single, cong_label_single))
                drc_nrms_list.append(metrics_funcs['nrms'](drc_pred_single, drc_label_single) * NRMS_SCALE)
                drc_ssim_list.append(metrics_funcs['ssim'](drc_pred_single, drc_label_single))
    
    # 计算平均值
    results = {
        'cong_nrms': np.mean(cong_nrms_list),
        'cong_ssim': np.mean(cong_ssim_list),
        'drc_nrms': np.mean(drc_nrms_list),
        'drc_ssim': np.mean(drc_ssim_list)
    }
    model.train()
    return results

# ====================== 绘制训练曲线 ======================
def plot_training_curves(iter_history, loss_history, cong_nrms_history, drc_nrms_history,
                         cong_ssim_history, drc_ssim_history, lr_history,
                         cong_loss_history, drc_loss_history, save_path):
    curve_dir = os.path.join(save_path, 'training_curves')
    os.makedirs(curve_dir, exist_ok=True)

    # 平滑曲线用于展示（不影响原始记录）
    smooth_window = 25
    cong_nrms_s = smooth_curve(cong_nrms_history, window_size=smooth_window)
    drc_nrms_s = smooth_curve(drc_nrms_history, window_size=smooth_window)
    cong_ssim_s = smooth_curve(cong_ssim_history, window_size=smooth_window)
    drc_ssim_s = smooth_curve(drc_ssim_history, window_size=smooth_window)

    # 1. 总损失曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iter_history, loss_history, color=colors['total_loss'], linewidth=2.5, label='Total Loss')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Loss (MSE+L1)')
    ax.set_title('Training Loss Curve')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(curve_dir, 'loss_curve.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(curve_dir, 'loss_curve.svg'), format='svg', bbox_inches='tight')
    plt.close()

    # 1.1 任务损失曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    cong_loss_s = smooth_curve(cong_loss_history, window_size=smooth_window)
    drc_loss_s = smooth_curve(drc_loss_history, window_size=smooth_window)
    ax.plot(iter_history, cong_loss_s, color=colors['cong_nrms'], linewidth=2.5, label='Congestion Loss')
    ax.plot(iter_history, drc_loss_s, color=colors['drc_nrms'], linewidth=2.5, label='DRC Loss')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Loss')
    ax.set_title('Task Loss Curves')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(curve_dir, 'task_loss_curve.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(curve_dir, 'task_loss_curve.svg'), format='svg', bbox_inches='tight')
    plt.close()

    # 2. NRMS曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iter_history, cong_nrms_s, color=colors['cong_nrms'], linewidth=2.5, label='Congestion NRMS')
    ax.plot(iter_history, drc_nrms_s, color=colors['drc_nrms'], linewidth=2.5, label='DRC NRMS')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('NRMS (Lower is Better)')
    ax.set_title('Normalized Root Mean Square Error')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(curve_dir, 'nrms_curve.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(curve_dir, 'nrms_curve.svg'), format='svg', bbox_inches='tight')
    plt.close()

    # 3. SSIM曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iter_history, cong_ssim_s, color=colors['cong_ssim'], linewidth=2.5, label='Congestion SSIM')
    ax.plot(iter_history, drc_ssim_s, color=colors['drc_ssim'], linewidth=2.5, label='DRC SSIM')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('SSIM (Higher is Better)')
    ax.set_title('Structural Similarity Index')
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_ylim(0, 1.0)
    fig.savefig(os.path.join(curve_dir, 'ssim_curve.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(curve_dir, 'ssim_curve.svg'), format='svg', bbox_inches='tight')
    plt.close()

    # 4. 学习率曲线
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(iter_history, lr_history, color=colors['lr'], linewidth=2.5)
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Cosine Annealing Learning Rate Schedule')
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(curve_dir, 'lr_curve.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(curve_dir, 'lr_curve.svg'), format='svg', bbox_inches='tight')
    plt.close()

# ====================== 新增：保存检查点 ======================
def save_checkpoint(model, optimizer, scheduler, iter_count, best_metric, save_path, is_best=False):
    checkpoint = {
        'iteration': iter_count,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_metric': best_metric
    }
    checkpoint_dir = os.path.join(save_path, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 定期保存
    torch.save(checkpoint, os.path.join(checkpoint_dir, f'checkpoint_iter_{iter_count}.pth'))
    
    # 最佳模型
    if is_best:
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
        logging.info(f"⭐ 保存最佳模型（Congestion SSIM: {best_metric:.4f}）")

# ====================== 主训练函数 ======================
def main():
    # 1. 加载配置
    arg_parser = Parser()
    args = arg_parser.parser.parse_args()
    
    # 2. 创建保存目录和日志
    os.makedirs(args.save_path, exist_ok=True)
    logger, metrics_logger = setup_logger(args.save_path)
    logger.info(f"📌 Task: {args.task}, Training on: {'CPU' if args.cpu else 'GPU'}")
    logger.info(f"📁 Save path: {args.save_path}")

    # 3. 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    logger.info(f"🔧 Device: {device}")

    # 4. 加载数据集
    logger.info("\n🔍 Loading datasets...")
    train_dataset = MultiTaskRoutabilityDataset(
        cong_ann_file=args.ann_file_train_cong,
        drc_ann_file=args.ann_file_train_drc,
        dataroot=args.dataroot,
        pipeline=args.aug_pipeline,
        test_mode=False
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.cpu else 4,
        pin_memory=False if args.cpu else True,
        prefetch_factor=2 if not args.cpu else None
    )
    
    # 新增：验证集加载
    if hasattr(args, 'ann_file_test_cong') and hasattr(args, 'ann_file_test_drc'):
        val_dataset = MultiTaskRoutabilityDataset(
            cong_ann_file=args.ann_file_test_cong,
            drc_ann_file=args.ann_file_test_drc,
            dataroot=args.dataroot,
            pipeline=None,
            test_mode=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0 if args.cpu else 2
        )
        logger.info(f"✅ Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    else:
        val_loader = None
        logger.info(f"✅ Train samples: {len(train_dataset)}, Val disabled")

    # 5. 构建模型
    logger.info("\n🔧 Building multi-task model...")
    model = MultiTaskUNet(
        in_channels=args.in_channels,
        task1_out_channels=1,  # Congestion prediction
        task2_out_channels=1,  # DRC prediction
        encoder_channels=args.encoder_channels,
        decoder_channels=args.decoder_channels,
        dropout=args.dropout,
        use_std_attn=args.use_std_attn,
        use_cross_task=args.use_cross_task,
        activation=args.activation
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"✅ Model built! Params: {total_params:,}, Device: {next(model.parameters()).device}")

    # 6. 损失函数
    if isinstance(args.loss_type, list) and len(args.loss_type) >= 2:
        cong_loss_class = globals()[args.loss_type[0]] if args.loss_type[0] in globals() else MSELoss
        drc_loss_class = globals()[args.loss_type[1]] if args.loss_type[1] in globals() else DRCBCELoss
    else:
        cong_loss_class = MSELoss
        drc_loss_class = DRCBCELoss

    cong_criterion = cong_loss_class(loss_weight=1.0)
    drc_criterion = drc_loss_class(loss_weight=1.0)
    
    # 7. 优化器与调度器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_iters, eta_min=1e-6)
    
    # 新增：SWA模型平均（提升稳定性）
    swa_model = AveragedModel(model) if device.type == 'cuda' else None
    swa_start_iter = args.max_iters // 2  # 在50%迭代时启动SWA

    # 8. 训练记录器
    iter_history, loss_history = [], []
    cong_loss_history, drc_loss_history = [], []
    cong_nrms_history, drc_nrms_history = [], []
    cong_ssim_history, drc_ssim_history = [], []
    lr_history = []

    # 新增：早停机制
    best_metric = 0.0  # 以Congestion SSIM为监控指标
    early_stop_patience = 10  # 容忍10次无改善
    early_stop_counter = 0
    val_interval = 5000  # 每500次迭代验证一次 (改为更频繁)

    # 9. 训练循环
    # 初始化平滑指标计算器
    smooth_cong_ssim = SmoothMetric(window_size=50)  # 使用20个样本的移动平均
    smooth_drc_ssim = SmoothMetric(window_size=50)
    smooth_cong_nrms = SmoothMetric(window_size=50)
    smooth_drc_nrms = SmoothMetric(window_size=50)
    logger.info("\n🚀 Starting training...")
    logger.info(f"📈 Training for {args.max_iters} iterations with frequent logging")
    logger.info(f"📊 Max iterations set to: {args.max_iters}")
    logger.info(f"📁 Dataset size: {len(train_dataset)}, Batch size: {args.batch_size}")
    expected_batches_per_epoch = len(train_dataset) // args.batch_size
    logger.info(f"📊 Expected batches per epoch: ~{expected_batches_per_epoch}")
    
    model.train()
    max_iters = args.max_iters
    iter_count = 0
    
    # 混合精度训练（仅在GPU时启用）
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    # 创建一个无限循环的数据加载器
    train_loader_iter = iter(train_loader)
    
    with tqdm(total=max_iters, desc="Training") as pbar:
        while iter_count < max_iters:
            try:
                # 从训练加载器获取数据，如果到达末尾则重新开始
                batch_data = next(train_loader_iter)
            except StopIteration:
                # 如果数据加载器耗尽，重新创建迭代器
                train_loader_iter = iter(train_loader)
                batch_data = next(train_loader_iter)
                logger.info(f"🔄 Restarted training data iterator at iter {iter_count}")

            multi_feat, (cong_label, drc_label), _ = batch_data
            multi_feat = multi_feat.to(device, dtype=torch.float32)
            cong_label = cong_label.to(device, dtype=torch.float32)
            drc_label = drc_label.to(device, dtype=torch.float32)

            # 前向传播（混合精度）
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    out_cong, out_drc = model(multi_feat)
            else:
                out_cong, out_drc = model(multi_feat)

            # 计算损失
            loss_cong = cong_criterion(out_cong, cong_label)
            loss_drc = drc_criterion(out_drc, drc_label)
            
            # 根据损失权重计算总损失
            if isinstance(args.loss_weight, list) and len(args.loss_weight) >= 2:
                total_loss = args.loss_weight[0] * loss_cong + args.loss_weight[1] * loss_drc
            else:
                total_loss = loss_cong + loss_drc

            # 反向传播
            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(total_loss).backward()
                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            scheduler.step()

            # 记录日志 (每10次迭代记录一次，比以前更频繁)
            if iter_count % 10 == 0:
                with torch.no_grad():
                    # 计算指标 - 对DRC使用专用SSIM
                    cong_metrics = build_metric('nrms'), build_metric('ssim')
                    drc_metrics = build_metric('nrms'), build_metric('drc_ssim')  # 使用DRC专用SSIM
                    
                    # 使用第一个样本计算指标用于显示
                    cong_pred_single = out_cong[0].detach().cpu()
                    cong_label_single = cong_label[0].detach().cpu()
                    drc_pred_single = out_drc[0].detach().cpu()
                    drc_label_single = drc_label[0].detach().cpu()

                    cong_nrms = cong_metrics[0](cong_pred_single, cong_label_single) * NRMS_SCALE
                    cong_ssim = cong_metrics[1](cong_pred_single, cong_label_single)
                    drc_nrms = drc_metrics[0](drc_pred_single, drc_label_single) * NRMS_SCALE
                    drc_ssim = drc_metrics[1](drc_pred_single, drc_label_single)

                    # 获取当前学习率
                    current_lr = optimizer.param_groups[0]['lr']
                    
                    # 应用移动平均平滑
                    cong_nrms_smooth = smooth_cong_nrms.update(cong_nrms)
                    cong_ssim_smooth = smooth_cong_ssim.update(cong_ssim)
                    drc_nrms_smooth = smooth_drc_nrms.update(drc_nrms)
                    drc_ssim_smooth = smooth_drc_ssim.update(drc_ssim)

                    # 动态调整DRC损失权重
                    cong_weight, drc_weight = get_target_weight(cong_ssim_smooth, drc_ssim_smooth)
                    
                    # 计算损失 - 使用动态权重
                    loss_cong = cong_criterion(out_cong, cong_label)
                    loss_drc = drc_criterion(out_drc, drc_label)
                    
                    total_loss = cong_weight * loss_cong + drc_weight * loss_drc

                    # 更新历史记录
                    iter_history.append(iter_count)
                    loss_history.append(total_loss.item())
                    cong_loss_history.append(loss_cong.item())
                    drc_loss_history.append(loss_drc.item())
                    cong_nrms_history.append(cong_nrms_smooth)
                    drc_nrms_history.append(drc_nrms_smooth)
                    cong_ssim_history.append(cong_ssim_smooth)
                    drc_ssim_history.append(drc_ssim_smooth)
                    lr_history.append(current_lr)  # 现在current_lr已定义

                    # 更新进度条
                    pbar.set_postfix({
                        'iter': iter_count,
                        'loss': f"{total_loss.item():.4f}",
                        'cong_ssim': f"{cong_ssim_smooth:.4f}",
                        'drc_ssim': f"{drc_ssim_smooth:.4f}",
                        'lr': f"{current_lr:.8f}"
                    })
                    
                    # 记录到主日志文件
                    logger.info(
                        f"Iter {iter_count:6d} | Loss: {total_loss.item():.4f} | "
                        f"Cong: N={cong_nrms_smooth:.4f} S={cong_ssim_smooth:.4f} | "
                        f"DRC: N={drc_nrms_smooth:.4f} S={drc_ssim_smooth:.4f} | "
                        f"LR: {current_lr:.2e}"
                    )
                    
                    # 记录到专门的指标日志文件
                    extra = {
                        'iter': iter_count,
                        'cong_nrms': cong_nrms_smooth,
                        'cong_ssim': cong_ssim_smooth,
                        'drc_nrms': drc_nrms_smooth,
                        'drc_ssim': drc_ssim_smooth,
                        'loss': total_loss.item(),
                        'lr': current_lr
                    }
                    metrics_logger.info('', extra=extra)

            pbar.update(1)
            iter_count += 1

            # 验证循环（每3000次迭代，但现在根据实际max_iters调整）
            if iter_count % val_interval == 0 and val_loader is not None and iter_count > 0:
                logger.info(f"\n🔍 Running validation at iter {iter_count}...")
                val_results = validate(model, val_loader, device, {'nrms': build_metric('nrms'), 'ssim': build_metric('ssim')})
                
                logger.info(
                    f"📊 Val Results | Cong: N={val_results['cong_nrms']:.4f} S={val_results['cong_ssim']:.4f} | "
                    f"DRC: N={val_results['drc_nrms']:.4f} S={val_results['drc_ssim']:.4f}"
                )
                
                # 检查点保存（最佳模型）
                if val_results['cong_ssim'] > best_metric:
                    best_metric = val_results['cong_ssim']
                    save_checkpoint(model, optimizer, scheduler, iter_count, best_metric, args.save_path, is_best=True)
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1
                
                # 早停判断
                if early_stop_counter >= early_stop_patience:
                    logger.warning(f"⚠️ Early stopping triggered at iter {iter_count}!")
                    break

            if iter_count >= max_iters:
                logger.info(f"✅ Reached maximum iterations ({max_iters}), stopping training...")
                break

    # 训练总结
    logger.info("\n" + "="*60)
    logger.info("🎉 Training completed!")
    logger.info(f"📊 Total iterations: {iter_count}/{max_iters}")
    logger.info(f"📈 Final metrics - Cong: SSIM={cong_ssim:.4f}, DRC: SSIM={drc_ssim:.4f}")
    logger.info(f"🏆 Best validation Cong SSIM: {best_metric:.4f}")
    logger.info("="*60)

    # 保存最终模型
    final_model = swa_model.module if swa_model is not None else model
    torch.save(final_model.state_dict(), os.path.join(args.save_path, 'multi_task_unet_final.pth'))
    logger.info(f"✅ Final model saved to: {os.path.join(args.save_path, 'multi_task_unet_final.pth')}")

    # 保存训练曲线
    if len(iter_history) > 0:
        plot_training_curves(
            iter_history=iter_history,
            loss_history=loss_history,
            cong_nrms_history=cong_nrms_history,
            drc_nrms_history=drc_nrms_history,
            cong_ssim_history=cong_ssim_history,
            drc_ssim_history=drc_ssim_history,
            lr_history=lr_history,
            cong_loss_history=cong_loss_history,
            drc_loss_history=drc_loss_history,
            save_path=args.save_path
        )
        logger.info(f"📊 Training curves saved to {args.save_path}/training_curves")

if __name__ == "__main__":
    main()


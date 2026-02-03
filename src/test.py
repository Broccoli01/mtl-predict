import os
import numpy as np
import torch
from tqdm import tqdm
import time
from dataset.mtl_dataset import MultiTaskRoutabilityDataset
from model.multi_task_unet import MultiTaskUNet
from utils.config import Parser
from utils.metrics import build_metric
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import ndimage
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def resize(input, out_shape):
    dimension = input.shape
    result = ndimage.zoom(input, (out_shape[0] / dimension[0], out_shape[1] / dimension[1]), order=3)
    return result

def std(input):
    if input.max() == 0:
        return input
    else:
        result = (input - input.min()) / (input.max() - input.min())
        return result

def test():
    argp = Parser()
    arg = argp.parser.parse_args()
    arg_dict = vars(arg)

    # 设置设备
    if arg.cpu:
        device = torch.device("cpu")
        print('using cpu for testing')
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f'using {device} for testing')

    # 加载数据集
    print('===> Loading test datasets')
    test_dataset = MultiTaskRoutabilityDataset(
        cong_ann_file=arg.ann_file_test_cong,
        drc_ann_file=arg.ann_file_test_drc,
        dataroot=arg.dataroot,
        pipeline=None,  # 测试时不使用数据增强
        test_mode=True
    )

    # 构建模型
    print('===> Building model')
    model = MultiTaskUNet(
        in_channels=arg.in_channels,
        task1_out_channels=1,  # Congestion prediction
        task2_out_channels=1,  # DRC prediction
        encoder_channels=arg.encoder_channels,
        decoder_channels=arg.decoder_channels,
        dropout=arg.dropout,
        use_std_attn=arg.use_std_attn,
        use_cross_task=arg.use_cross_task,
        activation=arg.activation
    ).to(device)

    # 加载预训练权重
    if hasattr(arg, 'pretrained') and arg.pretrained is not None:
        checkpoint = torch.load(arg.pretrained, map_location=device)
        model.load_state_dict(checkpoint)
        print(f'Loaded pretrained model from {arg.pretrained}')
    else:
        print('Warning: No pretrained model loaded!')

    model.eval()  # 设置为评估模式

    # 构建评估指标
    if hasattr(arg, 'eval_metric'):
        metrics = {k: build_metric(k) for k in arg.eval_metric}
        avg_metrics = {k: 0 for k in arg.eval_metric}
    else:
        # 默认指标
        metrics = {'nrms': build_metric('nrms'), 'ssim': build_metric('ssim')}
        avg_metrics = {'nrms': 0, 'ssim': 0}

    print('===> Starting inference')
    count = 1
    with torch.no_grad():
        for i, (multi_feat, (cong_label, drc_label), _) in enumerate(tqdm(test_dataset)):
            # 准备输入数据
            multi_feat = multi_feat.unsqueeze(0).to(device, dtype=torch.float32)  # 添加batch维度
            cong_label = cong_label.unsqueeze(0).to(device, dtype=torch.float32)  # 添加batch维度
            drc_label = drc_label.unsqueeze(0).to(device, dtype=torch.float32)    # 添加batch维度

            # 推理
            start_time = time.time()
            out_cong, out_drc = model(multi_feat)
            end_time = time.time()

            print(f'# {count} Inference time: {end_time - start_time:.4f}s')

            # 分离Congestion和DRC输出
            cong_prediction = out_cong[0]  # 移除batch维度
            drc_prediction = out_drc[0]    # 移除batch维度

            # 计算指标（仅对Congestion）
            cong_pred_cpu = cong_prediction.detach().cpu()
            cong_label_cpu = cong_label[0].detach().cpu()  # 移除batch维度

            for metric_name, metric_func in metrics.items():
                result = metric_func(cong_pred_cpu, cong_label_cpu)
                print(f'Congestion {metric_name}: {result:.4f}')
                avg_metrics[metric_name] += result

            # 保存预测结果
            if hasattr(arg, 'save_path') and arg.save_path:
                save_dir = os.path.join(arg.save_path, 'test_result')
                os.makedirs(save_dir, exist_ok=True)

                # 保存Congestion预测结果
                cong_pred_np = cong_prediction.detach().cpu().numpy()
                np.save(os.path.join(save_dir, f'cong_pred_{i:04d}.npy'), cong_pred_np)

                # 保存DRC预测结果
                drc_pred_np = drc_prediction.detach().cpu().numpy()
                np.save(os.path.join(save_dir, f'drc_pred_{i:04d}.npy'), drc_pred_np)

            # 可视化（如果需要）
            if hasattr(arg, 'plot') and arg.plot:
                save_path = os.path.join(arg.save_path, 'test_result_visualization') if hasattr(arg, 'save_path') and arg.save_path else './test_result_visualization'
                os.makedirs(save_path, exist_ok=True)

                # Congestion预测热图
                cong_pred_np = cong_prediction.detach().cpu().numpy()
                fig = plt.figure(figsize=(10, 8))
                sns.heatmap(data=cong_pred_np[0], cmap="viridis", vmin=0, vmax=1)
                plt.title("Congestion Prediction")
                plt.savefig(os.path.join(save_path, f'cong_pred_{i:04d}.png'), dpi=150, bbox_inches='tight')
                plt.close()

                # DRC预测热图
                drc_pred_np = drc_prediction.detach().cpu().numpy()
                fig = plt.figure(figsize=(10, 8))
                sns.heatmap(data=drc_pred_np[0], cmap="viridis", vmin=0, vmax=1)
                plt.title("DRC Prediction")
                plt.savefig(os.path.join(save_path, f'drc_pred_{i:04d}.png'), dpi=150, bbox_inches='tight')
                plt.close()

                # 如果有标签，也保存标签可视化
                if cong_label is not None:
                    cong_label_np = cong_label[0].detach().cpu().numpy()
                    fig = plt.figure(figsize=(10, 8))
                    sns.heatmap(data=cong_label_np[0], cmap="viridis", vmin=0, vmax=1)
                    plt.title("Congestion Label")
                    plt.savefig(os.path.join(save_path, f'cong_label_{i:04d}.png'), dpi=150, bbox_inches='tight')
                    plt.close()

                if drc_label is not None:
                    drc_label_np = drc_label[0].detach().cpu().numpy()
                    fig = plt.figure(figsize=(10, 8))
                    sns.heatmap(data=drc_label_np[0], cmap="viridis", vmin=0, vmax=1)
                    plt.title("DRC Label")
                    plt.savefig(os.path.join(save_path, f'drc_label_{i:04d}.png'), dpi=150, bbox_inches='tight')
                    plt.close()

            count += 1

    # 打印平均指标
    total_samples = len(test_dataset)
    print('\n===> Average Metrics:')
    for metric_name, avg_metric in avg_metrics.items():
        avg_value = avg_metric / total_samples if total_samples > 0 else 0
        print(f"Average Congestion {metric_name}: {avg_value:.4f}")

    print(f"\nTest completed. Predictions saved in {'test_result' if hasattr(arg, 'save_path') and arg.save_path else './test_result'}")


if __name__ == "__main__":
    test()
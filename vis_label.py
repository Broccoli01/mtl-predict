import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse

def plot_and_save(data_matrix, save_path):
    """ 绘制并保存热力图 """
    try:
        plt.figure()
        sns.heatmap(data=data_matrix, cmap="rainbow")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"[Success] 图片已保存: {save_path}")
    except Exception as e:
        print(f"[Error] 画图失败 {save_path}: {e}")

def visualize_npy(file_path, output_dir=None):
    print(f"--- 开始处理文件: {file_path} ---")
    
    # 1. 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"[Error] 找不到文件: {file_path}")
        print("请检查路径是否正确？")
        return

    # 2. 加载数据
    try:
        data = np.load(file_path)
        print(f"[Info] 数据加载成功，原始形状 (Shape): {data.shape}")
    except Exception as e:
        print(f"[Error]无法读取 .npy 文件: {e}")
        return

    # 3. 准备输出目录
    file_name = os.path.basename(file_path).replace('.npy', '')
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(file_path), 'visualization_results')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"[Info] 创建输出目录: {output_dir}")

    # 4. 压缩维度 (Squeeze)
    data = np.squeeze(data)
    print(f"[Info] Squeeze 后的形状: {data.shape}")

    # 5. 核心逻辑：根据形状决定怎么画
    ndim = data.ndim
    shape = data.shape

    # 情况 A: 形状 [2, H, W] (双通道)
    if ndim == 3 and shape[0] == 2:
        print("[Action] 检测到双通道数据 (VDD/GND)，正在绘图...")
        plot_and_save(data[0], os.path.join(output_dir, f"{file_name}_vdd.png"))
        plot_and_save(data[1], os.path.join(output_dir, f"{file_name}_gnd.png"))

    # 情况 B: 形状 [H, W] (单张图)
    elif ndim == 2:
        print("[Action] 检测到 2D 矩阵，正在绘图...")
        plot_and_save(data, os.path.join(output_dir, f"{file_name}_heatmap.png"))

    # 情况 C: 形状 [C, H, W] (多通道特征，比如 Feature)
    elif ndim == 3 and shape[0] > 2:
        print(f"[Action] 检测到多通道特征 (通道数={shape[0]})，将绘制前 10 个通道...")
        # 限制只画前10张，防止通道太多卡死
        max_channels = min(shape[0], 10) 
        for i in range(max_channels):
            plot_and_save(data[i], os.path.join(output_dir, f"{file_name}_ch{i}.png"))

    # 情况 D: 形状 [H, W, C] (通道在最后) -> 转置处理
    elif ndim == 3 and shape[2] < 50: # 假设最后一维较小则是通道
        print(f"[Action] 检测到通道在最后 {shape}，正在转置并绘制前几个通道...")
        data = np.transpose(data, (2, 0, 1)) # 换成 [C, H, W]
        for i in range(min(data.shape[0], 10)):
            plot_and_save(data[i], os.path.join(output_dir, f"{file_name}_ch{i}.png"))

    # 情况 E: 4维数据 [B, C, H, W] (比如 Batch 没去干净)
    elif ndim == 4:
        print(f"[Action] 检测到 4维数据 {shape}，取第一个样本进行绘制...")
        data_sample = data[0] # 取 Batch 中的第一个
        # 递归调用自己处理降维后的数据
        # 这里简单处理：假设剩下的是 [C, H, W]
        for i in range(min(data_sample.shape[0], 10)):
             plot_and_save(data_sample[i], os.path.join(output_dir, f"{file_name}_sample0_ch{i}.png"))

    else:
        print(f"[Warning] 未知的数据形状 {shape}，无法自动可视化。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('file_path', type=str)
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()
    
    visualize_npy(args.file_path, args.out)

import os
import argparse
import numpy as np
import cv2
from multiprocessing import Process
from typing import List

# --- 自定义配色方案 ---
def create_teal_yellow_lut():
    """
    创建一个从 青色(Teal) 到 黄色(Yellow) 的渐变颜色表。
    """
    # 起点颜色 (背景): Teal [R=32, G=128, B=129] -> BGR: [129, 128, 32]
    start_color = np.array([129, 128, 32]) 
    
    # 终点颜色 (高亮): Yellow [R=255, G=255, B=0] -> BGR: [0, 255, 255]
    end_color = np.array([0, 255, 255])
    
    # 创建 256 个渐变级
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        ratio = i / 255.0
        # 线性插值
        color = (start_color * (1 - ratio) + end_color * ratio)
        lut[i, 0] = color.astype(np.uint8)
        
    return lut

def divide_n(list_in, n):
    list_out = [ [] for i in range(n)]
    for i,e in enumerate(list_in):
        list_out[i%n].append(e)
    return list_out

def get_sub_path(path):
    sub_path = []
    if isinstance(path, List):
        for p in path:
            if os.path.isdir(p):
                for file in os.listdir(p):
                    sub_path.append(os.path.join(p, file))
            else:
                continue
    else:
        if os.path.isdir(path):
            for file in os.listdir(path):
                sub_path.append(os.path.join(path, file))
    return sub_path

def std(input):
    """ 归一化到 0-1 """
    if input.max() - input.min() == 0:
        return np.zeros_like(input)
    else:
        result = (input - input.min()) / (input.max() - input.min())
        return result

# --- 核心处理逻辑 ---
def vis_data(args, path_list):
    feature_save_path = os.path.join(args.save_path)
    if not os.path.exists(feature_save_path):
        try:
            os.makedirs(feature_save_path)
        except FileExistsError:
            pass 

    # 在进程内生成一次 LUT 表
    custom_lut = create_teal_yellow_lut()

    for path in path_list:
        try:
            name = os.path.basename(path)
            
            # 1. 加载数据
            raw_data = np.load(path)
            
            # 2. 压缩维度
            raw_data = np.squeeze(raw_data)
            if raw_data.ndim == 3:
                raw_data = raw_data[0, :, :]

            # 3. 归一化并转为 0-255 的灰度图
            img_gray = (255 * std(raw_data)).astype(np.uint8)

            # 4. 旋转
            img_rotated = np.rot90(img_gray, 1)
            
            # 5. 【修复关键点】先转为 BGR 三通道
            # OpenCV 的 LUT 要求：如果 LUT 是 3 通道，输入图片也必须是 3 通道
            img_bgr = cv2.cvtColor(img_rotated, cv2.COLOR_GRAY2BGR)

            # 6. 应用自定义颜色表
            img_color = cv2.LUT(img_bgr, custom_lut)

            # 7. 保存
            save_name = name.replace('.npy', '.jpg')
            cv2.imwrite(os.path.join(feature_save_path, save_name), img_color)
            
        except Exception as e:
            print(f"Error processing {path}: {e}")

def parse_args():
    parser = argparse.ArgumentParser()
    # 请确保路径正确
    parser.add_argument("--data_path", default='../data/drc_task/label', type=str, help='path to the dataset')
    parser.add_argument("--save_path", default='../visual_test_teal_drc_label', type=str, help='path to save')
    args = parser.parse_args()                                      
    return args

if __name__ == '__main__':
    args = parse_args()
    
    if not os.path.exists(args.data_path):
        print(f"Error: Data path {args.data_path} does not exist.")
    else:
        path_list = get_sub_path(args.data_path)
        print(f'Processing {len(path_list)} files...')
        
        n_process = 10
        nlist = divide_n(path_list, n_process)
        
        process = []
        for list_chunk in nlist:
            p = Process(target=vis_data, args=(args, list_chunk))
            process.append(p)
        
        for p in process:
            p.start()
        
        for p in process:
            p.join()
            
        print("All done.")

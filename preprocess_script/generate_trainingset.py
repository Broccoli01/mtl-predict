import os
import argparse
import numpy as np
import cv2
from scipy import ndimage
from multiprocessing import Process
from tqdm import tqdm

def get_sub_path(path):
    sub_path = []
    if isinstance(path, list):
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

def resize(input):
    dimension = input.shape
    result = ndimage.zoom(input, (256 / dimension[0], 256 / dimension[1]), order=3)
    return result

def resize_cv2(input):
    output = cv2.resize(input, (256, 256), interpolation = cv2.INTER_AREA)
    return output

def std(input):
    if input.max() == 0:
        return input
    else:
        result = (input-input.min()) / (input.max()-input.min())
        return result

def save_npy(out_list, save_path, name):
    output = np.array(out_list)
    output = np.transpose(output, (1, 2, 0))
    np.save(os.path.join(save_path, name), output)

def divide_list(list, n):
    for i in range(0, len(list), n):
        yield list[i:i + n]

def pack_data(args, name_list, read_feature_list, read_label_list, save_path, process_id=None):
    os.makedirs(save_path, exist_ok=True)
    feature_save_path = os.path.join(args.save_path, args.task, 'feature')
    label_save_path = os.path.join(args.save_path, args.task, 'label')
    os.makedirs(feature_save_path, exist_ok=True)
    os.makedirs(label_save_path, exist_ok=True)

    # 创建进度条
    if process_id is not None:
        progress_desc = f"进程 {process_id+1}"
    else:
        progress_desc = "处理中"
    
    for full_name_path in tqdm(name_list, desc=progress_desc, position=process_id+1 if process_id is not None else 0):
        name = os.path.basename(full_name_path)
        out_feature_list = []
        
        for feature_name in read_feature_list:
            feature_file_path = os.path.join(args.data_path, feature_name, name)
            
            if not os.path.exists(feature_file_path):
                raise FileNotFoundError(f"特征文件不存在：{feature_file_path}")
            
            feature = np.load(feature_file_path)
            if args.task == 'congestion' or args.task == 'DRC':
                feature = std(resize(feature))
                out_feature_list.append(feature)
            else:
                raise ValueError('Task not implemented')

        save_npy(out_feature_list, feature_save_path, name)

        out_label_list = []
        congestion_temp = np.zeros((256,256))
        for label_name in read_label_list:
            label_file_path = os.path.join(args.data_path, label_name, name)
            if not os.path.exists(label_file_path):
                raise FileNotFoundError(f"标签文件不存在：{label_file_path}")
            
            label = np.load(label_file_path)
            if args.task == 'congestion': 
                congestion_temp += resize(label)
            elif args.task == 'DRC':
                label = np.clip(label, 0, 200)
                label = resize_cv2(label)/200
                out_label_list.append(label)
            else:
                raise ValueError('Task not implemented')

        if args.task == 'congestion': 
            out_label_list.append(std(congestion_temp))

        save_npy(out_label_list, label_save_path, name)

def parse_args():
    description = "you should add those parameter" 
    parser = argparse.ArgumentParser(description=description)
                                                             
    parser.add_argument("--task", default = 'congestion', type=str, help = 'select from congestion, DRC')
    parser.add_argument("--data_path", default = '/home/ljj/ssd1/xjy/mtl_predict/row_data/CircuitNet-N28_decompressed', type=str, help = 'path to the decompressed dataset')
    parser.add_argument("--save_path",  default = '/home/ljj/ssd1/xjy/mtl_predict/data/drc_task', type=str, help = 'path to save training set')

    args = parser.parse_args()                                       
    return args

if __name__ == '__main__':
    args = parse_args()
    if args.task == 'congestion':
        feature_list = [
            'macro_region', 
            'RUDY/RUDY', 
            'RUDY/RUDY_pin',
            #'cell_density'
        ]
        label_list = [
            'congestion/congestion_global_routing/utilization_based/congestion_GR_horizontal_util', 
            'congestion/congestion_global_routing/utilization_based/congestion_GR_vertical_util'
        ]

    elif args.task == 'DRC':
        feature_list = [
            'macro_region', 
            'RUDY/RUDY_long', 
            'RUDY/RUDY_short',
            'RUDY/RUDY_pin_long', 
            'congestion/congestion_early_global_routing/overflow_based/congestion_eGR_horizontal_overflow', 
            'congestion/congestion_early_global_routing/overflow_based/congestion_eGR_vertical_overflow', 
            'congestion/congestion_global_routing/overflow_based/congestion_GR_horizontal_overflow', 
            'congestion/congestion_global_routing/overflow_based/congestion_GR_vertical_overflow'
        ]
        label_list = ['DRC/DRC_all']

    else:
        raise ValueError('Please specify argument --task from congestion, DRC')

    label_root = os.path.join(args.data_path, label_list[0])
    name_list = get_sub_path(label_root)
    print(f'processing {len(name_list)} files')
    save_path = os.path.join(args.save_path, args.task)

    nlist = list(divide_list(name_list, 1000))
    
    # 打印进度条配置信息
    print(f"启动 {len(nlist)} 个进程处理数据...")
    
    process = []
    for i, sub_list in enumerate(nlist):
        p = Process(target=pack_data, args=(args, sub_list, feature_list, label_list, save_path, i))
        process.append(p)
    
    for p in process:
        p.start()
    
    for p in process:
        p.join()
    
    print("所有数据处理完成！")
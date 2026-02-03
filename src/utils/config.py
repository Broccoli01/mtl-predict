# Copyright 2022 CircuitNet. All rights reserved.
import argparse
import os
import sys

sys.path.append(os.getcwd())


class Parser(object):
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()
        self._add_base_args()
        
        # 解析基础参数以确定任务类型
        args, _ = self.parser.parse_known_args()
        self.task = args.task
        
        # 根据任务类型添加特定参数
        if self.task == 'multi_task_routability':
            self._add_multitask_args()
        else:
            raise ValueError(f"Only supported task: 'multi_task_routability', got '{self.task}'")

    def _add_base_args(self):
        """添加基础参数"""
        base_args = [
            ('--task', 'multi_task_routability', 'Only supported task: multi_task_routability'),
            ('--save_path', 'work_dir/multi_task_routability/', 'Path to save model and logs'),
            ('--pretrained', None, 'Path to pretrained model weights (optional)'),
            ('--max_iters', 5000, 'Maximum training iterations (paper: 300000)', int),
            ('--plot_roc', False, 'Whether to plot ROC curve (optional)', bool),
            ('--arg_file', None, 'Path to argument file (optional)'),
            ('--cpu', False, 'Use CPU for training (default: GPU)', bool),
        ]
        
        for arg in base_args:
            if len(arg) == 3:  # (name, default, help)
                self.parser.add_argument(arg[0], default=arg[1], help=arg[2])
            else:  # (name, default, help, type)
                self.parser.add_argument(arg[0], default=arg[1], help=arg[2], type=arg[3])

    def _add_multitask_args(self):
        """添加多任务特定参数"""
        # 数据路径配置
        data_config = {
            '--dataroot': {'default': '/home/ljj/ssd1/xjy/mtl_predict/data',
                          'help': 'Data root (contains congestion_task and drc_task)'},
            '--ann_file_train_cong': {'default': '/home/ljj/ssd1/xjy/mtl_predict/data/congestion_task/train_N28.csv',
                                    'help': 'Congestion training annotation file'},
            '--ann_file_train_drc': {'default': '/home/ljj/ssd1/xjy/mtl_predict/data/drc_task/train_N28.csv',
                                   'help': 'DRC training annotation file'},
            '--ann_file_test_cong': {'default': '/home/ljj/ssd1/xjy/mtl_predict/data/congestion_task/test_N28.csv',
                                   'help': 'Congestion testing annotation file'},
            '--ann_file_test_drc': {'default': '/home/ljj/ssd1/xjy/mtl_predict/data/drc_task/test_N28.csv',
                                  'help': 'DRC testing annotation file'},
            '--dataset_type': {'default': 'MultiTaskRoutabilityDataset',
                             'help': 'Multi-task dataset class name'},
        }
        
        for arg_name, arg_config in data_config.items():
            self.parser.add_argument(arg_name, **arg_config)
        
        # 训练超参数
        train_config = {
            '--batch_size': {'default': 16, 'help': 'Training batch size (paper: 16)', 'type': int},
            '--aug_pipeline': {'default': ['Flip', 'Rotation'], 
                             'help': 'Data augmentation pipeline (paper: Flip+Rotation)'},
        }
        
        for arg_name, arg_config in train_config.items():
            self.parser.add_argument(arg_name, **arg_config)
        
        # 模型参数
        model_config = {
            '--model_type': {'default': 'MultiTaskUNet',
                           'help': 'Model class name (paper-optimized)'},
            '--in_channels': {'default': 11, 'help': 'Input channels (3 for congestion + 8 for DRC, paper: 11)', 'type': int},
            '--out_channels': {'default': 2, 'help': 'Output channels (1 per task, paper: 2)', 'type': int},
            '--encoder_channels': {'default': [64, 128, 256, 512],
                                 'help': 'Encoder channel list (paper: [64,128,256,512])', 'type': list},
            '--decoder_channels': {'default': [256, 128, 64, 32],
                                 'help': 'Decoder channel list (paper: [256,128,64,32])', 'type': list},
            '--dropout': {'default': 0.1, 'help': 'Dropout probability (paper: 0.1)', 'type': float},
            '--use_std_attn': {'default': True, 'help': 'Enable StdAttention (paper: True)', 'type': bool},
            '--use_cross_task': {'default': True, 'help': 'Enable cross-task interaction (paper: True)', 'type': bool},
            '--activation': {'default': 'PReLU', 'help': 'Activation function (paper: PReLU)'},
        }
        
        for arg_name, arg_config in model_config.items():
            self.parser.add_argument(arg_name, **arg_config)
        
        # 优化器参数
        optimizer_config = {
            '--lr': {'default': 2e-4, 'help': 'Learning rate (paper: 2e-4)', 'type': float},
            '--weight_decay': {'default': 1e-4, 'help': 'Weight decay (paper: 1e-4)', 'type': float},
            '--loss_type': {'default': ['MSELoss', 'MSELoss'], 
                          'help': 'Loss function for each task (paper: MSE+L1)', 'type': list},
            '--loss_weight': {'default': [1.0, 1.0], 
                            'help': 'Loss weight for congestion and DRC (paper: 1.0+1.0)', 'type': list},
        }
        
        for arg_name, arg_config in optimizer_config.items():
            self.parser.add_argument(arg_name, **arg_config)
        
        # 评估指标
        eval_config = {
            '--eval-metric': {'default': ['NRMS', 'SSIM', 'EMD'], 
                            'help': 'Evaluation metrics (paper: NRMS+SSIM)', 'type': list},
        }
        
        for arg_name, arg_config in eval_config.items():
            self.parser.add_argument(arg_name, **arg_config)


if __name__ == "__main__":
    # 测试参数解析
    parser = Parser()
    args = parser.parser.parse_args()
    print("✅ Config loaded successfully!")
    print(f"Key params: batch_size={args.batch_size}, in_channels={args.in_channels}, use_std_attn={args.use_std_attn}")
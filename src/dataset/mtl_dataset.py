# Copyright 2022 CircuitNet. All rights reserved.
import os.path as osp
import copy
import numpy as np
from torchvision.transforms import Compose
# 导入你的数据增强类（确保路径正确！）
from .augmentation import Flip, Rotation  # 假设Flip/Rotation在data_aug.py中

class MultiTaskRoutabilityDataset(object):
    def __init__(self, 
                 cong_ann_file,
                 drc_ann_file,
                 dataroot,
                 pipeline=None,
                 test_mode=False,
                 cong_normalize=True,
                 **kwargs):
        super().__init__()
        self.dataroot = dataroot
        self.test_mode = test_mode
        self.cong_normalize = cong_normalize

        # 核心修复：将字符串列表转换为数据增强类实例
        self.pipeline = self._build_pipeline(pipeline) if (pipeline and not test_mode) else None

        # 加载标注信息
        self.cong_data_infos = self.load_annotations(cong_ann_file, "congestion_task")
        self.drc_data_infos = self.load_annotations(drc_ann_file, "drc_task")

        # 校验样本数一致
        assert len(self.cong_data_infos) == len(self.drc_data_infos), \
            f"Congestion样本数（{len(self.cong_data_infos)}）与DRC样本数（{len(self.drc_data_infos)}）不一致！"

    def _build_pipeline(self, pipeline_cfg):
        """将字符串列表转换为数据增强类实例（核心修复）"""
        if not pipeline_cfg:
            return Compose([])
        # 字符串到类的映射（与你的data_aug.py中类名一致）
        aug_map = {
            'Flip': Flip,
            'Rotation': Rotation
        }
        # 转换为实例列表
        aug_list = []
        for aug_name in pipeline_cfg:
            if aug_name not in aug_map:
                raise ValueError(f"不支持的数据增强方式：{aug_name}，仅支持{list(aug_map.keys())}")
            aug_list.append(aug_map[aug_name]())  # 实例化（若需参数可在这里添加，如Flip(flip_ratio=0.5)）
        return Compose(aug_list)

    def load_annotations(self, ann_file, task_dir):
        data_infos = []
        with open(ann_file, 'r') as fin:
            for line_idx, line in enumerate(fin):
                line = line.strip()
                parts = line.split(',')
                assert len(parts) == 2, f"{task_dir}标注文件第{line_idx+1}行格式错误！需2列路径，实际{len(parts)}列"
                
                feat_path = osp.join(self.dataroot, task_dir, parts[0])
                label_path = osp.join(self.dataroot, task_dir, parts[1])

                for path in [feat_path, label_path]:
                    assert osp.exists(path), f"{task_dir}文件不存在：{path}"

                data_infos.append(dict(feat_path=feat_path, label_path=label_path))
        return data_infos

    def prepare_cong_data(self, idx):
        cong_info = copy.deepcopy(self.cong_data_infos[idx])
        cong_feat = np.load(cong_info['feat_path'])
        cong_label = np.load(cong_info['label_path'])

        # 应用数据增强（现在是实例，可调用）
        if self.pipeline is not None:
            temp_results = dict(feature=cong_feat, label=cong_label)
            temp_results = self.pipeline(temp_results)
            cong_feat = temp_results['feature']
            cong_label = temp_results['label']

        # 转置+类型转换
        cong_feat = cong_feat.transpose(2, 0, 1).astype(np.float32)
        cong_label = cong_label.transpose(2, 0, 1).astype(np.float32)

        # 校验特征和标签形状
        assert cong_feat.shape == (3, 256, 256), f"Congestion特征维度错误！实际{cong_feat.shape}，预期(3,256,256)"
        assert cong_label.shape[1:] == (256, 256), f"Congestion标签维度错误！实际{cong_label.shape}，预期(C,256,256)"

        # 归一化
        if self.cong_normalize:
            cong_label = (cong_label - cong_label.min()) / (cong_label.max() - cong_label.min() + 1e-8)

        return cong_feat, cong_label

    def prepare_drc_data(self, idx):
        drc_info = copy.deepcopy(self.drc_data_infos[idx])
        drc_feat = np.load(drc_info['feat_path'])
        drc_label = np.load(drc_info['label_path'])

        # 应用数据增强
        if self.pipeline is not None:
            temp_results = dict(feature=drc_feat, label=drc_label)
            temp_results = self.pipeline(temp_results)
            drc_feat = temp_results['feature']
            drc_label = temp_results['label']

        # 转置+类型转换（保留原始连续值）
        drc_feat = drc_feat.transpose(2, 0, 1).astype(np.float32)
        drc_label = drc_label.transpose(2, 0, 1).astype(np.float32)

        # 校验特征和标签形状
        assert drc_feat.shape == (8, 256, 256), f"DRC特征维度错误！实际{drc_feat.shape}，预期(8,256,256)"
        assert drc_label.shape[1:] == (256, 256), f"DRC标签维度错误！实际{drc_label.shape}，预期(C,256,256)"

        return drc_feat, drc_label

    def __len__(self):
        return len(self.cong_data_infos)

    def __getitem__(self, idx):
        cong_feat, cong_label = self.prepare_cong_data(idx)
        drc_feat, drc_label = self.prepare_drc_data(idx)

        # 拼接多任务特征（3+8=11通道）
        multi_feat = np.concatenate([cong_feat, drc_feat], axis=0)

        # 生成样本标识
        sample_id = osp.splitext(osp.basename(self.cong_data_infos[idx]['feat_path']))[0]

        return multi_feat, (cong_label, drc_label), sample_id
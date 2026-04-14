import os
import json
import random
import pandas as pd

from tqdm import tqdm
from pathlib import Path


def build_AMPLE(csv_path: Path):
    """根据csv文件数据构建AMPLE方法训练所需的数据"""
    csv_dir = Path(os.path.dirname(csv_path))  # csv所在目录

    AMPLE_dir = csv_dir / 'AMPLE'  # AMPLE数据集目录
    os.makedirs(AMPLE_dir, exist_ok=True)  # 若目录不存在则创建目录

    source_code = AMPLE_dir / 'source_code'  # 源代码文件目录
    os.makedirs(source_code, exist_ok=True)
    data_split_dir = AMPLE_dir / 'data_split'  # 划分训练集、验证集和测试集
    os.makedirs(data_split_dir, exist_ok=True)

    label0_data = list()  # 无缺陷数据
    label1_data = list()  # 有缺陷数据

    csv_data = pd.read_csv(csv_path)  # 读取csv文件的数据
    for index, row in tqdm(csv_data.iterrows(), total=len(csv_data), desc="build AMPLE source_code dir"):
        file_name = str(row['id']) + '_' + str(row['target']) + '.c'

        line = dict()  # 根据csv一行数据构建的dict对象
        line['idx'] = index
        line['code'] = row['func']
        line['label'] = row['target']
        line['file_path'] = file_name
        if line['label'] == 0:
            label0_data.append(line)
        if line['label'] == 1:
            label1_data.append(line)

        target_file = source_code / file_name  # 目标文件路径
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(row['func'])

    """按train:valid:test = 8:1:1的比例拆分数据集"""
    random.shuffle(label0_data)
    random.shuffle(label1_data)

    train_raw_code_json = os.path.join(data_split_dir, 'train_raw_code.json')
    valid_raw_code_json = os.path.join(data_split_dir, 'valid_raw_code.json')
    test_raw_code_json = os.path.join(data_split_dir, 'test_raw_code.json')

    train_data = label0_data[:int(len(label0_data) * 0.8)] + label1_data[:int(len(label1_data) * 0.8)]
    valid_data = label0_data[int(len(label0_data) * 0.8):int(len(label0_data) * 0.9)] + \
                 label1_data[int(len(label1_data) * 0.8):int(len(label1_data) * 0.9)]
    test_data = label0_data[int(len(label0_data) * 0.9):] + label1_data[int(len(label1_data) * 0.9):]

    random.shuffle(train_data)
    random.shuffle(valid_data)
    random.shuffle(test_data)

    with open(train_raw_code_json, 'w', encoding='utf-8') as f:
        json.dump(train_data, f)

    with open(valid_raw_code_json, 'w', encoding='utf-8') as f:
        json.dump(valid_data, f)

    with open(test_raw_code_json, 'w', encoding='utf-8') as f:
        json.dump(test_data, f)
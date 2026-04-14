import re
import os
import json
import random
import pandas as pd
from tqdm import tqdm
from pathlib import Path


def build_ReGVD(csv_path: Path):
    """根据csv文件数据构建ReGVD方法训练所需的数据格式，默认包含以下几列：id文件号，func函数文本，target文件标签"""
    csv_dir = Path(os.path.dirname(csv_path))  # csv所在目录

    ReGVD_dir = csv_dir / "ReGVD"  # ReGVD数据集目录
    os.makedirs(ReGVD_dir, exist_ok=True)  # 若目录不存在则创建目录

    """按照 train:test:valid = 8:1:1 的比例构造ReGVD数据，对应train.jsonl、test.jsonl、valid.jsonl文件"""
    train_jsonl = ReGVD_dir / "train.jsonl"  # 训练数据文件
    test_jsonl = ReGVD_dir / "test.jsonl"  # 测试数据文件
    valid_jsonl = ReGVD_dir / "valid.jsonl"  # 验证数据文件

    # if not os.path.exists(train_jsonl) or not os.path.exists(test_jsonl) or not os.path.exists(valid_jsonl):
    csv_data = pd.read_csv(csv_path)  # 从csv文件中读取数据

    # 将函数名中包含的good和bad关键字替换
    for index, row in tqdm(csv_data.iterrows(), total=len(csv_data), desc="build ReGVD train|valid|test.jsonl"):
        func_str = row['func']
        result = re.sub(r'good|bad', 'func', func_str, flags=re.IGNORECASE)
        csv_data.at[index, 'func'] = result

    label0_data = csv_data.loc[csv_data['target'] == 0]['id'].tolist()  # 无缺陷数据ID列表
    label1_data = csv_data.loc[csv_data['target'] == 1]['id'].tolist()  # 有缺陷数据ID列表

    random.shuffle(label0_data)
    random.shuffle(label1_data)

    train_data = (label0_data[:int(len(label0_data) * 0.8)] +
                  label1_data[:int(len(label1_data) * 0.8)])  # 0%~80%作为训练数据
    test_data = (label0_data[int(len(label0_data) * 0.8):int(len(label0_data) * 0.9)] +
                 label1_data[int(len(label1_data) * 0.8):int(len(label1_data) * 0.9)])  # 80%~90%作为测试数据
    valid_data = (label0_data[int(len(label0_data) * 0.9):] +
                  label1_data[int(len(label1_data) * 0.9):])  # 90%~100%作为验证数据

    random.shuffle(train_data)
    random.shuffle(test_data)
    random.shuffle(valid_data)

    with open(train_jsonl, "w", encoding="utf-8") as f:
        for id in train_data:
            data = csv_data.loc[csv_data['id'] == id]
            data = data.to_dict(orient='records')[0]
            data['idx'] = id
            f.write(json.dumps(data) + "\n")

    with open(test_jsonl, "w", encoding="utf-8") as f:
        for id in test_data:
            data = csv_data.loc[csv_data['id'] == id]
            data = data.to_dict(orient='records')[0]
            data['idx'] = id
            f.write(json.dumps(data) + "\n")

    with open(valid_jsonl, "w", encoding="utf-8") as f:
        for id in valid_data:
            data = csv_data.loc[csv_data['id'] == id]
            data = data.to_dict(orient='records')[0]
            data['idx'] = id
            f.write(json.dumps(data) + "\n")
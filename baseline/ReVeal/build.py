import os
import json

import pandas as pd
from tqdm import tqdm

from util.path_util import *


def build_ReVeal(csv_path: Path):
    # 根据csv数据构建ReVeal方法所需的数据，具体包括row_code文件夹和ReVeal_cfg_full_text_files.json文件
    csv_dir = Path(os.path.dirname(csv_path))  # csv所在目录

    ReVeal_dir = csv_dir / 'ReVeal'  # ReVeal数据集目录
    os.makedirs(ReVeal_dir, exist_ok=True)  # 若目录不存在则创建目录

    df = pd.read_csv(csv_path)  # 从csv文件中读取数据

    """构建row_code文件夹和_full_text_files.json文件"""
    row_code_dir = ReVeal_dir / 'row_code'
    os.makedirs(row_code_dir, exist_ok=True)

    dataset_name = csv_path.parent.name
    ReVeal_json_path = ReVeal_dir / f'{dataset_name}_full_text_files.json'

    if not os.path.exists(row_code_dir) or not os.path.exists(ReVeal_json_path):
        json_data = list()  # json文件数据
        for _, row in tqdm(df.iterrows(), total=len(df), desc='build ReVeal row_code dir'):
            file_id = int(row['id'])
            file_name = str(file_id) + '_' + str(row['target']) + '.c'
            file_path = row_code_dir / file_name
            with open(file_path, 'w', encoding="utf-8") as f:
                f.write(row['func'])
            json_data.append({
                'file_name': file_name,
                'code': row['func']
            })

        with open(ReVeal_json_path, 'w', encoding="utf-8") as f:
            json.dump(json_data, f)


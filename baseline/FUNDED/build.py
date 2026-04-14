import os
import pandas as pd

from tqdm import tqdm
from pathlib import Path

def build_FUNDED(csv_path: Path):
    """根据csv文件数据构建FUNDED方法训练所需的数据格式，默认包含以下几列：id文件号，func函数文本，target文件标签"""
    csv_dir = Path(os.path.dirname(csv_path))  # csv所在目录

    FUNDED_dir = csv_dir / 'FUNDED'  # FUNDED数据集目录
    os.makedirs(FUNDED_dir, exist_ok=True)  # 若目录不存在则创建目录

    slice_dir = FUNDED_dir / '1slice'  # 分别包含good和bad两个文件夹，存储相应的无缺陷和有缺陷函数
    os.makedirs(slice_dir, exist_ok=True)

    """按函数的标签，分别存储到1slice/good和1slice/bad文件夹下"""
    slice_good_dir = slice_dir / 'good'  # 无缺陷函数目录
    slice_bad_dir = slice_dir / 'bad'  # 有缺陷函数目录

    if not os.path.exists(slice_good_dir) or not os.path.exists(slice_bad_dir):
        os.makedirs(slice_good_dir, exist_ok=True)
        os.makedirs(slice_bad_dir, exist_ok=True)

        csv_data = pd.read_csv(csv_path)  # 读取csv文件的数据
        for index, row in tqdm(csv_data.iterrows(), total=len(csv_data), desc="build FUNDED 1slice dir"):
            target_dir = slice_good_dir if row['target'] == 0 else slice_bad_dir  # 根据标签值选择目标目录
            target_file_dir = target_dir / (str(row['id']) + '-' + str(row['target']) + '.c')  # 目标文件路径
            with open(target_file_dir, "w", encoding="utf-8") as f:
                f.write(row['func'])

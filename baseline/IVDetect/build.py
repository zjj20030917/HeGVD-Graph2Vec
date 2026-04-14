import os
import pandas as pd

from tqdm import tqdm
from pathlib import Path


def build_IVDetect(csv_path: Path):
    """根据csv文件数据构建IVDetect方法训练所需的数据格式，默认包含以下几列：id文件号，func函数文本，target文件标签"""
    csv_dir = Path(os.path.dirname(csv_path))  # csv所在目录

    IVDetect_dir = csv_dir / 'IVDetect'  # IVDetect数据集目录
    os.makedirs(IVDetect_dir, exist_ok=True)

    source_code = IVDetect_dir / "source_code"  # 源代码文件目录
    os.makedirs(source_code, exist_ok=True)

    csv_data = pd.read_csv(csv_path)  # 读取csv文件的数据
    for index, row in tqdm(csv_data.iterrows(), total=len(csv_data), desc="build IVDetect source_code dir"):
        target_file = source_code / (str(row['id']) + '-' + str(row['target']) + '.c')  # 目标文件路径
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(row['func'])


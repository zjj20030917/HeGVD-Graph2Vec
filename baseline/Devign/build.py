import os
import shutil

from tqdm import tqdm
from util.path_util import *


def build_Devign(csv_path: Path):
    # 根据ReVeal数据构建训练Devign所需的数据，也就是full_experiment_real_data_processed文件夹
    csv_dir = Path(os.path.dirname(csv_path))  # csv所在目录

    ReVeal_dir = csv_dir / 'ReVeal'  # ReVeal数据集目录
    Devign_dir = csv_dir / 'Devign'  # Devign数据目录
    os.makedirs(Devign_dir, exist_ok=True)  # 若目录不存在则创建目录

    source_dir = ReVeal_dir / 'full_experiment_real_data_processed'  # 源文件路径
    target_dir = Devign_dir / 'full_experiment_real_data_processed'  # 目标文件路径
    os.makedirs(target_dir, exist_ok=True)

    file_list = os.listdir(source_dir)
    # 遍历源文件夹中的所有文件
    for item in tqdm(file_list, total=len(file_list), desc="build Devign full_experiment_real_data_processed dir"):
        src_path = source_dir / item
        dst_path = target_dir / item

        if item.lower().endswith('.json'):  # 判断是否是 .json 文件
            shutil.copy(src_path, dst_path)

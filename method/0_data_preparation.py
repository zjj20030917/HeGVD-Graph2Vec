import os
import shutil
import subprocess
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool

from util.code_util import *
from util.file_util import *
from util.path_util import *


def clean_func_code(func_code: str):
    """将函数代码中无用的空行、注释和空格删除"""
    """删除注释"""
    func_code = remove_comments(func_code)
    """删除空行"""
    func_code = remove_empty_lines(func_code)
    """删除行末空格"""
    func_code = remove_line_end_space(func_code)
    return func_code


def clean_abnormal_func(data: pd.DataFrame):
    """清除不正确截断的函数"""
    """删除不以 } 和 ; 结尾的函数"""
    data = data[~data.apply(lambda x: x.func.strip()[-1] != "}" and x.func.strip()[-1] != ";", axis=1)]
    """删除以 ); 结尾的函数"""
    data = data[~data.func.apply(lambda x: x[-2:] == ");")]
    return data


def process_joern(row):
    """利用joern运行get_func_graph_script_path脚本，解析.c文件得到对应的edges.json和nodes.json文件并保存在同目录下"""
    file_path = row["func_dir"] / (str(row["id"]) + ".c")  # 文件路径

    """如果.c文件不存在，则将func的内容写入.c中"""
    if not os.path.exists(file_path):
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(row["func"])

    """如果.c.edges.json或.c.nodes.json文件不存在，则利用joern进行解析"""
    if not os.path.exists(f"{file_path}.edges.json") or not os.path.exists(f"{file_path}.nodes.json"):
        script_file = get_func_graph_script_path()
        params = f"filename={file_path}"
        command = f"joern.bat --script {script_file} --params=\"{params}\""
        command = str(joern_dir() / command)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
        output = process.communicate()
        print(output[1].decode("GBK"))
        try:
            shutil.rmtree(project_dir() / "method" / "workspace" / os.path.basename(file_path))
        except Exception as e:
            print(e)


def func_parse(data: pd.DataFrame, workers: int = 4):
    """多线程调用joern对源代码进行解析"""
    processed = []
    samples = data.to_dict('records')
    desc = f"({workers} Workers) process joern"
    with Pool(processes=workers) as p:
        map_func = getattr(p, "imap_unordered")  # 无序调用函数的迭代器
        for ret in tqdm(map_func(process_joern, samples, 10), total=len(samples), desc=desc):
            processed.append(ret)


def check_parse_validity(row: dict):
    """检查.c.nodes.json文件和.c.edges.json文件中是否包含所需的数据"""
    valid = 0  # 0: 代表解析结果存在问题，1：代表解析结果没有问题
    file_path = os.path.join(str(row["func_dir"]), str(row["id"]) + ".c")
    try:
        """通过节点信息进行判断"""
        nodes = load_json_file(Path(file_path + ".nodes.json"))
        line_numbers = set()  # 用于记录nodes中的lineNumber项的数据
        for n in nodes:
            if "lineNumber" in n.keys():
                line_numbers.add(n["lineNumber"])
                if len(line_numbers) > 1:
                    valid = 1
                    break
        if valid == 0:
            return False

        """通过边缘信息进行判断"""
        edges = load_json_file(Path(file_path + ".edges.json"))
        edge_set = set([e[2] for e in edges])  # 边缘种类集合
        if "REACHING_DEF" not in edge_set and "CDG" not in edge_set:  # 说明这个函数代码就没有程序依赖图
            return False
        return True
    except Exception as e:
        print(file_path + " parse error")
        return False


def clean_parse_error_func(data: pd.DataFrame, workers: int = 4):
    """删除Joern解析失败的函数"""
    result = []
    samples = data.to_dict('records')
    desc = f"({workers} Workers check parse validity"
    with Pool(processes=workers) as p:
        map_func = getattr(p, "imap")  # 有序调用函数的迭代器
        for ret in tqdm(map_func(check_parse_validity, samples, 10), total=len(samples), desc=desc):
            result.append(ret)
    return data[result]


def clean_loc_abnormal_func(data: pd.DataFrame, min_loc: int = 1, max_loc: int = 500):
    """删除代码长度不在[min_loc,max_loc]之间的函数"""
    """根据源文件构建loc列，即有多少行代码"""
    data["loc"] = 0
    for index, row in data.iterrows():
        file_path = os.path.join(str(row["func_dir"]), str(row["id"]) + ".c")
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        data.loc[index, "loc"] = len(lines)
    data = data[(data['loc'] >= min_loc) & (data['loc'] <= max_loc)]  # 保留loc在[min_loc,max_loc]之间的函数
    return data


def clean_dataset(data: pd.DataFrame):
    """这里默认数据集已转成了csv文件数据，并且包含以下几列：id文件号，func函数文本，target文件标签"""
    print("before dataset filter, data shape: ", data.shape)
    data['func'] = data['func'].apply(lambda x: clean_func_code(x))  # 清除代码文本无用字符

    """1.删除可能存在重复的函数"""
    data = data[~data['func'].duplicated(keep=False)]
    print("after remove duplicate function, data shape: ", data.shape)

    """2.删除不正确截断的函数"""
    data = clean_abnormal_func(data)
    print("after remove abnormal function, data shape: ", data.shape)

    """3.删除Joern解析失败的函数"""
    func_parse(data=data, workers=4)  # 利用joern进行解析
    data = clean_parse_error_func(data, workers=4)
    print("after remove parse error function, data shape: ", data.shape)

    """3.保留LOCs<=100的函数"""
    data = clean_loc_abnormal_func(data, min_loc=1, max_loc=100)
    print("after remove loc abnormal function, data shape: ", data.shape)

    return data


def main(csv_path: Path):
    data = pd.read_csv(csv_path)  # 从csv文件中读取数据

    csv_dir = csv_path.parent  # csv数据所在的目录
    HeGVD_dir = csv_dir / 'HeGVD'  # HeGVD方法所用到的数据
    os.makedirs(HeGVD_dir, exist_ok=True)  # 创建HeGVD目录

    """过滤数据集并构建相应的func目录"""
    func_dir = HeGVD_dir / 'func'  # 存储.c源代码文本文件和.c.edges.json代码边缘文件和.c.nodes.json代码节点文件
    os.makedirs(func_dir, exist_ok=True)
    data['func_dir'] = func_dir  # 加上函数目录字段，用于存储对应的文件
    data = clean_dataset(data)  # 清洗数据集数据

    """将过滤后的dataFrame数据保存为pkl文件"""
    data_pkl_path = HeGVD_dir / 'data.pkl'
    data.to_pickle(data_pkl_path)


if __name__ == '__main__':
    # 实验数据集
    # Devign : FFmpeg | qemu
    # Reveal : chrome | debian
    # FUNDED :
    # for cwe_type in ["CWE-077", "CWE-078", "CWE-118"]:
    #     dataset_csv = Path(rf"D:\HeGVD\Dataset\FUNDED\C-{cwe_type}\{cwe_type}.csv")
    #     main(dataset_csv)
    dataset_csv = Path(rf"D:\HeGVD\Dataset\Devign\qemu\qemu.csv")
    # dataset_csv = Path(rf"D:\HeGVD\Dataset\FUNDED\Test\dataset.csv")
    main(dataset_csv)
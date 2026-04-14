import os.path
import pandas as pd
from tqdm import tqdm
from loguru import logger

from data.Graph import Graph
from util.file_util import *
from util.graph_util import *


def read_nodes_and_edges_json(func_dir: Path, func_id: int):
    edges_json_path = func_dir / f'{func_id}.c.edges.json'  # joern解析出的edges.json文件
    """读取edges.json文件的数据"""
    edges = load_json_file(edges_json_path)
    edges = pd.DataFrame(edges, columns=["innode", "outnode", "etype", "dataflow"])  # 开始节点，结束节点，边缘种类，数据流
    edges = edges.fillna("")  # 填充空字符串

    """依据etype列过滤边缘"""
    edges = edges[edges.etype != "CONTAINS"]  # 将etype列为CONTAINS的边缘过滤掉
    edges = edges[edges.etype != "SOURCE_FILE"]  # 将etype列为SOURCE_FILE的边缘过滤掉
    edges = edges[edges.etype != "DOMINATE"]  # 将etype列为DOMINATE的边缘过滤掉
    edges = edges[edges.etype != "POST_DOMINATE"]  # 将etype列为POST_DOMINATE的边缘过滤掉

    nodes_json_path = func_dir / f'{func_id}.c.nodes.json'  # joern解析出的nodes.json文件
    """读取nodes.json文件的数据"""
    nodes = load_json_file(nodes_json_path)
    nodes = pd.DataFrame.from_records(nodes)  # 转为DataFrame对象
    nodes = nodes.fillna("")  # 填充空字符串

    """依据name列过滤节点"""
    nodes = nodes[(nodes['name'] != '<global>')]  # 将name列为<global>的节点过滤掉

    """依据_label列过滤节点"""
    nodes = nodes[~nodes['_label'].apply(lambda x: 'META' in x)]  # 将_label列包含META的节点过滤掉
    nodes = nodes[nodes._label != "COMMENT"]  # 将_label列为COMMENT的节点过滤掉
    nodes = nodes[nodes._label != "FILE"]  # 将_label列为FILE的节点过滤掉

    """处理节点code列的内容"""
    nodes.code = nodes.apply(lambda x: "" if x.code == "<empty>" else x.code, axis=1)  # 将code列的<empty>替换成""

    return nodes, edges


def build_graph(data_pkl_path: Path):
    dataset_dir = data_pkl_path.parent  # 数据集所在目录
    data = pd.read_pickle(data_pkl_path)  # df.DataFrame数据

    """创建存储程序图结构的目录"""
    graph_dir = dataset_dir / 'graph'
    os.makedirs(graph_dir, exist_ok=True)

    logger.info(f"Build Program Graph({len(data)} Sample)")

    """根据每一行数据构建一个程序图"""
    for index, row in tqdm(data.iterrows(), total=len(data), desc="build graph dir"):
        func_dir = row["func_dir"]  # .c源代码文件所在目录
        file_id = row["id"]  # .c源文件的id
        nodes, edges = read_nodes_and_edges_json(func_dir, file_id)
        file_path = func_dir / f'{file_id}.c'
        graph = Graph(file_path, nodes, edges)
        """将构建的图数据进行保存"""
        if graph.check_nodes_validity():
            graph_file_path = graph_dir / f'{file_id}.pkl'  # 构建对应的程序图文件路径
            dump_pkl_file(graph, graph_file_path)


if __name__ == '__main__':
    data_pkl_path = Path(rf"D:\HeGVD\Dataset\FUNDED\C-CWE-121\HeGVD\data.pkl")
    build_graph(data_pkl_path)
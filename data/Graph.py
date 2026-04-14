import pandas as pd

from util.file_util import *
from data.Node import get_node_type, DataNode, ControlNode, StructureNode  # 异构图节点类


class Graph:
    """通过分析源代码构建的图结构，包含程序依赖图、控制流图和顺序依赖图"""

    def __init__(self, file_path: Path, nodes_json: pd.DataFrame, edges_json: pd.DataFrame):
        self.file_path = file_path  # 源代码文件

        """根据nodes.json的数据构建程序异构图的节点数据"""
        self.nodes = list()  # Node对象字典，键：节点行号，值：节点对象
        self.build_nodes(nodes_json)

        """根据edges.json的数据构建程序异构图的边缘数据"""
        self.edges = set()  # Edge对象集合，用三元组表示，异构图边缘
        self.build_edges(nodes_json, edges_json)  # 包含CFG、CDG、REACHING_DEF三种类型

    def build_nodes(self, nodes_json: pd.DataFrame):
        """构建异构图节点"""
        nodes_json.drop(nodes_json[nodes_json['lineNumber'] == ""].index, inplace=True)  # 过滤没有lineNumber的节点
        nodes_json.loc[:, "lineNumber"] = nodes_json["lineNumber"].astype(int)  # 指定lineNumber的类型为int

        """将_label为CALL且name为<operator>.assignment的节点认为是数据类型的节点，将其_label改为ASSIGNMENT"""
        nodes_json.loc[
            nodes_json.apply(lambda x: x['_label'] == 'CALL' and "<operator>.assignment" in x["name"], axis=1),
            "_label"
        ] = "ASSIGNMENT"

        """将_label为RETURN和JUMP_TARGET的节点认为是控制类型节点，将其controlStructure改为RETURN和GOTO"""
        nodes_json.loc[
            nodes_json.apply(lambda x: x['_label'] == 'RETURN', axis=1),
            "controlStructureType"
        ] = "RETURN"
        nodes_json.loc[
            nodes_json.apply(lambda x: x['_label'] == 'JUMP_TARGET', axis=1),
            "controlStructureType"
        ] = "GOTO"
        nodes_json.loc[
            nodes_json.apply(lambda x: x['_label'] == 'RETURN' or x['_label'] == 'JUMP_TARGET', axis=1),
            "_label"
        ] = "CONTROL_STRUCTURE"

        """读取源代码文件"""
        codes = read_txt_file(self.file_path)

        """构建行号与节点数据之间的字典"""
        nodes_data = dict()  # 每行和对应的该行的nodes.csv数据
        for index in range(len(codes)):
            line_number = index + 1  # 列表是从0开始索引的，行号是从1开始索引的，所以应该表示为 line_number = index + 1
            nodes_data[line_number] = nodes_json[nodes_json["lineNumber"] == line_number]  # 这一行包含的节点数据
            node_type = get_node_type(nodes_data[line_number])

            """根据节点类型确定具体的节点对象"""
            if node_type == "data":  # 数据类型节点
                node = DataNode(code=codes[index])
            elif node_type == "control":  # 控制类型节点
                node = ControlNode(code=codes[index])
            else:  # 结构类型节点
                node = StructureNode(code=codes[index])
            node.build_attribute(nodes_data[line_number])
            self.nodes.append(node)

    def build_edges(self, nodes_json: pd.DataFrame, edges_json: pd.DataFrame):
        """构建异构图边缘"""
        """构建节点之间的顺序依赖关系(不同窗口大小)"""
        for window_size in [2, 3, 4, 5, 6, 7]:
            if len(self.nodes) > window_size:  # 当节点的数量大于窗口的数量时
                for i in range(0, len(self.nodes) - window_size + 1):
                    for j in range(i + 1, i + window_size):
                        self.edges.add((i+1, "SEQUENCE" + str(window_size), j+1))
            else:  # 当节点的数量小于窗口的数量时
                for i in range(0, len(self.nodes) - 1):
                    for j in range(i + 1, len(self.nodes)):
                        self.edges.add((i+1, "SEQUENCE" + str(window_size), j+1))

        edges_json = edges_json.merge(
            nodes_json[["id", "lineNumber"]].rename(columns={"lineNumber": "line_out"}),
            left_on="outnode",
            right_on="id"
        )
        edges_json = edges_json.merge(
            nodes_json[["id", "lineNumber"]].rename(columns={"lineNumber": "line_in"}),
            left_on="innode",
            right_on="id"
        )

        # 过滤掉没有行号信息的边缘数据
        edges_json = edges_json[(edges_json.line_out != "") & (edges_json.line_in != "")]
        edges_json = edges_json[
            (edges_json.etype == "CFG") |  # 控制流图
            (edges_json.etype == "CDG") |  # 程序依赖图-控制依赖
            (edges_json.etype == "REACHING_DEF")  # 程序依赖图-数据依赖
        ]

        # 过滤掉自己指向自己的边缘数据
        edges_json = edges_json[edges_json.line_out != edges_json.line_in]

        """构建异构图边缘数据"""
        for index, row in edges_json.iterrows():
            self.edges.add((row["line_out"], row["etype"], row["line_in"]))

    def check_nodes_validity(self):
        return not any(node.description == "" for node in self.nodes)
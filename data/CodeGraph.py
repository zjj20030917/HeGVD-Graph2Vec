"""
这里的设计思路是节点及相关嵌入是一致的，PHG和PDG、CFG的差异仅体现在边类型上
"""


class CodeNode:
    def __init__(self, nodes: list):
        """为适应dgl的输入要求，而构建的代码节点"""
        # 构建顺序 节点->嵌入

        """节点的数量以及编号列表是统一的"""
        self.nodes = list(range(0, len(nodes)))  # 图中包含的节点数据

        """节点的嵌入向量，与nodes是一一对应的，所有的嵌入向量都是一致的"""
        self.d2v_vector = list()
        self.ast_vector = list()
        self.attr_vector = list()
        self.get_node_embedding(nodes)

    def get_node_embedding(self, nodes):
        for index, node in enumerate(nodes):
            self.d2v_vector.append(node.doc2vec_vector)
            self.ast_vector.append(node.infercode_vector)
            self.attr_vector.append(node.attribute_vector)


class CodeEdge:
    def __init__(self):
        """边缘的数量以及边缘类型是不统一的"""
        self.edges = list()  # 图中包含的边缘数据
        self.edge_type = 0  # 图中包含的边缘类型

    def get_edge_info(self, edges, edge_type_dict):
        """根据索引和映射关系找到开始节点类型，边缘类型，结束节点类型，并作为DGLGraph数据的key值"""
        self.edge_type = len(edge_type_dict)
        for edge in edges:
            start_node_ln, edge_type, end_node_ln = edge[0], edge[1], edge[-1]  # 开始节点行号，边缘类型，结束节点行号
            if edge_type in edge_type_dict.keys():
                self.edges.append((start_node_ln - 1, edge_type_dict[edge_type], end_node_ln - 1))


class PHG(CodeEdge):

    def __init__(self, edges: list, window_size: int = 4):
        super().__init__()
        """程序异构图数据"""
        edge_type_dict = {
            "CDG": 0,  # 控制依赖关系
            "REACHING_DEF": 1,  # 数据依赖关系
            "CFG": 2,  # 控制流关系
            "SEQUENCE" + str(window_size): 3  # 顺序依赖关系
        }

        """构建边缘数据"""
        self.get_edge_info(edges, edge_type_dict)


class PDG(CodeEdge):

    def __init__(self, edges: list, node_number: int):
        """程序依赖图数据"""
        super().__init__()

        edge_type_dict = {
            "CDG": 0,  # 控制依赖关系
            "REACHING_DEF": 1,  # 数据依赖关系
        }

        """构建边缘数据"""
        self.get_edge_info(edges, edge_type_dict)

        """孤行控制，给每个节点增加一个自己指向自己的数据控制依赖关系"""
        for node in range(node_number):
            self.edges.append((node, 0, node))


class CFG(CodeEdge):

    def __init__(self, edges: list, node_number: int):
        """控制流图数据"""
        super().__init__()

        edge_type_dict = {
            "CFG": 0,  # 控制流关系
        }

        """构建边缘数据"""
        self.get_edge_info(edges, edge_type_dict)

        """孤行控制，给每个节点增加一个自己指向自己的数据控制依赖关系"""
        for node in range(node_number):
            self.edges.append((node, 0, node))
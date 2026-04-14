import dgl
import torch
import numpy as np
from tqdm import tqdm
from loguru import logger

from util.code_util import *
from util.file_util import *
from util.path_util import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Dataset:
    def __init__(self, batch_size: int, dataset_dir: Path, graph_type: str):
        self.batch_size = batch_size  # 批次数据量
        self.dataset_dir = dataset_dir  # 数据目录
        self.graph_type = graph_type  # 图类型

        self.train_graph = list()  # 训练数据
        self.valid_graph = list()  # 验证数据
        self.test_graph = list()  # 测试数据

        self.train_batches = list()  # 按批次大小划分训练数据
        self.valid_batches = list()  # 按批次大小划分验证数据
        self.test_batches = list()  # 按批次大小划分测试数据

        self.build_dataset()

    def build_dataset(self):
        """构建训练模型所用到的数据集"""
        """1.data_preparation.py构建的存储csv数据的data.pkl文件"""
        df = load_pkl_file(self.dataset_dir / 'data.pkl')

        """2.拆分成 训练集、验证集和测试集"""
        df = split_dataset(df)

        train_df = df[df["partition"] == "train"]  # 训练集df数据集合
        valid_df = df[df["partition"] == "valid"]  # 验证集df数据集合
        test_df = df[df["partition"] == "test"]  # 测试集df数据集合

        """3.加载数据集数据"""
        logger.info(f"Load Train Dataset({len(train_df)} Samples) from {self.dataset_dir} ")
        self.train_graph = self.load_dataset(train_df)
        logger.info(f"Load Valid Dataset({len(valid_df)} Samples) from {self.dataset_dir}")
        self.valid_graph = self.load_dataset(valid_df)
        logger.info(f"Load Test Dataset({len(test_df)} Samples) from {self.dataset_dir}")
        self.test_graph = self.load_dataset(test_df)

        """4.按批次大小划分数据集"""
        self.initialize_dataset()

    # def load_dataset(self, dataset_df: pd.DataFrame):
    #     """"""
    #     dataset_data = list()
    #
    #     for _, row in tqdm(dataset_df.iterrows(), desc="Load Dataset Samples", total=len(dataset_df)):
    #         """从phg目录下加载对应的phg数据"""
    #         sample_id = row["id"]  # 样本的文件号
    #         sample_target = row["target"]  # 样本的标签
    #         sample_edge_file = self.dataset_dir / self.graph_type / f"{sample_id}.pkl"  # 样本边缘数据所在的目录
    #         sample_node_file = self.dataset_dir / "node" / f"{sample_id}.pkl"  # 样本节点数据所在的目录
    #         if sample_edge_file.exists() and sample_node_file.exists() :
    #             sample_edge = pd.read_pickle(sample_edge_file)
    #             sample_node = pd.read_pickle(sample_node_file)
    #             if len(sample_edge.edges) == 0:  # 没有边缘连接，跳过
    #                 continue
    #             dataset_data.append(((sample_edge, sample_node), sample_target))
    #
    #     return dataset_data
    def load_dataset(self, dataset_df: pd.DataFrame):
        dataset_data = list()
        # 【新增】：加载刚才自动生成的 Graph2Vec 字典
        g2v_dict_path = self.dataset_dir / "g2v_dict.pkl"
        g2v_dict = load_pkl_file(g2v_dict_path) if g2v_dict_path.exists() else {}

        for _, row in tqdm(dataset_df.iterrows(), desc="Load Dataset Samples", total=len(dataset_df)):
            sample_id = row["id"]
            sample_target = row["target"]
            sample_edge_file = self.dataset_dir / self.graph_type / f"{sample_id}.pkl"
            sample_node_file = self.dataset_dir / "node" / f"{sample_id}.pkl"
            if sample_edge_file.exists() and sample_node_file.exists():
                sample_edge = pd.read_pickle(sample_edge_file)
                sample_node = pd.read_pickle(sample_node_file)
                if len(sample_edge.edges) == 0:
                    continue

                # 获取该图的 g2v 向量（如果没找到则用0填充128维）
                g2v_vector = g2v_dict.get(sample_id, [0.0] * 128)
                # 【修改】：加入 g2v_vector
                dataset_data.append(((sample_edge, sample_node), g2v_vector, sample_target))

        return dataset_data

    def get_dataset_batch_graph(self, dataset_graph: list, sample_index: list):
        sample_graphs = [dataset_graph[index][0] for index in sample_index]
        # 【修改】：增加提取 g2v 的逻辑，标签索引变为 2
        sample_g2v = [dataset_graph[index][1] for index in sample_index]
        sample_labels = [dataset_graph[index][2] for index in sample_index]

        hetero_graph_list = list()
        for graph in sample_graphs:
            (edges, nodes) = graph
            """构建dgl图"""
            source_node = list()
            target_node = list()
            edge_types = list()

            """构建边缘数据"""
            for edge in edges.edges:
                source_node.append(edge[0])
                edge_types.append(edge[1])
                target_node.append(edge[-1])

            dgl_graph = dgl.graph((source_node, target_node))
            dgl_graph.edata["etype"] = torch.tensor(edge_types)

            """节点类型与对应数量"""
            dgl_graph.ndata["attr"] = torch.FloatTensor(nodes.attr_vector)  # 属性向量
            dgl_graph.ndata["d2v"] = torch.FloatTensor(nodes.d2v_vector)  # 文本向量
            dgl_graph.ndata["ast"] = torch.FloatTensor(nodes.ast_vector)  # 抽象语法树向量

            dgl_graph = dgl_graph.to(device)
            hetero_graph_list.append(dgl_graph)

        # 【修改】：多返回一个 Graph2Vec 张量
        return hetero_graph_list, torch.FloatTensor(sample_g2v), torch.FloatTensor(sample_labels)

    def initialize_dataset(self):
        """在每轮训练开始前初始化数据集"""
        logger.info(f"Split Train Graph(Sample Size: {len(self.train_graph)}, Batch Size: {self.batch_size})")
        self.train_batches = self.split_dataset_batch(self.train_graph, shuffle=True)
        logger.info(f"Split Valid Graph(Sample Size: {len(self.valid_graph)}, Batch Size: {self.batch_size})")
        self.valid_batches = self.split_dataset_batch(self.valid_graph, shuffle=False)
        logger.info(f"Split Test Graph(Sample Size: {len(self.test_graph)}, Batch Size: {self.batch_size})")
        self.test_batches = self.split_dataset_batch(self.test_graph, shuffle=False)

    def split_dataset_batch(self, dataset_graph: list, shuffle: bool):
        """按批次大小将输入数据集划分成多个批次"""
        total = len(dataset_graph)  # 数据集大小
        indices = np.arange(0, total, 1)  # 对应于dataset_graph中的索引
        """是否要打乱顺序"""
        if shuffle:
            np.random.shuffle(indices)
        """包括训练时每一批次的索引"""
        batch_indices = list()
        start = 0  # 每一批次在indices中的开始索引
        while start < total:
            end = start + self.batch_size if start + self.batch_size < total else total
            batch_indices.append(indices[start:end])
            start = end

        return batch_indices

    # def get_dataset_batch_graph(self, dataset_graph: list, sample_index: list):
    #     sample_graphs = [dataset_graph[index][0] for index in sample_index]  # 这一批数据的图列表
    #     sample_labels = [dataset_graph[index][1] for index in sample_index]  # 这一批数据对应的标签
    #
    #     """根据这一批数据的HetGraph构建符合训练所需的异构图"""
    #     hetero_graph_list = list()
    #     for graph in sample_graphs:
    #         (edges, nodes) = graph
    #         """构建dgl图"""
    #         source_node = list()
    #         target_node = list()
    #         edge_types = list()
    #
    #         """构建边缘数据"""
    #         for edge in edges.edges:
    #             source_node.append(edge[0])
    #             edge_types.append(edge[1])
    #             target_node.append(edge[-1])
    #
    #         dgl_graph = dgl.graph((source_node, target_node))
    #         dgl_graph.edata["etype"] = torch.tensor(edge_types)
    #
    #         """节点类型与对应数量"""
    #         dgl_graph.ndata["attr"] = torch.FloatTensor(nodes.attr_vector)  # 属性向量
    #         dgl_graph.ndata["d2v"] = torch.FloatTensor(nodes.d2v_vector)  # 文本向量
    #         dgl_graph.ndata["ast"] = torch.FloatTensor(nodes.ast_vector)  # 抽象语法树向量
    #
    #         dgl_graph = dgl_graph.to(device)
    #         hetero_graph_list.append(dgl_graph)
    #
    #     return hetero_graph_list, torch.FloatTensor(sample_labels)

    def get_next_train_batch(self):
        sample_index = self.train_batches.pop()
        return self.get_dataset_batch_graph(self.train_graph, sample_index)  # 获得这一批训练数据构建出来的图

    def get_next_valid_batch(self):
        sample_index = self.valid_batches.pop()
        return self.get_dataset_batch_graph(self.valid_graph, sample_index)  # 获得这一批验证数据构建出来的图

    def get_next_test_batch(self):
        sample_index = self.test_batches.pop()
        return self.get_dataset_batch_graph(self.test_graph, sample_index)  # 获得这一批测试数据构建出来的图
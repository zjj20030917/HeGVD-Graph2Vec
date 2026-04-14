import dgl
import torch
import torch.nn.functional as f

from torch import nn
from dgl.nn.pytorch import GatedGraphConv

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class GGNN(nn.Module):
    def __init__(self, in_features, out_features, edge_types, num_steps):
        super(GGNN, self).__init__()
        self.input_features = in_features  # 输入向量维度（除属性向量）
        self.out_features = out_features  # 输出向量维度
        self.cat_features = out_features * 2  # 拼接向量维度
        self.edge_types = edge_types  # 图中包含的边缘种类
        self.num_steps = num_steps  # GGNN迭代次数

        # 仅用于属性全连接层的升维 99 => 100
        self.attr_fc = nn.Linear(99, 100)
        # 图神经网络层
        self.ggnn_layer = GatedGraphConv(in_feats=self.input_features, out_feats=self.out_features,
                                         n_steps=self.num_steps, n_etypes=self.edge_types)

        # 全连接层
        self.mlp = nn.Linear(in_features=self.cat_features, out_features=1)

        # 激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, graph_list):
        """通过图神经网络构建图的特征向量"""
        batch_graph = dgl.batch(graph_list)

        feature1 = batch_graph.ndata["d2v"]
        feature2 = batch_graph.ndata["ast"]
        feature3 = self.attr_fc(batch_graph.ndata["attr"])  # 属性向量
        node_feature_1 = torch.cat((feature1, feature2, feature3), dim=1)
        # 经过图神经网络聚合信息的特征
        node_feature_2 = self.ggnn_layer(batch_graph, node_feature_1, batch_graph.edata["etype"])
        # 将二者拼在一起作为节点特征
        batch_graph.ndata["feat"] = torch.cat((node_feature_1, node_feature_2), dim=-1)

        unbatched_graphs = dgl.unbatch(batch_graph)

        X_i = self.unified_embedding(unbatched_graphs)
        Z_i = self.mlp(X_i.sum(dim=1))

        return self.sigmoid(Z_i).squeeze(dim=-1)

    def unified_embedding(self, graph_list):
        vectors = [graph.ndata["feat"] for graph in graph_list]  # 得到每个样本的特征
        feature_length = [data.size(0) for data in vectors]  # 每组图中含有的所有节点大小
        max_length = max(feature_length)  # 以最大的为标准进行补0
        """以max_length为标准进行补0"""
        for i, v in enumerate(vectors):
            vectors[i] = torch.cat(
                (v,
                 torch.zeros(size=(max_length - v.size(0), *(v.shape[1:])), requires_grad=v.requires_grad,
                             device=v.device)),
                dim=0
            )
        return torch.stack(vectors)

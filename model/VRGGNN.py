# -*- coding: utf-8 -*-
# @文件 : VRGGNN.py
# @开发人 : 肖齐彬
# @开发时间 : 2025/3/24 20:11
# @功能 : 异构图卷积模型
import dgl
import torch
import torch.nn.functional as f

from torch import nn
from dgl.nn.pytorch import RelGraphConv, GatedGraphConv


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class VRGGNN(nn.Module):
    def __init__(self, in_features, out_features, edge_types, num_steps):
        super(VRGGNN, self).__init__()

        self.input_features = in_features  # 输入向量维度（除属性向量）
        self.out_features = out_features  # 输出向量维度
        self.cat_features = out_features * 2  # 拼接向量维度
        self.edge_types = edge_types  # 图中包含的边缘种类
        self.num_steps = num_steps  # GGNN迭代次数

        # 仅用于属性全连接层的升维 99 => 100
        self.attr_fc = nn.Linear(99, 100)
        # 图神经网络层
        self.ggnn_layer = GatedGraphConv(in_feats=self.out_features, out_feats=self.out_features,
                                         n_steps=self.num_steps, n_etypes=self.edge_types)
        # 卷积池化层（最大）
        self.max_conv_l1 = torch.nn.Conv1d(self.cat_features, self.cat_features, 3)
        self.max_pool1 = torch.nn.MaxPool1d(3, stride=2)
        self.max_conv_l2 = torch.nn.Conv1d(self.cat_features, self.cat_features, 2)
        self.max_pool2 = torch.nn.MaxPool1d(2, stride=1)
        # 卷积池化层（平均）
        self.avg_conv_l1 = torch.nn.Conv1d(self.cat_features, self.cat_features, 3)
        self.avg_pool1 = torch.nn.AvgPool1d(3, stride=2)
        self.avg_conv_l2 = torch.nn.Conv1d(self.cat_features, self.cat_features, 2)
        self.avg_pool2 = torch.nn.AvgPool1d(2, stride=1)

        # 全连接层
        self.mlp = nn.Linear(in_features=self.cat_features, out_features=1)
        # 激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, graph_list):
        """通过图神经网络构建图的特征向量"""
        batch_graph = dgl.batch(graph_list)

        # 未经图神经网络聚合信息的特征
        feature1 = batch_graph.ndata["d2v"]  # 段落向量
        node_feature_1 = feature1

        # 消融实验
        if self.input_features == 100:
            node_feature_1 = feature1
        elif self.input_features == 200:
            feature2 = batch_graph.ndata["ast"]  # 属性向量
            node_feature_1 = torch.cat((feature1, feature2), dim=1)
        elif self.input_features == 300:
            feature2 = batch_graph.ndata["ast"]  # AST向量
            feature3 = self.attr_fc(batch_graph.ndata["attr"])  # 属性向量
            node_feature_1 = torch.cat((feature1, feature2, feature3), dim=1)

        # 经过图神经网络聚合信息的特征
        node_feature_2 = self.ggnn_layer(batch_graph, node_feature_1, batch_graph.edata["etype"])
        # 将二者拼在一起作为节点特征
        batch_graph.ndata["feat"] = torch.cat((node_feature_1, node_feature_2), dim=-1)

        unbatched_graphs = dgl.unbatch(batch_graph)

        X_i = self.unified_embedding(unbatched_graphs)

        Y_1 = self.max_pool1(f.relu(self.max_conv_l1(X_i.transpose(1, 2))))
        Y_2 = self.max_pool2(f.relu(self.max_conv_l2(Y_1))).transpose(1, 2)

        Z_1 = self.avg_pool1(f.relu(self.avg_conv_l1(X_i.transpose(1, 2))))
        Z_2 = self.avg_pool2(f.relu(self.avg_conv_l2(Z_1))).transpose(1, 2)

        mul_res = torch.mul(self.mlp(Y_2), self.mlp(Z_2))
        avg = mul_res.mean(dim=1)

        return self.sigmoid(avg).squeeze(dim=-1)

    def unified_embedding(self, graph_list):
        vectors = [graph.ndata["feat"] for graph in graph_list]  # 得到每个样本的特征
        feature_length = [data.size(0) for data in vectors]  # 每组图中含有的所有节点大小
        max_length = max(feature_length)  # 以最大的为标准进行补0
        """以max_length为标准进行补0"""
        for i, v in enumerate(vectors):
            vectors[i] = torch.cat(
                (v,
                torch.zeros(size=(max_length - v.size(0), *(v.shape[1:])),requires_grad=v.requires_grad, device=v.device)),
                dim=0
            )
        return torch.stack(vectors)

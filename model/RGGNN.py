# -*- coding: utf-8 -*-
import dgl
import torch
import torch.nn.functional as f
from torch import nn
from dgl.nn.pytorch import RelGraphConv, GatedGraphConv

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class RGGNN(nn.Module):
    def __init__(self, in_features, out_features, edge_types, num_steps):
        super(RGGNN, self).__init__()

        self.input_features = in_features
        self.out_features = out_features
        self.cat_features = self.input_features + self.out_features
        self.edge_types = edge_types
        self.num_steps = num_steps
        self.g2v_dim = 128

        self.attr_fc = nn.Linear(99, 100)

        self.r_gcn_layer = RelGraphConv(in_feat=self.input_features, out_feat=self.out_features,
                                        num_rels=self.edge_types)
        self.ggnn_layer = GatedGraphConv(in_feats=self.out_features, out_feats=self.out_features,
                                         n_steps=self.num_steps, n_etypes=self.edge_types)

        # 拓扑引导门控
        self.g2v_norm = nn.LayerNorm(128)
        self.attention_gate = nn.Sequential(
            nn.Linear(128, self.cat_features),
            nn.Sigmoid()
        )

        # 最终分类头
        self.final_classifier = nn.Sequential(
            nn.Linear(self.cat_features, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, graph_list, g2v_features):
        batch_graph = dgl.batch(graph_list)

        feature_d2v = batch_graph.ndata["d2v"]
        feature_ast = batch_graph.ndata["ast"]
        feature_attr = self.attr_fc(batch_graph.ndata["attr"])
        node_feature_1 = torch.cat((feature_d2v, feature_ast, feature_attr), dim=1)

        # 节点特征掩码 (Node Feature Dropout) 缓解过拟合
        node_feature_1 = f.dropout(node_feature_1, p=0.3, training=self.training)

        r_gcn_feature = self.r_gcn_layer(batch_graph, node_feature_1, etypes=batch_graph.edata["etype"])
        node_feature_2 = self.ggnn_layer(batch_graph, r_gcn_feature, batch_graph.edata["etype"])

        batch_graph.ndata["feat"] = torch.cat((node_feature_1, node_feature_2), dim=-1)

        # 无参数图池化 (DGL自带，取代之前的 Conv1d 灾难)
        h_mean = dgl.mean_nodes(batch_graph, "feat")
        h_max = dgl.max_nodes(batch_graph, "feat")
        gnn_feat = h_mean + h_max

        # 门控机制引导
        g2v_feat = self.g2v_norm(g2v_features)
        g2v_feat = f.dropout(g2v_feat, p=0.4, training=self.training)

        gate_weights = self.attention_gate(g2v_feat)
        gated_gnn_feat = gnn_feat * gate_weights

        # 分类
        logits = self.final_classifier(gated_gnn_feat)

        return self.sigmoid(logits).squeeze(dim=-1)



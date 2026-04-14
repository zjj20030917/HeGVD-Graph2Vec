# -*- coding: utf-8 -*- 
# @文件 : graph_util.py  
# @开发人 : 肖齐彬
# @开发时间 : 2025/3/24 21:05 
# @功能 : 图操作工具

from pathlib import Path
from graphviz import Digraph


def visualize(nodes: list, edges: list, node_info: list, graph_path: Path):
    graph = Digraph('Program Heterogeneous Graph')

    for index in range(len(nodes)):
        # 将节点信息加入有向图中，参数依次是节点名称，节点内容，节点形状
        graph.node(str(index + 1), str(index + 1) + str(node_info[index]), shape="box")

    for edge in edges:
        # 将边缘信息加入有向图中
        if edge[1] == "CFG":
            graph.edge(str(edge[0]), str(edge[2]), color="red")
        if edge[1] == "CDG":
            graph.edge(str(edge[0]), str(edge[2]), color="green")
        if edge[1] == "REACHING_DEF":
            graph.edge(str(edge[0]), str(edge[2]), color="blue")
        if edge[1] == "SEQUENCE":
            graph.edge(str(edge[0]), str(edge[2]), color="black")

    graph.render(str(graph_path), format='png')


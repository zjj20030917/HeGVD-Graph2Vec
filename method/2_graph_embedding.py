import os
import numpy as np
from tqdm import tqdm
from loguru import logger
from multiprocessing import Pool
from infercode.client.infercode_client import InferCodeClient
from gensim.models.doc2vec import Doc2Vec, Word2Vec, TaggedDocument

from data.CodeGraph import *
from util.code_util import *
from util.file_util import *
from util.path_util import *

import json
import subprocess
import sys
from data.Node import DataNode, ControlNode, StructureNode


def run_graph2vec_pipeline(dataset_dir: Path):
    """自动化 Graph2Vec 提取流水线：生成JSON -> 调用第三方库 -> 转为字典"""
    json_output_dir = dataset_dir / "g2v_dataset"
    os.makedirs(json_output_dir, exist_ok=True)
    data_pkl_path = dataset_dir / 'data.pkl'
    df = load_pkl_file(data_pkl_path)

    logger.info("正在导出 Graph2Vec 所需的 JSON 图结构 (0:控制, 1:数据, 2:结构)...")
    valid_count = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generate G2V JSON"):
        sample_id = row['id']
        edge_file = dataset_dir / "phg" / f"{sample_id}.pkl"
        node_file = dataset_dir / "node" / f"{sample_id}.pkl"
        if edge_file.exists() and node_file.exists():
            edges_data = load_pkl_file(edge_file)
            nodes_data = load_pkl_file(node_file)
            if len(edges_data.edges) == 0: continue

            edges_list = [[e[0], e[-1]] for e in edges_data.edges]
            features_dict = {}
            for i, node in enumerate(nodes_data.nodes):
                if isinstance(node, ControlNode):
                    node_label = "0"
                elif isinstance(node, DataNode):
                    node_label = "1"
                elif isinstance(node, StructureNode):
                    node_label = "2"
                else:
                    node_label = "2"
                features_dict[str(i)] = node_label

            with open(json_output_dir / f"{sample_id}.json", "w") as f:
                json.dump({"edges": edges_list, "features": features_dict}, f)
            valid_count += 1

    logger.info(f"成功生成 {valid_count} 个 JSON 文件，开始运行第三方 Graph2Vec...")
    # 定位你放在根目录的 graph2vec.py 脚本
    project_root = Path(__file__).resolve().parent.parent
    g2v_script = project_root / "graph_embedding" / "graph2vec" / "src" / "graph2vec.py"
    out_csv = dataset_dir / "g2v_out.csv"

    # 使用命令行自动执行
    cmd = [
        sys.executable, str(g2v_script),
        "--input-path", str(json_output_dir) + "/",
        "--output-path", str(out_csv),
        "--dimensions", "128"
    ]
    subprocess.run(cmd, check=True)

    logger.info("Graph2Vec 运行完毕，正在将 CSV 转换为字典格式...")
    g2v_dict = {}
    if out_csv.exists():
        g2v_df = pd.read_csv(out_csv)
        for _, row in g2v_df.iterrows():
            sample_id = int(row['type'])
            g2v_dict[sample_id] = row.drop('type').tolist()
        dump_pkl_file(g2v_dict, dataset_dir / "g2v_dict.pkl")
    logger.info("Graph2Vec 全局拓扑特征无缝融合完毕！")


class MyWord2Vec:

    def __init__(self, model_path: str, w2v_vector_size: int = 30):
        self.model_path = model_path  # 模型路径
        self.vector_size = w2v_vector_size  # 向量维度
        self.epochs = 100  # 训练word2vec模型批次大小
        self.model = None  # word2vec模型

    def train_word2vec_model(self, sentences: list):
        model = Word2Vec(sentences=sentences, workers=16, vector_size=self.vector_size)
        for _ in tqdm(range(self.epochs), total=self.epochs, desc="train word2vec model"):
            model.train(sentences, total_examples=len(sentences), epochs=1)
        model.save(self.model_path)

    def load_word2vec_model(self):
        self.model = Word2Vec.load(self.model_path)

    def get_word2vec_embedding(self, words: list):
        """对输入单词列表进行嵌入后取平均值并返回"""
        embedding = np.zeros(self.vector_size).astype(np.float32)
        if len(words) > 0:
            embedding = np.mean(
                [self.model.wv[i] if i in self.model.wv else np.zeros(self.vector_size) for i in words], axis=0
            ).astype(np.float32)
        return embedding


def generate_doc2vec_model(data: pd.DataFrame, model_path: str):
    """利用data中的数据训练doc2vec模型"""
    token_corpus = list()  # 训练doc2vec模型用的函数标记语料库

    for index, row in tqdm(data.iterrows(), total=len(data), desc="generate doc2vec model token corpus"):
        """1.从源文件中读取代码"""
        file_path = os.path.join(str(row["func_dir"]), str(row["id"]) + ".c")
        with open(file_path, "r", encoding="utf-8") as f:
            codes = f.readlines()

        function_token_sequence = list()  # 一个函数样本包含的token序列
        for code in codes:
            """2.对每行代码进行符号化"""
            symbolized_code = symbolization(code)
            """3.将符号化后的一行代码转化成为标记序列"""
            token_sequence = split_token_sequence(symbolized_code)
            function_token_sequence.extend(token_sequence)

        """4.根据相关信息构建训练doc2vec所需的语料库"""
        token_corpus.append(function_token_sequence)

    """根据训练数据和训练标签构建doc2vec训练所需的TaggedDocument文档列表"""
    documents = []  # 一个TaggedDocument文档列表
    for index in range(len(token_corpus)):
        documents.append(TaggedDocument(token_corpus[index], [index]))

    """训练对应的doc2vec模型"""
    model = Doc2Vec(documents, vector_size=100, workers=6, min_count=1, epochs=100)
    model.save(model_path)


def doc2vec_embedding(codes: list, doc2vec_model: Doc2Vec):
    """对输入的代码行利用训练号的doc2vec模型进行嵌入"""
    doc2vec_vector = list()
    for code in codes:
        symbolized_code = symbolization(code)  # 符号化
        token_sequence = split_token_sequence(symbolized_code)  # 拆分成token列表
        doc2vec_vector.append(doc2vec_model.infer_vector(token_sequence).tolist())

    return doc2vec_vector


# 编程语言为C,以选择相应的解析器。为参数中的每个文件生成一个numpy向量
infercode = InferCodeClient(language="c")  # 设置代码的编程语言为C
infercode.init_from_config()  # 根据配置初始化


def infercode_embedding(codes: list):
    """依次将每行代码利用infercode进行嵌入"""
    infercode_vector = list()
    for code in codes:
        try:
            symbolized_code = symbolization(code)  # 符号化
            infercode_vector.append(infercode.encode([symbolized_code.strip()])[0].tolist())
        except Exception as e:
            infercode_vector.append([0 for _ in range(100)])

    return infercode_vector


def node_embedding(dataset_dir: Path, file_id: int, window_size: int, word2vec_model, doc2vec_model):
    graph_pkl_path = dataset_dir / "graph" / f"{file_id}.pkl"  # 程序图源文件路径
    source_code_path = dataset_dir / "func" / f"{file_id}.c"  # 代码源文件路径
    """源文件不存在则跳过"""
    if not graph_pkl_path.exists() or not source_code_path.exists():
        return

    graph = load_pkl_file(graph_pkl_path)  # 加载图结构数据
    codes = read_txt_file(source_code_path)  # 读取源代码文件
    """属性嵌入"""
    for node in graph.nodes:
        node.build_attribute_vector(word2vec_model)
    """doc2vec嵌入"""
    doc2vec_vector = doc2vec_embedding(codes, doc2vec_model)
    """infercode嵌入"""
    infercode_vector = infercode_embedding(codes)
    """构建节点的各种嵌入"""
    for i in range(len(graph.nodes)):
        graph.nodes[i].doc2vec_vector = doc2vec_vector[i]
        graph.nodes[i].infercode_vector = infercode_vector[i]

    """依次存储PHG，PDG和CFG数据"""
    node_data = CodeNode(graph.nodes)
    dump_pkl_file(node_data, dataset_dir / "node" / f"{file_id}.pkl")

    phg_data = PHG(graph.edges, window_size)
    dump_pkl_file(phg_data, dataset_dir / "phg" / f"{file_id}.pkl")

    pdg_data = PDG(graph.edges, len(graph.nodes))
    dump_pkl_file(pdg_data, dataset_dir / "pdg" / f"{file_id}.pkl")

    cfg_data = CFG(graph.edges, len(graph.nodes))
    dump_pkl_file(cfg_data, dataset_dir / "cfg" / f"{file_id}.pkl")


def graph_node_embedding(dataset_dir: Path, params: dict):
    graph_dir = dataset_dir / 'graph'  # 构建的程序图pkl文件夹
    data_pkl_path = dataset_dir / 'data.pkl'
    data = pd.read_pickle(data_pkl_path)  # df.DataFrame数据

    """训练嵌入所需要的word2vec和doc2vec模型"""
    word2vec_model_path = str(dataset_dir / 'word2vec.model')  # word2vec模型路径
    word2vec_model = MyWord2Vec(model_path=word2vec_model_path, w2v_vector_size=params['w2v_vector_size'])
    """如果word2vec模型不存在则构建相应的语料库训练模型"""
    if not os.path.exists(word2vec_model_path):
        sentences = list()
        for file_name in tqdm(os.listdir(graph_dir), desc="generate word2vec model sentences"):
            graph_pkl_path = graph_dir / file_name
            graph_data = load_pkl_file(graph_pkl_path)
            for node in graph_data.nodes:
                words = node.get_words()
                for word in words:
                    if len(word) > 0:
                        sentences.append(word)
        logger.info("Train Word2vec Model...")
        word2vec_model.train_word2vec_model(sentences)

    doc2vec_model_path = str(dataset_dir / 'doc2vec.model')  # doc2vec模型路径
    """如果doc2vec模型不存在则训练模型"""
    if not os.path.exists(doc2vec_model_path):
        logger.info("Train Doc2vec Model...")
        generate_doc2vec_model(data=data, model_path=doc2vec_model_path)

    """存储Node、PHG、PDG和CFG的文件夹"""
    node_dir = dataset_dir / 'node'
    os.makedirs(node_dir, exist_ok=True)

    phg_dir = dataset_dir / 'phg'
    os.makedirs(phg_dir, exist_ok=True)

    pdg_dir = dataset_dir / 'pdg'
    os.makedirs(pdg_dir, exist_ok=True)

    cfg_dir = dataset_dir / 'cfg'
    os.makedirs(cfg_dir, exist_ok=True)

    """加载模型，准备进行嵌入"""
    logger.info(f"Graph Node Embedding({len(data)} Sample)")
    word2vec_model.load_word2vec_model()
    doc2vec_model = Doc2Vec.load(doc2vec_model_path)

    with Pool(processes=4) as pool:
        pool.starmap(node_embedding, [(dataset_dir, file_id, params['window_size'], word2vec_model, doc2vec_model,)
                                      for file_id in data["id"].to_list()])
    # 【新增】：在节点嵌入结束后，自动启动 Graph2Vec 流水线
    run_graph2vec_pipeline(dataset_dir)


if __name__ == '__main__':
    params = {
        'window_size': 4,
        'w2v_vector_size': 30,
    }
    dataset_dir = get_Dataset_dir() / "Devign" / "qemu" / "HeGVD"
    graph_node_embedding(dataset_dir, params)
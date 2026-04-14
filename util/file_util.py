# -*- coding: utf-8 -*- 
# @文件 : file_utils.py  
# @开发人 : 肖齐彬
# @开发时间 : 2024/3/15 22:35 
# @功能 : 文件操作工具

import json
import pickle
from pathlib import Path


def load_json_file(file_path: Path):
    """加载json文件数据"""
    """如果文件不存在，则直接返回"""
    if not Path.exists(file_path):
        print(str(file_path) + "不存在")
        return

    """读取json文件内容并返回"""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data


def load_pkl_file(file_path: Path):
    """加载pkl文件数据"""
    """如果文件不存在，则直接返回"""
    if not Path.exists(file_path):
        print(str(file_path) + "不存在")
        return

    """读取pkl文件内容并返回"""
    with open(file_path, "rb") as file:
        data = pickle.load(file)
    return data


def dump_pkl_file(data, file_path: Path):
    """将data序列化为pkl文件"""
    with open(file_path, "wb") as file:
        pickle.dump(data, file)


def read_txt_file(file_path: Path):
    """读取txt文件数据"""
    """如果文件不存在，则直接返回"""
    if not Path.exists(file_path):
        print(str(file_path) + "不存在")
        return

    with open(file_path, "r", encoding="utf-8") as file:
        data = file.readlines()
    return data


def calculate_metrics(file_path: Path):
    lines = read_txt_file(file_path)
    labels = list()
    predictions = list()
    for line in lines:
        data = line.strip().split(" ")
        labels.append(int(data[0]))
        predictions.append(int(data[1]))

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    accuracy = accuracy_score(labels, predictions) * 100
    precision = precision_score(labels, predictions) * 100
    recall = recall_score(labels, predictions) * 100
    f1 = f1_score(labels, predictions) * 100

    print("Accuracy : %5.2f" % accuracy)
    print("Precision : %5.2f" % precision)
    print("Recall : %5.2f" % recall)
    print("F1 : %5.2f" % f1)


if __name__ == '__main__':
    calculate_metrics(Path(r"D:\HeGVD\Dataset\FUNDED\C-CWE-133\ReGVD\saved_models\2025-05-18-14-20-30\prediction.txt"))


import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from time import time
from loguru import logger
from torch.optim import Adam
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from util.file_util import *
from util.path_util import *
from model.GAT import GAT
from model.GCN import GCN
from model.GGNN import GGNN
from model.RGCN import RGCN
from model.RGGNN import RGGNN
from model.VRGGNN import VRGGNN
from data.Dataset import Dataset

np.random.seed(1000)
torch.manual_seed(1000)
torch.cuda.empty_cache()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class FocalLoss(nn.Module):
    # 【核心修改】：把 alpha 从 0.35 改为 0.75，鼓励模型去寻找漏洞！
    def __init__(self, alpha=0.6, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = torch.nn.functional.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return torch.mean(focal_loss)
        else:
            return torch.sum(focal_loss)

def model_valid(model, dataset, loss_function):
    """在验证集上评估模型"""
    model.eval()
    valid_loss = list()
    valid_predictions = list()
    valid_labels = list()

    with torch.no_grad():
        while len(dataset.valid_batches) > 0:
            graph, g2v_features, labels = dataset.get_next_valid_batch()
            labels = labels.cuda()
            g2v_features = g2v_features.cuda()

            predictions = model(graph, g2v_features)
            batch_loss = loss_function(predictions, labels)

            valid_loss.append(batch_loss.detach().cpu().item())
            predictions = predictions.detach().cpu().numpy()
            valid_predictions.extend((predictions >= 0.5).astype(int).tolist())
            valid_labels.extend(labels.detach().cpu().numpy().tolist())

    model.train()

    accuracy = accuracy_score(valid_labels, valid_predictions) * 100
    precision = precision_score(valid_labels, valid_predictions) * 100
    recall = recall_score(valid_labels, valid_predictions) * 100
    f1 = f1_score(valid_labels, valid_predictions) * 100

    return np.mean(valid_loss).item(), accuracy, precision, recall, f1


def model_test(model, dataset, prediction_file):
    """在测试集上评估模型"""
    model.eval()
    test_predictions = list()
    test_labels = list()

    with torch.no_grad():
        while len(dataset.test_batches) > 0:
            graph, g2v_features, labels = dataset.get_next_test_batch()
            labels = labels.cuda()
            g2v_features = g2v_features.cuda()

            predictions = model(graph, g2v_features)

            predictions = predictions.detach().cpu()
            test_predictions.extend((predictions >= 0.5).int().cpu().tolist())
            test_labels.extend(labels.detach().cpu().numpy().tolist())

    with open(prediction_file, 'a') as f:
        for i in range(len(test_predictions)):
            f.write(str(int(test_labels[i])) + ' ' + str(int(test_predictions[i])) + '\n')

    accuracy = accuracy_score(test_labels, test_predictions) * 100
    precision = precision_score(test_labels, test_predictions) * 100
    recall = recall_score(test_labels, test_predictions) * 100
    f1 = f1_score(test_labels, test_predictions) * 100

    return accuracy, precision, recall, f1


def model_train(model, dataset, max_step, epoch_step, loss_function, optimizer, max_patience, model_path, log_path):
    """训练模型"""
    best_f1 = 0
    cur_patience = 0
    train_loss = list()

    for step in tqdm(range(max_step), desc="train model"):
        model.train()
        model.zero_grad()

        graph_list, g2v_features, labels = dataset.get_next_train_batch()
        labels = labels.cuda(device)
        g2v_features = g2v_features.cuda(device)

        predictions = model(graph_list, g2v_features)

        batch_loss = loss_function(predictions, labels)
        train_loss.append(batch_loss.detach().cpu().item())
        batch_loss.backward()
        optimizer.step()

        if step % epoch_step == (epoch_step - 1):
            valid_loss, valid_accuracy, valid_precision, valid_recall, valid_f1 = model_valid(model, dataset,
                                                                                              loss_function)

            # 强迫模型平衡保存
            # if valid_f1 > best_f1 and abs(valid_precision - valid_recall) < 25.0:
            if valid_f1 > best_f1 and abs(valid_precision - valid_recall) < 30.0:
                cur_patience = 0
                best_f1 = valid_f1
                with open(model_path, 'wb') as file:
                    torch.save(model, file)
            else:
                cur_patience += 1

            logger.info("Epoch %d: \t\t Train Loss %10.3f \t Valid Loss %10.3f \t Valid F1 %5.2f \t Patience %d" %
                        (step / epoch_step, np.mean(train_loss).item(), valid_loss, valid_f1, cur_patience))
            with open(log_path, 'a') as f:
                f.write("Epoch %d: \t\t Train Loss %10.3f \t Valid Loss %10.3f \t Patience %d\n" %
                        (step / epoch_step, np.mean(train_loss).item(), valid_loss, cur_patience))
                f.write("Epoch %d: \t\t Valid Acc %5.2f \t Valid Pre %5.2f \t Valid Rec %5.2f \t Valid F1 %5.2f \n" %
                        (step / epoch_step, valid_accuracy, valid_precision, valid_recall, valid_f1))

            train_loss.clear()
            dataset.initialize_dataset()

            if cur_patience > max_patience:
                break


def main(dataset_dir: Path, params: dict):
    save_dir = dataset_dir / "save_model" / datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    os.makedirs(save_dir, exist_ok=True)

    log_path = save_dir / "result.log"
    with open(log_path, 'a') as f:
        f.write("Hyperparameters:" + "=" * 50 + '\n')
        for key, value in params.items():
            f.write("%s: %s\n" % (key, value))
        f.write("============" + "=" * 50 + '\n')

    dataset_bin_path = save_dir / "dataset.bin"
    if not dataset_bin_path.exists():
        dataset = Dataset(batch_size=params['batch_size'], dataset_dir=dataset_dir, graph_type=params['graph_type'])
        dump_pkl_file(dataset, dataset_bin_path)
    dataset = load_pkl_file(dataset_bin_path)

    model = RGGNN(in_features=params['input_dim'],
                  out_features=params['output_dim'],
                  edge_types=params['edge_types'],
                  num_steps=params['num_steps'])

    if params['model'] == 'gat':
        model = GAT(in_features=params['input_dim'], out_features=params['output_dim'])
    elif params['model'] == 'gcn':
        model = GCN(in_features=params['input_dim'], out_features=params['output_dim'])
    elif params['model'] == 'ggnn':
        model = GGNN(in_features=params['input_dim'], out_features=params['output_dim'],
                     edge_types=params['edge_types'], num_steps=params['num_steps'])
    elif params['model'] == 'rgcn':
        model = RGCN(in_features=params['input_dim'], out_features=params['output_dim'],
                     edge_types=params['edge_types'])
    elif params['model'] == 'vrggnn':
        model = VRGGNN(in_features=params['input_dim'], out_features=params['output_dim'],
                       edge_types=params['edge_types'], num_steps=params['num_steps'])

    model.to(device)

    # 【应用 Focal Loss 和 L2 正则化】
    loss_function = FocalLoss(alpha=0.5, gamma=2.0, reduction='mean')
    optimizer = Adam(model.parameters(), lr=params['learning_rate'], weight_decay=1e-4)

    model_path = save_dir / "model.pt"
    epoch_step = len(dataset.train_batches)
    max_step = epoch_step * params['epoch']

    model_train(
        model=model,
        dataset=dataset,
        max_step=max_step,
        epoch_step=epoch_step,
        loss_function=loss_function,
        optimizer=optimizer,
        max_patience=params['max_patience'],
        model_path=model_path,
        log_path=log_path
    )

    with open(model_path, "rb") as file:
        model = torch.load(file)
    accuracy, precision, recall, f1 = model_test(model, dataset, save_dir / "prediction.txt")
    logger.info("Test:")
    logger.info("Accuracy: %0.2f \t Precision: %0.2f \t Recall: %0.2f \t F1-Score: %0.2f" %
                (accuracy, precision, recall, f1))
    with open(log_path, "a") as f:
        f.write("Test:")
        f.write("Accuracy: %0.2f \t Precision: %0.2f \t Recall: %0.2f \t F1-Score: %0.2f\n" %
                (accuracy, precision, recall, f1))


if __name__ == '__main__':
    params = {'epoch': 100,
              'batch_size': 64,
              'max_patience': 50,
              'learning_rate': 5e-4,
              'window_size': 4,
              'num_steps': 6,
              'graph_type': 'phg',
              'model': 'rggnn',
              'edge_types': 4,
              'input_dim': 300,
              'output_dim': 300}

    if params['graph_type'] == 'phg':
        params['edge_types'] = 4
    elif params['graph_type'] == 'pdg':
        params['edge_types'] = 2
    elif params['graph_type'] == 'cfg':
        params['edge_types'] = 1

    dataset_dir = get_Dataset_dir() / "Devign" / "qemu" / "HeGVD"
    main(dataset_dir, params)
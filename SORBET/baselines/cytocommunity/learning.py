import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.loader import DenseDataLoader
from torch_geometric.nn import GraphConv, DenseGraphConv, dense_mincut_pool
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T
import os
import shutil
import numpy as np
import datetime
import csv
import random

from tqdm import tqdm as tqdm

## Hyperparameters
Num_TCN = 2
Num_Times = 10
Num_Folds = 10
Num_Epoch = 100
Embedding_Dimension = 512
LearningRate = 0.0001
MiniBatchSize = 16
beta = 0.9

#device = 'cpu'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Net(torch.nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels=Embedding_Dimension):
        super(Net, self).__init__()

        self.conv1 = DenseGraphConv(in_channels, hidden_channels)
        num_cluster1 = Num_TCN   #This is a hyperparameter.
        self.pool1 = Linear(hidden_channels, num_cluster1)

        self.conv3 = DenseGraphConv(hidden_channels, hidden_channels)

        self.lin1 = Linear(hidden_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, out_channels)

    def forward(self, x, adj, mask=None):

        x = x.float()

        x = F.relu(self.conv1(x, adj, mask))
        s = self.pool1(x)  #here s is a non-softmax tensor.
        x, adj, mc1, o1 = dense_mincut_pool(x, adj, s, mask)
        #Save important clustering results_1.
        ClusterAssignTensor_1 = s
        ClusterAdjTensor_1 = adj

        x = self.conv3(x, adj)

        x = x.mean(dim=1)
        x = F.relu(self.lin1(x))
        x = self.lin2(x)
        return F.log_softmax(x, dim=-1), mc1, o1, ClusterAssignTensor_1, ClusterAdjTensor_1

def train(model, train_loader, optimizer):
    model.to(device)
    model.train()
    loss_all = 0
    loss_CE_all = 0
    loss_MinCut_all = 0

    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()

        out, mc_loss, o_loss, _, _ = model(data.x, data.adj, data.mask)

        loss_CE = F.nll_loss(out, data.y.view(-1))
        loss_MinCut = mc_loss + o_loss

        #loss = F.nll_loss(out, data.y.view(-1)) * (1 - beta) + (mc_loss + o_loss) * beta
        loss = loss_CE * (1 - beta) + loss_MinCut * beta
        loss.backward()

        loss_all += data.y.size(0) * loss.item()  #total running loss for a mini-batch.
        loss_CE_all += data.y.size(0) * loss_CE.item()
        loss_MinCut_all += data.y.size(0) * loss_MinCut.item()

        optimizer.step()

    return loss_all / train_loader.__len__(), loss_CE_all / train_loader.__len__(), loss_MinCut_all / train_loader.__len__()  #average sample loss for this particular epoch.


@torch.no_grad()
def test(model, test_loader):
    model.to(device)
    model.eval()
    correct = 0
    pr_Table = np.zeros([1,4]) #initializing an array.
    predictions, labels = list(), list()

    for data in test_loader:
        data = data.to(device)
        #pred = model(data.x, data.adj, data.mask)[0].max(dim=1)[1]
        ModelResultPr = model(data.x, data.adj, data.mask)[0]
        pred = ModelResultPr.max(dim=1)[1]
        correct += pred.eq(data.y.view(-1)).sum().item()

        #cat by columns. And convert log_softmax back to probability.
        pred_info = np.column_stack((np.array(torch.exp(ModelResultPr.cpu())), np.array(pred.cpu()), np.array(data.y.view(-1).cpu())))
        pr_Table = np.row_stack((pr_Table, pred_info)) #cat by rows.

        predictions.append(ModelResultPr.cpu().numpy()[0])
        labels.append(data.y.cpu().numpy()[0])

    labels = np.hstack(labels)
    predictions = np.vstack(predictions)
    return correct / test_loader.__len__(), pr_Table, (predictions, labels)

def train_combined_model(dataset, train_indices, test_indices, random_seed=None):
    # Kfold CV In original File does not Change the Hyperparameters? Excluding.
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(random_seed)
            torch.cuda.manual_seed_all(random_seed)

    test_dataset = dataset[test_indices]
    train_dataset = dataset[train_indices]

    train_loader = DenseDataLoader(train_dataset, batch_size=MiniBatchSize, shuffle=True, num_workers=0)
    test_loader = DenseDataLoader(test_dataset, batch_size=1, num_workers=0)

    model = Net(dataset.num_features, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LearningRate)

    for epoch in tqdm(range(1, Num_Epoch+1)):
        train_loss, train_loss_CE, train_loss_MinCut = train(model, train_loader, optimizer)

    test_acc, test_pr, (predictions, labels) = test(model, test_loader)
    predictions = np.exp(predictions)[:,1] # Invert log-softmax and return likelihood of label == 1

    return labels, predictions, model

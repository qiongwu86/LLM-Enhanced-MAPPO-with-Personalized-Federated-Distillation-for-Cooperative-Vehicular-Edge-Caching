# -*- coding: utf-8 -*- 
# Author: Jacky
# Creation Date: 2021/3/24
from torch.nn import functional as F
import numpy as np
import torch
from collections import Counter
from torch import nn
from torch.utils.data import DataLoader, Dataset
from data_set import convert
from model import loss_func
from torch.autograd import Variable
import copy



def KL_loss( output_batch, teacher_outputs):
    T = 2.0
    if output_batch.dim() == 1:
        dim = 0
    else:
        dim = 1
    output_batch = F.log_softmax(output_batch / T, dim=dim)
    teacher_outputs = F.softmax(teacher_outputs / T, dim=dim) + 10 ** (-7)
    loss = T * T * nn.KLDivLoss(reduction='batchmean')(output_batch, teacher_outputs)
    return loss


class MovieDataset(Dataset):

    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]
        # self.user_movie = convert(self.dataset[self.idxs], max(self.dataset[:, 1]))

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        ratings = self.dataset[self.idxs[item], 1:-3]
        return torch.tensor(ratings).float()


class LocalUpdate(object):
    def __init__(self, args, dataset, idxs):
        self.args = args
        self.dataset = convert(dataset[idxs], int(max(dataset[:, 1])))
        self.idxs = np.arange(0, len(self.dataset))
        self.trainloader = DataLoader(MovieDataset(self.dataset, self.idxs),
                                      batch_size=self.args.local_bs, shuffle=True)
        self.device = 'cuda' if args.gpu else 'cpu'
        # Default criterion set to MSE Loss function
        self.criterion = nn.MSELoss().to(self.device)

    def update_weights(self, model, client_idx, global_round):
        # Set mode to train model
        model.train()
        epoch_loss = []

        # Set optimizer for the local updates
        if self.args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                        momentum=0.5)
        elif self.args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr, betas = (0.9, 0.999), eps = 1e-08,
                                         weight_decay=1e-4)
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, ratings in enumerate(self.trainloader):
                ratings = ratings.to(self.device).float()

                model.zero_grad()
                outputs = model(ratings)
                loss = self.criterion(outputs, ratings)
                loss.backward()
                optimizer.step()

                if self.args.verbose and (batch_idx % 5 == 0):
                    print(
                        '| Global Round : {} | Client : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                            global_round, client_idx, iter + 1, batch_idx * len(ratings),
                            len(self.trainloader.dataset), 100. * batch_idx / len(self.trainloader), loss.item()))
                batch_loss.append(loss.item())
                # print(model.state_dict()['linear.weight'].numpy())

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        return model.state_dict(), sum(epoch_loss) / len(epoch_loss),copy.deepcopy(model)



class Asy_LocalUpdate(object):
    def __init__(self, args, dataset, idxs):
        self.args = args
        self.dataset = convert(dataset[idxs], int(max(dataset[:, 1])))
        self.idxs = np.arange(0, len(self.dataset))
        self.trainloader = DataLoader(MovieDataset(self.dataset, self.idxs),
                                      batch_size=self.args.local_bs, shuffle=True)
        self.device = 'cuda' if args.gpu else 'cpu'
        # Default criterion set to MSE Loss function
        self.criterion = nn.MSELoss().to(self.device)

    def update_weights(self, model, client_idx, global_round,local_learning_rate):
        # Set mode to train model
        model.train()
        epoch_loss = []

        # Set optimizer for the local updates
        if self.args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                        momentum=0.5)
        elif self.args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=local_learning_rate,betas=(0.9, 0.999), eps=1e-08,
                                         weight_decay=1e-4)
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, ratings in enumerate(self.trainloader):
                ratings = ratings.to(self.device).float()
                model.zero_grad()
                outputs = model(ratings)
                loss = self.criterion(outputs, ratings)
                loss.backward()
                optimizer.step()

                if self.args.verbose and (batch_idx % 5 == 0):
                    print(
                        '| Global Round : {} | Client : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                            global_round, client_idx, iter + 1, batch_idx * len(ratings),
                            len(self.trainloader.dataset), 100. * batch_idx / len(self.trainloader), loss.item()))
                batch_loss.append(loss.item())
                # print(model.state_dict()['linear.weight'].numpy())

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
            #print(epoch_loss)
        return model.state_dict(), sum(epoch_loss) / len(epoch_loss), copy.deepcopy(model)


def cache_hit_ratio(test_dataset, cache_items, request_num):
    requset_items = test_dataset[:request_num, 1]
    count = Counter(requset_items)
    CACHE_HIT_NUM = 0
    for item in cache_items:
        CACHE_HIT_NUM += count[item]
    CACHE_HIT_RATIO = CACHE_HIT_NUM / len(requset_items) * 100

    return CACHE_HIT_RATIO


def cache_hit_ratio_compare(test_dataset, cache_items):
    requset_items = test_dataset[:, 1]
    count = Counter(requset_items)
    CACHE_HIT_NUM = 0
    for item in cache_items:
        CACHE_HIT_NUM += count[item]
    CACHE_HIT_RATIO = CACHE_HIT_NUM / len(requset_items) * 100

    return CACHE_HIT_RATIO


def cache_hit_ratio2(test_dataset, cache_items,cache_items2,request_num):
    requset_items = test_dataset[:request_num, 1]
    count = Counter(requset_items)
    CACHE_HIT_NUM = 0
    for item in cache_items:
        if item not in cache_items2:
            CACHE_HIT_NUM += count[item]
    CACHE_HIT_RATIO = CACHE_HIT_NUM / len(requset_items) * 100

    return CACHE_HIT_RATIO


def cache_hit_ratio3(test_dataset, cache_items, cache_items2, cache_items3, request_num):
    requset_items = test_dataset[:request_num, 1]
    count = Counter(requset_items)
    CACHE_HIT_NUM = 0
    for item in cache_items:
        if item not in cache_items2 and item not in cache_items3:
            CACHE_HIT_NUM += count[item]
    CACHE_HIT_RATIO = CACHE_HIT_NUM / len(requset_items) * 100
    return CACHE_HIT_RATIO


def cache_hit_ratio4(test_dataset, cache_items, cache_items2, cache_items3, cache_items4, request_num):
    requset_items = test_dataset[:request_num, 1]
    count = Counter(requset_items)
    CACHE_HIT_NUM = 0
    for item in cache_items:
        if item not in cache_items2 and item not in cache_items3 and item not in cache_items4:
            CACHE_HIT_NUM += count[item]
    CACHE_HIT_RATIO = CACHE_HIT_NUM / len(requset_items) * 100
    return CACHE_HIT_RATIO


def cache_hit_ratio_general(test_dataset, cache_items, prev_caches, request_num):
    req_items = test_dataset[:request_num, 1]
    count = Counter(req_items)
    CACHE_HIT_NUM = 0
    for item in cache_items:
        in_prev = False
        for prev in prev_caches:
            if item in prev:
                in_prev = True
                break
        if not in_prev:
            CACHE_HIT_NUM += count[item]
    CACHE_HIT_RATIO = CACHE_HIT_NUM / len(req_items) * 100
    return CACHE_HIT_RATIO
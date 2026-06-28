import torch
from torch.utils.data import DataLoader
from collections import Counter

import random
import numpy as np
import os

import ipdb

from .mnist.loader import get_all_targets_mnist, get_dataloader_mnist
from .cifar10.loader import get_all_targets_cifar10, get_dataloader_cifar10
from .cifar100.loader import get_all_targets_cifar100, get_dataloader_cifar100
from .cinic10.loader import get_all_targets_cinic10, get_dataloader_cinic10
from .tinyimagenet.loader import (
    get_all_targets_tinyimagenet,
    get_dataloader_tinyimagenet,
)
from .sentiment140.loader import get_all_targets_sentiment140, get_dataloader_sentiment140
from .shakespeare.loader import get_all_targets_shakespeare, get_dataloader_shakespeare
from algorithms.adaptive_fedecado.ecco_dnn import ECCO_DNN
import global_vars as global_vars 

__all__ = ["data_distributer"]

DATA_INSTANCES = {
    "mnist": get_all_targets_mnist,
    "cifar10": get_all_targets_cifar10,
    "cifar100": get_all_targets_cifar100,
    "cinic10": get_all_targets_cinic10,
    "tinyimagenet": get_all_targets_tinyimagenet,
    "sentiment140": get_all_targets_sentiment140,
    "shakespeare": get_all_targets_shakespeare,
}
DATA_LOADERS = {
    "mnist": get_dataloader_mnist,
    "cifar10": get_dataloader_cifar10,
    "cifar100": get_dataloader_cifar100,
    "cinic10": get_dataloader_cinic10,
    "tinyimagenet": get_dataloader_tinyimagenet,
    "sentiment140": get_dataloader_sentiment140,
    "shakespeare": get_dataloader_shakespeare,
}

CLIENT_OPT = {
  "sgd": torch.optim.SGD,
  "adam": torch.optim.Adam,
  "adagrad": torch.optim.Adagrad,
  "rmsprop": torch.optim.RMSprop,
  "ecco": ECCO_DNN,
}


CLIENT_SCHEDULER = {
        "exponential": torch.optim.lr_scheduler.ExponentialLR,
    }


def adam_optimizer_params(use_random = True, lr = 0.01, beta1=  0.9, beta2= 0.9):

    nominal_lr = 0.1
    min_lr = 0.01 if not global_vars.perturb_hyperparameters else (1-global_vars.perturb_val)*nominal_lr
    max_lr = 1 if not global_vars.perturb_hyperparameters else (1+global_vars.perturb_val)*nominal_lr

    nominal_beta1 = 0.95
    min_beta1 = 0.8 if not global_vars.perturb_hyperparameters else (1-global_vars.perturb_val)*nominal_beta1
 
    max_beta1 = 0.999 if not global_vars.perturb_hyperparameters else (1+global_vars.perturb_val)*nominal_beta1

 
  
    min_beta2 = 0.85 if not global_vars.perturb_hyperparameters else (1-global_vars.perturb_val)*nominal_beta2
 
    max_beta2 = 0.999 if not global_vars.perturb_hyperparameters else (1+global_vars.perturb_val)*nominal_beta2
 
    if use_random:
        lr = random.uniform(min_lr, max_lr)
        beta1 = random.uniform(min_beta1, max_beta1)
        beta2 = random.uniform(min_beta2, max_beta2)
         
    
    return {"lr": lr, "beta1": beta1, "beta2": beta2}

def adagrad_optimizer_params(use_random=True, lr = 0.01, lr_decay = 0, weight_decay = 0):

    min_lr = 0.0001
    max_lr = 1

    min_lr_decay=0
    max_lr_decay = 0.001
    
    min_weight_decay = 0
    max_weight_decay =0.1

    if use_random:
        lr = random.uniform(min_lr, max_lr)
        lr_decay = random.uniform(min_lr_decay, max_lr_decay)
        weight_decay = random.uniform(min_weight_decay, max_weight_decay)

    return {"lr": lr, "lr_decay": lr_decay, "weight_decay": weight_decay}


def rmsprop_optimizer_params(use_random=True, lr = 0.1, momentum = 0, alpha = 0.99, weight_decay = 0):

    min_lr = 0.0001
    max_lr = 1

    min_momentum=0
    max_momentum = 0.1
    
    min_weight_decay = 0
    max_weight_decay =0.1


    min_alpha = 0
    max_alpha = 0.01

    if use_random:
        lr = 0.1#random.uniform(min_lr, max_lr)
        momentum = 0#random.uniform(min_momentum, max_momentum)
        weight_decay = 0#random.uniform(min_weight_decay, max_weight_decay)
        alpha = 0#random.uniform(min_alpha, max_alpha)

    return {"lr": lr, "momentum": momentum, "weight_decay": weight_decay, "alpha": alpha}

    
def sgd_optimizer_params(use_random=True, lr = 0.1):

    nominal_lr = 0.1
    min_lr = 0.00001 if not global_vars.perturb_hyperparameters else (1-global_vars.perturb_val)*nominal_lr
    #max_lr = .001 if not global_vars.perturb_hyperparameters else (1+global_vars.perturb_val)*nominal_lr
    max_lr = 1 if not global_vars.perturb_hyperparameters else (1+global_vars.perturb_val)*nominal_lr


    if use_random:
        lr = random.uniform(min_lr, max_lr)

    #lr = 1
    print('LR: ', lr)
    return {"lr": lr}


def scheduler_params(use_random = True, gamma = 0.1):

    min_gamma = 0
    max_gamma = 1
    
    if use_random:
        gamma = random.uniform(min_gamma, max_gamma)

    return {"gamma": gamma}



def data_distributer(
    root,
    dataset_name,
    batch_size,
    n_clients,
    partition,
    oracle_size=0,
    oracle_batch_size=None,
    client_optimizer = "sgd",
    client_scheduler = None,
    use_random_optim_params = False
):
    """
    Distribute dataloaders for server and locals by the given partition method.
    """

    try:
        use_id_lr = partition.use_id_lr

    except:
        use_id_lr = False

    print("USING IDENTICAL LR: ", use_id_lr)

    root = os.path.join(root, dataset_name)
    all_targets = DATA_INSTANCES[dataset_name](root)
    num_classes = len(np.unique(all_targets))
    net_dataidx_map_test = None

    local_loaders = {
        i: {"datasize": 0, "train": None, "test": None} for i in range(n_clients)
    }

    if partition.method == "centralized":
        net_dataidx_map = centralized_partition(all_targets)
    elif partition.method == "iid":
        net_dataidx_map = iid_partition(all_targets, n_clients)
    elif partition.method == "non_iid":
        net_dataidx_map = non_iid_partition(all_targets, n_clients)
    elif partition.method == "sharding":
        net_dataidx_map, rand_set_all = sharding_partition(
            all_targets, n_clients, partition.shard_per_user
        )
        all_targets_test = DATA_INSTANCES[dataset_name](root, train=False)
        net_dataidx_map_test, _ = sharding_partition(
            all_targets_test,
            n_clients,
            partition.shard_per_user,
            rand_set_all=rand_set_all,
        )
    elif partition.method == "sharding_max":
        net_dataidx_map = sharding_max_partition(all_targets, n_clients, partition.K)
    elif partition.method == "lda":
        net_dataidx_map = lda_partition(all_targets, n_clients, partition.alpha)
    else:
        raise NotImplementedError

    total_train_datasize = 0
    print(">>> Distributing client train data...")
    for client_idx, dataidxs in net_dataidx_map.items():
        total_train_datasize += len(dataidxs)
        local_loaders[client_idx]["datasize"] = len(dataidxs)
        local_loaders[client_idx]["train"] = DATA_LOADERS[dataset_name](
            root, train=True, batch_size=batch_size, dataidxs=dataidxs,
        )


    print(">>> Distributing client test data...")
    if net_dataidx_map_test is not None:
        for client_idx, dataidxs in net_dataidx_map_test.items():
            local_testloader = DATA_LOADERS[dataset_name](
                root, train=False, batch_size=batch_size, dataidxs=dataidxs,
            )
            local_loaders[client_idx]["test"] = local_testloader
            local_loaders[client_idx]["dist"] = get_dist_vec(
                local_testloader, num_classes
            )

    print(">>> Setting Client Local Training Settings...")
    random.seed(5)
    for client_idx, dataidxs in net_dataidx_map.items():
        if use_id_lr:
            local_loaders[client_idx]["local_epoch"] = 5#random.randrange(1,10)       
            local_loaders[client_idx]["lr"] = 0.5#random.random()*0.2
            optim_params = sgd_optimizer_params()
            local_loaders[client_idx]["optim_params"] = optim_params

        else:
            local_loaders[client_idx]["local_epoch"] = random.randrange(1,10)  

            if client_optimizer == "sgd":
                optim_params = sgd_optimizer_params(use_random_optim_params)
            elif client_optimizer == "adam":
                optim_params = adam_optimizer_params(use_random_optim_params)
            elif client_optimizer == "adagrad":
                optim_params = adagrad_optimizer_params(use_random_optim_params)
            elif client_optimizer == "rmsprop":
                optim_params = rmsprop_optimizer_params(use_random_optim_params)

            local_loaders[client_idx]["optim_params"] = optim_params
        
            if client_scheduler is not None:
                local_loaders[client_idx]["scheduler_params"] = scheduler_params(use_random_optim_params)

            #local_loaders[client_idx]["lr"] = random.random()*0.2
 

        


    global_loaders = {
        "train": DATA_LOADERS[dataset_name](root, train=True, batch_size=batch_size),
        "test": DATA_LOADERS[dataset_name](root, train=False, batch_size=batch_size),
    }

    # Count class samples in Clients
    data_map = net_dataidx_map_counter(net_dataidx_map, all_targets)

    data_distributed = {
        "global": global_loaders,
        "local": local_loaders,
        "data_map": data_map,
        "num_classes": num_classes,
        "total_datasize": total_train_datasize, 
    }

    # Set oracle loader for CL-like memory
    oracle_idxs = oracle_partition(all_targets, oracle_size=oracle_size)
    obs = batch_size

    if oracle_batch_size is not None:
        obs = oracle_batch_size

    if oracle_idxs is not None:
        data_distributed["oracle"] = DATA_LOADERS[dataset_name](
            root, train=True, batch_size=obs, dataidxs=oracle_idxs
        )

    return data_distributed


def centralized_partition(all_targets):
    labels = all_targets
    tot_idx = np.arange(len(labels))
    net_dataidx_map = {}

    tot_idx = np.array(tot_idx)
    np.random.shuffle(tot_idx)
    net_dataidx_map[0] = tot_idx

    return net_dataidx_map


def iid_partition(all_targets, n_clients):
    labels = all_targets
    length = int(len(labels) / n_clients)
    tot_idx = np.arange(len(labels))
    net_dataidx_map = {}

    for client_idx in range(n_clients):
        np.random.shuffle(tot_idx)
        data_idxs = tot_idx[:length]
        tot_idx = tot_idx[length:]
        net_dataidx_map[client_idx] = np.array(data_idxs)

    return net_dataidx_map


def non_iid_partition(all_targets, n_clients):
    labels = all_targets
    rand_vals = np.random.rand(n_clients)
    data_len = len(labels)
    part_lens = np.zeros(n_clients)

    participation_lower_bound =0.5
    participation_upper_bound = 1.5
    participation_factors = np.array(np.random.uniform(participation_lower_bound, participation_upper_bound, n_clients))

    participation_factors /= np.sum(participation_factors)

    part_lens = (data_len*participation_factors).astype(int)

    '''for i in range(n_clients):
        upper_bound = total_len - lower_bound*(n_clients-i)
        part_lens[i] = int(random.randint(lower_bound, upper_bound))
        total_len -= part_lens[i]
    '''
    net_dataidx_map = {}
    tot_idx = np.arange(len(labels))
    
    for client_idx in range(n_clients):
        np.random.shuffle(tot_idx)
        part_len = int(part_lens[client_idx])
        data_idxs = tot_idx[:part_len]
        tot_idx = tot_idx[part_len:]
        net_dataidx_map[client_idx] = np.array(data_idxs)

    return net_dataidx_map
     


def sharding_partition(all_targets, n_clients, shard_per_user, rand_set_all=[]):
    net_dataidx_map = {i: np.array([], dtype="int64") for i in range(n_clients)}
    idxs_dict = {}

    for i in range(len(all_targets)):
        label = torch.tensor(all_targets[i]).item()
        if label not in idxs_dict.keys():
            idxs_dict[label] = []
        idxs_dict[label].append(i)

        num_classes = len(np.unique(all_targets))
        shard_per_class = int(shard_per_user * n_clients / num_classes)

    for label in idxs_dict.keys():
        x = idxs_dict[label]
        num_leftover = len(x) % shard_per_class
        leftover = x[-num_leftover:] if num_leftover > 0 else []
        x = np.array(x[:-num_leftover]) if num_leftover > 0 else np.array(x)
        x = x.reshape((shard_per_class, -1))
        x = list(x)

        for i, idx in enumerate(leftover):
            x[i] = np.concatenate([x[i], [idx]])
        idxs_dict[label] = x

    if len(rand_set_all) == 0:
        rand_set_all = list(range(num_classes)) * shard_per_class
        random.shuffle(rand_set_all)
        rand_set_all = np.array(rand_set_all).reshape((n_clients, -1))

    # divide and assign
    for i in range(n_clients):
        rand_set_label = rand_set_all[i]
        rand_set = []
        for label in rand_set_label:
            idx = np.random.choice(len(idxs_dict[label]), replace=False)
            rand_set.append(idxs_dict[label].pop(idx))
        net_dataidx_map[i] = np.concatenate(rand_set).astype("int")

    test = []
    for key, value in net_dataidx_map.items():
        x = np.unique(torch.tensor(all_targets)[value])
        assert (len(x)) <= shard_per_user
        test.append(value)
    test = np.concatenate(test)
    assert len(test) == len(all_targets)
    assert len(set(list(test))) == len(all_targets)

    return net_dataidx_map, rand_set_all


def sharding_max_partition(all_targets, n_clients, K):
    labels = all_targets
    length = int(len(labels) / n_clients)
    net_dataidx_map = {}

    shard_size = int(length / K)
    unique_classes = np.unique(labels)

    tot_idx_by_label = []
    for i in unique_classes:
        idx_by_label = np.where(labels == i)[0]
        tmp = []
        while 1:
            tmp.append(idx_by_label[:shard_size])
            idx_by_label = idx_by_label[shard_size:]
            if len(idx_by_label) < shard_size / 2:
                break
        tot_idx_by_label.append(tmp)

    for client_idx in range(n_clients):
        idx_by_devices = []

        while len(idx_by_devices) < K:
            chosen_label = np.random.choice(unique_classes, 1, replace=False)[
                0
            ]  # 임의의 Label을 하나 뽑음

            if (
                len(tot_idx_by_label[chosen_label]) > 0
            ):  # 만약 해당 Label의 shard가 하나라도 남아있다면,
                l_idx = np.random.choice(
                    len(tot_idx_by_label[chosen_label]), 1, replace=False
                )[
                    0
                ]  # shard 중 일부를 하나 뽑고
                idx_by_devices.append(
                    tot_idx_by_label[chosen_label][l_idx].tolist()
                )  # 클라이언트에 넣어준다.
                del tot_idx_by_label[chosen_label][l_idx]  # 뽑힌 shard의 원본은 제거!

        data_idxs = np.concatenate(idx_by_devices)
        np.random.shuffle(data_idxs)
        net_dataidx_map[client_idx] = data_idxs

    return net_dataidx_map


def lda_partition(all_targets, n_clients, alpha):
    labels = all_targets
    length = int(len(labels) / n_clients)
    net_dataidx_map = {}

    unique_classes = np.unique(labels)

    tot_idx_by_label = []
    for i in unique_classes:
        idx_by_label = np.where(labels == i)[0]
        tot_idx_by_label.append(idx_by_label)

    min_size = 0

    while min_size < 10:
        idx_batch = [[] for _ in range(n_clients)]
        N, K = len(all_targets), len(np.unique(all_targets))
        for k in range(K):
            # get a list of batch indexes which are belong to label k
            idx_k = np.where(all_targets == k)[0]
            idx_batch, min_size = partition_class_samples_with_dirichlet_distribution(
                N, alpha, n_clients, idx_batch, idx_k
            )

    for i in range(n_clients):
        np.random.shuffle(idx_batch[i])
        net_dataidx_map[i] = idx_batch[i]

    return net_dataidx_map


def partition_class_samples_with_dirichlet_distribution(
    N, alpha, client_num, idx_batch, idx_k
):
    np.random.shuffle(idx_k)
    # using dirichlet distribution to determine the unbalanced proportion for each client (client_num in total)
    # e.g., when client_num = 4, proportions = [0.29543505 0.38414498 0.31998781 0.00043216], sum(proportions) = 1
    proportions = np.random.dirichlet(np.repeat(alpha, client_num))

    # get the index in idx_k according to the dirichlet distribution
    proportions = np.array(
        [p * (len(idx_j) < N / client_num) for p, idx_j in zip(proportions, idx_batch)]
    )
    proportions = proportions / proportions.sum()
    proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]

    # generate the batch list for each client
    idx_batch = [
        idx_j + idx.tolist()
        for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))
    ]
    min_size = min([len(idx_j) for idx_j in idx_batch])

    return idx_batch, min_size


def oracle_partition(all_targets, oracle_size=0):
    oracle_idxs = None

    if oracle_size != 0:
        idxs_dict = {}

        for i in range(len(all_targets)):
            label = torch.tensor(all_targets[i]).item()
            if label not in idxs_dict.keys():
                idxs_dict[label] = []
            idxs_dict[label].append(i)

            oracle_idxs = []

        for value in idxs_dict.values():

            oracle_idxs += value[0:oracle_size]

    return oracle_idxs


def get_dist_vec(dataloader, num_classes):
    """Calculate distribution vector for local set"""
    targets = dataloader.dataset.targets
    dist_vec = torch.zeros(num_classes)
    counter = Counter(targets)

    for class_idx, count in counter.items():
        dist_vec[class_idx] = count

    dist_vec /= len(targets)

    return dist_vec


def net_dataidx_map_counter(net_dataidx_map, all_targets):
    data_map = [[] for _ in range(len(net_dataidx_map.keys()))]
    num_classes = len(np.unique(all_targets))

    prev_key = -1
    for key, item in net_dataidx_map.items():
        client_class_count = [0 for _ in range(num_classes)]
        class_elems = all_targets[item]
        for elem in class_elems:
            client_class_count[elem] += 1

        data_map[key] = client_class_count

    return np.array(data_map)

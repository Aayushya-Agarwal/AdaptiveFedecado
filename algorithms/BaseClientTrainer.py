import torch
import torch.nn as nn
import copy
import ipdb
import random

from .measures import *

__all__ = ["BaseClientTrainer"]


class BaseClientTrainer:
    def __init__(self, algo_params, model, local_epochs, device, num_classes, client_optimizer = "sgd", client_scheduler = None):
        """
        ClientTrainer class contains local data and local-specific information.
        After local training, upload weights to the Server.
        """

        # algorithm-specific parameters
        self.algo_params = algo_params

        # model & optimizer
        self.model = model
        self.lr = 0.1
        self.client_optimizer = client_optimizer

        if self.client_optimizer == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        elif self.client_optimizer == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9,0.999))
        elif self.client_optimizer == "adagrad":
            self.optimizer = torch.optim.Adagrad(self.model.parameters(), lr=self.lr, lr_decay=0, weight_decay=0)
        elif self.client_optimizer == "rmsprop":
            self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss()
        self.local_epochs = local_epochs
        self.device = device
        self.datasize = None
        self.num_classes = num_classes
        self.trainloader = None
        self.testloader = None

        self.client_scheduler = client_scheduler
        self.scheduler = None
        random.seed(1994234817)

        if self.client_scheduler == "exponential":
            max_gamma = 1
            min_gamma = 0
            gamma =random.uniform(min_gamma, max_gamma) 
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer = self.optimizer, gamma=gamma)

        elif self.client_scheduler == "multistep":
            max_gamma = 1
            min_gamma = 0
            gamma =random.uniform(min_gamma, max_gamma) 
            milestone1 = random.randrange(10,200)
            milestones = random.randrange(10,200)
        
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer = self.optimizer, milestones = [min(milestone1, milestone2), max(milestone1, milestone2)], gamma=gamma)

            

    def train(self):
        """Local training"""

        self.model.train()
        self.model.to(self.device)

        local_size = self.datasize

        print("Adam parameters: ", self.optimizer)

        for _ in range(self.local_epochs):
            for data, targets in self.trainloader:
                self.optimizer.zero_grad()

                # forward pass
                data, targets = data.to(self.device), targets.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, targets)

                # backward pass
                loss.backward()
                self.optimizer.step()
            if self.scheduler:
                print("stepping scheduler")
                self.scheduler.step()
        local_results = self._get_local_stats()

        return local_results, local_size

    def finetune(self, server_weights, server_optimizer):
        tuning_results = {}

        # Download Global model and Optimizer
        self.model.load_state_dict(server_weights)
        self.model.to(self.device)

        tuning_criterion = nn.CrossEntropyLoss()
        tuning_optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        tuning_optimizer.load_state_dict(server_optimizer)

        initial_acc, initial_loss = evaluate_model(self.model, self.testloader, self.device)
        tuning_results["finetune_0"] = initial_acc

        # Finetune downloaded models
        for tuning_epoch in range(1, 6):
            self.model.train()
            for data, targets in self.trainloader:
                tuning_optimizer.zero_grad()

                # forward pass
                data, targets = data.to(self.device), targets.to(self.device)
                output = self.model(data)
                loss = tuning_criterion(output, targets)

                # backward pass
                loss.backward()
                tuning_optimizer.step()

            tuning_acc,tuning_loss = evaluate_model(self.model, self.testloader, self.device)
            tuning_results["finetune_%d" % tuning_epoch] = tuning_acc

        return tuning_results

    def _get_local_stats(self):
        local_results = {}

        local_results["train_acc"], train_loss = evaluate_model(
            self.model, self.trainloader, self.device
        )
        (
            local_results["classwise_accuracy"],
            local_results["test_acc"],
        ) = evaluate_model_classwise(
            self.model, self.testloader, self.num_classes, device=self.device,
        )

        return local_results

    def download_global(self, server_weights, server_optimizer):
        """Load model & Optimizer"""
        self.model.cuda()
        self.model.load_state_dict(server_weights)
        self.optimizer.load_state_dict(server_optimizer)

    def set_optimizer_params(self, optim_params):
        self.lr = optim_params["lr"]
        #print("LR: ", self.lr)
        for g in self.optimizer.param_groups:
            #g['lr'] = self.data_distributed["local"][client_idx]["lr"]
            g['lr'] = optim_params["lr"]
            #self.lr = optim_params["lr"]
            if self.client_optimizer == "adam":
                #g['betas'] = (optim_params['beta1'], optim_params['beta2'])
                print("Adam beta1: %f beta2: %f lr: %f" %(optim_params['beta1'], optim_params['beta2'], optim_params["lr"]))
            elif self.client_optimizer == "adagrad":
                g['lr_decay'] = optim_params['lr_decay']
                g['weight_decay'] = optim_params['weight_decay']

            elif self.client_optimizer == 'rmsprop':
                g['momentum'] = optim_params['momentum']
                g['weight_decay'] = optim_params['weight_decay']
                g['alpha'] = optim_params['alpha'] 

    


    def upload_local(self):
        """Uploads local model's parameters"""
        local_weights = copy.deepcopy(self.model.state_dict())

        return local_weights

    def reset(self):
        """Clean existing setups"""
        self.datasize = None
        self.trainloader = None
        self.testloader = None
        #self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0)
        if self.client_optimizer == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        elif self.client_optimizer == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        elif self.client_optimizer == "adagrad":
            self.optimizer = torch.optim.Adagrad(self.model.parameters(), lr=self.lr)
        elif self.client_optimizer == "rmsprop":
            self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.lr)

    def _keep_global(self):
        """Keep distributed global model's weight"""
        self.dg_model = copy.deepcopy(self.model)
        self.dg_model.to(self.device)

        for params in self.dg_model.parameters():
            params.requires_grad = False

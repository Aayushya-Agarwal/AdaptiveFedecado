import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "../../")))

from algorithms.BaseClientTrainer import BaseClientTrainer
from algorithms.adaptive_fedecado.utils import *
import torch
from algorithms.adaptive_fedecado.ecco_dnn import ECCO_DNN
import ipdb

__all__ = ["ClientTrainer"]


class ClientTrainer(BaseClientTrainer):
    def __init__(self, eta, **kwargs):
        self.eta = eta
        super(ClientTrainer, self).__init__(**kwargs)
        """
        ClientTrainer class contains local data and local-specific information.
        After local training, upload weights to the Server.
        """
        self.optimizer = ECCO_DNN(self.model.parameters(), eta=self.eta, alpha_0 =self.lr) 
        print("Initialized Client for Adaptive FedECADO with ETA: ", self.eta)


    def train(self):
        """Local training"""

        # Keep global model weights
        self._keep_global()

        self.model.train()
        self.model.to(self.device)

        local_size = self.datasize

        total_sim_time = 0


        for _ in range(self.local_epochs):
            for data, targets in self.trainloader:
                grads = self._ecado_client_step(data, targets)
            total_sim_time+= self.optimizer.param_groups[0]['prev_alpha'] 

        # update control variates for scaffold algorithm
        grads_th = grads.detach().clone() #- self.chord_r_val*self.IL_t.cuda()
        local_lr = self.optimizer.param_groups[0]['prev_alpha']#self.__get_learning_rate()

        local_weights = torch.from_numpy(flatten_weights(self.model))
        #Ivec = self.IL_t.cuda() + (local_lr/self.L)*(-grads_th) 
        
        Ivec = (local_lr/self.L)*(self.IL_t.cuda()*self.chord_r_val -local_weights.cuda())
        #Ivec = local_weights.cuda()
        xth_t1_local = local_weights.cuda() #- self.IL_t.cuda()*self.chord_r_val
        local_results = self._get_local_stats()


        return local_results, local_size, Ivec, xth_t1_local, local_lr,self.local_epochs, total_sim_time 

    def download_global(self, server_weights, server_optimizer, IL_t, L, chord_r_val):
        """Load model & Optimizer"""
        self.model.load_state_dict(server_weights)
        self.optimizer.load_state_dict(server_optimizer)
        #self.IL_t = torch.tensor(IL_t)#.cuda()
        self.IL_t = IL_t#.cuda()
        self.L = L
        self.chord_r_val = chord_r_val

    def reset(self):
        """Clean existing setups"""
        self.datasize = None
        self.trainloader = None
        self.testloader = None
        self.optimizer = ECCO_DNN(self.model.parameters(), eta=self.eta, alpha_0 =self.lr)




    def _ecado_client_step(self, data, targets):
        self.optimizer.zero_grad()

        # forward pass
        data, targets = data.to(self.device), targets.to(self.device)
        logits = self.model(data)
        loss = self.criterion(logits, targets)

        # backward pass
        loss.backward()

        grad_batch = flatten_grads(self.model).detach().clone() #- self.IL_t.cuda()
        grad_batch = grad_batch.type(torch.float32)

        self.optimizer.zero_grad()

        self.model = assign_grads(self.model, torch.tensor(grad_batch))

        self.optimizer.step()

        return grad_batch

    def _ecado_client_step2(self, data, targets):
        self.optimizer.zero_grad()

        # forward pass
        data, targets = data.to(self.device), targets.to(self.device)
        logits = self.model(data)
        loss = self.criterion(logits, targets)

        # backward pass
        loss.backward()

        grad_batch = flatten_grads(self.model).detach().clone() - self.IL_t.cuda()
        grad_batch = grad_batch.type(torch.float32)

        self.optimizer.zero_grad()

        self.model = assign_grads(self.model, torch.tensor(grad_batch))
        self.optimizer.step()

        return grad_batch

    '''def __get_learning_rate(self):
        for param_group in self.optimizer.param_groups:
            return param_group["lr"]'''


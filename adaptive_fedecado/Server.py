import copy
import os
import sys
import ipdb
import scipy as sp
from scipy.sparse import csc_matrix,csr_matrix, linalg as sla
from scipy.sparse.linalg import spsolve
import time
import wandb
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "../../")))

from algorithms.adaptive_fedecado.ClientTrainer import ClientTrainer
from algorithms.measures import *
from algorithms.BaseServer import BaseServer
from algorithms.adaptive_fedecado.utils import *
import numpy as np
from algorithms.adaptive_fedecado.ecco_dnn import ECCO_DNN

import torch

__all__ = ["Server"]


class Server(BaseServer):

    def stampG( self, i,  j,  val, 
                    G_row, 
                    G_col, 
                    G_val, idx):
        G_val[idx] = val
        G_row[idx] = i
        G_col[idx] = j
        idx += 1
        return (G_row, G_col, G_val,idx)

    def stampCapacitorCompanion(self, yrow, ycol, yval, idx_y):

        (yrow, ycol, yval, idx_y) = self.stampG(0, 0, self.Cglobal/self.delta_t, yrow, ycol, yval, idx_y)

        return (yrow, ycol, yval, idx_y)


    def stampSeriesInductorCompanion(self, chord_val, client_idx, agent_start_idx, yrow, ycol, yval, idx_y):

        i=0

        #stamp in central agent row
        (yrow, ycol, yval, idx_y) = self.stampG(i, agent_start_idx+i, 1, yrow, ycol, yval, idx_y)

        #stamp in agent row
        (yrow, ycol, yval, idx_y) = self.stampG(agent_start_idx+i, agent_start_idx+i, 1+chord_val*self.delta_t/self.L[client_idx], yrow, ycol, yval, idx_y)

        (yrow, ycol, yval, idx_y) = self.stampG(agent_start_idx+i, i, -self.delta_t/self.L[client_idx], yrow, ycol, yval, idx_y)

        return (yrow, ycol, yval, idx_y)

    def createActiveClientGmatrix(self, n_active_clients, sampled_clients):

        yrow = np.zeros(n_active_clients*10)
        ycol = np.zeros(n_active_clients*10)
        yval = np.zeros(n_active_clients*10)
        idx_y = 0

        (yrow, ycol, yval, idx_y) = self.stampCapacitorCompanion(yrow, ycol, yval, idx_y)

        i=0
        for client_idx in sampled_clients:
            agent_start_idx = (i+1)
            (yrow, ycol, yval, idx_y) = self.stampSeriesInductorCompanion( self.chord_list[client_idx], client_idx, agent_start_idx, yrow, ycol, yval, idx_y)

            i+=1
        Gmat = csc_matrix((yval, (yrow,ycol)),shape=((1+n_active_clients), (1+n_active_clients)))

        return Gmat


    def __get_learning_rate(self):
        for param_group in self.optimizer.param_groups:
            return param_group["lr"]


    def __init__(
        self, algo_params, model, data_distributed, optimizer, scheduler, **kwargs
    ):
        super(Server, self).__init__(
            algo_params, model, data_distributed, optimizer, scheduler, **kwargs
        )
        """
        Server class controls the overall experiment.
        """
        self.client = ClientTrainer(
            algo_params=self.algo_params,
            model=copy.deepcopy(model),
            local_epochs=self.local_epochs,
            device=self.device,
            num_classes=self.num_classes,
            eta = optimizer.eta
        )



        self.total_datasize = data_distributed['total_datasize'] 
        self.len_weights = len(flatten_weights(self.model))
        self.xvec = torch.zeros( self.n_clients+1, self.len_weights)
        self.xvec[0,:] = torch.from_numpy(flatten_weights(self.model))

        self.delta_t = 0.1#self.__get_learning_rate() 
        self.Cglobal = self.algo_params.Cglobal


        self.LTE_tol = optimizer.eta
        self.chord_r_val = 0.5
        self.base_chord_r = self.chord_r_val 

        self.chord_list = np.ones(self.n_clients)*self.base_chord_r
        self.L = self.algo_params.L*np.ones(self.n_clients)#self.algo_params.L

        self.Ivec = torch.zeros(self.n_clients+1, self.len_weights)

        for i in range(self.n_clients):
            self.Ivec[i+1,:] = -(self.delta_t/self.L[i])*self.xvec[0,:]#(self.delta_t/self.L)*-self.xvec[0,:]



        #self.VL_t = torch.zeros(self.n_clients, self.len_weights).detach().numpy()
        self.VL_t = torch.zeros(self.n_clients, self.len_weights).double()#.detach().numpy()

        self.alpha = 0.8


        print("\n>>> FedEcado Server initialized...\n")





    def run(self):
        """Run the FL experiment"""
        self._print_start()

        for round_idx in range(self.n_rounds):

            print("ROUND ",round_idx)

            # Initial Model Statistics
            if round_idx == 0 and False:
                test_acc, test_loss = evaluate_model(
                    self.model, self.testloader, device=self.device
                )
                self.server_results["test_accuracy"].append(test_acc)
                self.server_results["test_loss"].append(test_loss)


            # Make local sets to distributed to clients
            sampled_clients = self._client_sampling(round_idx)
            self.server_results["client_history"].append(sampled_clients)

            # (Distributed) global weights
            dg_weights = copy.deepcopy(self.model.state_dict())

            start_time = time.time()

            # Client training stage to upload weights & stats
            updated_local_weights, client_sizes, round_results,  updated_xth, active_clients_delta_t, active_clients_nepochs, active_clients_sim_time = self._clients_training(
                sampled_clients
            )

            # Get aggregated weights & update global
            ag_weights = self._ecado_aggregation(
                dg_weights, updated_local_weights, client_sizes, updated_xth,active_clients_delta_t, active_clients_nepochs, sampled_clients, active_clients_sim_time 
            )
  
            # Update global weights and evaluate statistics
            self._update_and_evaluate(ag_weights, round_results, round_idx, start_time)

    def _clients_training(self, sampled_clients):
        """Conduct local training and get trained local models' weights"""

        updated_local_weights, client_sizes = {}, {}
        updated_xth = {}
        active_client_delta_t = {}
        active_client_nepochs = {}        
        active_client_sim_time = {}

        updated_xth_list = []
        round_results = {}

        active_client_delta_t_list = []
        active_client_nepochs_list = []

        server_weights = self.model.state_dict()
        server_optimizer = self.optimizer.state_dict()

        # Client training stage
        for client_idx in sampled_clients:

            # Fetch client datasets
            self._set_client_data(client_idx)

            #IL = torch.from_numpy(self.xvec[(client_idx+1),:])
            IL = 0.0
            IL = torch.tensor(IL)
            # Download global
            self.client.download_global(
                server_weights,
                server_optimizer,
                IL,
                self.L[client_idx],
                self.chord_r_val
            )

            # Local training
            local_results, local_size, Ivec_client, xth_t1_client, client_delta_t, client_local_epochs, client_sim_time = self.client.train()

            updated_xth[client_idx] = xth_t1_client
            updated_xth_list.append(xth_t1_client)
  
            active_client_delta_t[client_idx]  = client_delta_t
            active_client_nepochs[client_idx] = client_local_epochs
            active_client_sim_time[client_idx] = client_sim_time
            active_client_delta_t_list.append(client_delta_t)
            active_client_nepochs_list.append(client_local_epochs)
            # Upload locals
            local_w = self.client.upload_local()
            updated_local_weights[client_idx] =local_w# self.client.upload_local()
            # Update results
            round_results = self._results_updater(round_results, local_results)
            client_sizes[client_idx] = local_size
            # Reset local model
            self.client.reset()

        return updated_local_weights, client_sizes, round_results,  updated_xth, active_client_delta_t, active_client_nepochs, active_client_sim_time

    @torch.no_grad()
    def calcLTE(self, Ic_t1, Ic_t, VL_t1, VL_t,sampled_clients):
        eta_C = -(self.delta_t/self.Cglobal)*torch.max(Ic_t1- Ic_t)
        eta_L = -self.delta_t/(2) *torch.max((VL_t1- VL_t)*torch.Tensor(self.L[sampled_clients]).pow_(-1)[:,None])

        max_LTE = max(eta_C, eta_L)

        return max_LTE


    @torch.no_grad()
    def update_delta_t(self, Ic_t1, Ic_t, VL_t1, VL_t, sampled_clients):

        max_LTE = self.calcLTE(Ic_t1, Ic_t, VL_t1, VL_t, sampled_clients)/torch.max(torch.abs(Ic_t1))

        if max_LTE > self.LTE_tol:
            self.delta_t *= self.alpha 
            self.createGmatrix()
            print("Updated delta t due to max LTE to : ",self.delta_t)

        '''if np.linalg.norm(IL_t1_sum-IL_t_sum)-self.abs_diff_IL > 0:
            self.delta_t *= self.alpha
            self.createGmatrix()
            print("Updated delta t due to diff_x to : ",self.delta_t)'''

        '''self.diff_x_sum = diff_x_sum_t1

        self.abs_diff_IL = np.linalg.norm(IL_t1_sum-IL_t_sum)
        self.IL_t_sum = IL_t1_sum '''




    @torch.no_grad()
    def update_chord(self, client_idx, local_size):
        self.chord_list[client_idx] = 2*self.base_chord_r*(local_size/self.total_datasize) #+ 1/self.delta_t 

        self.L[client_idx] = min(0.5,((1/self.chord_list[client_idx])**2)/4)


    @torch.no_grad()
    def estimate_xth(self, xth_t, xth_t1, t1, t0, t):
        #if xth_t.get_device() !=-1 or xth_t1.get_device() !=-1:
        #    ipdb.set_trace()
        xth_estimate = xth_t + (xth_t1 - xth_t)*(t-t0)/(t1-t0)

        return xth_estimate

    @torch.no_grad()
    def _ecado_aggregation(self, dg_weights, updated_local_weights, client_sizes,  updated_xth, active_client_delta_t, active_client_nepoch, sampled_clients, active_client_total_time):


        n_active_clients = len(sampled_clients)
        '''active_client_total_time = {}
        for client_idx in sampled_clients:
            active_client_total_time[client_idx] = active_client_delta_t[client_idx]*active_client_nepoch[client_idx]
        '''


        t = 0
        t_idx = 0
        sorted_times = sorted(active_client_total_time.values()) 

        xvec = torch.zeros(n_active_clients+1, self.len_weights)

        xth_t = torch.from_numpy(flatten_weights(self.model)).cpu()
        xvec[0,:] = xth_t

        #Ic_t = self.xvec[1:,:].detach().numpy().sum(axis=0)
        Ic_t = torch.sum(self.xvec[1:,:],0)
        
        VL_t1 = torch.zeros(n_active_clients, self.len_weights)

        while t < max(active_client_total_time.values()):
      
            
            Ivec = torch.zeros(n_active_clients+1, self.len_weights) 
            self.delta_t = sorted_times[t_idx] - t


            t  += self.delta_t #min(t+self.delta_t,max(active_client_total_time.values())) 
            #t  = min(t+self.delta_t,max(active_client_total_time.values())) 
  
            sampled_client_idx = -1
            for client_idx in sampled_clients: 
                sampled_client_idx+=1
                t1 = float(active_client_total_time[client_idx])
                t0 =0 
                xth_t1 = updated_xth[client_idx].cpu()

                xth = self.estimate_xth( xth_t.cpu(), xth_t1.cpu(), t1, t0, float(t)) 
                #Ivec[sampled_client_idx+1,:] = xvec[sampled_client_idx+1,:].cpu() + (self.delta_t/self.L)*(-xth)
                Ivec[sampled_client_idx+1,:] = xvec[sampled_client_idx+1,:].cpu() + float(self.delta_t/self.L[sampled_client_idx+1])*(-xth.cpu())

                self.update_chord( client_idx, client_sizes[client_idx]) 
                #if xth.get_device() != -1 or Ivec.get_device()!=-1 or xvec.get_device()!=-1: #or VL_t1.get_device()!=-1:
                #    ipdb.set_trace()                

        
                # ipdb.set_trace()
                #VL_t1[sampled_client_idx,:] = -xth.detach().numpy()
                VL_t1[sampled_client_idx,:] = -xth.detach().clone()#.numpy()


            Ivec[0,:] = float(self.Cglobal/self.delta_t)*xvec[0,:].cpu()

            activeGmat = self.createActiveClientGmatrix(n_active_clients, sampled_clients)

            self.xvec = torch.from_numpy(np.linalg.solve(activeGmat.todense(), Ivec))
            t_idx+=1


            #VL_t1 = (VL_t1 + self.xvec[0,:].cpu().detach().numpy())
            VL_t1 = (VL_t1 + self.xvec[0,:])

            #Ic_t1 = self.xvec[1:,:].detach().numpy().sum(axis=0)
            Ic_t1 = torch.sum(self.xvec[1:,:].detach(),0)


            self.update_delta_t(Ic_t1, Ic_t, VL_t1, self.VL_t[sampled_clients,:], sampled_clients)

            self.VL_t[sampled_clients,:]= VL_t1

        self.model = assign_weights(self.model, self.xvec[0,:].numpy())
        self.server_weights = self.model.state_dict()



        return self.server_weights


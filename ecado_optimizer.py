#!/usr/bin/env python
# coding=utf-8
import numpy as np

from ..utils import NAG, GD, GD2
from .centralized_optimizer import CentralizedOptimizer
import scipy as sp
from scipy.sparse import csc_matrix,csr_matrix, linalg as sla
import ipdb

class ecado_optimizer(CentralizedOptimizer):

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

        for i in range(self.len_x):
            (yrow, ycol, yval, idx_y) = self.stampG(i, i, self.Cglobal/self.delta_t, yrow, ycol, yval, idx_y)

        return (yrow, ycol, yval, idx_y)


    def stampSeriesInductorCompanion(self, chord_val, agent_start_idx, yrow, ycol, yval, idx_y):

        for i in range(self.len_x):

            #stamp in central agent row
            (yrow, ycol, yval, idx_y) = self.stampG(i, agent_start_idx+i, -1, yrow, ycol, yval, idx_y)

            #stamp in agent row
            (yrow, ycol, yval, idx_y) = self.stampG(agent_start_idx+i, agent_start_idx+i, 1+chord_val*self.delta_t/self.L, yrow, ycol, yval, idx_y)

            (yrow, ycol, yval, idx_y) = self.stampG(agent_start_idx+i, i, -self.delta_t/self.L, yrow, ycol, yval, idx_y)

        return (yrow, ycol, yval, idx_y)

    def createGmatrix(self):

        yrow = np.zeros(self.p.n_agent*self.len_x*10)
        ycol = np.zeros(self.p.n_agent*self.len_x*10)
        yval = np.zeros(self.p.n_agent*self.len_x*10)
        idx_y = 0

        (yrow, ycol, yval, idx_y) = self.stampCapacitorCompanion(yrow, ycol, yval, idx_y)

        for i in range(self.p.n_agent):
            agent_start_idx = (i+1)*self.len_x
            (yrow, ycol, yval, idx_y) = self.stampSeriesInductorCompanion( self.chord_r_val, agent_start_idx, yrow, ycol, yval, idx_y)


        Gmat = csc_matrix((yval, (yrow,ycol)),shape=((1+self.p.n_agent)*self.len_x, (1+self.p.n_agent)*self.len_x))

        self.G_lu = sla.splu(Gmat)


    def calcLTE(self, IL_t_sum, IL_t1_sum, diff_x_sum_t1):
        eta_C = -(self.delta_t/self.Cglobal)*np.max((IL_t1_sum-IL_t_sum))
        eta_L = -self.delta_t/(2*self.L) *np.max(diff_x_sum_t1-self.diff_x_sum)

        max_LTE = max(eta_C, eta_L)

        return max_LTE

    def update_delta_t(self, IL_t_sum, IL_t1_sum, diff_x_sum_t1):

        max_LTE = self.calcLTE(IL_t_sum, IL_t1_sum, diff_x_sum_t1)/np.max(np.abs(IL_t1_sum))

        if max_LTE > self.LTE_tol:
            self.delta_t *= self.alpha 
            self.createGmatrix()
            print("Updated delta t due to max LTE to : ",self.delta_t)

        if np.linalg.norm(IL_t1_sum-IL_t_sum)-self.abs_diff_IL > 0:
            self.delta_t *= self.alpha
            self.createGmatrix()
            print("Updated delta t due to diff_x to : ",self.delta_t)

        self.diff_x_sum = diff_x_sum_t1

        self.abs_diff_IL = np.linalg.norm(IL_t1_sum-IL_t_sum)
        self.IL_t_sum = IL_t1_sum 





    def __init__(self, p,  local_n_iters=1, alpha=0.95, delta_t_init=1, delta=None,Cglobal=0.001, L = 1*0.5/1000,LTE_tol = 1000, W=None, local_optimizer='NAG', **kwargs):
        super().__init__(p, **kwargs) 
        self.local_optimizer = local_optimizer
        self.local_n_iters = local_n_iters

        self.delta_t =  delta_t_init 
        self.Cglobal = Cglobal
        self.W = W
        self.prev_global_x = 0
        self.alpha = alpha

        self.delta = self.delta_t 
        self.LTE_tol = LTE_tol

        self.L = L

        self.x_hist = np.copy(self.x_vec)
        self.diff_x_sum = np.zeros(self.len_x)
        self.x_vec[self.len_x:-1] = 0
        #self.chord_r_val =1/p.chord_val
        self.chord_r_val = p.calc_Rchord(self.delta_t)#  1/p.chord_val

        self.createGmatrix()

        self.I_vec = np.zeros((self.p.n_agent+1)*self.len_x)
        self.IL_sum = 0
        self.IL_t_sum = np.zeros(self.len_x)
        self.abs_diff_IL = 1e10

    def update(self):
        self.n_comm[self.t] += 1

        self.I_vec = np.zeros((self.p.n_agent+1)*self.len_x)

        diff_x_sum_t1 = np.zeros(self.len_x)

        IL_t1_sum = np.zeros(self.len_x)


        for i in range(self.p.n_agent):
    
            IL_t = self.x_vec[(i+1)*self.len_x:(i+2)*self.len_x]

            def _grad(tmp):
                return self.grad(tmp, i) - IL_t 
            if self.delta is not None:
                x_i_tmp, t_i,grad_x_i = GD2(_grad, self.x_hist[(i+1)*self.len_x:(i+2)*self.len_x].copy(), self.delta, self.local_n_iters)
            else:
                x_i_tmp, t_i,grad_x_i = GD2(_grad, self.x_hist[(i+1)*self.len_x:(i+2)*self.len_x].copy(), self.delta, self.local_n_iters)


            self.x_hist[(i+1)*self.len_x:(i+2)*self.len_x] = x_i_tmp 
            x_i_th = x_i_tmp -self.chord_r_val*IL_t


            self.I_vec[(i+1)*self.len_x:(i+2)*self.len_x] = self.x_vec[(i+1)*self.len_x:(i+2)*self.len_x] + (self.delta_t/self.L) * (-x_i_th)

            diff_x_sum_t1 += (self.x_vec[0:self.len_x] - x_i_tmp)

            IL_t1_sum += self.x_vec[(i+1)*self.len_x:(i+2)*self.len_x] + (self.delta_t/self.L) * (-x_i_th)


        self.I_vec[0:self.len_x] = (self.Cglobal/self.delta_t)*self.x_vec[0:self.len_x]

        self.x_vec = self.G_lu.solve(self.I_vec)

        self.x = self.x_vec[0:self.len_x]
        
        self.update_delta_t(self.IL_t_sum, IL_t1_sum, diff_x_sum_t1)
         


import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

import algorithms
from train_tools import *
from utils import *

import numpy as np
import argparse
import warnings
import wandb
import random
import pprint
import os
import ipdb
import global_vars as global_vars

from algorithms.adaptive_fedecado.ecco_dnn import ECCO_DNN

warnings.filterwarnings("ignore")

# Set torch base print precision
torch.set_printoptions(10)

ALGO = {
    "adaptive_fedecado": algorithms.adaptive_fedecado.Server,
}

SCHEDULER = {
    "step": lr_scheduler.StepLR,
    "multistep": lr_scheduler.MultiStepLR,
    "cosine": lr_scheduler.CosineAnnealingLR,
    "exponential": lr_scheduler.ExponentialLR
}


def _get_setups(args):
    """Get train configuration"""

    # Fix randomness for data distribution
    np.random.seed(19940817)
    random.seed(19940817)

    # Distribute the data to clients
    client_optimizer = args.train_setups.algo.client_optimizer if 'client_optimizer' in args.train_setups.algo else 'sgd'
    client_scheduler = args.train_setups.algo.client_scheduler if 'client_scheduler' in args.train_setups.algo else None
    use_random_client_optimizer_params = args.train_setups.algo.random_opt_params if 'random_opt_params' in args.train_setups.algo else False

    data_distributed = data_distributer(**args.data_setups, client_optimizer =client_optimizer, client_scheduler = client_scheduler, use_random_optim_params = use_random_client_optimizer_params)

    # Fix randomness for experiment
    _random_seeder(args.train_setups.seed)
    model = create_models(
        args.train_setups.model.name,
        args.data_setups.dataset_name,
        **args.train_setups.model.params,
    )

    # Optimization setups
    if args.train_setups.algo.name == "adaptive_fedecado":
        ipdb.set_trace()
        optimizer = ECCO_DNN(model.parameters(), **args.train_setups.optimizer.params)
        if use_random_client_optimizer_params:
            min_eta = 1e-3
            max_eta = 100
            eta = random.uniform(min_eta, max_eta)
            optimizer.eta = eta
    else:
        if client_optimizer == 'sgd':
            optimizer = optim.SGD(model.parameters(), **args.train_setups.optimizer.params)
        elif client_optimizer == 'adam':
            optimizer = optim.Adam(model.parameters(), **args.train_setups.optimizer.params)
        elif client_optimizer == 'adagrad':
            optimizer = optim.Adagrad(model.parameters(), **args.train_setups.optimizer.params)
        elif client_optimizer == 'rmsprop':
            optimizer = optim.RMSprop(model.parameters(), **args.train_setups.optimizer.params)


    scheduler = None

    if client_scheduler ==None:
        scheduler_enabled = False
    else:
        scheduler_enabled =args.train_setups.scheduler.enabled 
    if 'perturb_hyperparameters' in args.train_setups.algo:

        if args.train_setups.algo.perturb_hyperparameters:
            global_vars.perturb_hyperparameters = True
        else:
            global_vars.perturb_hyperparameters = False

    else:
        global_vars.perturb_hyperparameters = False

    if scheduler_enabled:
        scheduler = SCHEDULER[args.train_setups.scheduler.name](
            optimizer, **args.train_setups.scheduler.params
        )

    # Algorith-specific global server container
    algo_params = args.train_setups.algo.params
    server = ALGO[args.train_setups.algo.name](
        algo_params,
        model,
        data_distributed,
        optimizer,
        scheduler,
        **args.train_setups.scenario,
        client_optimizer = client_optimizer,
        client_scheduler = client_scheduler
    )

    return server


def _random_seeder(seed):
    """Fix randomness"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(args):
    """Execute experiment"""

    # Load the configuration
    server = _get_setups(args)

    # Conduct FL
    server.run()

    # Save the final global model
    model_path = os.path.join(wandb.run.dir, "model.pth")
    torch.save(server.model.state_dict(), model_path)

    # Upload model to wandb
    wandb.save(model_path)


# Parser arguments for terminal execution
parser = argparse.ArgumentParser(description="Process Configs")
parser.add_argument("--config_path", default="./config/fedavg.json", type=str)
parser.add_argument("--dataset_name", type=str)
parser.add_argument("--n_clients", type=int)
parser.add_argument("--batch_size", type=int)
parser.add_argument("--partition_method", type=str)
parser.add_argument("--partition_s", type=int)
parser.add_argument("--partition_alpha", type=float)
parser.add_argument("--model_name", type=str)
parser.add_argument("--n_rounds", type=int)
parser.add_argument("--sample_ratio", type=float)
parser.add_argument("--local_epochs", type=int)
parser.add_argument("--lr", type=float)
parser.add_argument("--momentum", type=float)
parser.add_argument("--wd", type=float)
parser.add_argument("--algo_name", type=str)
parser.add_argument("--device", type=str)
parser.add_argument("--seed", type=int)
parser.add_argument("--group", type=str)
parser.add_argument("--exp_name", type=str)
parser.add_argument("--eta", type=float)
parser.add_argument("--perturb_hyperparameters", type=str, default=0)
args = parser.parse_args()

#######################################################################################

if __name__ == "__main__":
    # Load configuration from .json file
    opt = ConfLoader(args.config_path).opt

    # Overwrite config by parsed arguments
    opt = config_overwriter(opt, args)

    # Print configuration dictionary pretty
    print("")
    print("=" * 50 + " Configuration " + "=" * 50)
    pp = pprint.PrettyPrinter(compact=True)
    pp.pprint(opt)
    print("=" * 120)

    # Initialize W&B
    wandb.init(config=opt, **opt.wandb_setups)

    # How many batches to wait before logging training status
    wandb.config.log_interval = 10

    # Execute expreiment
    main(opt)

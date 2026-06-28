# Adaptive FedECADO 

This code implements Adaptive FedECADO, an adaptive federated learning method for heterogeneous settings. Our code structure is based on [FedML](https://doc.fedml.ai/) .


## Requirements

- This codebase is written for `python3` (used `python 3.8.8` while implementing).




## Running the code

The configuration skeleton for each algorithm is in `./config/*.json`. 

The following settings can be used:

- `--n_clients`: the number of total clients (default: 100).
- `--batch_size`: the size of batch to be used for local training. (default: 50)
- `--partition_method`: non-IID partition strategy (e.g. `sharding`, `lda`).
- `--partition_s`: shard per user (only for `sharding`).
- `--partition_alpha`: concentration parameter alpha for latent Dirichlet Allocation (only for `lda`).
- `--model_name`: model architecture to be used (e.g., `fedavg_mnist`, `fedavg_cifar`, or `mobile`).
- `--n_rounds`: the number of total communication rounds. (default: `200`)
- `--sample_ratio`: fraction of clients to be ramdonly sampled at each round (default: `0.1`)
- `--local_epochs`: the number of local epochs (default: `5`).
- `--lr`: the initial learning rate for local training (default: `0.01`)
- `--momentum`: the momentum for SGD (default: `0.9`).
- `--algo_name`: algorithm name of the experiment (e.g., `fedavg`, `fedntd`)




# AdaptiveFedecado
# Adaptive FedECADO

**Adaptive Federated Learning via Electrical Circuit Analogy with Dynamic Optimization**

Adaptive FedECADO is a federated learning algorithm designed for heterogeneous client settings. It models the federated aggregation process as an electrical circuit — treating the global model as a capacitor and each client's update trajectory as an inductor in series — and uses circuit simulation techniques (Modified Nodal Analysis) to perform principled, adaptive aggregation across clients with varying data distributions, local compute, and optimizer configurations.

This codebase is based on the [FedML](https://doc.fedml.ai/) framework.

---

## Key Ideas

**Circuit-Inspired Aggregation.** Rather than a simple weighted average of client weights, the server solves a sparse linear system derived from companion models for capacitor and inductor circuit elements. The global model state (analogous to capacitor voltage) evolves by balancing contributions from all active clients (inductors) at each communication round.

**Adaptive Time-Stepping.** The server monitors a Local Truncation Error (LTE) estimate across rounds. When the LTE exceeds a tolerance threshold `eta`, the integration step size `delta_t` is reduced to improve stability, mimicking adaptive step-size control in ODE solvers.

**Client Heterogeneity via Per-Client Inductance.** Each client is assigned an inductance value `L` that is updated based on its local dataset size relative to the total. Clients with more data exert stronger influence on the global update trajectory. A chord resistance value further modulates the coupling between local and global models.

**ECCO-DNN Local Optimizer.** Clients use a custom optimizer (`ECCO_DNN`) that implements an adaptive learning rate schedule. The optimizer tracks a per-step `alpha` (learning rate) and provides the server with timing information used to synchronize client trajectories during aggregation.

**Asynchronous-Aware Aggregation.** The server interpolates each client's weight trajectory between the initial global model and the final local model, evaluated at a common simulation time. This allows the aggregation to account for clients that complete different amounts of local work.

---

## Project Structure

```
Adaptive_FedECADO_code/
├── main.py                              # Entry point: parses config, initializes server, runs FL
├── utils.py                             # Config loading, data distribution, model creation utilities
├── requirements.txt
│
├── algorithms/
│   ├── BaseServer.py                    # Base FL server (client sampling, evaluation, logging)
│   ├── BaseClientTrainer.py             # Base client trainer (local SGD/Adam/etc., upload/download)
│   ├── AdaptiveBaseClientTrainer.py     # Extended base trainer for adaptive optimizer clients
│   ├── measures.py                      # Accuracy evaluation (global, classwise, personalized)
│   ├── utils.py                         # Gradient descent helpers (NAG, GD, GD2)
│   │
│   └── adaptive_fedecado/
│       ├── Server.py                    # FedECADO server: circuit matrix construction & aggregation
│       ├── ClientTrainer.py             # FedECADO client: ECCO-DNN local training loop
│       ├── ecco_dnn2.py                 # ECCO-DNN optimizer (adaptive alpha, step tracking)
│       ├── ecado_optimizer.py           # Centralized ECADO optimizer (for reference/ablation)
│       └── utils.py                     # Weight flattening, assignment, gradient utilities
│
├── train_tools/
│   ├── models/
│   │   ├── resnet.py                    # ResNet-18 / ResNet-34
│   │   ├── vgg.py                       # VGG variants
│   │   ├── fedavgnet.py                 # FedAvg CNN for MNIST/CIFAR
│   │   ├── simple_dnn.py                # Lightweight MLP
│   │   ├── char_lstm.py                 # Character-level LSTM
│   │   └── char_lstm_shakespeare.py     # LSTM variant for Shakespeare dataset
│   └── preprocessing/
│       └── datasetter.py                # Dataset loading & non-IID partitioning (sharding, LDA)
│
└── config/
    └── adaptive/
        └── adaptive_fedecado_cifar100/
            └── adaptive_fedecado_cifar100.json   # Example config for CIFAR-100
```

---

## Requirements

Python 3.8+ is recommended (developed on Python 3.8.8).

```
numpy==1.21.2
torch==1.9.0
torchvision==0.10.0
scipy
wandb
```

Install dependencies:

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended. The default config targets `cuda:0`.

---

## Running an Experiment

Experiments are configured via JSON files. A reference config for CIFAR-100 is provided at `config/adaptive/adaptive_fedecado_cifar100/adaptive_fedecado_cifar100.json`.

```bash
python main.py --config_path config/adaptive/adaptive_fedecado_cifar100/adaptive_fedecado_cifar100.json
```

Any config value can be overridden from the command line:

```bash
python main.py \
  --config_path config/adaptive/adaptive_fedecado_cifar100/adaptive_fedecado_cifar100.json \
  --n_clients 50 \
  --n_rounds 100 \
  --sample_ratio 0.1 \
  --local_epochs 5 \
  --device cuda:0 \
  --seed 42
```

Experiment results are logged to [Weights & Biases](https://wandb.ai). Set your W&B project and group in the `wandb_setups` block of the config file, and ensure you are logged in (`wandb login`) before running.

---

## Configuration Reference

### `data_setups`

| Key | Description | Default |
|-----|-------------|---------|
| `dataset_name` | Dataset to use (`cifar10`, `cifar100`, etc.) | `cifar100` |
| `n_clients` | Total number of clients | `100` |
| `batch_size` | Local mini-batch size | `50` |
| `partition.method` | Data heterogeneity strategy (`sharding`, `lda`, `non_iid`) | `non_iid` |
| `partition.shard_per_user` | Shards per client (for `sharding`) | `2` |
| `partition.alpha` | Dirichlet concentration parameter (for `lda`; lower = more heterogeneous) | — |

### `train_setups`

| Key | Description | Default |
|-----|-------------|---------|
| `algo.name` | Algorithm (`adaptive_fedecado`) | — |
| `algo.params.Cglobal` | Global capacitance — controls inertia of the global model | `5e-3` |
| `algo.params.L` | Base inductance per client — controls how strongly clients pull the global model | `0.5` |
| `algo.random_opt_params` | If `true`, randomize per-client `eta` at initialization | `true` |
| `scenario.n_rounds` | Total communication rounds | `200` |
| `scenario.sample_ratio` | Fraction of clients sampled per round | `0.1` |
| `scenario.local_epochs` | Local training epochs per round | `5` |
| `scenario.device` | Compute device | `cuda:0` |
| `optimizer.params.alpha_0` | Initial learning rate for ECCO-DNN | `0.01` |
| `optimizer.params.eta` | LTE tolerance — controls adaptive step-size sensitivity | `0.1` |
| `model.name` | Model architecture (`res18`, `res34`, `vgg`, `fedavg_mnist`, `fedavg_cifar`, `simple_dnn`) | `res34` |
| `seed` | Random seed for reproducibility | `2022` |

---

## Supported Datasets & Models

**Datasets** (placed in `./data/`, downloaded automatically via torchvision where supported):
- CIFAR-10, CIFAR-100
- MNIST
- Shakespeare (character-level text)

**Models:**
- ResNet-18, ResNet-34 (`res18`, `res34`)
- VGG variants
- FedAvg CNN for MNIST / CIFAR (`fedavg_mnist`, `fedavg_cifar`)
- Simple MLP (`simple_dnn`)
- Character LSTM (`char_lstm`, `char_lstm_shakespeare`)

---

## How the Algorithm Works

At each communication round:

1. **Client Sampling.** The server randomly samples a fraction of clients.
2. **Global Broadcast.** Each sampled client downloads the current global model weights and optimizer state.
3. **Local Training.** Each client runs several epochs using the ECCO-DNN optimizer, which adapts its step size `alpha` during training and records the total simulation time elapsed.
4. **Weight Upload.** Clients return their final weights (`xth_t1`) along with timing metadata.
5. **Circuit Aggregation.** The server interpolates each client's weight trajectory to a common time grid, constructs a sparse conductance matrix (capacitor + inductors via Modified Nodal Analysis), solves the resulting linear system, and extracts the new global model from the solution.
6. **Adaptive Step Control.** The server estimates the LTE from changes in inductor currents and capacitor voltage. If LTE exceeds `eta`, `delta_t` is shrunk by factor `alpha` (default 0.8).
7. **Evaluation.** The updated global model is evaluated on the test set and metrics are logged to W&B.

---

## Citation

If you use this code in your research, please cite the associated paper (update with the appropriate reference):

```bibtex
@inproceedings{adaptive_fedecado,
  title     = {Adaptive FedECADO: Adaptive Federated Learning via Electrical Circuit Analogy},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}
```

---

## License

This project is released for research use. Please refer to the repository for license details.

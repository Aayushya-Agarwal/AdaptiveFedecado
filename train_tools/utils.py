from .models import *

__all__ = ["create_models"]

MODELS = {
    "fedavg_mnist": fedavgnet.FedAvgNetMNIST,
    "fedavg_cifar": fedavgnet.FedAvgNetCIFAR,
    "fedavg_tiny": fedavgnet.FedAvgNetTiny,
    "vgg11": vgg.vgg11,
    "res10": resnet.resnet10,
    "res18": resnet.resnet18,
    "res18_tiny": resnet.resnet18_tiny,
    "res34": resnet.resnet34,
    "res51": resnet.resnet51,
    "simple_dnn": SimpleDNN,
    "char_lstm": CharLSTM,
    "char_lstm_shakespeare": CharLSTMShakespeare,
}

NUM_CLASSES = {
    "mnist": 10,
    "cifar10": 10,
    "cifar100": 100,
    "cinic10": 10,
    "tinyimagenet": 200,
}



def create_models(model_name, dataset_name):
    """Create a network model"""

    if dataset_name == "shakespeare" or dataset_name =="sentiment140":
        model = MODELS[model_name]()
    else:
        num_classes = NUM_CLASSES[dataset_name]
        model = MODELS[model_name](num_classes=num_classes)

    return model

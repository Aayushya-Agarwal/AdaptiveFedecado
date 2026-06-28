import torch.nn as nn
import torch.nn.functional as F
import ipdb

class SimpleDNN(nn.Module):

    def __init__(self,num_classes=10):
        super(SimpleDNN, self).__init__()
        input_size=784   #28X28 pixel of image
        hidden_size1=200 #size of 1st hidden layer(number of perceptron)
        hidden_size2=150 #size of second hidden layer
        hidden_size3=100 #size of third hidden layer
        hidden_size=80   #size of fourth hidden layer
        self.f_connected1=nn.Linear(input_size,hidden_size1)
        self.f_connected2=nn.Linear(hidden_size1,hidden_size2)
        self.f_connected3=nn.Linear(hidden_size2,hidden_size3)
        self.f_connected4=nn.Linear(hidden_size3,hidden_size)
        self.out_connected=nn.Linear(hidden_size,num_classes)
    def forward(self,x):
        x = x.reshape((-1, 28*28))
        out=F.relu(self.f_connected1(x)) 
        out=F.relu(self.f_connected2(out))
        out=F.relu(self.f_connected3(out))
        out=F.relu(self.f_connected4(out))
        out=self.out_connected(out)
        return out

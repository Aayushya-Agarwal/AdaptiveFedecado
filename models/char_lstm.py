import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import ipdb
import json
import torch
from gensim.models import KeyedVectors
GOOGLE_W2V = "../Federated-Learning-for-NLP-Tasks/data/GoogleNews-vectors-negative300.bin"

class CharLSTM(nn.Module):
    def __init__(self):
        super(CharLSTM, self).__init__()
        '''self.embed = nn.Embedding(80, 8)
        self.lstm = nn.LSTM(8, 256, 2, batch_first=True)
        # self.h0 = torch.zeros(2, batch_size, 256).requires_grad_()
        self.drop = nn.Dropout()
        self.out = nn.Linear(256, 80)'''

        vocab_size = 13393 #13354
        hidden_dim = 128
        #hidden_dim = 32
        num_layers = 1
        output_size = 2
        vocab_file = "vocab.json"

        self.embed = nn.Embedding.from_pretrained(embed_vocab(vocab_file, vocab_size, 300)).requires_grad_()
        #@self.embed = nn.Embedding(vocab_size+1, 300)
        self.lstm = nn.LSTM(input_size=300,
                            hidden_size=hidden_dim,
                            num_layers=num_layers,
                            bidirectional=True,
                            batch_first=True)
        
        self.fc = nn.Sequential(nn.Linear(hidden_dim,32),
                                nn.ReLU(),
                                nn.Linear(32,4),
                                nn.Dropout(0.6),
                                nn.ReLU(),
                                nn.Linear(4,output_size))

    def forward(self, x):
        #ipdb.set_trace()
        '''x = self.embed(x)
        # if self.h0.size(1) == x.size(0):
        #     self.h0.data.zero_()
        #     # self.c0.data.zero_()
        # else:
        #     # resize hidden vars
        #     device = next(self.parameters()).device
        #     self.h0 = torch.zeros(2, x.size(0), 256).to(device).requires_grad_()
        x, hidden = self.lstm(x)
        x = self.drop(x)
        # x = x.contiguous().view(-1, 256)
        # x = x.contiguous().view(-1, 256)
        return self.out(x[:, -1, :])'''

        embeds = self.embed(x)
        _,(hn,_) = self.lstm(embeds)
        return self.fc(hn[-1])
    

    # def init_hidden(self, batch_size):
    #     weight = next(self.parameters()).data
    #
    #     initial_hidden = (weight.new(2, batch_size, 256).zero_(),
    #                       weight.new(2, batch_size, 256).zero_())
    #
    #     return initial_hidden


# Function to embed the vocabulary
def embed_vocab(vocab_file, vocab_size, embedding_dim):
    with open(vocab_file,'r') as f:
        word2idx = json.load(f)

    word2vec = KeyedVectors.load_word2vec_format(GOOGLE_W2V, binary = True)
    embedding_matrix = np.zeros((vocab_size + 1, embedding_dim))
    for word, i in word2idx.items():
        if word in word2vec:
            embedding_matrix[i] = word2vec[word]
    return torch.tensor(embedding_matrix, dtype = torch.float)



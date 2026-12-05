"""Packed bidirectional LSTM with masked mean/max pooling."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, hidden_dim=128, dropout=.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 4, num_classes))

    def forward(self, input_ids, attention_mask):
        lengths = attention_mask.sum(1)
        if (lengths == 0).any():
            raise ValueError('Empty sequences cannot be packed')
        packed = pack_padded_sequence(self.embedding(input_ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=input_ids.shape[1])
        mask = attention_mask.unsqueeze(-1).bool()
        mean = (encoded * mask).sum(1) / lengths.unsqueeze(1)
        maximum = encoded.masked_fill(~mask, float('-inf')).amax(1)
        return self.head(torch.cat([mean, maximum], dim=1))

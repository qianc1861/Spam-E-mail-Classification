"""
LSTM classifier for spam: embedding -> LSTM -> fc -> binary.
"""
import torch
import torch.nn as nn


class SpamLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
        embedding_weights=None,
    ):
        super().__init__()
        self.embed = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=padding_idx,
        )
        if embedding_weights is not None:
            self.embed.weight.data.copy_(torch.tensor(embedding_weights, dtype=torch.float32))
            self.embed.weight.requires_grad = True  # fine-tune
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embed(x)  # (batch, seq_len, emb_dim)
        out, (h_n, _) = self.lstm(emb)  # h_n: (1, batch, hidden_dim)
        h = h_n.squeeze(0)  # (batch, hidden_dim)
        h = self.drop(h)
        logits = self.fc(h).squeeze(-1)  # (batch,)
        return logits

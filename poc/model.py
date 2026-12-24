import torch
import torch.nn as nn
import torch.nn.functional as F

class AGLSModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_features: int = 128, top_k: int = 6):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_features = n_features
        self.top_k = top_k

        self.embed = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)

        self.w_enc = nn.Linear(d_model, n_features)
        self.w_dec = nn.Linear(n_features, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        self.ablated_features = set()

    def forward(self, x):
        h, _ = self.gru(self.embed(x))
        raw_z = F.relu(self.w_enc(h))

        vals, idx = torch.topk(raw_z, self.top_k, dim=-1)
        z = torch.zeros_like(raw_z).scatter_(-1, idx, vals)

        if self.ablated_features:
            mask = torch.ones_like(z)
            for f_id in self.ablated_features:
                mask[..., f_id] = 0.0
            z = z * mask

        # Causal bottleneck: all predictions flow through the sparse feature layer
        h_out = self.w_dec(z)
        logits = self.lm_head(h_out)
        return logits, z

import torch
import torch.nn as nn
import torch.nn.functional as F

class AGLSModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_features: int = 192, top_k: int = 6, max_seq_len: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_features = n_features
        self.top_k = top_k

        # Standard Causal Transformer Backbone (Token + Learned Positional Embeddings)
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # AGLS Top-k Sparse Feature Layer (Residual Stream Checkpoint)
        self.w_enc = nn.Linear(d_model, n_features)
        self.w_dec = nn.Linear(n_features, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        self.ablated_features = set()

    def forward(self, x):
        B, T = x.shape
        positions = torch.arange(0, T, device=x.device).unsqueeze(0)
        h = self.token_embed(x) + self.pos_embed(positions)

        # Causal attention mask (prevents attending to future tokens)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.transformer(h, mask=causal_mask, is_causal=True)

        # Project residual stream activations into overcomplete sparse feature space
        raw_z = F.relu(self.w_enc(h))
        vals, idx = torch.topk(raw_z, self.top_k, dim=-1)
        z = torch.zeros_like(raw_z).scatter_(-1, idx, vals)

        if self.ablated_features:
            mask = torch.ones_like(z)
            for f_id in self.ablated_features:
                mask[..., f_id] = 0.0
            z = z * mask

        h_out = self.w_dec(z)
        logits = self.lm_head(h_out)
        return logits, z

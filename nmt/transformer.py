# nmt/transformer.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DEBUG = False 

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        if x.dim() != 3:
            raise ValueError("PositionalEncoding expects 3D tensor [batch, seq, d_model]")
        batch_size, seq_len, d = x.size()
        if d != self.d_model:
            raise ValueError(f"Last dim (d={d}) must equal d_model ({self.d_model})")
        if seq_len > self.pe.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.pe.size(1)}")
        return x + self.pe[:, :seq_len, :]

class MultiHeadAttention(nn.Module):
    """
    attention expects inputs q,k,v as [batch, seq_len, d_model]
    mask shapes supported:
      - src mask: [batch, 1, 1, src_len]
      - tgt mask (combined): [batch, 1, tgt_len, tgt_len]
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        # q/k/v: [batch, seq_len, d_model]
        if DEBUG:
            print("MHA input shapes: q", q.shape, "k", k.shape, "v", v.shape,
                  "mask", None if mask is None else mask.shape)
        assert q.dim() == 3 and k.dim() == 3 and v.dim() == 3

        batch_size, seq_len_q = q.size(0), q.size(1)
        seq_len_k = k.size(1)

        # Linear projections
        q = self.q_linear(q)  # [batch, seq_q, d_model]
        k = self.k_linear(k)
        v = self.v_linear(v)

        # Split heads: batch, n_heads, seq_len, d_k]
        q = q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product: scores: [batch, n_heads, seq_q, seq_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # scores: [batch, n_heads, seq_q, seq_k]
            if DEBUG:
                print("MHA before mask: scores", scores.shape, "mask", mask.shape)
            # Ensure mask is bool
            mask_bool = mask == 1 if mask.dtype != torch.bool else mask
            # Broadcast mask to [batch, 1, seq_q, seq_k] or [batch, 1, seq_q, seq_k]
            # If mask is [batch,1,1,seq_k] it will broadcast over seq_q
            try:
                scores = scores.masked_fill(~mask_bool.unsqueeze(1) if mask_bool.dim()==3 else ~mask_bool, float('-1e9'))
            except Exception as e:

                if mask_bool.dim() == 4:
                    m = mask_bool  # [batch,1,seq_q,seq_k] or [batch,1,1,seq_k]
                elif mask_bool.dim() == 3:
                    # e.g., [batch, 1, seq_k] -> convert to [batch,1,1,seq_k]
                    m = mask_bool.unsqueeze(2)
                else:
                    m = mask_bool
                # Now try broadcasting manually
                if DEBUG:
                    print("MHA mask fallback shape:", m.shape)
                scores = scores.masked_fill(~m.unsqueeze(1).bool(), float('-1e9'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # attn_output: [batch, n_heads, seq_q, d_k] -> combine heads
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.n_heads * self.d_k)

        return self.out_linear(attn_output), attn_weights

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        # x: [batch, seq, d_model]
        attn_output, attn_weights = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_output))

        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))

        return x, attn_weights

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask, tgt_mask):
        # x: [batch, tgt_len, d_model]
        self_attn_output, self_attn_weights = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_output))

        cross_attn_output, cross_attn_weights = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))

        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))

        return x, self_attn_weights, cross_attn_weights

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask):
        # src: [batch, seq]
        x = self.embedding(src)  # [batch, seq, d_model]
        x = self.pos_encoding(x)
        x = self.dropout(x)

        all_attn_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, src_mask)
            all_attn_weights.append(attn_weights)

        return x, all_attn_weights

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.linear = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, enc_output, src_mask, tgt_mask):
        # tgt: [batch, tgt_len]
        x = self.embedding(tgt)  # [batch, tgt_len, d_model]
        x = self.pos_encoding(x)
        x = self.dropout(x)

        all_self_attn_weights = []
        all_cross_attn_weights = []
        for layer in self.layers:
            x, self_attn_weights, cross_attn_weights = layer(x, enc_output, src_mask, tgt_mask)
            all_self_attn_weights.append(self_attn_weights)
            all_cross_attn_weights.append(cross_attn_weights)

        output = self.linear(x)  # [batch, tgt_len, vocab]
        return output, all_self_attn_weights, all_cross_attn_weights

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, n_layers=6,
                 n_heads=8, d_ff=2048, max_len=100, dropout=0.1):
        super().__init__()
        self.encoder = TransformerEncoder(src_vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout)
        self.decoder = TransformerDecoder(tgt_vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # src: [batch, src_len]
        # tgt: [batch, tgt_len]
        enc_output, enc_attn_weights = self.encoder(src, src_mask)
        dec_output, self_attn_weights, cross_attn_weights = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        return dec_output, enc_attn_weights, self_attn_weights, cross_attn_weights

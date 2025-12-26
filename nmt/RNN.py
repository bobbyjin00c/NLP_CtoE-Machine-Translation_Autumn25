# nmt/RNN.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_size, hidden_size, rnn_type="gru", num_layers=1, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        rnn_cls = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(emb_size, hidden_size, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers>1 else 0.0)

    def forward(self, src, src_lengths):
        # src: [B, T]
        embedded = self.embedding(src)  # [B, T, E]
        packed = nn.utils.rnn.pack_padded_sequence(embedded, src_lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        outputs, hidden = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)  # [B, T, H]
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, method, hidden_size):
        super().__init__()
        self.method = method
        if method == "additive":
            self.attn = nn.Linear(hidden_size * 2, hidden_size)
            self.v = nn.Parameter(torch.rand(hidden_size))
        elif method == "multiplicative":
            self.attn = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden, encoder_outputs):
        # hidden: [B, H], encoder_outputs: [B, T, H]
        if self.method == "dot":
            # scores: [B, T]
            return torch.bmm(encoder_outputs, hidden.unsqueeze(2)).squeeze(2)
        elif self.method == "multiplicative":
            energy = self.attn(encoder_outputs)  # [B, T, H]
            return torch.bmm(energy, hidden.unsqueeze(2)).squeeze(2)
        elif self.method == "additive":
            B, T, H = encoder_outputs.size()
            hidden_exp = hidden.unsqueeze(1).repeat(1, T, 1)  # [B, T, H]
            energy = torch.tanh(self.attn(torch.cat((hidden_exp, encoder_outputs), dim=2)))  # [B, T, H]
            return torch.bmm(energy, self.v.unsqueeze(0).unsqueeze(2).repeat(B, 1, 1)).squeeze(2)

class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_size, hidden_size,
                 rnn_type="gru", attn_type="dot", num_layers=1, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        self.attention = Attention(attn_type, hidden_size)
        rnn_cls = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(emb_size + hidden_size, hidden_size,
                           num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.out = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        """
        input_step: [B] (token indices)
        last_hidden: hidden state from encoder or previous time step
        encoder_outputs: [B, T, H]
        """
        # Embed and add time dim
        embedded = self.embedding(input_step)       # [B, E]
        embedded = embedded.unsqueeze(1)            # [B, 1, E]

        # Get the latest hidden for attention
        if isinstance(last_hidden, tuple):  # LSTM
            hidden_state = last_hidden[0][-1]     # [B, H]
        else:  # GRU
            hidden_state = last_hidden[-1]        # [B, H]

        # Compute attention
        attn_scores = self.attention(hidden_state, encoder_outputs)   # [B, T]
        attn_weights = F.softmax(attn_scores, dim=1)                  # [B, T]
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)  # [B, 1, H]

        # RNN input = [embedding; context]
        rnn_input = torch.cat((embedded, context), dim=2)  # [B, 1, E+H]

        # One-step decode
        output, hidden = self.rnn(rnn_input, last_hidden)
        output = output.squeeze(1)          # [B, H]
        context = context.squeeze(1)        # [B, H]
        output = self.out(torch.cat((output, context), dim=1))  # [B, Vocab]

        return output, hidden, attn_weights  # attn_weights: [B, T]

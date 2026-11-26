"""Mô hình Encoder–Decoder LSTM với các chế độ Attention: None, Bahdanau và Luong."""

from __future__ import annotations

import random
from typing import Literal

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.data import BOS_ID, EOS_ID, PAD_ID

AttentionMode = Literal["none", "bahdanau", "luong"]
VALID_ATTENTION_MODES = {"none", "bahdanau", "luong"}


class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(
            embedded,
            src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, (hidden, cell) = self.rnn(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src.size(1),
        )
        return encoder_outputs, (hidden, cell)


class BahdanauAttention(nn.Module):
    """Additive (Bahdanau) Attention: e_{t,i} = v^T tanh(W_q q_t + W_k h_i)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        energy = torch.tanh(self.w_q(query).unsqueeze(1) + self.w_k(keys))
        scores = self.v(energy).squeeze(-1)
        scores = scores.masked_fill(~src_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), keys).squeeze(1)
        return context, attn_weights


class LuongAttention(nn.Module):
    """Global General (Luong) Attention: e_{t,i} = q_t^T W h_i."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.w_general = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected_keys = self.w_general(keys)
        scores = torch.bmm(projected_keys, query.unsqueeze(2)).squeeze(2)
        scores = scores.masked_fill(~src_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), keys).squeeze(1)
        return context, attn_weights


class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.3,
        attention_mode: AttentionMode = "none",
    ) -> None:
        super().__init__()
        if attention_mode not in VALID_ATTENTION_MODES:
            raise ValueError(
                f"Unsupported attention_mode={attention_mode!r}; expected one of {sorted(VALID_ATTENTION_MODES)}"
            )

        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attention_mode = attention_mode

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)

        rnn_input_dim = emb_dim if attention_mode == "none" else emb_dim + hidden_dim
        self.rnn = nn.LSTM(
            input_size=rnn_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.attention: nn.Module | None
        self.combine: nn.Linear | None
        if attention_mode == "bahdanau":
            self.attention = BahdanauAttention(hidden_dim)
            self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        elif attention_mode == "luong":
            self.attention = LuongAttention(hidden_dim)
            self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            self.attention = None
            self.combine = None

        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward_step(
        self,
        token: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
        prev_attentional: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        embedded = self.dropout(self.embedding(token))

        if self.attention_mode == "none":
            lstm_out, next_state = self.rnn(embedded.unsqueeze(1), state)
            logits = self.fc_out(self.dropout(lstm_out.squeeze(1)))
            return logits, next_state, None, None

        if self.attention_mode == "bahdanau":
            assert self.attention is not None and self.combine is not None
            query = state[0][-1]
            context, attn_weights = self.attention(query, encoder_outputs, src_mask)
            rnn_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)
            lstm_out, next_state = self.rnn(rnn_input, state)
            combined = torch.tanh(
                self.combine(torch.cat([lstm_out.squeeze(1), context], dim=-1))
            )
            logits = self.fc_out(self.dropout(combined))
            return logits, next_state, attn_weights, None

        assert self.attention is not None and self.combine is not None
        if prev_attentional is None:
            prev_attentional = torch.zeros(
                token.size(0),
                self.hidden_dim,
                device=token.device,
                dtype=embedded.dtype,
            )
        rnn_input = torch.cat([embedded, prev_attentional], dim=-1).unsqueeze(1)
        lstm_out, next_state = self.rnn(rnn_input, state)
        query = lstm_out.squeeze(1)
        context, attn_weights = self.attention(query, encoder_outputs, src_mask)
        attentional = torch.tanh(self.combine(torch.cat([query, context], dim=-1)))
        logits = self.fc_out(self.dropout(attentional))
        return logits, next_state, attn_weights, attentional


class Seq2Seq(nn.Module):

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        emb_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
        attention_mode: AttentionMode = "none",
    ) -> None:
        super().__init__()
        self.attention_mode = attention_mode
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            attention_mode=attention_mode,
        )

    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        src_mask = src.ne(PAD_ID)
        encoder_outputs, state = self.encoder(src, src_lengths)

        tgt_len = tgt.size(1)
        input_token = tgt[:, 0]
        prev_attentional: torch.Tensor | None = None
        logits_per_step: list[torch.Tensor] = []

        for t in range(1, tgt_len):
            step_logits, state, _, prev_attentional = self.decoder.forward_step(
                token=input_token,
                state=state,
                encoder_outputs=encoder_outputs,
                src_mask=src_mask,
                prev_attentional=prev_attentional,
            )
            logits_per_step.append(step_logits)

            use_teacher_forcing = (
                teacher_forcing_ratio >= 1.0
                or (teacher_forcing_ratio > 0.0 and random.random() < teacher_forcing_ratio)
            )
            if use_teacher_forcing:
                input_token = tgt[:, t]
            else:
                input_token = step_logits.argmax(dim=-1)

        return torch.stack(logits_per_step, dim=1)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        max_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size = src.size(0)
        device = src.device
        src_mask = src.ne(PAD_ID)
        encoder_outputs, state = self.encoder(src, src_lengths)

        input_token = torch.full((batch_size,), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        prev_attentional: torch.Tensor | None = None

        pred_steps: list[torch.Tensor] = []
        attn_steps: list[torch.Tensor] = []

        for _ in range(max_steps):
            step_logits, state, attn_weights, prev_attentional = self.decoder.forward_step(
                token=input_token,
                state=state,
                encoder_outputs=encoder_outputs,
                src_mask=src_mask,
                prev_attentional=prev_attentional,
            )
            masked_logits = step_logits.clone()
            masked_logits[:, PAD_ID] = float("-inf")
            masked_logits[:, BOS_ID] = float("-inf")

            next_token = masked_logits.argmax(dim=-1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, PAD_ID),
                next_token,
            )

            pred_steps.append(next_token)
            if attn_weights is not None:
                attn_steps.append(attn_weights)

            finished = finished | next_token.eq(EOS_ID)
            if finished.all():
                break
            input_token = next_token

        pred_ids = torch.stack(pred_steps, dim=1)
        attn_matrix = torch.stack(attn_steps, dim=1) if attn_steps else None
        return pred_ids, attn_matrix

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ADTModelConfig
from transformers import PreTrainedModel
import torchaudio.transforms as T
from utils.utils import create_mask_plain


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, emb_size):
        """
        Args:
            vocab_size: Vocabulary size
            emb_size: Dimension of embedding vectors
        """
        super(TokenEmbedding, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.emb_size = emb_size

    def forward(self, token_vector: torch.Tensor):
        """
        Args:
            token_vector: One-hot or multi-hot tensor (batch, seq_len, vocab_size)
        Returns:
            Embedded vectors (batch, seq_len, emb_size)
        """
        # Get embedding weights (vocab_size, emb_size)
        embedding_weights = self.embedding.weight  # Get weights

        # Multiply one-hot or multi-hot vector with embedding weights
        embeddings = torch.matmul(token_vector, embedding_weights) * math.sqrt(
            self.emb_size
        )

        return embeddings


class TokenEmbedding_plain(nn.Module):
    def __init__(self, vocab_size, emb_size):
        super(TokenEmbedding_plain, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.emb_size = emb_size

    def forward(self, tokens: torch.Tensor):
        return self.embedding(tokens.long()) * math.sqrt(self.emb_size)


class PositionalEncoding(nn.Module):
    def __init__(self, emb_size: int, maxlen: int = 2048):
        super(PositionalEncoding, self).__init__()
        den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        pos_embedding = pos_embedding.unsqueeze(0)

        self.register_buffer("pos_embedding", pos_embedding)

    def forward(self, token_embedding: torch.Tensor, offset: int = 0):
        seq_len = token_embedding.size(1)
        return token_embedding + self.pos_embedding[:, offset : offset + seq_len, :]


class ComputeMelSpectrogram(torch.nn.Module):
    def __init__(self, sample_rate, win_length, time_res, n_mels):
        super(ComputeMelSpectrogram, self).__init__()
        with torch.device("cpu"):
            self.compute_spec = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=win_length,
                hop_length=int(time_res * sample_rate),
                n_mels=n_mels,
                f_min=20.0,
                power=2,
            )
        self.window_pad_idxs = int((win_length / 2) // int(time_res * sample_rate) + 1)

    def forward(self, wave):
        wave_device = wave.device
        self.compute_spec = self.compute_spec.to(wave_device)
        # Esegui in float32: torchaudio MelSpectrogram + bf16 autocast causano CUBLAS_STATUS_INVALID_VALUE
        with torch.amp.autocast(
            device_type="cuda" if wave_device.type == "cuda" else "cpu", enabled=False
        ):
            wave_f32 = wave.float()
            mel_spec = self.compute_spec(wave_f32)

        logmel_spec = torch.log(mel_spec + 1e-10)
        logmel_spec = torch.clamp(logmel_spec, -23, 12)
        logmel_spec = (logmel_spec + 23) / (12 + 23)

        return logmel_spec.permute(0, 2, 1)[
            :, self.window_pad_idxs : -(self.window_pad_idxs + 1), :
        ]  # (batch, len, emb)


class Encoder(nn.Module):
    def __init__(
        self,
        enc_layers,
        d_query,
        nhead,
        ffn_hid_dim,
        dropout,
        norm_first: bool = False,
    ):
        super(Encoder, self).__init__()
        self.num_features = d_query * nhead
        self.norm_first = norm_first
        self.dense_layer = nn.Linear(self.num_features, self.num_features, bias=False)
        self.positional_encoding = PositionalEncoding(self.num_features)
        self.layer_norm = nn.LayerNorm(
            normalized_shape=self.num_features, elementwise_affine=True
        )
        self.dropout_layer = nn.Dropout(p=dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=self.num_features,
            nhead=nhead,
            dim_feedforward=ffn_hid_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=enc_layers)

    def forward(self, src_emb):
        src_emb = self.dense_layer(src_emb)
        src_emb = self.positional_encoding(src_emb)
        src_emb = self.dropout_layer(src_emb)
        encoder_output = self.encoder(src_emb)
        encoder_output = self.dropout_layer(self.layer_norm(encoder_output))
        return encoder_output


class DecoderKVCache:
    """Pre-allocated self-attention KV cache and precomputed cross-attention KV cache."""

    def __init__(
        self,
        self_k: List[torch.Tensor],
        self_v: List[torch.Tensor],
        cross_kv: List[Tuple[torch.Tensor, torch.Tensor]],
    ):
        self.self_k = self_k
        self.self_v = self_v
        self.cross_kv = cross_kv
        self.seq_len = 0

    def update_self_kv(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_new = k.size(2)
        end = self.seq_len + t_new
        if end > self.self_k[layer_idx].size(2):
            raise ValueError(
                f"KV cache overflow: trying to write up to position {end}, "
                f"capacity is {self.self_k[layer_idx].size(2)}."
            )
        self.self_k[layer_idx][:, :, self.seq_len : end, :] = k
        self.self_v[layer_idx][:, :, self.seq_len : end, :] = v
        return (
            self.self_k[layer_idx][:, :, :end, :],
            self.self_v[layer_idx][:, :, :end, :],
        )


def _split_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    b, t, _ = x.shape
    return x.view(b, t, num_heads, head_dim).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    b, h, t, hd = x.shape
    return x.transpose(1, 2).contiguous().view(b, t, h * hd)


def _mha_project_qkv(
    mha: nn.MultiheadAttention, x: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    embed_dim = mha.embed_dim
    num_heads = mha.num_heads
    head_dim = embed_dim // num_heads
    qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    return (
        _split_heads(q, num_heads, head_dim),
        _split_heads(k, num_heads, head_dim),
        _split_heads(v, num_heads, head_dim),
    )


def _mha_project_q(mha: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    embed_dim = mha.embed_dim
    num_heads = mha.num_heads
    head_dim = embed_dim // num_heads
    q_weight = mha.in_proj_weight[:embed_dim, :]
    q_bias = mha.in_proj_bias[:embed_dim] if mha.in_proj_bias is not None else None
    q = F.linear(x, q_weight, q_bias)
    return _split_heads(q, num_heads, head_dim)


def _mha_project_kv(
    mha: nn.MultiheadAttention, memory: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    embed_dim = mha.embed_dim
    num_heads = mha.num_heads
    head_dim = embed_dim // num_heads
    kv_weight = mha.in_proj_weight[embed_dim:, :]
    kv_bias = mha.in_proj_bias[embed_dim:] if mha.in_proj_bias is not None else None
    kv = F.linear(memory, kv_weight, kv_bias)
    k, v = kv.chunk(2, dim=-1)
    return (
        _split_heads(k, num_heads, head_dim),
        _split_heads(v, num_heads, head_dim),
    )


class Decoder(nn.Module):
    def __init__(
        self,
        dec_layers,
        d_query,
        nhead,
        ffn_hid_dim,
        tgt_vocab_size,
        dropout,
        plain=False,
        norm_first: bool = False,
    ):
        super(Decoder, self).__init__()
        self.num_features = d_query * nhead
        self.nhead = nhead
        self.d_query = d_query
        self.norm_first = norm_first
        if plain:
            self.tgt_tok_emb = TokenEmbedding_plain(tgt_vocab_size, self.num_features)
        if not plain:
            self.tgt_tok_emb = TokenEmbedding(tgt_vocab_size, self.num_features)
        self.positional_encoding = PositionalEncoding(self.num_features)
        self.dropout_layer = nn.Dropout(p=dropout)
        self.generator = nn.Linear(self.num_features, tgt_vocab_size)

        layer = nn.TransformerDecoderLayer(
            d_model=self.num_features,
            nhead=nhead,
            dim_feedforward=ffn_hid_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        final_norm = nn.LayerNorm(self.num_features) if norm_first else None
        self.decoder = nn.TransformerDecoder(
            layer, num_layers=dec_layers, norm=final_norm
        )

    def precompute_cross_kv(
        self, encoder_output: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Project encoder memory to cross-attention (K, V) once per decoder layer."""
        return [
            _mha_project_kv(layer.multihead_attn, encoder_output)
            for layer in self.decoder.layers
        ]

    def init_kv_cache(
        self,
        batch_size: int,
        max_length: int,
        encoder_output: torch.Tensor,
    ) -> DecoderKVCache:
        """Allocate per-layer self-attention KV buffers and precompute cross-attention KV."""
        dtype = encoder_output.dtype
        device = encoder_output.device
        num_layers = len(self.decoder.layers)
        self_k = [
            torch.empty(
                (batch_size, self.nhead, max_length, self.d_query),
                dtype=dtype,
                device=device,
            )
            for _ in range(num_layers)
        ]
        self_v = [
            torch.empty(
                (batch_size, self.nhead, max_length, self.d_query),
                dtype=dtype,
                device=device,
            )
            for _ in range(num_layers)
        ]
        cross_kv = self.precompute_cross_kv(encoder_output)
        return DecoderKVCache(self_k=self_k, self_v=self_v, cross_kv=cross_kv)

    def _run_layer_cached(
        self,
        layer: nn.TransformerDecoderLayer,
        x: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        past_self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cache: Optional[DecoderKVCache] = None,
        layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        t_new = x.size(1)
        sa_dropout = layer.self_attn.dropout if self.training else 0.0
        ca_dropout = layer.multihead_attn.dropout if self.training else 0.0

        def sa_block(inp: torch.Tensor):
            q, k_new, v_new = _mha_project_qkv(layer.self_attn, inp)
            if cache is not None:
                k_all, v_all = cache.update_self_kv(layer_idx, k_new, v_new)
                present = None
                past_len = cache.seq_len
            elif past_self_kv is not None:
                past_k, past_v = past_self_kv
                k_all = torch.cat([past_k, k_new], dim=2)
                v_all = torch.cat([past_v, v_new], dim=2)
                present = (k_all, v_all)
                past_len = past_k.size(2)
            else:
                k_all, v_all = k_new, v_new
                present = (k_all, v_all)
                past_len = 0

            if t_new == 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=None, dropout_p=sa_dropout, is_causal=False
                )
            elif past_len == 0:
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=None, dropout_p=sa_dropout, is_causal=True
                )
            else:
                total_len = past_len + t_new
                causal_mask = torch.ones(
                    (t_new, total_len), dtype=torch.bool, device=inp.device
                ).tril(diagonal=past_len)
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_all,
                    v_all,
                    attn_mask=causal_mask,
                    dropout_p=sa_dropout,
                    is_causal=False,
                )
            out = layer.self_attn.out_proj(_merge_heads(attn_out))
            return layer.dropout1(out), present

        def ca_block(inp: torch.Tensor) -> torch.Tensor:
            q = _mha_project_q(layer.multihead_attn, inp)
            attn_out = F.scaled_dot_product_attention(
                q, cross_k, cross_v, attn_mask=None, dropout_p=ca_dropout, is_causal=False
            )
            out = layer.multihead_attn.out_proj(_merge_heads(attn_out))
            return layer.dropout2(out)

        if layer.norm_first:
            sa_out, present = sa_block(layer.norm1(x))
            x = x + sa_out
            x = x + ca_block(layer.norm2(x))
            x = x + layer._ff_block(layer.norm3(x))
        else:
            sa_out, present = sa_block(x)
            x = layer.norm1(x + sa_out)
            x = layer.norm2(x + ca_block(x))
            x = layer.norm3(x + layer._ff_block(x))

        return x, present

    def forward_cached(
        self,
        tgt: torch.Tensor,
        cache: DecoderKVCache,
    ) -> torch.Tensor:
        """Single-step (or multi-token) incremental forward using a pre-allocated DecoderKVCache."""
        t_new = tgt.size(1)
        x = self.positional_encoding(self.tgt_tok_emb(tgt), offset=cache.seq_len)
        x = self.dropout_layer(x)

        for layer_idx, layer in enumerate(self.decoder.layers):
            cross_k, cross_v = cache.cross_kv[layer_idx]
            x, _ = self._run_layer_cached(
                layer=layer,
                x=x,
                cross_k=cross_k,
                cross_v=cross_v,
                cache=cache,
                layer_idx=layer_idx,
            )

        cache.seq_len += t_new
        if self.decoder.norm is not None:
            x = self.decoder.norm(x)
        return self.generator(x)

    def forward_step(
        self,
        tgt: torch.Tensor,
        cross_kv: List[Tuple[torch.Tensor, torch.Tensor]],
        past_self_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental forward with dynamic tuple KV cache (used by beam search)."""
        x = self.positional_encoding(self.tgt_tok_emb(tgt), offset=pos_offset)
        x = self.dropout_layer(x)

        present_self_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx, layer in enumerate(self.decoder.layers):
            cross_k, cross_v = cross_kv[layer_idx]
            layer_past = past_self_kv[layer_idx] if past_self_kv is not None else None
            x, present = self._run_layer_cached(
                layer=layer,
                x=x,
                cross_k=cross_k,
                cross_v=cross_v,
                past_self_kv=layer_past,
                cache=None,
                layer_idx=layer_idx,
            )
            present_self_kv.append(present)

        if self.decoder.norm is not None:
            x = self.decoder.norm(x)
        return self.generator(x), present_self_kv

    def forward(self, tgt, encoder_output, tgt_mask, tgt_padding_mask):
        tgt_emb = self.positional_encoding(self.tgt_tok_emb(tgt))
        tgt_emb = self.dropout_layer(tgt_emb)
        # Pre-Norm models use exact -inf masking (zero future leakage);
        # legacy Post-Norm checkpoints keep -1e4 for backwards compatibility.
        mask_fill = float("-inf") if self.norm_first else -1e4
        if tgt_mask is not None:
            tgt_mask = torch.zeros_like(
                tgt_mask, dtype=tgt_emb.dtype, device=tgt_mask.device
            ).masked_fill_(tgt_mask, mask_fill)
        if tgt_padding_mask is not None and tgt_padding_mask.dtype == torch.bool:
            tgt_padding_mask = torch.zeros_like(
                tgt_padding_mask, dtype=tgt_emb.dtype, device=tgt_padding_mask.device
            ).masked_fill_(tgt_padding_mask, mask_fill)
        decoder_outputs = self.decoder(
            tgt_emb,
            encoder_output,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_mask=None,
            memory_key_padding_mask=None,
        )
        return self.generator(decoder_outputs)


class ADTModel(PreTrainedModel):
    config_class = ADTModelConfig
    _supports_assign_param_buffer = False
    _tied_weights_keys = []
    all_tied_weights_keys = {}

    def __init__(
        self,
        config: ADTModelConfig,
    ) -> None:
        super(ADTModel, self).__init__(config)
        self.config = config
        norm_first = bool(getattr(config, "norm_first", False))
        self.encoder = Encoder(
            enc_layers=config.enc_layers,
            d_query=config.d_query,
            nhead=config.nhead,
            ffn_hid_dim=int(config.d_query * config.nhead * 4),
            dropout=config.dropout,
            norm_first=norm_first,
        )
        self.decoder = Decoder(
            dec_layers=config.dec_layers,
            d_query=config.d_query,
            nhead=config.nhead,
            ffn_hid_dim=int(config.d_query * config.nhead * 4),
            dropout=config.dropout,
            tgt_vocab_size=config.tgt_vocab_size,
            plain=config.plain,
            norm_first=norm_first,
        )
        self.compute_spectrogram = ComputeMelSpectrogram(
            sample_rate=config.sample_rate,
            win_length=config.win_length,
            time_res=config.time_res,
            n_mels=config.n_mels,
        )
        self.project_to_mel = nn.Linear(
            config.n_mels, int(config.d_query * config.nhead)
        )

    def _loss_fn(
        self, logits: torch.FloatTensor, tgt: torch.LongTensor
    ) -> torch.FloatTensor:
        # Compute cross-entropy in fp32 and ignore PAD token (id=1);
        # do not silently mask NaN logits so divergence is caught immediately.
        logits = logits.float()
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tgt.long().reshape(-1),
            ignore_index=1,
        )

    def forward(
        self,
        src: torch.FloatTensor,
        tgt: torch.LongTensor,
        tgt_mask: Optional[torch.BoolTensor],
        tgt_padding_mask: Optional[torch.BoolTensor],
        labels: torch.LongTensor,
    ) -> torch.FloatTensor:
        src_emb = self.compute_spectrogram(src)
        src_emb = self.project_to_mel(src_emb)
        encoder_out = self.encoder(src_emb)

        # Build causal mask inside model so DataParallel does not split (T,T) across devices
        if tgt_mask is None:
            tgt_seq_len = tgt.size(1)
            tgt_mask, _ = create_mask_plain(tgt_seq_len, None, tgt.device)
        logits = self.decoder(tgt, encoder_out, tgt_mask, tgt_padding_mask)
        loss = self._loss_fn(logits, labels)
        return loss

    def sample(
        self,
        src: torch.FloatTensor,
        src_mask: torch.BoolTensor,
        tgt_mask: torch.BoolTensor,
        max_length: int = 1000,
        start_token: int = 2,
        end_token: int = 3,
        use_kv_cache: Optional[bool] = None,
    ) -> torch.LongTensor:
        """
        Basic autoregressive greedy sampling for ADT model.

        Args:
            src: Input audio tensor (batch_size, audio_length)
            src_mask: Source mask (not used in current implementation)
            tgt_mask: Target mask (not used in current implementation)
            max_length: Maximum sequence length to generate
            start_token: Token ID to start generation (default: 2)
            end_token: Token ID to end generation (default: 3, assuming EOS)
            use_kv_cache: Enable/disable decoder KV caching (defaults to config.use_kv_cache, True)

        Returns:
            Generated token sequence (batch_size, seq_length)
        """
        if not self.config.plain:
            raise NotImplementedError("Non-plain mode is not implemented")
        self.eval()
        device = src.device
        batch_size = src.shape[0]
        use_cache = (
            getattr(self.config, "use_kv_cache", True)
            if use_kv_cache is None
            else bool(use_kv_cache)
        )

        # Process input through encoder
        src_emb = self.compute_spectrogram(src)
        src_emb = self.project_to_mel(src_emb)
        memory = self.encoder(src_emb)

        # Initialize with start token
        generated = torch.full(
            (batch_size, 1), start_token, dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        if use_cache:
            cache = self.decoder.init_kv_cache(
                batch_size=batch_size,
                max_length=max(1, max_length),
                encoder_output=memory,
            )
            next_input = generated
            for _ in range(max_length - 1):
                logits = self.decoder.forward_cached(next_input, cache)
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1)
                next_token = torch.where(
                    finished, torch.full_like(next_token, end_token), next_token
                )
                generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
                finished = finished | (next_token == end_token)
                if torch.all(finished):
                    break
                next_input = next_token.unsqueeze(1)
            return generated

        # Greedy decoding loop without KV cache (full recomputation at every step)
        for step in range(max_length - 1):
            # Create causal mask for current sequence length (no padding in decoding)
            seq_len = generated.shape[1]
            tgt_mask, tgt_padding_mask = create_mask_plain(seq_len, None, device)

            # Get decoder output
            logits = self.decoder(
                generated,
                memory,
                tgt_mask,
                tgt_padding_mask=None,
            )

            # Get next token (greedy); freeze finished rows at EOS so they do not keep consuming argmax noise
            next_token_logits = logits[:, -1, :]  # Last position
            next_token = torch.argmax(next_token_logits, dim=-1)  # Greedy selection
            next_token = torch.where(
                finished, torch.full_like(next_token, end_token), next_token
            )
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == end_token)
            if torch.all(finished):
                break

        return generated

    def beam_search(
        self,
        src: torch.FloatTensor,
        src_mask: torch.BoolTensor,
        tgt_mask: torch.BoolTensor,
        beam_size: int = 5,
        max_length: int = 1000,
        start_token: int = 2,
        end_token: int = 3,
        length_penalty: float = 1.0,
        use_kv_cache: Optional[bool] = None,
    ) -> torch.LongTensor:
        """
        Beam search sampling for ADT model.

        Args:
            src: Input audio tensor (batch_size, audio_length)
            src_mask: Source mask (not used in current implementation)
            tgt_mask: Target mask (not used in current implementation)
            beam_size: Number of beams to keep at each step
            max_length: Maximum sequence length to generate
            start_token: Token ID to start generation (default: 2)
            end_token: Token ID to end generation (default: 3, assuming EOS)
            length_penalty: Length penalty factor for scoring (default: 1.0)
            use_kv_cache: Enable/disable decoder KV caching (defaults to config.use_kv_cache, True)

        Returns:
            Best generated token sequence (batch_size, seq_length)
        """
        if not self.config.plain:
            raise NotImplementedError("Non-plain mode is not implemented")

        self.eval()
        device = src.device
        batch_size = src.shape[0]
        use_cache = (
            getattr(self.config, "use_kv_cache", True)
            if use_kv_cache is None
            else bool(use_kv_cache)
        )

        # Process input through encoder
        src_emb = self.compute_spectrogram(src)
        src_emb = self.project_to_mel(src_emb)
        memory = self.encoder(src_emb)

        cross_kv_per_batch = None
        if use_cache:
            full_cross_kv = self.decoder.precompute_cross_kv(memory)
            cross_kv_per_batch = [
                [
                    (ck[batch_idx : batch_idx + 1], cv[batch_idx : batch_idx + 1])
                    for ck, cv in full_cross_kv
                ]
                for batch_idx in range(batch_size)
            ]

        # Initialize beams for each batch
        # Each beam contains: sequence, log_prob, finished, and (when cached) self_kv
        all_beams = []

        for batch_idx in range(batch_size):
            # Initialize beams for this batch item
            initial_sequence = torch.full(
                (1, 1), start_token, dtype=torch.long, device=device
            )
            beams = [
                {
                    "sequence": initial_sequence,
                    "log_prob": 0.0,
                    "finished": False,
                    "self_kv": None,
                }
            ]
            all_beams.append(beams)

        # Beam search loop
        for step in range(max_length - 1):
            new_all_beams = []

            for batch_idx in range(batch_size):
                beams = all_beams[batch_idx]
                new_beams = []

                # Skip if all beams are finished
                if all(beam["finished"] for beam in beams):
                    new_all_beams.append(beams)
                    continue

                # Collect all active sequences for this batch
                active_beams = [beam for beam in beams if not beam["finished"]]
                if not active_beams:
                    new_all_beams.append(beams)
                    continue

                present_self_kv = None
                if use_cache:
                    num_active = len(active_beams)
                    last_tokens = torch.cat(
                        [beam["sequence"][:, -1:] for beam in active_beams], dim=0
                    )
                    if step == 0:
                        past_self_kv = None
                    else:
                        num_layers = len(self.decoder.decoder.layers)
                        past_self_kv = [
                            (
                                torch.cat(
                                    [beam["self_kv"][l][0] for beam in active_beams],
                                    dim=0,
                                ),
                                torch.cat(
                                    [beam["self_kv"][l][1] for beam in active_beams],
                                    dim=0,
                                ),
                            )
                            for l in range(num_layers)
                        ]
                    batch_cross_kv = [
                        (
                            ck.expand(num_active, -1, -1, -1),
                            cv.expand(num_active, -1, -1, -1),
                        )
                        for ck, cv in cross_kv_per_batch[batch_idx]
                    ]
                    logits, present_self_kv = self.decoder.forward_step(
                        tgt=last_tokens,
                        cross_kv=batch_cross_kv,
                        past_self_kv=past_self_kv,
                        pos_offset=step,
                    )
                else:
                    # Stack sequences for parallel processing
                    sequences = torch.cat(
                        [beam["sequence"] for beam in active_beams], dim=0
                    )
                    batch_memory = memory[batch_idx : batch_idx + 1].expand(
                        len(active_beams), -1, -1
                    )

                    # Create causal mask
                    seq_len = sequences.shape[1]
                    tgt_mask = torch.triu(
                        torch.ones(seq_len, seq_len, device=device), diagonal=1
                    ).bool()

                    # Get decoder output
                    logits = self.decoder(
                        sequences,
                        batch_memory,
                        tgt_mask,
                        None,
                    )

                # Get next token probabilities
                next_token_logits = logits[:, -1, :]  # Last position
                log_probs = torch.log_softmax(next_token_logits, dim=-1)

                # Generate candidates for each active beam
                candidates = []
                for beam_idx, beam in enumerate(active_beams):
                    beam_log_probs = log_probs[beam_idx]
                    top_k_log_probs, top_k_tokens = torch.topk(
                        beam_log_probs, beam_size
                    )
                    beam_present_kv = (
                        [
                            (pk[beam_idx : beam_idx + 1], pv[beam_idx : beam_idx + 1])
                            for pk, pv in present_self_kv
                        ]
                        if present_self_kv is not None
                        else None
                    )

                    for k in range(beam_size):
                        token = top_k_tokens[k].item()
                        token_log_prob = top_k_log_probs[k].item()
                        new_log_prob = beam["log_prob"] + token_log_prob

                        # Create new sequence
                        new_sequence = torch.cat(
                            [beam["sequence"], torch.tensor([[token]], device=device)],
                            dim=1,
                        )

                        # Check if finished
                        finished = token == end_token

                        candidates.append(
                            {
                                "sequence": new_sequence,
                                "log_prob": new_log_prob,
                                "finished": finished,
                                "self_kv": None if finished else beam_present_kv,
                            }
                        )

                # Add finished beams (they don't expand further)
                finished_beams = [beam for beam in beams if beam["finished"]]
                candidates.extend(finished_beams)

                # Select top beam_size candidates
                candidates.sort(
                    key=lambda x: self._score_sequence(x, length_penalty), reverse=True
                )
                new_beams = candidates[:beam_size]

                new_all_beams.append(new_beams)

            all_beams = new_all_beams

            # Check if all beams in all batches are finished
            all_finished = all(
                all(beam["finished"] for beam in beams) for beams in all_beams
            )
            if all_finished:
                break

        # Select best sequence for each batch
        results = []
        for batch_idx in range(batch_size):
            beams = all_beams[batch_idx]
            # Sort by score and take the best
            beams.sort(
                key=lambda x: self._score_sequence(x, length_penalty), reverse=True
            )
            best_sequence = beams[0]["sequence"]
            results.append(best_sequence)

        # Stack results and pad to same length
        max_len = max(seq.shape[1] for seq in results)
        padded_results = []
        for seq in results:
            if seq.shape[1] < max_len:
                padding = torch.full(
                    (1, max_len - seq.shape[1]),
                    end_token,
                    dtype=torch.long,
                    device=device,
                )
                padded_seq = torch.cat([seq, padding], dim=1)
            else:
                padded_seq = seq
            padded_results.append(padded_seq)

        return torch.cat(padded_results, dim=0)

    def _score_sequence(self, beam: dict, length_penalty: float) -> float:
        seq_len = beam["sequence"].shape[1]
        if length_penalty == 0.0:
            return beam["log_prob"]
        else:
            # Length normalization: log_prob / (length^length_penalty)
            return beam["log_prob"] / (seq_len**length_penalty)

# ------------------------------------------------------------------------------
# Original Code developed by Jang-Hyun Kim
# Licensed under The MIT License
# GitHub Repository: https://github.com/snu-mllab/KVzip
# ------------------------------------------------------------------------------
import math
import torch
import torch.nn as nn
from typing import List, Union, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from transformers.cache_utils import Cache


class ScorePolicy:
    """Base class for different KV scoring policies."""
    
    def get_score(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional['Cache'] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # Auxiliary data from KVScore
        sink: Optional[int] = None,
        start_idx: Optional[int] = None,
        end_idx: Optional[int] = None,
        causal_mask_score: Optional[torch.Tensor] = None,
        score_helper=None,  # Reference to the KVScore instance for helper methods
        **kwargs
    ) -> torch.Tensor:
        """Compute KV importance scores.
        
        Args:
            query_states: Query tensor [bsz, num_heads, q_len, head_dim]
            key_states: Key tensor [bsz, num_heads_kv, k_len, head_dim] 
                k_len = [sink, context_len, repeat_q_len]
            layer_idx: Current layer index
            hidden_states: Original hidden states input
            position_embeddings: Position embeddings (cos, sin)
            attention_mask: Attention mask
            past_key_value: KV cache object
            cache_position: Cache position indices
            sink: Number of sink tokens to keep
            start_idx: Start index for KVZIP's chunk
            end_idx: End index for KVZIP's chunk
                chunk: a fragment of the context cache
            causal_mask_score: Precomputed causal mask
            score_helper: Reference to KVScore instance for helper methods
            **kwargs: Additional arguments
            
        Returns:
            score: KV importance scores [bsz, num_heads_kv, k_len]
        """
        raise NotImplementedError("Subclasses must implement get_score method")
    def get_valid_thres(self, ratio: float | None = None):
        raise NotImplementedError()

class KVZipPolicy(ScorePolicy):
    """Default KVZip scoring policy based on attention weights."""
    
    def get_score(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional['Cache'] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # Auxiliary data from KVScore
        sink: Optional[int] = None,
        start_idx: Optional[int] = None,
        end_idx: Optional[int] = None,
        causal_mask_score: Optional[torch.Tensor] = None,
        score_helper=None,
        **kwargs
    ) -> torch.Tensor:
        """Compute attention-based KV importance scores (original KVZip algorithm)."""
        # Check if we have the required auxiliary data
        if start_idx is None or end_idx is None or sink is None:
            # Return dummy scores if data is not available
            bsz, num_heads_kv, k_len, _ = key_states.shape
            return torch.zeros(bsz, num_heads_kv, k_len, dtype=key_states.dtype, device=key_states.device)
            
        bsz, num_heads, q_len, head_dim = query_states.shape
        num_kv = key_states.size(1)

        query_states = query_states.view(bsz, num_kv, -1, q_len, head_dim)
        key_states = torch.cat(
            [
                key_states[:, :, :sink],  # sink tokens (generally system prompt)
                key_states[:, :, start_idx:end_idx],  # KV chunk in the cache
                key_states[:, :, -q_len:],  # KV repeat chunk
            ],
            dim=2)

        # bsz, head, 1, dim, k
        key_states = key_states.unsqueeze(2).transpose(-2, -1).contiguous()
        ctx_len = end_idx - start_idx

        attn_weights = torch.matmul(query_states, key_states) / math.sqrt(head_dim)
        
        # Apply causal masking using the helper
        if score_helper is not None:
            score_helper._mask_causal(attn_weights, q_len)
        
        # bsz, head, group, q, ctx_len
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)  # not fp32
        attn_weights = attn_weights[..., sink:sink + ctx_len]
        score = attn_weights.amax(dim=(-3, -2))  # max over group, q

        return score


class KVScore:
    """Functions to compute the score for the KV features. (kvcache.py)"""

    def __init__(self, policy: ScorePolicy | None = None):
        self.n_heads_kv = None
        self.n_layers = None
        self.dtype = None
        self.device = None
        self.get_score = True
        self.causal_mask_score = None
        self.score = None
        self.sink = None
        self.start_idx, self.end_idx = None, None
        # Use KVZipPolicy as default if no policy is provided
        self.policy = policy if policy is not None else KVZipPolicy()

    def init_score(self):
        """Initialize score tracking."""
        self.get_score = True
        self.causal_mask_score = None
        if self.n_layers is not None and self.n_heads_kv is not None:
            self.score = [
                torch.zeros((1, self.n_heads_kv, 0), dtype=self.dtype, device=self.device)
                for _ in range(self.n_layers)
            ]
        else:
            self.score = []

    def _update_score(self, layer_idx: int, score: torch.Tensor):
        """Update score for a specific layer."""
        if self.score is not None and layer_idx < len(self.score):
            self.score[layer_idx] = torch.cat([self.score[layer_idx], score], dim=-1)

    def _get_score(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional['Cache'] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs
    ):
        """Compute KV importance scores.
        
        Args:
            query_states: Query tensor [bsz, num_heads, q_len, head_dim]
            key_states: Key tensor [bsz, num_heads_kv, k_len, head_dim]
            layer_idx: Current layer index
            hidden_states: Original hidden states input
            position_embeddings: Position embeddings (cos, sin)
            attention_mask: Attention mask
            past_key_value: KV cache object
            cache_position: Cache position indices
            **kwargs: Additional arguments
        """
        # Use policy to compute scores
        score = self.policy.get_score(
            query_states=query_states,
            key_states=key_states,
            layer_idx=layer_idx,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            # Pass auxiliary data to policy
            sink=self.sink,
            start_idx=self.start_idx,
            end_idx=self.end_idx,
            causal_mask_score=self.causal_mask_score,
            score_helper=self,  # Pass reference to self for helper methods
            **kwargs
        )
        self._update_score(layer_idx, score)

    def _make_mask(self, attn_weights: torch.Tensor, window_size: int):
        """ Define causal mask shared across layers
        """
        mask = torch.full((window_size, window_size),
                          torch.finfo(attn_weights.dtype).min,
                          device=attn_weights.device)
        mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        self.causal_mask_score = mask[None, None, None, :, :]

    def _mask_causal(self, attn_weights: torch.Tensor, window_size: int):
        """ Apply causal maksing
        """
        if self.causal_mask_score is None:
            self._make_mask(attn_weights, window_size)
        elif self.causal_mask_score.size(-1) != window_size:
            self._make_mask(attn_weights, window_size)

        attn_weights[..., -window_size:, -window_size:] += self.causal_mask_score

    ##################################################################################################
    def _threshold(self, score: Union[torch.Tensor, List[torch.Tensor]], ratio: float):
        """Apply thresholding to KV importance scores."""
        if isinstance(score, list):
            score = torch.stack(score, dim=0)
        if ratio < 1:
            score_sort = torch.sort(score.reshape(-1), descending=True).values
            n = max(int(len(score_sort) * ratio) - 1, 0)
            thres = score_sort[n].item()
            valids = torch.where(score > thres, True, False).bool()
        else:
            valids = torch.ones_like(score, dtype=torch.bool)
            thres = 0.

        return valids, thres

    def _threshold_uniform(self, scores: Union[torch.Tensor, List[torch.Tensor]], ratio: float):
        """Apply thresholding to KV importance scores with uniform head budgets."""
        valids = []
        if isinstance(scores, torch.Tensor):
            scores = [scores[i] for i in range(scores.size(0))]
            
        for nl, score in enumerate(scores):
            if ratio < 1:
                n_seq = score.size(-1)
                k = int(n_seq * ratio)
                _, topk_indices = torch.topk(score, k, dim=-1)
                valid = torch.zeros_like(score, dtype=torch.bool)
                valid.scatter_(-1, topk_indices, True)
            else:
                valid = torch.ones_like(score, dtype=torch.bool)
            valids.append(valid)

        valids = torch.stack(valids)
        return valids, 0


class HybridKVScore(KVScore):
    """Hybrid KV scoring that only scores certain layers."""

    def __init__(self, policy: ScorePolicy | None = None):
        super().__init__(policy)
        self.num_static_layers = None
        self.layer_id_to_static_id = {}

    def init_score(self):
        """Initialize score tracking for static layers only."""
        self.get_score = True
        self.causal_mask_score = None

        if self.num_static_layers is not None and self.n_heads_kv is not None:
            self.score = [
                torch.zeros((1, self.n_heads_kv, 0), dtype=self.dtype, device=self.device)
                for _ in range(self.num_static_layers)
            ]
        else:
            self.score = []

    def _get_score(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional['Cache'] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs
    ):
        """Get score only for static layers."""
        if layer_idx in self.layer_id_to_static_id:
            static_layer_idx = self.layer_id_to_static_id[layer_idx]
            # Use policy to compute scores with static layer index
            score = self.policy.get_score(
                query_states=query_states,
                key_states=key_states,
                layer_idx=static_layer_idx,  # Use static layer index
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                cache_position=cache_position,
                # Pass auxiliary data to policy
                sink=self.sink,
                start_idx=self.start_idx,
                end_idx=self.end_idx,
                causal_mask_score=self.causal_mask_score,
                score_helper=self,  # Pass reference to self for helper methods
                **kwargs
            )
            self._update_score(static_layer_idx, score)


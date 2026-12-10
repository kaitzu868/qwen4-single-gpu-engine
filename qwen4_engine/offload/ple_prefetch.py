"""Stage 1 Core: 20.5B PLE (Per-Layer N-gram Embedding) Host Offload & Async Prefetcher.

Exact architectural facts from Qwen4-35B-A3B-FP8:
- The 17.9 GiB FP8 table (`ple.ple_embedding.ngram_embedding`, split across 128 shards)
  lives 100% in Host RAM (0 bytes GPU VRAM) with a single scalar `weight_scale`.
- It is injected ONLY at Layer 1 (`ple_layer_ids = [2]`), using 16 n-gram heads x 128 dim = 2048.
- Because token IDs are known BEFORE Layer 0 starts, `PLEAsyncPrefetcher.prefetch_async()`
  gathers the tiny (B, S, 16, 128) FP8 rows into a Pinned Staging Buffer on CPU and launches
  a non-blocking H2D DMA copy on a dedicated `ple_copy_stream` while Layer 0 runs on GPU.
- Before Layer 1 PLE executes, `compute_stream.wait_event(ready_event)` synchronizes with
  zero CPU stall, achieving ~100% PCIe latency hiding.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from qwen4_engine.config import Qwen4TextConfig

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class PLEHostPrefetcher:
    """Host-resident FP8 N-gram table with sync vs double-buffered async H2D prefetch."""

    def __init__(
        self,
        cfg: Qwen4TextConfig,
        host_table_fp8: torch.Tensor,          # [padded_vocab_size, 128] float8_e4m3fn on CPU
        weight_scale: torch.Tensor,            # [1] float32/bf16 on GPU
        layer_multipliers: torch.Tensor | None = None,
        ngram_heads_vocab_sizes: torch.Tensor | None = None,
        ngram_heads_offsets: torch.Tensor | None = None,
        device: str = "cuda",
        max_stage_tokens: int = 4096,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.ngram_size = cfg.ngram_size
        self.context_len = cfg.ngram_size - 1
        self.heads_per_ngram = cfg.heads_per_ngram
        self.ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram  # 16
        self.head_dim = cfg.ple_embed_dim // self.ngram_heads          # 128
        self.eos_token_id = cfg.eos_token_id

        # Keep the 17.9 GiB FP8 table in normal Host RAM as a zero-copy uint8 view
        # (PyTorch CPU `index_select` does not support float8_e4m3fn directly, but uint8 is native!)
        assert host_table_fp8.device.type == "cpu", "PLE table must stay on CPU"
        self.host_table_u8 = host_table_fp8.view(torch.uint8)
        self.weight_scale_gpu = weight_scale.to(device=self.device, dtype=torch.bfloat16)

        if layer_multipliers is not None:
            self.layer_multipliers = layer_multipliers.to(device="cpu", dtype=torch.long)
        else:
            self.layer_multipliers = _build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed)

        if ngram_heads_vocab_sizes is not None and ngram_heads_offsets is not None:
            self.head_vocab_sizes = ngram_heads_vocab_sizes.to(device="cpu", dtype=torch.long)
            self.head_offsets = ngram_heads_offsets.to(device="cpu", dtype=torch.long)
        else:
            sizes, offsets, total = [], [], 0
            for h in range(self.ngram_heads):
                s = _find_nth_prime_after(cfg.ngram_vocab_size_base - 1, h + 1)
                sizes.append(s)
                offsets.append(total)
                total += s
            self.head_vocab_sizes = torch.tensor(sizes, dtype=torch.long)
            self.head_offsets = torch.tensor(offsets, dtype=torch.long)

        # Double-buffered Pinned CPU -> GPU staging buffers (uint8 zero-copy view of FP8)
        self.max_stage_tokens = max_stage_tokens
        self.host_stage = [
            torch.empty((max_stage_tokens, self.ngram_heads, self.head_dim), dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        self.gpu_stage = [
            torch.empty((max_stage_tokens, self.ngram_heads, self.head_dim), dtype=torch.uint8, device=self.device)
            for _ in range(2)
        ]
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.ready_events = [torch.cuda.Event() for _ in range(2)]
        self._buf_idx = 0
        self._pending: tuple[int, int, int] | None = None  # (buf_idx, B, S)

        # Telemetry counters
        self.total_h2d_bytes = 0
        self.total_lookups = 0

    def _shift_right_ignore_eos_cpu(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def compute_ngram_ids_cpu(
        self,
        input_ids_cpu: torch.Tensor,          # [B, S] int64 on CPU
        prev_context_cpu: torch.Tensor | None # [B, 2] int64 on CPU or None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (ngram_ids [B, S, 16] on CPU, updated_context [B, 2] on CPU).
        Matches Qwen4MoeTextNGramEmbedding.forward bit-for-bit.
        """
        B, S = input_ids_cpu.shape
        if prev_context_cpu is None:
            prev_ctx = input_ids_cpu.new_full((B, self.context_len), self.eos_token_id)
        else:
            prev_ctx = prev_context_cpu

        token_history = torch.cat([prev_ctx, input_ids_cpu], dim=-1)
        new_ctx = token_history[:, -self.context_len :].clone()

        shifted = [self._shift_right_ignore_eos_cpu(token_history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.layer_multipliers[pos])
            h_sizes = self.head_vocab_sizes[start_idx:end_idx]
            h_offs = self.head_offsets[start_idx:end_idx]
            ids = torch.remainder(mixed.unsqueeze(-1), h_sizes.view(1, 1, -1))
            blocks.append(ids + h_offs.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -S:]
        return ngram_ids, new_ctx

    def lookup_sync(
        self,
        input_ids_cpu: torch.Tensor,
        prev_context_cpu: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Baseline synchronous path (runs inline at Layer 1 on compute stream)."""
        torch.cuda.nvtx.range_push("PLE_sync_lookup")
        B, S = input_ids_cpu.shape
        ngram_ids, new_ctx = self.compute_ngram_ids_cpu(input_ids_cpu, prev_context_cpu)
        flat_ids = ngram_ids.reshape(-1)
        rows_cpu = self.host_table_u8[flat_ids]  # [B*S*16, 128] uint8 zero-copy FP8 on CPU
        rows_gpu = rows_cpu.to(device=self.device).view(torch.float8_e4m3fn)
        out = (rows_gpu.to(torch.bfloat16) * self.weight_scale_gpu).view(B, S, self.ngram_heads * self.head_dim)
        self.total_h2d_bytes += rows_cpu.numel()
        self.total_lookups += 1
        torch.cuda.nvtx.range_pop()
        return out, new_ctx

    def prefetch_async(
        self,
        input_ids_cpu: torch.Tensor,
        prev_context_cpu: torch.Tensor | None,
    ) -> torch.Tensor:
        """Stage 1 Async Prefetch: call BEFORE Layer 0 executes on compute_stream!
        Returns updated_context_cpu immediately; GPU transfer runs concurrently on copy_stream.
        """
        torch.cuda.nvtx.range_push("PLE_async_prefetch_launch")
        B, S = input_ids_cpu.shape
        num_toks = B * S
        ngram_ids, new_ctx = self.compute_ngram_ids_cpu(input_ids_cpu, prev_context_cpu)

        if num_toks > self.max_stage_tokens:
            # Fallback for very long prefills > max_stage_tokens
            flat_ids = ngram_ids.reshape(-1)
            rows_cpu = self.host_table_u8[flat_ids].pin_memory()
            with torch.cuda.stream(self.copy_stream):
                rows_gpu = rows_cpu.to(device=self.device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.copy_stream)
            self._pending = (-1, B, S, rows_gpu, ev)
            self.total_h2d_bytes += rows_cpu.numel()
            self.total_lookups += 1
            torch.cuda.nvtx.range_pop()
            return new_ctx

        buf = self._buf_idx
        self._buf_idx ^= 1
        flat_ids = ngram_ids.reshape(-1)
        # Gather directly into Pinned host staging buffer (uint8 zero-copy FP8)
        torch.index_select(
            self.host_table_u8, 0, flat_ids, out=self.host_stage[buf][:num_toks].view(-1, self.head_dim)
        )
        with torch.cuda.stream(self.copy_stream):
            self.gpu_stage[buf][:num_toks].copy_(self.host_stage[buf][:num_toks], non_blocking=True)
            self.ready_events[buf].record(self.copy_stream)

        self._pending = (buf, B, S)
        self.total_h2d_bytes += num_toks * self.ngram_heads * self.head_dim
        self.total_lookups += 1
        torch.cuda.nvtx.range_pop()
        return new_ctx

    def consume_prefetched(self) -> torch.Tensor:
        """Call right before Layer 1 PLE projection: waits on CUDA Event (zero CPU stall!)."""
        assert self._pending is not None, "consume_prefetched() called without prefetch_async()"
        torch.cuda.nvtx.range_push("PLE_async_consume")
        cur_stream = torch.cuda.current_stream(self.device)
        if self._pending[0] == -1:
            _, B, S, rows_gpu, ev = self._pending
            cur_stream.wait_event(ev)
            out = (rows_gpu.view(torch.float8_e4m3fn).to(torch.bfloat16) * self.weight_scale_gpu).view(
                B, S, self.ngram_heads * self.head_dim
            )
        else:
            buf, B, S = self._pending
            cur_stream.wait_event(self.ready_events[buf])
            rows_gpu = self.gpu_stage[buf][: B * S].view(torch.float8_e4m3fn)
            out = (rows_gpu.to(torch.bfloat16) * self.weight_scale_gpu).view(B, S, self.ngram_heads * self.head_dim)
        self._pending = None
        torch.cuda.nvtx.range_pop()
        return out

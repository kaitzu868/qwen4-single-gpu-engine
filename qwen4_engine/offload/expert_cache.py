"""Stage 2 Core: Cross-Layer Dynamic LRU GPU Expert Slot Pool + Async Batched Miss Fetcher.

Exact Qwen4-35B-A3B-FP8 expert geometry:
- 40 layers x 256 routed experts = 10,240 experts total.
- Each expert is repacked into contiguous FP8 + FP32 block scales:
    gate_up_w : [1024, 2048] float8_e4m3fn  (2.0 MiB)
    gate_up_s : [8, 16]      float32        (512 B)
    down_w    : [2048, 512]  float8_e4m3fn  (1.0 MiB)
    down_s    : [16, 4]      float32        (256 B)
  Total per expert = 3.0007 MiB -> 10,240 experts = 30.0 GiB total.
- On RTX 5090 32GB (or 4090 24GB), we allocate `num_slots` (e.g. 512 .. 6144) shared
  across all 40 layers. Hot experts stay resident on GPU; missed experts are fetched
  in batches over PCIe 5.0 (56 GB/s -> ~55 us per 3 MiB expert!) using Pinned Host
  RAM and a dedicated `copy_stream`.
"""

from __future__ import annotations

from collections import OrderedDict
import torch


class DynamicLRUExpertPool:
    """Cross-layer shared GPU FP8 expert slot pool with O(1) LRU eviction."""

    def __init__(
        self,
        num_layers: int,
        num_experts_per_layer: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_slots: int,
        host_gate_up_w: torch.Tensor,   # [L, E, 2*I, H] float8_e4m3fn (Pinned CPU)
        host_gate_up_s: torch.Tensor,   # [L, E, 2*I//128, H//128] float32 (Pinned CPU)
        host_down_w: torch.Tensor,      # [L, E, H, I] float8_e4m3fn (Pinned CPU)
        host_down_s: torch.Tensor,      # [L, E, H//128, I//128] float32 (Pinned CPU)
        device: str = "cuda",
        miss_batch_size: int = 8,
    ):
        self.num_layers = num_layers
        self.num_experts = num_experts_per_layer
        self.hidden_size = hidden_size
        self.inter_size = moe_intermediate_size
        self.num_slots = num_slots
        self.device = torch.device(device)
        self.miss_batch_size = max(1, miss_batch_size)

        self.host_gate_up_w = host_gate_up_w
        self.host_gate_up_s = host_gate_up_s
        self.host_down_w = host_down_w
        self.host_down_s = host_down_s

        # Allocate shared GPU slot pool
        self.gpu_gate_up_w = torch.empty(
            (num_slots, 2 * moe_intermediate_size, hidden_size),
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        self.gpu_gate_up_s = torch.empty(
            (num_slots, (2 * moe_intermediate_size) // 128, hidden_size // 128),
            dtype=torch.float32,
            device=self.device,
        )
        self.gpu_down_w = torch.empty(
            (num_slots, hidden_size, moe_intermediate_size),
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        self.gpu_down_s = torch.empty(
            (num_slots, hidden_size // 128, moe_intermediate_size // 128),
            dtype=torch.float32,
            device=self.device,
        )

        # LRU state: maps (layer_idx, expert_id) -> slot_id (most recently used at end)
        self._lru: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._free_slots: list[int] = list(range(num_slots - 1, -1, -1))

        # GPU-side lookup table [L, E] -> slot_id (-1 if not resident) for Stage 3 CUDA Graph hit path!
        self.gpu_slot_table = torch.full(
            (num_layers, num_experts_per_layer), -1, dtype=torch.int32, device=self.device
        )

        # Dedicated copy stream + event for async H2D miss refill
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.refill_event = torch.cuda.Event()

        # Reusable small GPU buffer for active slot ids (top_k=8)
        self._slot_id_buf = torch.empty((32,), dtype=torch.int32, device=self.device)

        # Telemetry counters
        self.bytes_per_expert = (
            self.gpu_gate_up_w[0].numel()
            + self.gpu_down_w[0].numel()
            + (self.gpu_gate_up_s[0].numel() + self.gpu_down_s[0].numel()) * 4
        )
        self.reset_stats()

    def reset_stats(self):
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.h2d_bytes = 0
        self.refill_batches = 0

    def clear_cache(self, reset_telemetry: bool = True):
        """Resets pool in-place to a true cold state (0 resident experts, fixed GPU tensor addresses preserved)."""
        self._lru.clear()
        self._free_slots = list(range(self.num_slots - 1, -1, -1))
        self.gpu_slot_table.fill_(-1)
        if reset_telemetry:
            self.reset_stats()

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "num_slots": self.num_slots,
            "miss_batch_size": self.miss_batch_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / max(1, total),
            "evictions": self.evictions,
            "h2d_gb": self.h2d_bytes / (1024**3),
            "refill_batches": self.refill_batches,
            "resident_count": len(self._lru),
        }

    def prewarm_uniform(self):
        """Evenly pre-fills GPU slots across all 40 layers so initial steps start warm."""
        per_layer = self.num_slots // self.num_layers
        if per_layer == 0:
            return
        with torch.cuda.stream(self.copy_stream):
            for layer_idx in range(self.num_layers):
                for exp_id in range(min(per_layer, self.num_experts)):
                    if not self._free_slots:
                        break
                    slot = self._free_slots.pop()
                    key = (layer_idx, exp_id)
                    self._lru[key] = slot
                    self.gpu_slot_table[layer_idx, exp_id] = slot
                    self.gpu_gate_up_w[slot].copy_(self.host_gate_up_w[layer_idx, exp_id], non_blocking=True)
                    self.gpu_gate_up_s[slot].copy_(self.host_gate_up_s[layer_idx, exp_id], non_blocking=True)
                    self.gpu_down_w[slot].copy_(self.host_down_w[layer_idx, exp_id], non_blocking=True)
                    self.gpu_down_s[slot].copy_(self.host_down_s[layer_idx, exp_id], non_blocking=True)
        self.copy_stream.synchronize()

    def _evict_one(self, protected: set[tuple[int, int]]) -> int:
        """True O(1) eviction: iterates LRU order without copying keys and stops at first non-protected slot."""
        victim = None
        for key in self._lru:
            if key not in protected:
                victim = key
                break
        if victim is not None:
            slot = self._lru.pop(victim)
            self.gpu_slot_table[victim[0], victim[1]] = -1
            self.evictions += 1
            return slot
        raise RuntimeError(
            f"All {self.num_slots} slots are protected in the current step ({len(protected)} experts needed)!"
        )

    def fetch_experts(self, layer_idx: int, expert_ids: list[int]) -> torch.Tensor:
        """Ensures all `expert_ids` for `layer_idx` are resident on GPU and returns their int32 slot IDs on GPU.
        Uses batched async H2D copies on `copy_stream` synchronized via CUDA Event (zero CPU stall!).
        """
        torch.cuda.nvtx.range_push(f"LRU_fetch_L{layer_idx}")
        protected = {(layer_idx, eid) for eid in expert_ids}
        slots_out: list[int] = []
        miss_pairs: list[tuple[int, int]] = []  # (expert_id, assigned_slot)

        for eid in expert_ids:
            key = (layer_idx, eid)
            slot = self._lru.get(key)
            if slot is not None:
                self._lru.move_to_end(key)
                self.hits += 1
                slots_out.append(slot)
            else:
                self.misses += 1
                if self._free_slots:
                    slot = self._free_slots.pop()
                else:
                    slot = self._evict_one(protected)
                self._lru[key] = slot
                self.gpu_slot_table[layer_idx, eid] = slot
                slots_out.append(slot)
                miss_pairs.append((eid, slot))

        if miss_pairs:
            # Batched H2D transfer on dedicated copy_stream
            cur_stream = torch.cuda.current_stream(self.device)
            # Wait for compute stream before overwriting evicted slots!
            ev_before = torch.cuda.Event()
            ev_before.record(cur_stream)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(ev_before)
                bs = self.miss_batch_size
                for start in range(0, len(miss_pairs), bs):
                    chunk = miss_pairs[start : start + bs]
                    self.refill_batches += 1
                    for eid, slot in chunk:
                        self.gpu_gate_up_w[slot].copy_(self.host_gate_up_w[layer_idx, eid], non_blocking=True)
                        self.gpu_gate_up_s[slot].copy_(self.host_gate_up_s[layer_idx, eid], non_blocking=True)
                        self.gpu_down_w[slot].copy_(self.host_down_w[layer_idx, eid], non_blocking=True)
                        self.gpu_down_s[slot].copy_(self.host_down_s[layer_idx, eid], non_blocking=True)
                        self.h2d_bytes += self.bytes_per_expert
                self.refill_event.record(self.copy_stream)
            cur_stream.wait_event(self.refill_event)

        n = len(slots_out)
        if n <= self._slot_id_buf.shape[0]:
            slot_tensor = self._slot_id_buf[:n]
            slot_tensor.copy_(torch.tensor(slots_out, dtype=torch.int32), non_blocking=True)
        else:
            slot_tensor = torch.tensor(slots_out, dtype=torch.int32, device=self.device)

        torch.cuda.nvtx.range_pop()
        return slot_tensor

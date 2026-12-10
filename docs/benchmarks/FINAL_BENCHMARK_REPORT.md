# Qwen4-35B-A3B-FP8 单卡 RTX 5090 推理引擎 · 完整真机实测报告

> **测试日期**：2026-12-10  
> **硬件与软件栈**：NVIDIA GeForce RTX 5090 (31.36 GiB VRAM, Blackwell SM 12.0, 170 SMs, 1,792 GB/s GDDR7, **PCIe 5.0 x16**)，容器配额 90 GiB RAM / 25 vCPU，Ubuntu 22.04，Python 3.12.3，CUDA 12.8，`torch 2.8.0+cu128`，`triton 3.9.0`，`fla 0.6.1`，`transformers 5.27.0`，`Nsight Systems 2025.1.1`。  
> **测试模型**：官方 `Qwen/Qwen4-35B-A3B-FP8`（56.07 GiB / 33 safetensors 分片，40 层 = 30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力 + 4 路 Hyper-Connections + 256 路由 FP8 专家 top-8 + 19.07 GiB PLE 128 分片 FP8 表 + 原生 1 层 MTP）。  
> **原始数据台账**：
> - `docs/benchmarks/qwen4_stage1_to_4_results.json`（完整 48-token Stage 1–4 实测）
> - `docs/benchmarks/qwen4_nsys_run.json`（nsys 伴随运行记录）
> - `docs/benchmarks/qwen4_5090_nsys_stats.txt`（Nsight Systems Kernel + Memcpy + NVTX 统计）

---

## 1. Day-0 硬件体检与精确显存/内存账

### 1.1 PCIe 5.0 x16 H2D 带宽与双流异步重叠（`scripts/bench_pcie_h2d.py`）

| 传输块大小 | 对应业务粒度 | Pageable H2D | Pinned H2D |
|---|---|---|---|
| 16 KB | PLE Decode | 0.014 ms / 1.15 GB/s | **0.007 ms / 2.32 GB/s** |
| 256 KB | PLE Prefill | 0.028 ms / 9.24 GB/s | **0.009 ms / 27.96 GB/s** |
| 1 MB | 单专家粒度 | 0.081 ms / 13.02 GB/s | **0.023 ms / 44.64 GB/s** |
| 4 MB | 批量专家 | 0.237 ms / 17.68 GB/s | **0.079 ms / 52.92 GB/s** |
| 32 MB | Bulk Copy | 1.695 ms / 19.80 GB/s | **0.599 ms / 56.06 GB/s** |

- **Compute (`8192²` BF16 GEMM, 4.735 ms) + Copy (`64 MB` Pinned H2D, 1.191 ms)**：串行 `5.926 ms` → 双流重叠 **`4.772 ms`（硬件 DMA 重叠率 96.9%）**。

### 1.2 `Qwen/Qwen4-35B-A3B-FP8` 精确内存账（`scripts/inspect_qwen4_ckpt.py`）

| 模块 | 张量数 | 精确体积 (GiB) | 精度与放置策略 |
|---|---:|---:|---|
| 非专家主干（含 4 路 HC） | 885 | **5.23** | BF16，常驻 GPU |
| 256 路由专家（40 层 × 256，单专家 3.00 MiB） | 61,440 | **30.01** | FP8 `[128,128]` 块量化，Host Pinned 全量副本 + GPU 动态 LRU 槽池 |
| PLE / Engram（128 分片 × `[1250028, 128]`） | 138 | **19.11** | FP8 全局 scale，常驻 Host RAM（0 显存）+ 独立 Copy Stream 跨层预取 |
| 原生 1 层 MTP（含 256 FP8 专家） | 1,565 | **0.85** | 常驻 GPU（100% 命中） |
| Vision Tower（纯文本引擎跳过） | 333 | ~~0.83~~ | 跳过加载 |
| **文本引擎总计** | **64,028** | **55.19** | 宿主机内存需求 ~49.12 GiB / 90 GiB 容器配额 |

---

## 2. 自定义 Blackwell SM120 Triton FP8 `[128, 128]` MoE 算子微基准

测试配置：单层 8 个激活 FP8 专家（`gate_up [1024, 2048]` + SwiGLU + `down [2048, 512]` + top-8 归约，总权重 24 MiB），带 **128 MB L2 Flush**（> RTX 5090 96 MB L2）测真实冷 HBM 带宽：

| 实现版本 | 数值余弦相似度 | 单层延迟 (μs) | 加速比 | 有效 HBM 带宽 |
|---|---:|---:|---:|---:|
| PyTorch BF16 反量化 + `F.linear` | 1.000000 (ref) | 1,415.5 | 1.00× | — |
| Triton FP8 v0（分离 SwiGLU + 串行 Down） | 0.999977 | 94.9 | 14.92× | 265.2 GB/s |
| Triton FP8 v2 Eager（融合 Gate+Up+SwiGLU + 2D 专家并行 Down） | 0.999982 | 58.7 | 24.10× | 428.5 GB/s |
| **Triton FP8 v2 Graph（128 MB L2 Flush 真实冷访存）** | **0.999982** | **34.8** | **40.66×** | **722.8 GB/s（40.3% GDDR7 峰值）** |
| Triton FP8 v2 Graph（L2-hot 上界，无 Flush） | 0.999982 | 14.4 | — | 1,751.3 GB/s（96 MB L2 驻留） |

- `nsys` 真实全链路统计（2,775 次调用）：`_fp8_fused_gate_up_swiglu_kernel` 中位 **11.87 μs**，`_fp8_down_expert_parallel_kernel` 中位 **6.43 μs**，`_reduce_experts_f32_to_bf16_kernel` 中位 **0.83 μs**（合计 **19.13 μs/层**）。

---

## 3. Stage 1–4 端到端实测结果汇总（Prompt 22 tok，生成 48 tok）

### 3.1 Stage 1：19.07 GiB PLE Host Offload 与异步预取 A/B

- **显存收益**：将 19.07 GiB FP8 N-gram 表完全保留在宿主机 RAM（零显存占用），零拷贝 `uint8` Gather + Pinned Staging Buffer 仅占 8 MiB；
- **数值一致性**：PLE 同步 vs 异步预取 **48/48 Token 100% Bit-Exact 一致**；
- **延迟隐藏实锤**：
  - 48-token 全程（6144 槽）：`TTFT 636.72 → 608.97 ms`，`TPOT 66.12 → 64.88 ms/tok`；
  - `S=2048` 长 Prefill（4 MiB PLE H2D，nsys 运行）：`L0 + L1.PLE` 同步 `101.71 ms` → 异步 **`97.60 ms`（节省 4.11 ms）**；
  - `nsys NVTX` 统计：`:PLE_sync_lookup` 平均 `2.255 ms`，`:PLE_async_consume` 中位仅 **`70.7 μs`**，H2D 几乎完全隐藏在 Layer 0 GPU 计算之下。

### 3.2 Stage 2：跨层动态 LRU 专家槽池扫描（256 路由专家，40 层共享）

| 专家槽位 (`num_slots`) | GPU 显存占用 (GiB) | 专家命中率 | 全程权重 H2D (GB) | Eager TPOT (ms/tok) | Eager 速度 (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **1,024** | 8.29 | 51.4% | 25.11 | 87.54 | 11.42 |
| **2,048** | 11.29 | 65.5% | 17.82 | 86.17 | 11.61 |
| **4,096** | 17.29 | 84.0% | 8.28 | 79.17 | 12.63 |
| **6,144** | **23.29** | **89.2%** | **5.57（-77.8%）** | **74.06** | **13.50** |

### 3.3 Stage 3 & Stage 4：分段 CUDA Graph + 原生 MTP 2-Pos 并行验证与回滚（6,144 槽热池）

| 推理路径 | 捕获 Graph 数 | 每层回传 CPU | 目标前向次数 | TPOT (ms/tok) | 端到端速度 (tok/s) | 相对 Eager 加速 |
|---|---:|---:|---:|---:|---:|---:|
| **Eager Decode**（热池，100% 命中） | 0 | — | 48 | 65.85 | 15.19 | 1.00× |
| **Stage 3：1-Pos 分段 CUDA Graph**（Pre-Router + GPU 查槽 + MoE Graph） | 82 | **64 B/层** | 48 | **14.97** | **66.81** | **4.40×** |
| **Stage 4：原生 1 层 MTP + 2-Pos 分段 Graph + GDN/QSA/PLE 回滚** | 82 (2-pos) | 128 B/层 | **27（-43.8%）** | **12.72** | **78.60** | **5.18×**（1.18× vs Graph） |

- **MTP 接受率**：21 accepts / 5 rejects = **80.8%**（前向验证次数由 48 降至 27）；
- **Nsight Systems 证据**：
  - `[CUDA memcpy Device-to-Host]` 中位仅 **0.352 μs（352 ns）**，占全部 MemOps 时间仅 **0.3%**；
  - `fused_recurrent_gated_delta_rule_fwd_kernel`（`fla 0.6.1 + triton 3.9.0`）中位 **3.26 μs**；
  - `:Graph_decode_step`（1 tok）中位 `19.94 ms` vs `:Graph_2pos_MTP_verify`（2 tok）中位 `19.75 ms`（nsys 追踪态下），证实双位置并行验证耗时几乎与单位置持平！

---

## 4. 诚实边界说明（面试必答）

1. **Token 7 的 BF16 近乎平票现象**：在 48-token 实测中，Eager 输出 `"what specific problem each solves, and how they work together..."`，Segmented Graph 输出 `"what specific problem each solves, and what the combined effect is..."`（前 7 个 token 完全一致，第 7 步为 `how` vs `what` 的 BF16 近乎平票，由 Flash/Unmasked SDPA 与 Masked-2048 SDPA、以及 cuBLAS `M=1` vs `M=2` 累加顺序 ~1e-3 舍入差触发；两路输出均完全通顺，且合成全链路回归测试已验证 GDN/QSA/PLE 回滚 `max_err = 0.0` Bit-Exact）。
2. **当前 Stage 3/4 覆盖单请求 Decode（`max_seq_len <= 2048`）**：大于 2048 上下文时的稀疏 QSA Indexer 分桶入图与多并发连续组批已预留接口，可作为下一阶段演进方向。

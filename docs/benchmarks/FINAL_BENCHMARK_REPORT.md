# Qwen4-35B-A3B-FP8 单卡 RTX 5090 推理引擎 · 完整真机实测报告（V2）

> **测试日期**：2026-12-10  
> **硬件与软件栈**：NVIDIA GeForce RTX 5090 (31.36 GiB VRAM, Blackwell SM 12.0, 170 SMs, 1,792 GB/s GDDR7, **PCIe 5.0 x16**)，容器配额 90 GiB RAM / 25 vCPU，Ubuntu 22.04，Python 3.12.3，CUDA 12.8，`torch 2.8.0+cu128`，`triton 3.9.0`，`fla 0.6.1`，`transformers 5.27.0`，`Nsight Systems 2025.1.1`。  
> **测试模型**：官方 `Qwen/Qwen4-35B-A3B-FP8`（56.07 GiB / 33 safetensors 分片，40 层 = 30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力 + 4 路 Hyper-Connections + 256 路由 FP8 专家 top-8 + 19.07 GiB PLE 128 分片 FP8 表 + 原生 1 层 MTP）。  
> **原始数据台账**：
> - `docs/benchmarks/qwen4_stage1_to_4_results.json`（完整 48-token Stage 1–4 V2 实测）
> - `docs/benchmarks/fp8_moe_v3_tune.json`（128 MB L2 Flush SM120 网格调优台账）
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
| 原生 1 层 MTP（含 256 FP8 专家） | 1,565 | **0.85** | 常驻 GPU（100% 命中）+ 单图 1-tok/2-tok CUDA Graph |
| Vision Tower（纯文本引擎跳过） | 333 | ~~0.83~~ | 跳过加载 |
| **文本引擎总计** | **64,028** | **55.19** | 宿主机内存需求 ~49.12 GiB / 90 GiB 容器配额 |

---

## 2. 自定义 Blackwell SM120 Triton 算子演进（FP8 MoE v0 → v4 + 融合 RMSNorm/HC）

测试配置：单层 8 个激活 FP8 专家（`gate_up [1024, 2048]` + SwiGLU + `down [2048, 512]` + top-8 归约，总权重 24 MiB），带 **128 MB L2 Flush**（> RTX 5090 96 MB L2）测真实冷 GDDR7 带宽：

| 实现版本 | 数值余弦相似度 | 单层延迟 (μs) | 加速比 | 有效冷 HBM 带宽 |
|---|---:|---:|---:|---:|
| PyTorch BF16 反量化 + `F.linear` | 1.000000 (ref) | 1,427.0 | 1.00× | — |
| Triton FP8 v0（分离 SwiGLU + 串行 Down） | 0.999977 | 94.9 | 15.04× | 265.2 GB/s (14.8%) |
| Triton FP8 v2（融合 SwiGLU + 2D Down, Graph Cold） | 0.999982 | 34.8 | 41.01× | 722.8 GB/s (40.3%) |
| Triton FP8 v3（标量 Scale + `BN=8, nw=8, ns=3`） | 0.999983 | 28.7 | 49.72× | 877.9 GB/s (49.0%) |
| **Triton FP8 v4（双块 `BK=256` 展开 + 标量 Scale + `ns=4`）** | **0.999982** | **24.6** | **58.07×** | **1,024.0 GB/s（57.1% 峰值）** |
| Triton FP8 v4（L2-hot 上界，无 Flush） | 0.999982 | 12.3 | — | 2,040.9 GB/s（96 MB L2 驻留） |

- **自研融合小算子 (`qwen4_engine/kernels/fused_ops.py`) `nsys` 实测中位耗时**：
  - `_rmsnorm_1pw_kernel`（8,977 次）：**1.22 μs**（替代 PyTorch 6-kernel 分散执行）
  - `_hc_mix_mean_4stream_kernel`（6,185 次）：**0.90 μs**（4 路 HC 门控加权均值单核融合）
  - `_hc_inject_add_4stream_kernel`（6,106 次）：**1.25 μs**（4 路 HC 残差原地注入，零中间拷贝）
  - `_fp8_fused_gate_up_swiglu_kernel`（2,722 次）：**11.39 μs**，`_fp8_down_expert_parallel_kernel`：**6.62 μs**，`_reduce_experts_f32_to_bf16_kernel`：**0.83 μs**（合计 **18.84 μs/层**）。

---

## 3. Stage 1–4 端到端实测结果汇总（Prompt 22 tok，生成 48 tok）

### 3.1 Stage 1：19.07 GiB PLE Host Offload 与异步预取 A/B

- **显存收益**：将 19.07 GiB FP8 N-gram 表完全保留在宿主机 RAM（零显存占用），零拷贝 `uint8` Gather + Pinned 双缓冲仅占 8 MiB；
- **数值一致性**：PLE 同步 vs 异步预取 **48/48 Token 100% Bit-Exact 一致**；
- **`nsys NVTX` 证据**：`:PLE_sync_lookup` 平均 `1.683 ms`，`:PLE_async_consume` 中位 **`88.5 μs`**（V1 中位 `70.7 μs`），Decode 路径将 `prefetch_async` 挪至 `seg_a_graphs[0].replay()` 发射后、同步前执行，与 Layer 0 GPU 计算重叠；
- **实验边界发现（反面消融记录）**：针对 `S=2048`（4 MiB）长 Prefill 尝试过 Python `ThreadPoolExecutor` 后台 gather，实测因 PyTorch C++ `index_select` OpenMP 线程池与主线程 Eager GPU 发射存在 GIL/上下文锁竞争反而变慢（63.4 → 94.3 ms），故回退为无线程锁争用的内联异步拷贝。

### 3.2 Stage 2：跨层动态 LRU 专家槽池扫描（真 O(1) 驱逐，40 层共享 256 专家）

| 专家槽位 (`num_slots`) | GPU 显存占用 (GiB) | 专家命中率 | 全程权重 H2D (GB) | Eager TPOT (ms/tok) | Eager 速度 (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **1,024** | 8.29 | 53.2% | 24.19 | 79.18 | 12.63 |
| **2,048** | 11.29 | 66.7% | 17.18 | 71.25 | 14.03 |
| **4,096** | 17.29 | 84.1% | 8.19 | 67.03 | 14.92 |
| **6,144** | **23.29** | **89.3%** | **5.53（-77.1%）** | **66.85** | **14.96** |

### 3.3 Stage 3 & Stage 4：V1 → V2 端到端优化消融（6,144 槽热池）

| 推理路径 | 关键优化项 | 目标前向 | TPOT (ms/tok) | 端到端速度 (tok/s) | 相对 Eager 加速 |
|---|---|---:|---:|---:|---:|
| **Eager Decode (V2)** | 融合 Triton RMSNorm/HC + `enable_gqa=True` | 48 | 63.55 | 15.73 | 1.00× |
| **Stage 3 V1（1-Pos 分段 Graph）** | 82 图 + 64 B/层 D2H | 48 | 14.97 | 66.81 | 4.40× |
| **Stage 3 V2（1-Pos 分段 Graph）** | + QSA 零拷贝 GQA（省 320 MiB/tok）+ 外提 Mask/RoPE + 融合 HC/RMSNorm + FP8 v4 | 48 | **10.82** | **92.39** | **5.87×**（+38.3% vs V1） |
| **Stage 4 V1（MTP Eager + 2-Pos Graph）** | 原生 1 层 MTP（Eager 草稿）+ 82 双位置图 | 27 (-43.8%) | 12.72 | 78.60 | 5.18× |
| **Stage 4 V2（单图 MTP + 2-Pos Graph）** | **+ `MTPGraphRunner` 单图草稿（1.09–1.18 ms）+ 2-Tok 批量 FP8 核 + 零分配回滚** | **27 (-43.8%)** | **9.92** | **100.85** | **6.41×**（峰值 113.14 tok/s） |

- **MTP 接受率**：21 accepts / 5 rejects = **80.8%**；
- **Nsight Systems V2 实锤**：
  - `[CUDA memcpy Device-to-Host]` 中位仅 **0.352 μs（352 ns）**，占 MemOps 时间仅 **0.3%**；
  - `:Graph_decode_step`（nsys 追踪态）中位由 V1 `19.94 ms` 降至 **`12.46 ms`**；
  - `:MTP_graph_draft_2tok` 中位 **`1.18 ms`**、`:MTP_graph_draft_1tok` 中位 **`1.09 ms`**（此前 Eager 草稿约 ~7 ms）。

---

## 4. 诚实边界说明（面试必答）

1. **BF16 极近乎平票分叉**：在 48-token 实测中，V2 分段 Graph 输出与官方 `transformers` 基线前 29 个 token 完全一致（`" what specific problem each solves, and how they work together..."`），Eager 路径在 Token 1 出现 `" specific"` vs `" problem"` 近乎平票（融合 RMSNorm / SDPA 累加顺序 ~1e-4 舍入差触发）；全链路合成回归测试已验证 Stage 3 Graph vs Eager 100% Token-Exact、Stage 4 GDN/QSA/PLE 回滚 `max_err = 0.0` Bit-Exact。
2. **硬件 PMU 限制与当前覆盖范围**：云容器未开放 `ncu` 硬件性能计数器权限（`ERR_NVGPUCTRPERM`），故算子带宽以 **128 MB L2 Flush 真冷访存基准** + **`nsys` 真机时间线** 双重交叉验证；当前 Stage 3/4 覆盖单请求 Decode（`max_seq_len <= 2048`），多并发连续组批与 `>2048` 稀疏 QSA 索引入图作为下一阶段演进方向。

# Qwen4-35B-A3B-FP8 单卡 RTX 5090 推理引擎 · 完整真机实测报告（V3 / V3.1）

> **测试日期**：2026-12-10 至 2026-12-26  
> **硬件与软件栈**：NVIDIA GeForce RTX 5090 (31.36 GiB VRAM, Blackwell SM 12.0, 170 SMs, 1,792 GB/s 标称 GDDR7 / **1,579.5 GB/s** 256 MB 实测纯流式读天花板, **PCIe 5.0 x16**)，容器配额 90 GiB RAM / 25 vCPU，Ubuntu 22.04，Python 3.12.3，CUDA 12.8，`torch 2.8.0+cu128`，`triton 3.9.0`，`fla 0.6.1`，`transformers 5.27.0`，`Nsight Systems 2025.1.1`。  
> **测试模型**：官方 `Qwen/Qwen4-35B-A3B-FP8`（56.07 GiB / 33 safetensors 分片，40 层 = 30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力 + 4 路 Hyper-Connections + 256 路由 FP8 专家 top-8 + 19.07 GiB PLE 128 分片 FP8 表 + 原生 1 层 MTP）。  
> **原始数据台账**：
> - `docs/benchmarks/cuda_vs_triton_fp8_results.json`（PyTorch vs Triton v4 vs 原生 CUDA C++ 192 MiB 亚微秒真冷 GDDR7 显存对比）
> - `docs/benchmarks/qwen4_stage1_to_4_results.json`（完整 48-token Stage 1–4 V3 实测）
> - `docs/benchmarks/v3_1_validation_results.json`（V3.1 合成回滚、5 领域四档缓存态、上下文阶梯、2049 稀疏 QSA 与热态耗时拆解）
> - `docs/benchmarks/v3_1_en_layer_bisect.txt`（真实 35B 40 层逐层二分与 Layer 16 路由翻转原始日志）
> - `docs/benchmarks/fp8_moe_v3_tune.json`（Triton SM120 网格调优台账）
> - `docs/benchmarks/qwen4_nsys_run.json` & `docs/benchmarks/qwen4_5090_nsys_stats.txt`（Nsight Systems Kernel + Memcpy + NVTX 统计）

---

## 1. Day-0 硬件体检与精确显存/内存账

### 1.1 PCIe 5.0 x16 H2D 与 GDDR7 物理带宽天花板

| 硬件子系统 | 测量项 | 实测结果 | 工具 |
|---|---|---:|---|
| **PCIe 5.0 x16** | Pinned H2D 峰值（32 MB）/ Compute+Copy DMA 重叠 | **56.06 GB/s** / **96.9%** | `scripts/bench_pcie_h2d.py` |
| **GDDR7 读天花板** | 25.17 MB 单次流式读 / 256 MB 持续流式读 (`ld.global.cs.v4.u32`) | **1,229.1 GB/s (20.48 μs)** / **1,579.5 GB/s** | `probe_gddr7_read_bw` (`fp8_moe_cuda.cu`) |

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

## 2. Blackwell SM120 FP8 `[128, 128]` MoE 算子全栈演进（PyTorch → Triton v4 → 原生 CUDA C++）

测试配置：单层 8 个激活 FP8 专家（25.17 MB 权重 + scales）。为彻底消除 RTX 5090 **96 MB L2 驻留** 及单次 `cudaEvent` `2.048 μs` 量化误差，采用 **128 MB L2 Flush + 8 组互不重叠专家（192 MiB > 96 MB L2）** 测亚微秒级真实冷 GDDR7 显存性能：

| 实现版本 | 精度（cos / 相对 Triton 最大误差） | 192 MiB 真冷延迟 (μs) | 真冷有效带宽 | 占标称峰值 / 实测天花板 | 2-Tok 冷延迟 (μs) | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| PyTorch BF16 反量化 + `F.linear` | 1.000000 (ref) | 1,541.63 | — | — | — | 1.00× |
| Triton FP8 v0（分离 SwiGLU + 串行 Down） | 0.999977 | 94.90 | 265.2 GB/s | 14.8% / 16.8% | — | 16.24× |
| Triton FP8 v2（融合 SwiGLU + 2D Down） | 0.999982 | 34.80 | 722.8 GB/s | 40.3% / 45.8% | — | 44.30× |
| Triton FP8 v4（双块 `BK=256` + 标量 Scale） | 0.999983 | 19.97 | 1,260.6 GB/s | 70.3% / 79.8% | 40.96 | 77.21× |
| **原生 CUDA C++ 2-Kernel 融合 (`fp8_moe_cuda.cu`)** | **0.999983 (`max_err=0.0`)** | **19.46** | **1,293.8 GB/s** | **72.2% / 81.9%** | **32.77 (+25%)** | **79.24×** |

- **原生 CUDA C++ 核关键微架构优化历程**（`qwen4_engine/kernels/csrc/fp8_moe_cuda.cu`）：
  1. **消除 16 路 Shared Memory Bank Conflict**：初版在 `smem_x` / `smem_inter` 按 `lane * 16` 步长取 `float4` 导致偶数 lane 撞 Bank 0、奇数 lane 撞 Bank 16；重构为零 SMEM、零 `__syncthreads()`，让 4 KB `x` 与 8 KB `inter` 100% 驻留 SM120 的 128 KB L1 Cache 并用 `uint4`（8×BF16）向量加载；
  2. **`ld.global.L1::evict_first.v4.u32` 精准缓存控制**：单线程 128-bit 合并加载 16 个 FP8 权重（1 Warp = 512 B = 恰好 4 个 `[128]` 量化块），绕开 L1 保护激活向量同时保留 96 MB L2 给 2-Tok MTP 共享专家复用，2-Tok 延迟从 Triton v4 的 `40.96 μs` 降至 **`32.77 μs`（+25%）**；
  3. **2-Kernel 融合架构**：将 `down_proj` 与确定性 top-8 归约合为单核（消除第 3 个归约核与全部 `partial_buf` 全局访存），结合 `pybind11` 将 Eager 启动开销从 `59.1 μs` 压至 **`16.1 μs`**，L2-hot 上界达 **`10.3 μs`（2,448.9 GB/s）**。
- **自研融合小算子 (`qwen4_engine/kernels/fused_ops.py`) `nsys` 实测中位耗时**：`_rmsnorm_1pw` **1.22 μs**、`_hc_mix_mean_4stream` **0.90 μs**、`_hc_inject_add_4stream` **1.25 μs**。

---

## 3. Stage 1–4 端到端实测结果汇总（Prompt 22 tok，生成 48 tok）

### 3.1 Stage 1：19.07 GiB PLE Host Offload 与异步预取 A/B
- **零显存占用 & 100% Bit-Exact**：19.07 GiB FP8 N-gram 表常驻 Host RAM，48-token 同步 vs 异步 **100% Bit-Exact**；`nsys NVTX` 实测 `:PLE_sync_lookup` 平均 `1.683 ms` → `:PLE_async_consume` 中位 **`88.5 μs`**；
- **反面消融记录**：尝试过 Python `ThreadPoolExecutor` 后台 gather 加速 `S=2048` 长 Prefill，实测引发 PyTorch OpenMP 与主线程 GIL/CUDA 上下文锁竞争反而变慢，已果断回退为无线程争用的内联异步预取。

### 3.2 Stage 2：跨层动态 LRU 专家槽池扫描（真 O(1) 驱逐，40 层共享 256 专家）

| 专家槽位 (`num_slots`) | GPU 显存占用 (GiB) | 专家命中率 | 全程权重 H2D (GB) | Eager TPOT (ms/tok) | Eager 速度 (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **1,024** | 8.29 | 53.1% | 24.22 | 78.75 | 12.70 |
| **2,048** | 11.29 | 66.7% | 17.21 | 69.12 | 14.47 |
| **4,096** | 17.29 | 84.1% | 8.20 | 62.57 | 15.98 |
| **6,144** | **23.29** | **89.3%** | **5.53（-77.2%）** | **64.31** | **15.55** |

### 3.3 Stage 3 & Stage 4：V1 → V2 → V3 端到端优化消融（6,144 槽热池）

| 推理路径 | 关键优化项 | 目标前向 | TPOT (ms/tok) | 端到端速度 (tok/s) | 相对 Eager 加速 |
|---|---|---:|---:|---:|---:|
| **Eager Decode (V3)** | 融合 Triton RMSNorm/HC + 零拷贝 GQA + 原生 CUDA C++ FP8 核 | 48 | 58.31 | 17.15 | 1.00× |
| **Stage 3 V1（1-Pos 分段 Graph）** | 82 图 + 64 B/层 D2H + Triton FP8 v2 | 48 | 14.97 | 66.81 | 4.40× |
| **Stage 3 V2/V3（1-Pos 分段 Graph）** | + 零拷贝 GQA（省 320 MiB/tok）+ 外提 Mask/RoPE + 融合 HC/RMSNorm + CUDA C++ FP8 核 | 48 | **10.94** | **91.40** | **5.33×**（vs V3 Eager） |
| **Stage 4 V1（MTP Eager + 2-Pos Graph）** | 原生 1 层 MTP（Eager 草稿）+ 82 双位置图 | 27 (-43.8%) | 12.72 | 78.60 | 5.18× |
| **Stage 4 V2（单图 MTP + Triton v4）** | + `MTPGraphRunner` 单图草稿（1.09–1.18 ms）+ 2-Tok Triton v4 | 27 (-43.8%) | 9.92 | 100.85 | 6.41× |
| **Stage 4 V3（单图 MTP + 原生 CUDA C++ 核）** | **+ 原生 CUDA C++ 2-Kernel 融合 FP8 核（2-Tok `32.77 μs`，+25% vs Triton）** | **27 (-43.8%)** | **8.86** | **112.86** | **6.58×**（1.23× vs Graph） |

- **MTP 接受率**：21 accepts / 5 rejects = **80.8%**；`nsys` D2H 64 B/层中位 **352 ns（0.3% MemOps）**，单图 MTP 草稿中位 **1.09–1.18 ms**。

![RTX 5090 Nsight Systems CUDA Graph 时间线](../charts/fig5_nsys_gpu_timeline.png)

---

## 4. 诚实边界说明（面试必答）

1. **BF16 近乎平票分叉**：V2/V3 分段 Graph 输出与官方 `transformers` 基线前 29 个 token 完全一致，Eager 路径在 Token 1 出现 `" specific"` vs `" problem"` 近乎平票；合成全链路回归测试已验证 Stage 3 Graph vs Eager 100% Token-Exact、Stage 4 GDN/QSA/PLE 回滚 `max_err = 0.0` Bit-Exact。
2. **容器 PMU 权限与后续方向**：云容器未放开 `ncu` 硬件性能计数器（`ERR_NVGPUCTRPERM`），算子以 **256 MB 硬件流式探针 + 192 MiB 亚微秒真冷 GDDR7 + `nsys` 全链路时间线** 交叉验证；多并发连续组批（`B=1..16`）、主干低比特量化、C++ 调度协调器与 `>2048` 稀疏 QSA 入图作为下一步演进方向。

---

## 5. V3.1 全面正确性与多场景真实负载补测（2026-12-26，RTX 5090）

> **原始数据台账**：`docs/benchmarks/v3_1_validation_results.json`（commit `559cc38`，由 `scripts/run_v3_1_validation.py --with-breakdown --resume` 一键产出，6,144 槽池）。

### 5.1 正确性与边界测试闭环

| 验证项 | 测试脚本与路径 | RTX 5090 实测结果 |
|---|---|---|
| CPU V3.1 正确性单测（6 项） | `tests/test_v3_1_correctness.py` | **PASS**（QSA 哨兵列防索引 0 冲突、2047/2048/2049 边界、`verify_alignment` 严格判错、Graph/MTP 越界保护、`clear_cache()`） |
| 真实 CUDA Graph MTP 回滚（4 种模式 + 零污染） | `tests/test_full_pipeline_synthetic.py` | **PASS**（`force_accept`、`force_reject`、`consecutive_reject`、`alternating_accept_reject` 逐层 GDN/QSA/PLE 状态与 logits 余弦 `0.99988–0.99993`；零污染隔离 **`max_err = 0.0`** Bit-Exact） |
| 真实 35B 超 2048 稀疏 QSA 路径 | `stage_qsa_over_2048`（`len=2049` + 4 步解码） | **PASS**（`all_logits_finite = true`，显存峰值 `25.28 GiB`，Prefill `4,856 ms`，输出连贯 `' The key single-GPU'`） |

### 5.2 真实 35B 上 1-Pos Graph 与 2-Pos MTP 首次分叉的 40 层二分归因

在 6 条 Prompt（原 V3 Prompt + 中、英、代码、数学、问答，各生成 128 token）上直接抓取第 1 步（回滚发生前）的 `1-pos` 与 `2-pos` logits（原始二分脚本见 `scripts/bisect_mtp_layers.py`，原始 40 层日志见 `docs/benchmarks/v3_1_en_layer_bisect.txt`）：
- **6 条真实 128-token 样本边界声明**：6 条样本的首次分叉分别出现在索引 `1`（orig_v3）、`2`（en）、`7`（qa）、`15`（zh）、`29`（code）、`64`（math），`exact_match_count = 0/6`。因此，**本引擎当前定位为面向单卡低延迟的近似贪心投机加速，尚不宣称真实 35B 全长严格无损投机解码**。
- **原 V3 Prompt (`orig_v3`)**：Step 1 的 Graph Top-1（`3050`, `20.75`）与 Top-2（`3377`, `20.625`）间隔仅 **`0.125`**（1 个 BF16 ULP）。
- **`en` 40 层逐层二分定位**：`PLE pos0` 误差严格为 **`0.000000`**；`L00` 到 `L14` 连续 15 层隐藏状态余弦保持在 **`0.99999 → 0.99990`**（最大误差 `0.00146 → 0.01172`）且每层 Top-8 路由专家集合完全一致；在 **Layer 16**，cuBLAS `M=2` GEMM 与 `M=1` GEMV 仅 `0.0117` 的 BF16 归约差使 256 选 8 路由的第 8 名专家从 `#212` 翻为 `#197`，随后在更深层逐级引发离散专家切换（`L17: #209→#177`、`L19: #10→#181` 等），最终放大至 `FINAL logits cos = 0.9157`。结合 4 层合成真机零污染回归（`max_err = 0.0`）与上述 40 层二分证据，当前强证据指向细粒度 MoE 在 `M=2` 与 `M=1` 间的 **BF16 Batch-Invariance 路由敏感性**（而非回滚状态污染）。

![40 层逐层二分与 Layer 16 MoE 路由翻转](../charts/fig3_layer16_moe_routing_bisect.png)

### 5.3 5 领域 4 种缓存态真实吞吐（6,144 槽，生成 128 token，拆分 Decode 统计）

| 缓存场景（5 领域：中、英、代码、数学、问答） | Graph P50 (tok/s) | Graph 区间 (tok/s) | Graph Decode 命中率 P50 | MTP P50 (tok/s) | MTP 区间 (tok/s) | MTP Decode 命中率 P50 | MTP 接受率 P50 |
|---|---:|---|---:|---:|---|---:|---:|
| **`cold_empty`**（每请求前空池清空） | **68.75** | 43.12–71.20 | 93.84% | **73.11** | 35.28–78.25 | 94.08% | 76.39% |
| **`uniform_prewarm`**（每请求前均匀预热） | **67.02** | 64.21–75.60 | 95.91% | **75.67** | 36.30–86.10 | 96.09% | 76.39% |
| **`cross_domain_stream`**（跨领域 7 请求连续流） | **80.49** | **78.44–83.02** | **97.32%** | **93.05** | **87.53–96.71** | **97.26%** | **76.39%** |
| **`warm_repeat`**（同 Prompt 热复现） | **81.74** | 53.82–88.27 | 100.00% | **91.69** | 69.11–106.84 | 99.08% | 76.39% |

> 注：实验运行于共享宿主机云容器，个别样本受宿主机瞬时 CPU 或 PCIe 争用影响出现单次下探（35–54 tok/s），因此同时汇报 P50 与完整区间；稳态短序列热池峰值仍为 `112.86 tok/s`。

![5 领域缓存态吞吐与跨领域连续流](../charts/fig2_cache_modes_and_cross_domain.png)

### 5.4 上下文长度阶梯测试（均匀预热，生成 128 token）

| Prompt 长度 | Eager (tok/s) | Graph TTFT (ms) | Graph TPOT (ms) | Graph (tok/s) | MTP TPOT (ms) | MTP (tok/s) | MTP 接受率 | 峰值显存 (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128** | 12.54 | 2,174.4 | 13.71 | 72.93 | **10.12** | **98.77** | 76.4% | 24.42 |
| **512** | 9.89 | 3,615.1 | 14.58 | 68.59 | 12.57 | 79.58 | 76.4% | 24.48 |
| **1024** | 11.40 | 3,336.3 | 14.17 | 70.56 | **10.76** | **92.96** | 84.1% | 24.63 |
| **1536** | 20.56 | 2,150.0 | **13.10** | **76.34** | 14.34 | 69.76 | 91.0% | 24.66 |

### 5.5 热态单 Token 关键路径耗时分解（1-Pos Graph，16 步均值）

| 阶段模块 | 耗时 (ms/tok) | 占 1-Pos 合计比例 | 说明 |
|---|---:|---:|---|
| **`seg_a`（40 层主干）** | **9.541** | **75.5%** | GDN + QSA + 4 路 HC + 共享专家 + 路由（最大瓶颈） |
| **`seg_b`（40 层 FP8 路由 MoE）** | 1.209 | 9.6% | 原生 CUDA C++ 双核融合 FP8 MoE + HC 注入 |
| **`sync_and_lru`（40 次同步与查表）** | 1.038 | 8.2% | 40 层 `cur_stream.synchronize()` + Python LRU 更新 |
| **`head`（LM Head）** | 0.660 | 5.2% | 终层 HC 混合 + `lm_head` + argmax |
| **`ple_consume` + `embed`** | 0.184 | 1.5% | PLE 异步消费（0.122 ms）+ Embedding（0.062 ms） |
| **1-Pos 拆解合计 / 未插桩基线** | **12.633 / 14.30** | 100.0% | 另测单图 `mtp_draft_1tok` 为 **`1.026 ms`** |

- **实测瓶颈洞察**：热池场景下最大开销已不在 FP8 路由 MoE（1.21 ms）或热命中同步（1.04 ms），而在 `seg_a` 内的 BF16 主干算子（9.54 ms），直接指明后续 V4 收益最大的方向是主干层低比特量化与 GDN 深度融合。

![热态关键路径拆解与上下文长度阶梯](../charts/fig4_breakdown_and_context_ladder.png)

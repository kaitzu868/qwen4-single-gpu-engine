# Qwen4-35B-A3B 单卡异构推理引擎 · 系统架构说明

本文档对应仓库当前 V3.1 实际代码实现，说明 55.19 GiB 纯文本权重在单张 31.36 GiB RTX 5090 上的显存分级、算子设计、82 段 CUDA Graph 与单图 MTP 运行时，以及当前已知边界。

![Qwen4-35B-A3B 单卡异构推理引擎架构全景](charts/fig1_system_architecture.png)

---

## 1. 模块映射

| 模块 | 路径 | 职责 |
|---|---|---|
| 模型配置与权重加载 | `qwen4_engine/config.py`、`qwen4_engine/weights/loader.py` | 解析 40 层混合架构配置（30 层 GDN + 10 层 QSA + 4 路 HC + PLE + MTP），跳过 Vision Tower，单块预分配 19.07 GiB PLE 避免加载双倍内存峰值 |
| PLE 主机异步预取 | `qwen4_engine/offload/ple_prefetch.py` | 19.11 GiB PLE 常驻主机内存（0 常驻显存），以零拷贝 `uint8` 视图在 CPU 侧 gather 进 8 MiB 双缓冲锁页暂存区，由独立 `ple_copy_stream` 在 Layer 0 期间异步拷贝上卡 |
| 跨层动态 LRU 专家池 | `qwen4_engine/offload/expert_cache.py` | 将 30.01 GiB 路由专家重排为每专家 3.00 MiB 连续锁页内存，40 层共享 6,144 GPU 槽位，O(1) `OrderedDict` 驱逐、激活槽保护、40 KB `[40, 256]` GPU 槽表及支持 Graph 的原地 `clear_cache()` |
| 原生 CUDA C++ 与 Triton 算子 | `qwen4_engine/kernels/csrc/fp8_moe_cuda.cu`、`cuda_fp8_moe.py`、`fp8_moe.py`、`fused_ops.py` | 原生 CUDA C++ 双核融合 FP8 `[128, 128]` MoE（支持 1-tok 与 2-tok）、Triton FP8 回退核、以及融合 RMSNorm 与 4 路 Hyper-Connections 小核 |
| 混合层与原生 MTP | `qwen4_engine/layers/primitives.py`、`mtp_head.py`、`qwen4_engine/engine.py` | GDN、QSA（含超 2048 稀疏哨兵列防索引 0 冲突）、4 路 HC、原生 1 层 HC MTP 模块及 Eager 执行引擎 |
| 分段 Graph 与单图 MTP 运行时 | `qwen4_engine/runtime/graph_runner.py` | 82 段单位置解码与双位置验证 CUDA Graph、每层 64 B D2H 查槽协调、独立 1-tok 与 2-tok 单图 `MTPGraphRunner`、以及 GDN 与 PLE 零分配快照和 QSA O(1) 回滚 |

---

## 2. 显存与主机内存分级（RTX 5090 31.36 GiB）

| 模块 | 体积 (GiB) | 存放位置 | 关键设计 |
|---|---:|---|---|
| 非专家主干（GDN、QSA、4 路 HC、共享专家、Embed、LM Head） | 5.23 | GPU 常驻（BF16） | 零拷贝 `enable_gqa=True` + 融合 RMSNorm 与 HC |
| 256 路由 FP8 专家（40 层 × 256） | 30.01 | Host Pinned 全量 + GPU 6,144 槽 LRU 池（18.0 GiB） | 命中率 89.3%（单次）到 97.3%（跨领域流），缺失走独立复制流异步 H2D |
| PLE 词表模块（128 分片 FP8） | 19.11 | Host RAM（0 常驻显存） | Layer 0 期间跨层预取，异步消费中位 88.5 μs |
| 原生 1 层 MTP（含 256 FP8 专家） | 0.85 | GPU 常驻 | 100% 显存命中，支持无分段单图草稿（1.03 到 1.18 ms） |
| 视觉塔（跳过） | 0.83 | 不加载 | 纯文本推理路径过滤 |

---

## 3. 原生 CUDA C++ FP8 MoE 微架构要点

针对 Decode 阶段单专家极瘦 GEMV 访存受限特征，`fp8_moe_cuda.cu` 采用以下设计：

1. **1 Warp × `uint4` 对齐 `[128, 128]` 块量化**：每线程 128-bit 合并加载 16 个连续 FP8 权重，32 线程单步读取 512 字节即 4 个量化块；同一线程的 16 个权重落于同一块，仅读 1 个标量 scale，经 `__nv_fp8x4_e4m3` 解包后走 5 步 `__shfl_down_sync` 寄存器归约。
2. **零共享内存消除 16 路 Bank Conflict**：BF16 激活向量 `x`（4 KB）与中间层 `inter`（8 KB）全部常驻 SM120 的 128 KB L1 Cache，以 `uint4` 向量化读取，取消 `__shared__` 与 `__syncthreads()`。
3. **`ld.global.L1::evict_first.v4.u32` 缓存分层**：流式权重绕开 L1 避免污染热激活，同时保留 RTX 5090 的 96 MB L2 给双位置 MTP 共享专家复用，使 2-tok 冷延迟压至 32.77 μs（较 Triton v4 快 25%）。
4. **双核融合消除全局中间缓冲**：将 `down_proj` 与 top-8 确定性归约合并为单核，单线程寄存器内顺序累加 8 个专家，无 `atomicAdd`，与 Triton 最大绝对误差为 `0.0`。

---

## 4. 82 段 CUDA Graph 与单图 MTP 状态回滚

- **每层分段执行**：`Embed Graph` + 40 ×（`Seg A Graph` + 64 B D2H 查槽与 LRU 更新 + `Seg B Graph`）+ `Head Graph`。即便发生专家缺失，前后端计算段依然全部在图内执行，仅对缺失专家做异步 H2D 补载。
- **双位置验证与三态零分配回滚**：
  - **GDN（30 层）**：在 2-pos `Seg A` 图内推完 pos-0 后原地拷贝 `gdn_conv` 与 `gdn_rec` 到预分配快照缓冲，拒绝时 `rollback_to_pos0()` 原地恢复。
  - **QSA（10 层）**：静态 KV 缓冲按位置写入，拒绝时仅步进逻辑位置 `pos += 1`，O(1) 零拷贝覆盖。
  - **PLE（Layer 1）**：图内同步快照卷积状态，CPU 侧回退 2-token 历史上下文。
- **生产路径回归校验**：在 4 层合成真机测试中覆盖强制接受、强制拒绝、连续拒绝、交替接受与拒绝 4 种模式，零污染隔离误差严格为 `0.0`。

---

## 5. 当前边界与下一步方向

- **适用范围**：分段 CUDA Graph 当前针对单请求 `batch=1` 且 `max_seq_len <= 2048`（入口已加显式越界检查）；超 2048 稀疏 QSA 路径已在 Eager 模式真实 35B `len=2049` 上验证无 `NaN`。
- **真实 35B MTP 精度边界**：6 条 128-token 真实样本上均存在由 Layer 16 起 BF16 `M=2` GEMM 与 `M=1` GEMV 归约差异触发的 MoE Top-8 路由翻转（`#212 → #197`），因此当前定位为近似贪心投机加速，不宣称真实 35B 全长严格无损。
- **热态瓶颈指引（V4 方向）**：V3.1 关键路径拆解显示热态单 token 耗时中 `seg_a` 主干占 9.541 ms（75.5%），而 `sync_and_lru` 仅占 1.038 ms（8.2%）；后续优化应优先针对主干层低比特量化与 GDN 深度融合，其次推进 Prefill Grouped GEMM 与多并发连续组批。

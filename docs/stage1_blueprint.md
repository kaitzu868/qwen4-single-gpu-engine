# Qwen4-35B-A3B 单卡推理引擎 · Stage 1 工程蓝图

> **目标定位**：对标一线大模型推理 Infra 实习核心项目，基于 2026.12 新发布的 `Qwen/Qwen4-35B-A3B`（40 层混合架构：30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力 + 256 路由专家 + 20.5B PLE/Engram + 原生 MTP），在单张消费级 GPU（RTX 4090 24GB 或 RTX 5080 16GB）上构建可复现、有 `nsys` 实锤、与官方逐 Token 数值对齐的高性能单卡推理引擎。

---

## 1. 租卡与权重选型清单（Day-0 避坑指南）

### 1.1 云端租卡硬性门槛（AutoDL / 算力平台）

| 配置项 | 最低要求 | 推荐配置 | 选型原因（避坑） |
|---|---|---|---|
| **GPU** | RTX 4090 24GB / RTX 5080 16GB | **RTX 4090 24GB**（性价比最高，~2 元/h） | 16–24GB 显存刚好逼出 57B 模型的双重 Offload 瓶颈；4090（SM89）生态比 5080（SM120）更成熟，`fla`/FlashInfer/Marlin 预编译 wheel 全覆盖 |
| **宿主机 RAM** | **≥ 96 GB** | **≥ 128 GB** | **最容易踩的坑！** 20.5B PLE（BF16/FP8 ~20–40GB）+ 35B MoE CPU 权重副本（INT4 ~18GB / FP8 ~35GB）+ Pinned Memory 缓冲 + PyTorch 加载峰值极易撑爆 64GB 宿主机 |
| **PCIe 带宽** | PCIe 4.0 x16（Pinned H2D ≥ 20 GB/s） | PCIe 4.0/5.0 x16（≥ 24 GB/s） | 开机第一时间跑 `scripts/bench_pcie_h2d.py`；若租到 PCIe 3.0 x8（< 10 GB/s）直接换机，否则 Offload 数据全废 |
| **持久化数据盘** | ≥ 120 GB SSD | **≥ 150 GB NVMe** | 权重单份 25–60 GB，必须挂持久化盘避免每次关机重下；Stage 1 不加载 Vision Tower 权重 |
| **软件栈** | CUDA 12.4+, PyTorch 2.5+, Nsight Systems (`nsys`) | CUDA 12.6/12.8 + `flash-linear-attention (fla)` + `flashinfer` + `vllm`（作基线对照） | 先在容器内 `which nsys` 确认已安装 Nsight Systems |

### 1.2 权重格式选型策略

| 候选权重 | 预估磁盘/内存占用（不含视觉塔） | 优缺点评估 | 阶段建议 |
|---|---|---|---|
| **社区 GPTQ / AWQ INT4（W4A16）** | MoE 专家 ~16–18 GB，PLE 另算 | **最适合单卡 16–24GB 极限 Offload**：单个专家体积比 FP8 再减半，PCIe H2D 搬运量直接少 50%，GPU 槽池可多存 2 倍热点专家 | **Stage 2–4 主力推荐**（优先找已验证的社区 GPTQ INT4 权重，避免单卡自量化） |
| **官方 `Qwen/Qwen4-35B-A3B-FP8`** | 主干+专家 ~35 GB，PLE ~20 GB（FP8） | **官方原版精度最稳**，SM89 原生支持 FP8 E4M3，且可用 `vLLM` 直接跑同权重对照基线 | **Stage 1 精度对齐首选**（若社区 INT4 尚未成熟，先用官方 FP8 跑通全链路） |
| **官方 `Qwen/Qwen4-35B-A3B` (BF16)** | ~114 GB | 宿主机内存压力大，仅在需要查 BF16 最高精度参照时使用 | 不作为单卡主路径 |

> **关键工程动作**：下载或解析 `model.safetensors.index.json` 时，**过滤掉 `visual.*` / `vision_tower.*` 多模态视觉编码器分片**，纯文本引擎不加载视觉权重，立省数 GB 磁盘读取与内存占用。

---

## 2. 单卡 24GB (4090) 显存 & 宿主机内存预算账

> 上机后第一步运行 `scripts/inspect_qwen4_ckpt.py`，用真实权重元数据回填下表精确字节数。

| 存储层级 | 模块 | 预计占用（INT4 专家方案） | 预计占用（FP8 专家方案） | 管理策略 |
|---|---|---|---|---|
| **GPU 24GB** | 非专家主干（Embedding/LM Head/GDN/QSA/Shared Expert/Norm） | ~3.5–4.5 GB | ~3.5–4.5 GB | 常驻 GPU（BF16/FP8） |
| **GPU 24GB** | 30 层 GDN 递归状态 + 10 层 QSA 分页 KV & Indexer | ~1.5–3.0 GB | ~1.5–3.0 GB | 双预算池（Stage 3） |
| **GPU 24GB** | 动态 LRU 专家槽池（256 专家按需缓存） | **~12–14 GB**（高命中率） | **~12–14 GB**（槽数减半） | 跨层共享槽池（Stage 2） |
| **GPU 24GB** | 激活值 + Pinned 双缓冲接收槽 + CUDA Graph 工作区 | ~2.0–2.5 GB | ~2.0–2.5 GB | 预分配静态 Buffer（Stage 3） |
| **Host RAM (Pinned)** | **20.5B PLE / Engram 查表表** | ~20–40 GB | ~20–40 GB | **Stage 1 核心：独立 Copy Stream 跨层异步预取** |
| **Host RAM (Pinned)** | 256 路由专家全量 CPU 权重副本（重排连续内存） | ~16–18 GB | ~32–35 GB | **Stage 2 核心：按槽位批量异步 H2D 补载** |

---

## 3. 工程目录结构（兼容 Stage 1 → Stage 4 无痛演进）

```text
qwen4-single-gpu-engine/
├── configs/
│   └── rtx4090_qwen4_35b.yaml       # 硬件约束、显存配额、槽池大小、预取深度配置
├── docs/
│   ├── stage1_blueprint.md          # 本设计文档
│   └── benchmarks/                  # 存放 nsys 截图、CSV/JSON 实测数据与消融图表
├── qwen4_engine/
│   ├── __init__.py
│   ├── config.py                    # 解析 Qwen4 config.json（自动识别 GDN/QSA 层分布、PLE、MoE、MTP）
│   ├── weights/
│   │   ├── loader.py                # 按 safetensors index 分类加载（跳过 visual，分流 GPU/Host Pinned）
│   │   └── repack.py                # [Stage 2] GPTQ/FP8 专家权重按 (layer, expert_id) 连续重排
│   ├── offload/
│   │   ├── ple_prefetch.py          # [Stage 1 核心] 20.5B PLE Host Pinned 表 + 双缓冲异步预取器
│   │   └── expert_cache.py          # [Stage 2] 跨层共享动态 LRU 专家槽池 + 独立 Copy Stream 补载
│   ├── layers/
│   │   ├── gdn_layer.py             # Gated DeltaNet 层封装（优先复用 fla kernel + 状态读写接口）
│   │   ├── qsa_layer.py             # Qwen Sparse Attention + block-4 Indexer 封装
│   │   ├── moe_layer.py             # 256 路由专家 + 1 共享专家（Stage 1 同步回退 -> Stage 2 LRU 槽池）
│   │   └── mtp_head.py              # [Stage 4] 原生 MTP 草拟与验证模块
│   ├── kv_state/
│   │   ├── gdn_state_pool.py        # [Stage 3/4] 30 层固定递归状态槽 + MTP 快照回滚缓冲
│   │   └── qsa_paged_kv.py          # [Stage 3/4] 10 层 QSA 分页 KV 与 Indexer 状态池
│   ├── runtime/
│   │   ├── model_runner.py          # 40 层前向编排（注入 PLE 异步预取 + 逐层 Hook 导出用于精度对齐）
│   │   ├── graph_runner.py          # [Stage 3] 分段 CUDA Graph（按 batch/页表分桶 + 极小回传）
│   │   └── scheduler.py             # [Stage 3] GDN + QSA 双预算 Continuous Batching 调度器
│   └── engine.py                    # 统一推理入口（支持 greedy/sampling、step 级计数器与事件打点）
├── scripts/
│   ├── bench_pcie_h2d.py            # [Day-0] 租卡体检：Pinned H2D 带宽 + Copy/Compute 流重叠验证
│   ├── inspect_qwen4_ckpt.py        # [Day-0] 零加载分析 safetensors 分片与各模块精确显存/内存账
│   ├── verify_alignment.py          # [Stage 1 核心] 黄金参照导出 + 逐层隐状态/逐 Token 100% 精度验收
│   └── profile_stage1_ple.sh        # [Stage 1 核心] nsys 一键抓取 PLE 同步 vs 异步预取对比 timeline
└── tests/
    ├── test_ple_prefetch.py         # PLE 预取数值一致性 & Event 同步竞态单测
    └── test_greedy_exact.py         # 固定 Prompt 集 100% token-exact 回归测试
```

---

## 4. Stage 1 核心设计详解

### 4.1 Qwen4 专属亮点：20.5B PLE (Engram) 跨层异步预取 (`ple_prefetch.py`)

**为什么 PLE 是极佳的 Stage 1 切入点？**
- 20.5B PLE 参数本质是**按 token/n-gram 索引的极稀疏查表**。在 Decode 阶段（batch=B），每层只需要从 Host RAM 读取 `B × d_ple`（仅几 KB 到几十 KB），但在 Prefill 或大 Batch 下单层读取量可达数 MB；
- 更关键的是：**Token ID（以及 n-gram hash）在进入第 0 层前就已经完全确定！** 不像 MoE 路由必须等上一层算完才知道激活哪几个专家，**每一层的 PLE 查表索引在 Step 开始瞬间就能一次性全部算完**！

**双缓冲流水线设计（隐藏 PCIe 延迟）**：
1. **数据布局**：将所有层的 PLE 权重以 `pin_memory()` 驻留在宿主机锁页内存（或在 CPU 侧做完索引 gather 到两块固定大小的 Pinned Staging Buffer `host_buf[0/1]`）。
2. **双流编排**：
   - `compute_stream`：执行第 `L` 层的 Attention（GDN/QSA）+ MoE 计算；
   - `ple_copy_stream`：在 `compute_stream` 算第 `L` 层时，提前将第 `L+1` 层（或 `L+k` 层）的 PLE 嵌入通过 `non_blocking=True` 异步拷贝至 GPU 双缓冲 `gpu_buf[(L+1) % 2]`，并记录 `ready_event[L+1]`；
   - 第 `L+1` 层用到 PLE 前，`compute_stream.wait_event(ready_event[L+1])`（**零 CPU 阻塞同步**，不调用 `torch.cuda.synchronize()`！）。
3. **消融实验（简历直接出数字）**：
   - **Arm A（同步查表）**：层内同步 `cpu_gather -> .to(cuda)`；
   - **Arm B（跨层异步预取）**：预取深度 `prefetch_depth = 1 / 2`，独立 `ple_copy_stream` + `Event`；
   - **输出指标**：单步 TPOT 变化 + **`nsys` timeline 实测 H2D 暴露时间占比**（证明 PLE 搬运耗时被 GPU 计算几乎完全掩盖）。

### 4.2 逐层 + 逐 Token 精度对齐协议 (`verify_alignment.py`)

**核心原则：在加任何异步流、槽池、CUDA Graph 之前，先建立黄金参照（Golden Reference），后续每一个 Stage 改动都必须跑通这套验收！**

1. **参照生成（`--mode dump-ref`）**：
   - 使用官方 `transformers`（或同权重的 `vLLM` eager 模式），在固定 5 条短/中测试 Prompt（覆盖英文代码、中文问答、数字推理、长重复模式）上以 `temperature=0`（Greedy）各生成 `64` 个 Token；
   - 记录三类黄金数据到 `golden_ref.pt`：
     - `prompt_ids` 与 `generated_ids`（Exact Token 序列）；
     - 首个 Decode Step 与第 16 Step 的 **Top-5 Logits 与最大差值基准**；
     - 关键锚点层（如 `layer 0, 3(首个QSA), 19, 39(末层)`）的 **隐状态张量指纹**（FP32 均值/L2 范数 + 小切片张量）。
2. **自研引擎验收（`--mode check`）**：
   - 通过 `register_layer_hook()` 挂载逐层比对，若输出 Token 出现偏差，脚本自动二分/顺序定位**第一个余弦相似度 < 0.999 或最大误差超阈值的精确层号**（直接区分是 GDN 算子、QSA Indexer、PLE 索引对齐，还是 MoE 权重重排出了 Bug）；
   - **Stage 1 硬性验收红线**：
     - 同步基线 vs 异步 PLE 预取：**100% Bit-exact / Token-exact 一致**；
     - 自研引擎 vs 官方同精度权重：5 条 Prompt × 64 token **Greedy 生成 Token 100% 一致**（若存在量化/算子累加顺序微小浮点差异，末层隐状态余弦相似度 ≥ `0.9995` 且 Top-1 margin 偏差可解释）。

---

## 5. Stage 1 验收清单 & `nsys` 抓图命令

完成以下 5 项打勾，即可正式冻结 Stage 1 进入 Stage 2（专家 LRU 槽池）：

- [ ] `scripts/bench_pcie_h2d.py` 确认租用机器 Pinned H2D 带宽 ≥ 20 GB/s，且双流重叠率 > 70%
- [ ] `scripts/inspect_qwen4_ckpt.py` 输出真实模型各模块精确字节数，填满第 2 节预算表
- [ ] `scripts/verify_alignment.py` 在 5 条固定 Prompt 上通过逐层隐状态校验与 64-token Greedy 精确对齐
- [ ] 完成 PLE 同步 vs 跨层异步预取 A/B 对照，记录显存节省量与 TPOT 变化
- [ ] 抓取 `nsys` timeline 实锤 PLE H2D Copy 与 GPU Compute 并行重叠：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  -o docs/benchmarks/stage1_ple_async \
  python -m qwen4_engine.benchmarks.bench_ple --mode async --steps 32 --nvtx
```

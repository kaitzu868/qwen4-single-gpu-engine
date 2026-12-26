# Qwen4-35B-A3B 单卡推理引擎（RTX 5090 / Blackwell SM120）

<p align="center">
  <b>简体中文</b> | <a href="README_EN.md">English</a>
</p>

面向 **Qwen4-35B-A3B-FP8**（55.19 GiB 纯文本权重，57B 总参数；40 层混合架构，含 **30 层 Gated DeltaNet、10 层 Qwen Sparse Attention、4 路 Hyper-Connections、256 个 FP8 路由专家、19.07 GiB PLE 词表与原生 1 层 MTP**）的从零手写单卡异构推理引擎。

在单张 **RTX 5090 32 GB** 消费级显卡上，通过主机内存分级卸载、手写原生 CUDA C++（`fp8_moe_cuda.cu` 与 `pybind11`）双核融合 FP8 MoE 算子（**1,293.8 GB/s** 真冷 GDDR7 显存带宽，达实测硬件流式读上限 81.9%，较 PyTorch 提速 79.24 倍）、Triton 融合 RMSNorm 与 4 路 HC 核、82 段零拷贝 GQA 分段 CUDA Graph 以及原生单图 MTP 投机解码与零分配状态回滚，实测达到 **跨领域连续请求中位 93.05 tok/s**、**热缓存稳态峰值 112.86 tok/s（8.86 ms，较 Eager 提速 6.58 倍；无 MTP 91.40 tok/s）**。

![Qwen4-35B-A3B 单卡异构推理引擎架构全景](docs/charts/fig1_system_architecture.png)

---

## 核心真机实测指标（RTX 5090 32 GB · PCIe 5.0 x16 · CUDA 12.8 · Triton 3.9.0）

| 优化阶段 | 指标维度 | 实测结果（V3 / V3.1） | 证据与说明 |
|---|---|---|---|
| **硬件物理基线** | PCIe 5.0 H2D 与 GDDR7 流式读上限 | **56.06 GB/s（96.9% 重叠）** 与 **1,579.5 GB/s** | `scripts/bench_pcie_h2d.py` 与 `probe_gddr7_read_bw`（256 MB） |
| **原生 CUDA C++ FP8 MoE（`fp8_moe_cuda.cu`）** | 192 MiB 真冷 GDDR7 与双位置 MTP | **19.46 μs（79.24×）** 与 **1,293.8 GB/s** | 达标称峰值 72.2%、实测上限 81.9%；零共享内存、`L1::evict_first`、双核融合 `down+reduce`；双位置 **32.77 μs**（较 Triton v4 快 25%）；`cos=0.999983`，`max_err_vs_triton=0.0` |
| **Triton FP8 MoE v4 回退核（`fp8_moe.py`）** | 192 MiB 真冷 GDDR7 | **19.97 μs（77.21×）** 与 **1,260.6 GB/s** | 双块 `BK=256` 展开加标量 `[128,128]` 缩放因子（标称峰值 70.3%） |
| **Triton 融合小算子（RMSNorm 与 4 路 HC）** | `nsys` 单次启动中位耗时 | **0.90–1.25 μs** | `_rmsnorm_1pw`（1.22 μs）、`_hc_mix_mean`（0.90 μs）、`_hc_inject_add`（1.25 μs） |
| **Stage 1：19.07 GiB PLE 主机卸载** | 常驻显存与异步消费耗时 | **0 GiB 常驻显存**，消费中位 **88.5 μs** | 128 分片 FP8 词表常驻主机内存；CPU 零拷贝 `uint8` 读取加双缓冲复制流（48 token 逐位一致） |
| **Stage 2：跨层动态 LRU 专家槽池** | 1,024 增至 6,144 槽（真 O(1) 驱逐） | 首次命中率 **53.1% 升至 89.3%** | 权重 H2D 传输量 **24.22 降至 5.53 GB（下降 77.2%）**，覆盖 40 层 × 256 专家（30.01 GiB） |
| **Stage 3：82 段分段 CUDA Graph（V3）** | 82 图加零拷贝 QSA（`enable_gqa`） | **58.31 降至 10.94 ms/tok** | **91.40 tok/s（较 V3 Eager 提速 5.33 倍）**；省去 320 MiB/tok D2D 拷贝；每层 64 B 回传（352 ns） |
| **Stage 4：单图原生 MTP 与 CUDA C++ 核** | 无分段 MTP 单图加 82 双位置验证图 | **8.86 ms/tok（112.86 tok/s）** | 热缓存稳态峰值（48 token，接受率 80.8%，前向 48 降至 27）；`MTPGraphRunner` 1.03–1.18 ms，较 Eager 提速 6.58 倍 |
| **V3.1 多领域、冷热缓存与长上下文验证** | 5 领域 × 4 缓存态、128–1536 阶梯、2049 稀疏 QSA | 跨领域 MTP 中位 **93.05 tok/s** | 冷池 P50 **73.11**（命中 94.1%）、均匀预热 **75.67**、跨领域 **87.53–96.71**（命中 97.3%）、热复现最高 **106.84**；2049 稀疏 QSA 无 NaN；真机合成回滚隔离 **`max_err=0.0`** |

> 完整原始实验台账、V1 到 V3.1 消融记录、40 层二分日志及 `nsys stats` 导出均已归档至 [`docs/benchmarks/`](docs/benchmarks/)：
> - [`docs/benchmarks/FINAL_BENCHMARK_REPORT.md`](docs/benchmarks/FINAL_BENCHMARK_REPORT.md)
> - [`docs/benchmarks/cuda_vs_triton_fp8_results.json`](docs/benchmarks/cuda_vs_triton_fp8_results.json)
> - [`docs/benchmarks/qwen4_stage1_to_4_results.json`](docs/benchmarks/qwen4_stage1_to_4_results.json)
> - [`docs/benchmarks/v3_1_validation_results.json`](docs/benchmarks/v3_1_validation_results.json)
> - [`docs/benchmarks/v3_1_en_layer_bisect.txt`](docs/benchmarks/v3_1_en_layer_bisect.txt)
> - [`docs/benchmarks/qwen4_5090_nsys_stats.txt`](docs/benchmarks/qwen4_5090_nsys_stats.txt)

---

## 可视化实测与 Profiling 亮点

### 1. 5 领域 4 档缓存态吞吐与跨领域 7 请求连续流
![5 领域缓存态吞吐与跨领域连续流](docs/charts/fig2_cache_modes_and_cross_domain.png)

### 2. 40 层逐层二分定位：细粒度 MoE 批不变性路由翻转（Layer 16）
![40 层逐层二分与 Layer 16 MoE 路由翻转](docs/charts/fig3_layer16_moe_routing_bisect.png)

### 3. 热态单 Token 关键路径拆解与 128–1536 上下文阶梯（含 2049 稀疏 QSA 验证）
![热态关键路径拆解与上下文长度阶梯](docs/charts/fig4_breakdown_and_context_ladder.png)

### 4. RTX 5090 Nsight Systems 纳秒级 CUDA Graph 执行时间线
![RTX 5090 Nsight Systems CUDA Graph 时间线](docs/charts/fig5_nsys_gpu_timeline.png)

---

## 仓库目录结构

```text
qwen4-single-gpu-engine/
├── README.md                           # 简体中文说明（默认）
├── README_EN.md                        # English documentation
├── qwen4_engine/
│   ├── config.py                       # Qwen4TextConfig 类型化配置解析
│   ├── engine.py                       # 40 层单卡推理主引擎（Eager 与指标统计）
│   ├── kernels/
│   │   ├── csrc/fp8_moe_cuda.cu        # 原生 CUDA C++ SM120 双核融合 FP8 MoE（1,293.8 GB/s，L1::evict_first）
│   │   ├── cuda_fp8_moe.py             # pybind11 JIT 编译加载器与 Python 封装
│   │   ├── fp8_moe.py                  # 自动分派 FP8 MoE 接口（CUDA C++ 优先，Triton v4 BK=256 回退）
│   │   └── fused_ops.py                # Triton 融合 1+w RMSNorm 与 4 路 Hyper-Connections 核
│   ├── offload/
│   │   ├── ple_prefetch.py             # 19.07 GiB PLE 主机卸载与双缓冲异步 H2D 预取器
│   │   └── expert_cache.py             # 跨层共享动态 LRU 专家槽池（真 O(1) 驱逐与原地冷清空）
│   ├── layers/
│   │   ├── primitives.py               # GDN（FLA 与 PyTorch）、QSA（零拷贝 GQA 与哨兵列稀疏 Mask）、HC、PLE、MoE
│   │   └── mtp_head.py                 # 原生 1 层 4 路 HC MTP 草稿模块与三状态回滚
│   ├── runtime/
│   │   └── graph_runner.py             # 82 段分段 CUDA Graph（单位置与双位置）+ 单图 MTPGraphRunner
│   └── weights/
│       └── loader.py                   # 并行 safetensors 权重加载器（跳过视觉分支）
├── scripts/
│   ├── bench_pcie_h2d.py               # PCIe 5.0 H2D 带宽与算传重叠基准
│   ├── inspect_qwen4_ckpt.py           # 零加载 safetensors 精确显存内存账本脚本
│   ├── bench_cuda_vs_triton_fp8.py     # PyTorch、Triton v4 与原生 CUDA C++ 对照（192 MiB 真冷 GDDR7 + 带宽探针）
│   ├── tune_fp8_moe.py                 # 128 MB L2 Flush Blackwell SM120 Triton 网格调优
│   ├── profile_fp8_ncu.py              # L2 冷态 Nsight Compute 驱动脚本
│   ├── verify_alignment.py             # 官方模型参考导出与严格逐层精度对齐脚本
│   ├── run_qwen4_suite.py              # Stage 1–4 端到端基准套件
│   ├── run_v3_1_validation.py          # V3.1 断点续测套件（回滚、MTP 诊断、冷热缓存、上下文阶梯、2049 QSA、耗时拆解）
│   ├── bisect_mtp_layers.py            # 40 层单位置与双位置隐藏状态及 MoE 路由二分定位工具
│   ├── generate_v3_1_charts.py         # 从原始 JSON 与二分日志一键复现全部中文高清图
│   └── run_nsys_captures.sh            # Nsight Systems 轨迹抓取与统计脚本
├── tests/
│   ├── test_v3_1_correctness.py        # 纯 CPU 可跑的 QSA 2047/2048/2049 边界、对齐校验、越界与清池单测
│   ├── test_kernels_and_offload.py     # FP8 MoE（128 MB L2 Flush）、PLE 逐位一致与 LRU DMA 单测
│   └── test_full_pipeline_synthetic.py # 4 层全链路合成、Graph 对齐与真实双位置 MTP 回滚零污染测试
└── docs/
    ├── stage1_blueprint.md
    ├── charts/                         # 架构图、V3.1 缓存/上下文/拆解图、Layer 16 二分图与 nsys 时间线图
    └── benchmarks/
        ├── FINAL_BENCHMARK_REPORT.md
        ├── cuda_vs_triton_fp8_results.json
        ├── qwen4_stage1_to_4_results.json
        ├── v3_1_validation_results.json
        ├── v3_1_en_layer_bisect.txt
        ├── fp8_moe_v3_tune.json
        ├── qwen4_nsys_run.json
        └── qwen4_5090_nsys_stats.txt
```

---

## 快速开始与复现命令

```bash
# 1. 安装依赖（Blackwell SM120 需 CUDA 12.8+、Triton >= 3.7.1，原生 CUDA C++ JIT 需 ninja）
pip install -r requirements.txt

# 2. 对比 PyTorch、Triton v4 与原生 CUDA C++ FP8 MoE（192 MiB 真冷 GDDR7 显存）
python scripts/bench_cuda_vs_triton_fp8.py

# 3. 运行 CPU 正确性单测（支持 python 或 pytest）与 GPU 4 层全链路合成回滚回归
python tests/test_v3_1_correctness.py
python tests/test_kernels_and_offload.py
python tests/test_full_pipeline_synthetic.py

# 4. 在 Qwen4-35B-A3B-FP8 上跑完整 Stage 1–4 基准套件
python scripts/run_qwen4_suite.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/qwen4_stage1_to_4_results.json \
  --slots 1024 2048 4096 6144 \
  --gen-tokens 48

# 5. 运行 V3.1 断点续测套件（真实 GPU 回滚 + MTP 诊断 + 冷热与跨领域缓存 + 上下文阶梯 + 2049 QSA）
python scripts/run_v3_1_validation.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/v3_1_validation_results.json \
  --with-breakdown \
  --resume
```

---

## License

MIT License。模型权重归属 Alibaba Qwen Team（`Qwen/Qwen4-35B-A3B-FP8`，Apache 2.0）。

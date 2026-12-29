# Qwen4-35B-A3B 单卡推理引擎

<p align="center">
  <b>简体中文</b> | <a href="README_EN.md">English</a>
</p>

面向 **Qwen4-35B-A3B-FP8**（55.19 GiB 纯文本权重，40 层混合 Gated DeltaNet 与 Qwen Sparse Attention 架构）的从零手写单卡异构推理引擎，在单张 **RTX 5090 32 GB** 上通过主机内存分级卸载、原生 CUDA C++ FP8 MoE 融合核、82 段分段 CUDA Graph 及单图原生 MTP 实现高吞吐低延迟推理。

![Qwen4-35B-A3B 单卡异构推理引擎架构全景](docs/charts/fig1_system_architecture.png)

---

## 核心实测摘要

测试环境：RTX 5090 32 GB（Blackwell SM120，PCIe 5.0 x16）、CUDA 12.8、PyTorch 2.8、Triton 3.9，单请求 `batch=1`，6,144 槽跨层动态 LRU 专家池。

| 维度 | 核心结果 | 口径与证据 |
|---|---|---|
| **显存分级与卸载** | 31.36 GiB 显存承载 55.19 GiB 模型 | 19.07 GiB PLE 词表 0 常驻显存（异步消费 88.5 μs）；30.01 GiB 路由专家锁页卸载，H2D 下降 77.2% |
| **原生 CUDA C++ FP8 MoE 核** | 19.46 μs，1,293.8 GB/s（提速 79.24 倍） | 192 MiB 真冷 GDDR7 显存（达实测上限 1,579.5 GB/s 的 81.9%）；双位置 32.77 μs，`max_err_vs_triton=0.0` |
| **分段 CUDA Graph（无 MTP）** | 10.94 ms/tok（91.40 tok/s） | 82 段 Graph + 64 B/层回传（352 ns）+ 零拷贝 GQA + 融合 RMSNorm 与 HC，较 V3 Eager 提速 5.33 倍 |
| **单图 MTP 与多场景真实吞吐** | 跨领域 P50 93.05 tok/s；热态峰值 112.86 tok/s | 5 领域生成 128 token：冷池 73.11、均匀预热 75.67、跨领域 7 请求 87.53–96.71、热复现最高 106.84 tok/s |
| **正确性验证与已知边界** | 合成 Graph 回滚隔离 `max_err=0.0`；2049 长度无 `NaN` | 6 条真实 128 token 样本均存在由 Layer 16 起 MoE 路由翻转引发的分叉，当前定位为近似贪心加速 |

---

## 项目结构

| 目录 | 说明 |
|---|---|
| `qwen4_engine/` | 核心引擎实现：原生 CUDA C++ 与 Triton 算子（`kernels/`）、PLE 与动态 LRU 卸载（`offload/`）、混合注意力与 MTP 层（`layers/`）、82 段 Graph 与单图 MTP 运行时（`runtime/`）、并行权重加载（`weights/`） |
| `scripts/` | 硬件带宽探针、Stage 1–4 基准套件、V3.1 断点续测套件、40 层逐层二分定位工具、图表复现与 `nsys` 抓取脚本 |
| `tests/` | 纯 CPU 可运行的 V3.1 边界与对齐单测、GPU 算子单测、4 层全链路合成及真实双位置 MTP 回滚回归测试 |
| `docs/` | 设计蓝图、完整实测分析报告、全部可视化图表及原始 JSON 与日志台账 |

---

## 快速开始

```bash
# 1. 安装依赖（Blackwell SM120 需 CUDA 12.8+、Triton >= 3.7.1，原生 CUDA C++ JIT 需 ninja）
pip install -r requirements.txt

# 2. 运行零 GPU 数据台账核验、CPU 正确性单测与 GPU 合成回滚回归
python scripts/check_results.py
python tests/test_v3_1_correctness.py
python tests/test_full_pipeline_synthetic.py

# 3. 运行完整 V3.1 断点续测套件（回滚回归 + MTP 诊断 + 冷热与跨领域缓存 + 上下文阶梯 + 2049 稀疏 QSA）
python scripts/run_v3_1_validation.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/v3_1_validation_results.json \
  --with-breakdown \
  --resume
```

---

## 技术文档与可追溯数据

- **完整实测报告（含全部消融表、冷热曲线、Layer 16 路由二分图、耗时拆解图与 `nsys` 时间线）**：[`docs/benchmarks/FINAL_BENCHMARK_REPORT.md`](docs/benchmarks/FINAL_BENCHMARK_REPORT.md)
- **系统架构说明**：[`docs/architecture.md`](docs/architecture.md)
- **原始可追溯台账**：
  - V3.1 多场景缓存、上下文阶梯与耗时拆解：[`docs/benchmarks/v3_1_validation_results.json`](docs/benchmarks/v3_1_validation_results.json)
  - 真实 35B 40 层逐层二分原始日志：[`docs/benchmarks/v3_1_en_layer_bisect.txt`](docs/benchmarks/v3_1_en_layer_bisect.txt)
  - FP8 MoE 算子真冷显存对照：[`docs/benchmarks/cuda_vs_triton_fp8_results.json`](docs/benchmarks/cuda_vs_triton_fp8_results.json)
  - Stage 1–4 消融与 `nsys` 统计：[`docs/benchmarks/qwen4_stage1_to_4_results.json`](docs/benchmarks/qwen4_stage1_to_4_results.json) · [`docs/benchmarks/qwen4_5090_nsys_stats.txt`](docs/benchmarks/qwen4_5090_nsys_stats.txt)

---

## License

MIT License。模型权重归属 Alibaba Qwen Team（`Qwen/Qwen4-35B-A3B-FP8`，Apache 2.0）。

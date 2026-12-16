# E05 v2 Pure-Native Small-Sample LoRA (`e05-v2-pure-native`)

本目录为彻底清洗去毒后的第二代纯原生 Gemma 4 LoRA 独立工程，不修改任何历史归档目录。

## 核心修正点（针对 v1 A/B 退步根因）

1. **100% 纯原生 + 严格仓库隔离（方案 1 / 口径 B）**：完全物理隔离 `external_A/B/B2` 外部转换数据与 `__public_sft_output` 合成外壳；与 75 题评测集及公开 4 仓（`fastapi/fastapi`, `textualize/rich`, `psf/requests`, `encode/httpx`）保持 0 题目重叠、0 仓库重叠。
2. **6 条程序化硬规则 + 单题上限**：剔除 13 条修改仓库 `tests/` 的违规轨迹、9 条含异常字面 `\n` 的 `unescaped` 编辑、所有冗余/无因果 `read_file` 与临时脚本运行；设定 `read_file <= 3`、`run_command <= 3`、`edit_file <= 4`（`edit_recovery` 免疫上限）、`total <= 10`。
3. **Gemma 4 原生模板严格对齐**：将顶部系统提示词统一对齐到 [system_e05_40c6m_v2.md](prompts/system_e05_40c6m_v2.md)（40 calls / 6 min + 极简 2 行最终提交收紧），开启 `enable_thinking=True, preserve_thinking=True`，100% 保留前缀真实原生思考（0 空思考）。
4. **独立 `assistant_final` 收尾样本**：仅从真实非空 `submit_patch` 后直接结束的干净轨迹构造，保留原原生首句简短确认思考，将长篇 Markdown 总结替换为精确的 `Done<turn|>`，并记录 `final_split_idx` 以便验证时单独拆报 `thought_ce` 与 `done_ce`。
5. **样本加权 Loss + 多点中间快照 + Gate 2 行为探针选点**：
   - `edit_recovery=2.0`, `edit_file=1.5`, `read_file=1.0`, `run_command=1.0`, `submit_patch=0.75`, `assistant_final=0.5`（按 batch 权重之和归一化梯度）；
   - 同时保留 A（`r=16, alpha=8, lr=1e-5, wd=0.01`）与 B（`r=16, alpha=16, lr=1e-5, wd=0.01`）两套配置；
   - 在 `0.5 / 1.0 / 1.5 / 2.0 epoch` 导出中间适配器快照，废除盲目 `min(macro_loss)` 自动晋级，改由 Gate 2 四组确定性离线行为探针评定胜者。

## 常用命令

### 1. 生成数据集与 15 项深度审计（CPU）
```bash
PYTHONPATH=src python -m e05_v2.data_builder --config configs/dataset_v2.yaml
PYTHONPATH=src python -m e05_v2.dataset_audit --config configs/dataset_v2.yaml
```

### 2. 运行全部自动化单元测试（CPU）
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

### 3. 4×80GB 服务器训练（推荐 DDP，预计单套 ~4.5–5 小时完成 2 epochs）
```bash
# 解压后先核验文件完整性并运行自包含训练器单测（无需外部原始轨迹文件）：
sha256sum -c SHA256SUMS.txt
PYTHONPATH=src python3 -m unittest tests/test_modeling_and_training.py -v

# 一键顺序运行 A (alpha=8) 与 B (alpha=16)，各导出 0.5 / 1.0 / 1.5 / 2.0 四个快照
E05_TRAIN_MODEL_DIR=/path/to/gemma-4-31B-it-qat-q4_0-unquantized \
E05_V2_OUTPUT_ROOT=/path/to/v2_runs \
NPROC_PER_NODE=4 \
bash scripts/run_train_ddp.sh ALL

# 也可单独运行 A 或 B：
# bash scripts/run_train_ddp.sh A
# bash scripts/run_train_ddp.sh B

# 若显存 < 80GB/卡（如 4×24GB L4），改用单进程 model_parallel：
# E05_TRAIN_MODEL_DIR=... E05_V2_OUTPUT_DIR=... \
# PYTHONPATH=src python -m e05_v2.training --config configs/train_v2_A_alpha8.yaml --backend model_parallel
```

### 4. Gate 2 离线行为探针评选（vLLM 在线服务，无需容器）
```bash
# 先对无 LoRA 基座跑一次
PYTHONPATH=src python -m e05_v2.gate2_probes evaluate \
  --suite data/gate2_probe_suite.jsonl \
  --api-base http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it-qat-w4a16-ct \
  --output runs/gate2_base.json

# 再对各快照（epoch_0p5 / 1p0 / 1p5 / 2p0）跑探针并对比门禁
PYTHONPATH=src python -m e05_v2.gate2_probes evaluate \
  --suite data/gate2_probe_suite.jsonl \
  --api-base http://127.0.0.1:8000/v1 \
  --model e05_lora \
  --output runs/gate2_A_epoch1p0.json

PYTHONPATH=src python -m e05_v2.gate2_probes compare \
  --baseline runs/gate2_base.json \
  --candidate runs/gate2_A_epoch1p0.json
```

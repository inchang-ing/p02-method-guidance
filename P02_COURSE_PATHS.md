# P02 原始模板、学校路径与课程环境

学校 JupyterHub 入口：https://hub.comp-teach.qmul.ac.uk/

## 原始模板与已有实现的区别

- `P02_original_download_83cells.ipynb` 是最初下载的课程练习模板，83格、无已保存输出，训练、求解和评测代码保留 Your code here。文件保持原字节。SHA-256：`917192790dc73687a908afcb854fcccdaf30f0efbf106d4bbaf5bfe1d55a78e6`。
- 仓库中既有 `P02_Enhancing_Reasoning_Capability_in_LLMs_student.ipynb` 是85格的已实现工作副本；另有明确标注 DRAFT 的候选。三者不应混称为未经修改的原始模板。
- 83格原件的元数据写着 `python3`，但学校实际课程内核应核对为 `reasoning-llms`，不能仅凭原件中的显示名判断解释器。

## 学校路径（历史记录中已核对）

| 用途 | 路径 |
| --- | --- |
| 课程项目 | `/home/jovyan/reasoning-and-agents-education/` |
| 课程 Python | `/home/jovyan/reasoning-and-agents-education/.venv/bin/python` |
| 课程内核目录 | `/home/jovyan/.local/share/jupyter/kernels/reasoning-llms/` |
| 课程预下载基座 | `/home/jovyan/reasoning-and-agents-shared/huggingface/models/Qwen2-1.5B-Instruct` |
| GSM8K 实际缓存目录 | `/home/jovyan/.cache/huggingface/datasets/openai___gsm8k/main/0.0.0/cc7b047b6e5bb11b4f1af84efc572db110a51b3c` |
| 另一个 Conda Python | `/opt/conda/bin/python`；它与课程 `.venv` 是不同解释器 |

GSM8K 的原代码入口是 `load_dataset("openai/gsm8k", "main")`。缓存路径有运行日志证据，不等于已证实存在另一个共享预下载 GSM8K 目录。没有确认具体 train/test Arrow 文件名。

GSM8K 路径依据包括归档的 `p02_results/fulltrain_3232_final/evidence/p02_fulltrain_3232_run.log:4`、`p02_results/grpo_from_sft500_final/evidence/p02_grpo_priority_2000_20261130.log:82`，以及 GRPO1400 评测日志。模型路径由原始模板指定，历史运行使用同一路径。

## 环境文件与版本

下载同目录的 `P02_course_environment_20261202.zip`。解压后 `course_environment/` 中包括原字节的 `pyproject.toml`、`uv.lock`、`.python-version` 和课程 README，以及实际运行/内核记录 `environment_actual.json`、`school_kernel_readiness.json`。

这些课程文件来自本地课程仓库快照，提交 `62e09c0555f24b45667d1cd0ed4eb930d97f08b8`。锁文件的七项关键版本与归档的学校实测记录逐一一致：

| 组件 | 学校归档实际版本 |
| --- | --- |
| Python | 3.12.15（版本文件指定3.12） |
| PyTorch | 2.10.0 |
| TRL | 0.24.0 |
| Transformers | 4.57.6 |
| PEFT | 0.18.1 |
| Unsloth | 2026.3.10 |
| vLLM | 0.18.0 |
| Datasets | 4.3.0 |

锁文件另含 accelerate1.13.0、unsloth-zoo2026.3.4、NumPy2.2.6、safetensors0.7.0。课程 pyproject 对部分 GPU 依赖使用 Linux 平台条件；仅在 Windows 装依赖不能证明与学校 CUDA 环境一致。

这是环境文件和历史路径交接，不是已经完成新的隔离部署、实时文件检查或 GPU 验收。学校当前 pyproject/uv.lock 的全量散列尚未重新读取；驱动/CUDA/完整依赖也需在目标隔离环境核对。包内没有凭据、基座模型本体、tokenizer 或完整 GSM8K 数据。

`P02_COURSE_ENVIRONMENT_MANIFEST.json` 记录文件字节数与 SHA-256。本次补充文件不改写之前发布的材料快照。

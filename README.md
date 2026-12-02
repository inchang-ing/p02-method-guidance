# P02 课程要求、方法指导与实验材料

截至 2026 年 12 月 2 日，用于向指导者介绍课程限制、已有实验和待解决问题。

## 阅读顺序

1. [完整课程要求（4页）](P02_完整课程要求_20261202.pdf)：任务、评分、代码与资源限制、正式评测及提交清单。
2. [方法指导重点版（2页）](P02_方法指导重点版_20261202.pdf)：主要尝试、关键结果与希望获得的指导。
3. [实验方法全记录（19页）](P02_课程要求与实验方法全记录_供方法指导_20261202.pdf)：训练、推理、奖励、数据增强及失败和取消分支。
4. [新增 notebook、训练源码、LoRA 与原始评测记录](https://github.com/inchang-ing/p02-method-guidance/releases/tag/p02-artifacts-20261202)。

## 实验材料下载

- [完整材料包，约79 MB](https://github.com/inchang-ing/p02-method-guidance/releases/download/p02-artifacts-20261202/P02_research_artifacts_20261202.zip)：含174个 Python 源文件及测试、notebook、配置、历史 SFT500→GRPO1400 候选的 BF16 LoRA、训练与原始评测证据，以及逐项校验清单。
- [仅源码、notebook 和结果摘要，约4.2 MB](https://github.com/inchang-ing/p02-method-guidance/releases/download/p02-artifacts-20261202/P02_source_and_summaries_20261202.zip)：适合先阅读代码；不含模型权重和原始缓存 ZIP。
- [候选 notebook 草稿](https://github.com/inchang-ing/p02-method-guidance/releases/download/p02-artifacts-20261202/P02_existing_grpo_candidate_DRAFT.ipynb)：关闭运行开关、尚未执行，最终选择未冻结。
- [全部发布文件与校验信息](https://github.com/inchang-ing/p02-method-guidance/releases/tag/p02-artifacts-20261202)：包括独立下载的 GRPO、历史1319题评测和投票扩展三个原始记录包。

解压完整包后从 `p02/README.md` 开始。原始回答缓存位于 `p02/evidence/`，按 README 中的命令解压即可恢复原相对布局。文件大小与 SHA-256 见发布页的 `SHA256SUMS.txt`、`PUBLIC_UPLOAD_INDEX.json` 和 `UPLOAD_MANIFEST.json`。

## 使用说明

- 最新投票扩展为同一批400题、温度0.5、31份原始回答的前缀比较，已经独立复算。
- 现有结果已参与开发和选择，不能视为独立泛化证明或最终课程成绩。基座与 LoRA 各四轮正式评测尚未完成。
- 历史整轮 baseline 是已训练的历史候选，不是未适配基座。不同题量、温度、输出长度的结果不能直接作为严格对照。
- 公开副本已处理姓名、学号、私有本机路径和凭据字面量；LoRA 权重原字节保留，原始本地材料未修改。基座、tokenizer、数据集和课程 GPU 环境需另行准备。
- PDF 与最初文档 ZIP 的散列仍见 `manifest.json`；原文档 ZIP 中 README 是最初仅含文档的快照。
- 完整课程要求中的截止时间来自用户提供的课程通知；如教师更新，以最新公告为准。

## 原始模板与课程环境补充

- [83格原始下载模板](P02_original_download_83cells.ipynb)：保留练习占位，区别于85格已实现工作副本。
- [学校地址、模型/GSM8K路径与版本核对说明](P02_COURSE_PATHS.md)。
- [课程环境文件包](P02_course_environment_20261202.zip)：原字节 pyproject.toml、uv.lock、.python-version、课程 README、环境和内核记录；[散列清单](P02_COURSE_ENVIRONMENT_MANIFEST.json)。
- 路径和学校运行版本来自历史归档；当前学校文件存在性、新隔离环境部署及GPU验收仍需实时核对。

# TUTTI

**TUTTI** 是一个用于音频到乐谱转录（Audio-to-Score, A2S）的深度学习系统，能够将音频录音直接转换为 [ABC 格式](https://abcnotation.com) 的符号乐谱。

## 概览

系统以音频录音作为输入，输出结构化的 ABC 记谱转录结果，可用于乐谱编辑、音乐分析、音乐检索等下游应用。

## Demo 数据

公开的 demo 包位于 `data/demo/`，包含 6 条真实的 ABC/WAV 配对样本，适合快速体验和测试。

`scripts/` 目录下包含 `extract_spectrogram.py`，可从原始 WAV 文件中提取频谱特征。

## 发布镜像

- ModelScope：[Animatopzzhu/TuttiCorpus](https://modelscope.cn/datasets/Animatopzzhu/TuttiCorpus)
- Hugging Face：[pzzzzz/TuttiCorpus](https://huggingface.co/datasets/pzzzzz/TuttiCorpus)
- ModelScope 已完整发布。
- Hugging Face 基本完整，但因为容量限制，少量文件暂时缺失，正在补齐。

生成好的 split 文件位于仓库根目录的 `partitions/` 下：

- `partitions/pretrain/train.jsonl`
- `partitions/pretrain/valid.jsonl`
- `partitions/pretrain/test.jsonl`

如果需要频谱特征，可用下方运行指南中的命令生成对应的 `.npy` 文件。

## 运行方式

### 1. 配置环境

从仓库根目录开始，创建并激活一个名为 `tutti` 的 conda 环境，然后安装所需依赖。以下步骤适用于全新克隆后的环境，不依赖任何个人容器路径或本地私有配置：

```bash
cd ./
conda create -n tutti python=3.10 -y
conda activate tutti
pip install -r requirements.txt
```

### 2. 预训练

```bash
cd ./pretrain
python train.py
```

该步骤读取 `../partitions/pretrain/` 下的预训练 split，并将检查点写入 `pretrain/outputs/smoke/`。

### 3. 微调

```bash
cd ./finetune
python train.py
```

该步骤读取 `../partitions/finetune/` 和 `../partitions/test/` 下的 split，并将输出写入 `finetune/outputs/smoke/`。

### 4. 测试

```bash
cd ./test
bash run_test_pipeline.sh
```

该步骤会生成 ABC 预测结果、将其转换为 MIDI，并计算 MV2H 指标。

如果想直接运行测试流程：

```bash
python test_pipeline_new_asap.py --gpu 0 --workers 1
```

### 5. 提取频谱

```bash
cd ./
python scripts/extract_spectrogram.py --input-dir /path/to/wavs --output-dir /path/to/npy --workers 4
```

## 推荐目录

数据集文件放在 `data/` 下，split 文件放在仓库根目录的 `partitions/` 下，各训练阶段各自管理自己的输出：

- `partitions/pretrain/...`：预训练 split
- `partitions/finetune/...`：微调 split
- `partitions/test/...`：测试 split
- `data/demo/...`：公开的 demo 样本包
- `pretrain/outputs/...`：预训练检查点、日志与生成文件
- `finetune/outputs/...`：微调检查点、日志与生成文件

## 引用

我们的论文已被 **ISMIR 2026** 接收。

正式的 camera-ready 版本与 arXiv 预印本将很快发布。在此之前，如果你在研究中使用了 **TUTTI**、我们的数据集或代码，请使用以下 BibTeX 条目引用我们：

```bibtex
@inproceedings{hu2026tutti,
  title     = {TUTTI: Toward Generalizable Audio-to-Score Transcription via Fully Synthesized Data},
  author    = {Hu, Jianhuai and Wang, Yashan and Wu, Shangda and Guo, Zhancheng and Liang, Shijie and Meng, Wuna and Yang, Chuanqi and Li, Xiaobing and Yu, Feng and Sun, Maosong},
  booktitle = {Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
  year      = {2026},
  note      = {Accepted for publication},
  url       = {https://github.com/a-musiclover/TUTTI}
}
```

## 许可证

- **代码**：采用标准 [MIT License](LICENSE)。
- **数据集 (TuttiCorpus)**：采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)（仅限非商业用途）。

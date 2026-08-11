# TUTTI

**TUTTI** is a deep learning system for audio-to-score (A2S) transcription, converting audio recordings directly into symbolic music notation in [ABC format](https://abcnotation.com/).

## Overview

Given an audio recording as input, the system produces a structured ABC notation transcription as output, enabling downstream applications such as score editing, music analysis, and retrieval.

## Demo Data

The public demo bundle is stored under `data/demo/` and contains 10 real ABC/WAV pairs.

The `scripts/` directory includes `extract_spectrogram.py`, which extracts spectrogram features from raw WAV files.

## Published Mirrors

- ModelScope: [Animatopzzhu/TuttiCorpus](https://modelscope.cn/datasets/Animatopzzhu/TuttiCorpus)
- Hugging Face: [pzzzzz/TuttiCorpus](https://huggingface.co/datasets/pzzzzz/TuttiCorpus)
- ModelScope is complete.
- Hugging Face is nearly complete; a small number of files are temporarily missing because of capacity limits and are being backfilled.

The generated split files live at the repository root in `partitions/`:

- `partitions/pretrain/train.jsonl`
- `partitions/pretrain/valid.jsonl`
- `partitions/pretrain/test.jsonl`

If you need spectrograms, use the command in the run guide above to generate the matching `.npy` files.

## Requirements

```bash
pip install -r requirements.txt
```

<<<<<<< HEAD
## Citation

Our paper has been accepted by **ISMIR 2026**! 

The official camera-ready paper and arXiv preprint will be available soon. For now, if you use **TUTTI**, our dataset, or code in your research, please cite us using the following BibTeX entry:

```bibtex
@inproceedings{hu2026tutti,
  title     = {TUTTI: Toward Generalizable Audio-to-Score Transcription via Fully Synthesized Data},
  author    = {Hu, Jianhuai and Wang, Yashan and Wu, Shangda and Guo, Zhancheng and Liang, Shijie and Meng, Wuna and Yang, Chuanqi and Li, Xiaobing and Yu, Feng and Sun, Maosong},
  booktitle = {Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
  year      = {2026},
  note      = {Accepted for publication},
  url       = {[https://github.com/a-musiclover/TUTTI](https://github.com/a-musiclover/TUTTI)}
=======
## How To Run

### 1. Set up the environment

From the repository root, create and activate a dedicated conda environment named `tutti`, then install the required dependencies. The steps below are intended for a fresh checkout and do not rely on any personal container paths or local configuration:

```bash
cd ./
conda create -n tutti python=3.10 -y
conda activate tutti
pip install -r requirements.txt
```

### 2. Pretrain

```bash
cd ./pretrain
python train.py
```

This reads the pretrain splits from `../partitions/pretrain/` and writes checkpoints to `pretrain/outputs/smoke/`.

### 3. Finetune

```bash
cd ./finetune
python train.py
```

This reads the finetune splits from `../partitions/finetune/` and `../partitions/test/`, then writes outputs to `finetune/outputs/smoke/`.

### 4. Test

```bash
cd ./test
bash run_test_pipeline.sh
```

This generates ABC predictions, converts them to MIDI, and computes MV2H metrics.

If you want to run the test pipeline directly:

```bash
python test_pipeline_new_asap.py --gpu 0 --workers 1
```

### 5. Extract spectrograms

```bash
cd ./
python scripts/extract_spectrogram.py --input-dir /path/to/wavs --output-dir /path/to/npy --workers 4
```

## Suggested Layout

Keep dataset files under `data/`, keep split files under the repository-root `partitions/`, and let each training stage own its own outputs:

- `partitions/pretrain/...` for pretrain splits
- `partitions/finetune/...` for finetune splits
- `partitions/test/...` for test splits
- `data/demo/...` for the 10-sample public demo bundle
- `pretrain/outputs/...` for pretrain checkpoints, logs, and generated files
- `finetune/outputs/...` for finetune checkpoints, logs, and generated files



## Citation

Our paper has been accepted by **ISMIR 2026**.

The official camera-ready paper and arXiv preprint will be available soon. For now, if you use **TuttiCorpus**, our dataset, or code in your research, please cite us using the following BibTeX entry:

```bibtex
@inproceedings{hu2026tutti,
	title     = {TUTTI: Toward Generalizable Audio-to-Score Transcription via Fully Synthesized Data},
	author    = {Hu, Jianhuai and Wang, Yashan and Wu, Shangda and Guo, Zhancheng and Liang, Shijie and Meng, Wuna and Yang, Chuanqi and Li, Xiaobing and Yu, Feng and Sun, Maosong},
	booktitle = {Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
	year      = {2026},
	note      = {To appear},
	url       = {https://github.com/a-musiclover/TUTTI}
>>>>>>> 39fbf50 (Add demo data and update docs for public release)
}
```

## License

<<<<<<< HEAD
* **Code**: Standard [MIT License](LICENSE).
* **Dataset (TuttiCorpus)**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (Non-Commercial use only).
=======
This project is licensed under the MIT License.

## 中文版

TUTTI 是一个用于音频到乐谱转录的深度学习系统，输入是音频录音，输出是 ABC 格式的符号乐谱。

### 概览

当前仓库里的公开 demo 数据位于 `data/demo/`，共有 10 条真实的 ABC/WAV 配对样本，适合快速体验和测试。

### 发布镜像

- ModelScope：[Animatopzzhu/TuttiCorpus](https://modelscope.cn/datasets/Animatopzzhu/TuttiCorpus)
- Hugging Face：[pzzzzz/TuttiCorpus](https://huggingface.co/datasets/pzzzzz/TuttiCorpus)
- ModelScope 已完整发布。
- Hugging Face 基本完整，但因为容量限制，少量文件暂时缺失，正在补齐。

如果你只是想发布 TUTTI 这里的公开 demo 包，建议上传 `data/demo/` 以及根目录下的 `partitions/`。这个仓库里的 `pretrain/`、`finetune/` 和 `test/` 目录主要是本地训练与评测流程用的，不是公开 demo 包本体。

### 运行方式

从仓库根目录开始，先创建并激活一个名为 `tutti` 的 conda 环境，然后安装所需依赖。以下步骤适用于全新克隆后的环境，不依赖任何个人容器路径或本地私有配置：

```bash
cd ./
conda create -n tutti python=3.10 -y
conda activate tutti
pip install -r requirements.txt
```

然后依次进入各阶段目录运行：

```bash
cd ./pretrain
python train.py
```

```bash
cd ./finetune
python train.py
```

```bash
cd ./test
bash run_test_pipeline.sh
```

这些步骤都假设你已经位于仓库根目录，并且不依赖任何个人容器路径或本地私有配置。这样上传到仓库后，其他人可以从零开始直接复现整个流程。

### 推荐目录

- `partitions/pretrain/...`：预训练 split
- `partitions/finetune/...`：微调 split
- `partitions/test/...`：测试 split
- `data/demo/...`：10 条公开 demo 样本
- `pretrain/outputs/...`：预训练输出
- `finetune/outputs/...`：微调输出

### 引用

我们的论文已经被 **ISMIR 2026** 接收。

正式 camera-ready 版本和 arXiv 预印本很快会发布。现在如果你在研究中使用 **TuttiCorpus**、我们的数据集或代码，请按下面的 BibTeX 引用：

```bibtex
@inproceedings{hu2026tutti,
	title     = {TUTTI: Toward Generalizable Audio-to-Score Transcription via Fully Synthesized Data},
	author    = {Hu, Jianhuai and Wang, Yashan and Wu, Shangda and Guo, Zhancheng and Liang, Shijie and Meng, Wuna and Yang, Chuanqi and Li, Xiaobing and Yu, Feng and Sun, Maosong},
	booktitle = {Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
	year      = {2026},
	note      = {To appear},
	url       = {https://github.com/a-musiclover/TUTTI}
}
```

### 许可证

本项目采用 MIT License。
>>>>>>> 39fbf50 (Add demo data and update docs for public release)

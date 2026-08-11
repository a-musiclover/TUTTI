# TUTTI

**TUTTI** is a deep learning system for audio-to-score (A2S) transcription, converting audio recordings directly into symbolic music notation in [ABC format](https://abcnotation.com).

## Overview

Given an audio recording as input, the system produces a structured ABC notation transcription as output, enabling downstream applications such as score editing, music analysis, and retrieval.

## Demo Data

The public demo bundle is stored under `data/demo/` and contains 6 real ABC/WAV pairs.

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

If you need spectrograms, use the command in the run guide below to generate the matching `.npy` files.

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
- `data/demo/...` for the public demo bundle
- `pretrain/outputs/...` for pretrain checkpoints, logs, and generated files
- `finetune/outputs/...` for finetune checkpoints, logs, and generated files

## Citation

Our paper has been accepted by **ISMIR 2026**.

The official camera-ready paper and arXiv preprint will be available soon. For now, if you use **TUTTI**, our dataset, or code in your research, please cite us using the following BibTeX entry:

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

## License

- **Code**: Standard [MIT License](LICENSE).
- **Dataset (TuttiCorpus)**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (Non-Commercial use only).

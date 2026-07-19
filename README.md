# Multi-Task BiRNN — SST-2 · MRPC · QQP · MNLI

A single shared bidirectional RNN trained end-to-end on four GLUE language-understanding tasks at once — sentiment classification, paraphrase detection, duplicate-question detection, and natural language inference — with a soft-alignment layer that lets sentence pairs attend to each other before classification.

## 🎯 Overview

Instead of training four separate models, this project trains **one shared encoder** across all four tasks, with lightweight task-specific heads on top. This tests how much a single representation can generalize across very different sentence-understanding problems.

| Task | Type | Classes |
|------|------|---------|
| SST-2 | Single-sentence sentiment | Negative / Positive |
| MRPC | Sentence-pair paraphrase | Not Paraphrase / Paraphrase |
| QQP | Sentence-pair duplicate detection | Not Duplicate / Duplicate |
| MNLI | Sentence-pair inference | Entailment / Neutral / Contradiction |

## 🧠 Architecture

![Architecture Diagram](architecture_diagram.png)

- **Embeddings:** Pretrained GloVe (300d), fine-tuned during training
- **Shared encoder:** 2-layer bidirectional RNN (384 hidden units)
- **Single-sentence tasks (SST-2):** Attention pooling over the encoder output
- **Sentence-pair tasks (MRPC / QQP / MNLI):**
  - A **soft-alignment layer** (ESIM-style) lets every word in sentence A attend to every word in sentence B and vice versa
  - A second, smaller **composition RNN** merges the aligned representations
  - Pooled features (avg + max) are combined with the simple sentence-pair features (concat, diff, product)
- **Task-specific heads:** A small feed-forward classifier per task, all sharing the same upstream encoder

## 📈 Results

| Task | Accuracy | Recall | Precision | F1-Score |
|------|----------|--------|-----------|----------|
| SST-2 | 84.40% | 84.40% | 84.40% | 84.40% |
| MRPC  | 81.86% | 74.65% | 81.77% | 76.70% |
| QQP   | 79.57% | 78.98% | 78.14% | 78.48% |
| MNLI  | 64.08% | 63.98% | 64.83% | 63.97% |

**Overall accuracy: 73.45%** · Weight size: ~122.68 MB · Inference: ~0.33 ms/sample · Training time: 2h 47m

## 🚀 Improvement Journey

![Training Progress](training_progress.png)

1. **Baseline BiRNN** — plain encoder + concatenated sentence vectors → 67.5%
2. **Capacity + context** — bigger hidden size, longer max sequence length → 69.0%
3. **Soft alignment** — word-to-word attention between sentence pairs → 71.0% (MNLI jumped from 57% to 62% F1 almost immediately)
4. **More training data** — raised the QQP/MNLI training caps to match the model's added capacity → **73.5% final accuracy**

Stabilized along the way with label smoothing, gradient clipping, a gentler LR schedule, and Stochastic Weight Averaging (SWA) over the final epochs.

## 🗂️ Project Structure

```
├── projectweek1.ipynb            # Training notebook (data, model, training loop)
├── app.py                        # Standalone Gradio demo app
├── best_multitask_model.pt       # Trained model weights
├── vocab.json                    # Word → index vocabulary
├── embedding_matrix.npy          # GloVe embedding matrix
├── architecture_diagram.png      # Model architecture diagram
├── training_progress.png         # Training curves
└── README.md
```

## 🖥️ Running the Demo

![Demo Screenshot](demo_screenshot.png)

```bash
pip install -q gradio torch numpy
python app.py
```

The app opens two tabs:
- **Try the Model** — pick a task, type your sentence(s), and see live predictions
- **About the Model** — architecture, training journey, and final metrics

> Make sure `best_multitask_model.pt`, `vocab.json`, and `embedding_matrix.npy` are in the same folder as `app.py`.

## 🛠️ Tech Stack

`PyTorch` · `Gradio` · `GloVe` · `GLUE benchmark` (SST-2, MRPC, QQP, MNLI) · `gensim`

## 📊 Data

All four datasets are from the [GLUE benchmark](https://gluebenchmark.com/) via Hugging Face `datasets`. Due to size, QQP and MNLI training sets were capped (80k and 180k examples respectively) to keep training time manageable.

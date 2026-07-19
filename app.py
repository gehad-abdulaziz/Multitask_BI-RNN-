"""
Multi-Task BiRNN — Gradio App
=============================
Tabs:
  1) Try the Model  — live predictions for SST2 / MRPC / QQP / MNLI
  2) About the Model — architecture, journey, and final metrics

Files this app expects to find next to it (produced by your training notebook):
    best_multitask_model.pt
    vocab.json
    embedding_matrix.npy
    architecture_diagram.png
    training_progress.png
"""

import json
import re
import os

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import gradio as gr

# ============================================================
# 1) Model definition — MUST match training exactly
# ============================================================

class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, outputs, mask):
        scores = self.attn(outputs).squeeze(-1)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return torch.sum(outputs * weights, dim=1)


class SoftAlignment(nn.Module):
    def forward(self, u, v, mask_u, mask_v):
        attn = torch.bmm(u, v.transpose(1, 2))
        mask_v_exp = mask_v.unsqueeze(1)
        mask_u_exp = mask_u.unsqueeze(2)
        attn_u = attn.masked_fill(mask_v_exp == 0, float("-inf"))
        attn_v = attn.masked_fill(mask_u_exp == 0, float("-inf"))
        weights_u = torch.softmax(attn_u, dim=2)
        weights_v = torch.softmax(attn_v, dim=1)
        a_tilde = torch.bmm(weights_u, v)
        b_tilde = torch.bmm(weights_v.transpose(1, 2), u)
        u_enh = torch.cat([u, a_tilde, u - a_tilde, u * a_tilde], dim=-1)
        v_enh = torch.cat([v, b_tilde, v - b_tilde, v * b_tilde], dim=-1)
        return u_enh, v_enh


class MultiTaskBiRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, embedding_matrix, hidden_dim=384, num_layers=2,
                 num_labels_mrpc=2, num_labels_qqp=2, num_labels_mnli=3, comp_hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(embedding_matrix, dtype=torch.float), freeze=False, padding_idx=0
        )
        self.embed_norm = nn.LayerNorm(embed_dim)
        self.embed_dropout = nn.Dropout(0.2)
        self.birnn = nn.RNN(embed_dim, hidden_dim, num_layers=num_layers, nonlinearity="tanh",
                             batch_first=True, dropout=0.1, bidirectional=True)
        self.attention_pool = AttentionPooling(hidden_dim * 2)
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(0.3)

        self.align = SoftAlignment()
        rnn_dim = hidden_dim * 2
        self.composition_rnn = nn.RNN(rnn_dim * 4, comp_hidden_dim, num_layers=1,
                                       nonlinearity="tanh", batch_first=True, bidirectional=True)

        simple_pair_dim = rnn_dim * 4
        aligned_pair_dim = (comp_hidden_dim * 4) * 4
        pair_dim = simple_pair_dim + aligned_pair_dim
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.pair_dropout = nn.Dropout(0.3)

        self.sst_head = nn.Sequential(nn.Linear(rnn_dim, 256), nn.ReLU(), nn.Dropout(0.15), nn.Linear(256, 2))
        self.mrpc_head = nn.Sequential(nn.Linear(pair_dim, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_labels_mrpc))
        self.qqp_head = nn.Sequential(nn.Linear(pair_dim, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_labels_qqp))
        self.mnli_head = nn.Sequential(
            nn.Linear(pair_dim, 768), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(768, 384), nn.ReLU(), nn.Dropout(0.2), nn.Linear(384, num_labels_mnli)
        )
        self.max_labels = max(2, num_labels_mrpc, num_labels_qqp, num_labels_mnli)

    def _masked_avg_max(self, x, mask):
        mask_f = mask.unsqueeze(-1).float()
        summed = (x * mask_f).sum(1)
        counts = mask_f.sum(1).clamp(min=1e-6)
        avg = summed / counts
        x_masked = x.masked_fill(mask_f == 0, float("-inf"))
        mx, _ = x_masked.max(1)
        mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
        return torch.cat([avg, mx], dim=-1)

    def encode(self, input_ids, lengths):
        mask = (input_ids != 0).float()
        x = self.embedding(input_ids)
        x = self.embed_norm(x)
        x = self.embed_dropout(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.birnn(packed)
        output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=input_ids.size(1))
        pooled = self.attention_pool(output, mask)
        pooled = self.layer_norm(pooled)
        return output, mask, pooled

    def forward(self, input_ids_a, lengths_a, input_ids_b, lengths_b, task_ids):
        out_u, mask_u, pooled_u = self.encode(input_ids_a, lengths_a)
        out_v, mask_v, pooled_v = self.encode(input_ids_b, lengths_b)

        pooled_u_d = self.dropout(pooled_u)
        pooled_v_d = self.dropout(pooled_v)
        simple_pair = torch.cat([pooled_u_d, pooled_v_d, torch.abs(pooled_u_d - pooled_v_d), pooled_u_d * pooled_v_d], dim=1)

        u_enh, v_enh = self.align(out_u, out_v, mask_u, mask_v)
        len_u = mask_u.sum(1).long().cpu().clamp(min=1)
        len_v = mask_v.sum(1).long().cpu().clamp(min=1)

        packed_u = pack_padded_sequence(u_enh, len_u, batch_first=True, enforce_sorted=False)
        comp_u, _ = self.composition_rnn(packed_u)
        comp_u, _ = pad_packed_sequence(comp_u, batch_first=True, total_length=out_u.size(1))

        packed_v = pack_padded_sequence(v_enh, len_v, batch_first=True, enforce_sorted=False)
        comp_v, _ = self.composition_rnn(packed_v)
        comp_v, _ = pad_packed_sequence(comp_v, batch_first=True, total_length=out_v.size(1))

        pooled_comp_u = self._masked_avg_max(comp_u, mask_u)
        pooled_comp_v = self._masked_avg_max(comp_v, mask_v)
        aligned_pair = torch.cat([
            pooled_comp_u, pooled_comp_v,
            torch.abs(pooled_comp_u - pooled_comp_v), pooled_comp_u * pooled_comp_v
        ], dim=1)

        pair_feat = torch.cat([simple_pair, aligned_pair], dim=1)
        pair_feat = self.pair_norm(pair_feat)
        pair_feat = self.pair_dropout(pair_feat)

        batch_size = input_ids_a.size(0)
        logits = torch.zeros(batch_size, self.max_labels, device=input_ids_a.device)

        sst_mask = task_ids == 0
        if sst_mask.any():
            logits[sst_mask, :2] = self.sst_head(pooled_u_d[sst_mask])
        for task_id, head in ((1, self.mrpc_head), (2, self.qqp_head), (3, self.mnli_head)):
            tmask = task_ids == task_id
            if tmask.any():
                out = head(pair_feat[tmask])
                logits[tmask, :out.size(1)] = out
        return logits


# ============================================================
# 2) Load vocab / embeddings / weights
# ============================================================

ASSET_DIR = os.getcwd()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LEN = 128
TASK_NAMES = {0: "SST2", 1: "MRPC", 2: "QQP", 3: "MNLI"}
TASK_LABELS = {
    0: ["Negative", "Positive"],
    1: ["Not Paraphrase", "Paraphrase"],
    2: ["Not Duplicate", "Duplicate"],
    3: ["Entailment", "Neutral", "Contradiction"],
}
NUM_CLASSES = {0: 2, 1: 2, 2: 2, 3: 3}

_model = None
_word2idx = None
_load_error = None

try:
    with open(os.path.join(ASSET_DIR, "vocab.json")) as f:
        _word2idx = json.load(f)
    embedding_matrix = np.load(os.path.join(ASSET_DIR, "embedding_matrix.npy"))
    vocab_size, embed_dim = embedding_matrix.shape[0], embedding_matrix.shape[1]

    _model = MultiTaskBiRNN(vocab_size, embed_dim, embedding_matrix, hidden_dim=384, num_layers=2)
    state = torch.load(os.path.join(ASSET_DIR, "best_multitask_model.pt"), map_location=device)
    _model.load_state_dict(state)
    _model.to(device)
    _model.eval()
except Exception as e:
    _load_error = str(e)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_to_indices(text):
    tokens = clean_text(text).split()
    ids = [_word2idx.get(tok, 1) for tok in tokens]
    length = min(len(ids), MAX_LEN)
    if len(ids) < MAX_LEN:
        ids = ids + [0] * (MAX_LEN - len(ids))
    else:
        ids = ids[:MAX_LEN]
    return ids, max(length, 1)


def predict(task_name, sentence_a, sentence_b):
    if _model is None:
        return f"Model failed to load: {_load_error}"
    if not sentence_a.strip():
        return "Please enter Sentence A."

    task_id = {v: k for k, v in TASK_NAMES.items()}[task_name]
    if task_id == 0:
        sentence_b = sentence_a  # SST2 is single-sentence

    ids_a, len_a = text_to_indices(sentence_a)
    ids_b, len_b = text_to_indices(sentence_b if sentence_b.strip() else sentence_a)

    input_ids_a = torch.tensor([ids_a], dtype=torch.long).to(device)
    lengths_a = torch.tensor([len_a], dtype=torch.long)
    input_ids_b = torch.tensor([ids_b], dtype=torch.long).to(device)
    lengths_b = torch.tensor([len_b], dtype=torch.long)
    task_ids = torch.tensor([task_id], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = _model(input_ids_a, lengths_a, input_ids_b, lengths_b, task_ids)
        n_cls = NUM_CLASSES[task_id]
        probs = torch.softmax(logits[0, :n_cls], dim=0).cpu().numpy()

    labels = TASK_LABELS[task_id]
    return {label: float(p) for label, p in zip(labels, probs)}


def toggle_sentence_b(task_name):
    return gr.update(visible=(task_name != "SST2"))


# ============================================================
# 3) About-model content
# ============================================================

METRICS_TABLE = [
    ["SST2", "84.40%", "84.40%", "84.40%", "84.40%"],
    ["MRPC", "81.86%", "74.65%", "81.77%", "76.70%"],
    ["QQP",  "79.57%", "78.98%", "78.14%", "78.48%"],
    ["MNLI", "64.08%", "63.98%", "64.83%", "63.97%"],
]

ABOUT_HTML = """
<div class="about-wrap">
  <div class="about-hero">
    <h1>Multi-Task BiRNN</h1>
    <p class="tagline">One shared bidirectional RNN, four language-understanding tasks,
    and a soft-alignment layer that lets sentence pairs actually look at each other.</p>
  </div>

  <div class="stat-row">
    <div class="stat-card"><span class="stat-num">73.45%</span><span class="stat-label">Overall Accuracy</span></div>
    <div class="stat-card"><span class="stat-num">122.68 MB</span><span class="stat-label">Weight Size</span></div>
    <div class="stat-card"><span class="stat-num">0.33 ms</span><span class="stat-label">Inference / sample</span></div>
    <div class="stat-card"><span class="stat-num">2h 47m</span><span class="stat-label">Training Time</span></div>
  </div>

  <h2>How it's built</h2>
  <p>
    Each sentence is embedded with pretrained <strong>GloVe (300d)</strong> vectors, then read by a shared
    <strong>2-layer bidirectional RNN</strong> (384 hidden units). For single-sentence tasks (SST-2), the
    sequence is summarised with <strong>attention pooling</strong>. For sentence-pair tasks (MRPC, QQP, MNLI),
    a <strong>soft-alignment layer</strong> — inspired by ESIM — lets every word in one sentence attend directly
    to every word in the other, before a second, smaller <strong>composition RNN</strong> merges what it found.
    A dedicated head per task turns the resulting features into a prediction.
  </p>

  <h2>How it improved</h2>
  <ul class="journey-list">
    <li><strong>Baseline BiRNN</strong> — plain encoder + concatenated sentence vectors → 67.5% accuracy.</li>
    <li><strong>Capacity + context</strong> — bigger hidden size, longer max sequence length → 69.0%.</li>
    <li><strong>Soft alignment</strong> — word-to-word attention between sentence pairs → 71.0%, and MNLI
        jumped from 57% to 62% F1 almost immediately.</li>
    <li><strong>More training data</strong> — raised the QQP/MNLI training caps so the stronger architecture
        had enough examples to use its capacity → <strong>73.5% final accuracy</strong>.</li>
  </ul>
  <p class="note">Stabilised along the way with label smoothing, gradient clipping, a gentler LR schedule,
  and Stochastic Weight Averaging (SWA) over the final epochs.</p>
</div>
"""

CUSTOM_CSS = """
:root {
    --navy: #152238;
    --navy-light: #22314f;
    --parchment: #F3EEE3;
    --gold: #D9A441;
    --teal: #4E8B8B;
    --coral: #C1666B;
}
.about-wrap { font-family: Georgia, 'Times New Roman', serif; color: var(--navy); padding: 4px 6px; }
.about-hero { text-align: center; padding: 18px 0 8px 0; }
.about-hero h1 { font-size: 2.4em; margin-bottom: 4px; letter-spacing: 0.5px; }
.about-hero .tagline { font-size: 1.05em; color: var(--teal); font-style: italic; max-width: 620px; margin: 0 auto; }
.stat-row { display: flex; gap: 14px; justify-content: center; flex-wrap: wrap; margin: 22px 0 30px 0; }
.stat-card {
    background: var(--navy); color: var(--parchment); border: 1px solid var(--gold);
    border-radius: 10px; padding: 16px 22px; text-align: center; min-width: 140px;
}
.stat-num { display: block; font-size: 1.6em; font-weight: bold; color: var(--gold); }
.stat-label { display: block; font-size: 0.82em; letter-spacing: 0.4px; margin-top: 4px; opacity: 0.9; }
.about-wrap h2 { color: var(--navy); border-bottom: 2px solid var(--gold); display: inline-block; padding-bottom: 2px; margin-top: 26px; }
.journey-list li { margin-bottom: 8px; line-height: 1.5; }
.about-wrap .note { color: var(--teal); font-style: italic; margin-top: 12px; }
"""

# ============================================================
# 4) Build the app
# ============================================================

with gr.Blocks(css=CUSTOM_CSS, title="Multi-Task BiRNN") as demo:
    with gr.Tabs():
        with gr.TabItem("Try the Model"):
            gr.Markdown("## Try the Model\nPick a task, type your sentence(s), and see the prediction.")
            task_dropdown = gr.Dropdown(choices=list(TASK_NAMES.values()), value="SST2", label="Task")
            sentence_a = gr.Textbox(label="Sentence A", placeholder="e.g. The movie was a total waste of time.")
            sentence_b = gr.Textbox(label="Sentence B", placeholder="(only used for MRPC / QQP / MNLI)", visible=False)
            predict_btn = gr.Button("Predict", variant="primary")
            output_label = gr.Label(label="Prediction")

            task_dropdown.change(toggle_sentence_b, inputs=task_dropdown, outputs=sentence_b)
            predict_btn.click(predict, inputs=[task_dropdown, sentence_a, sentence_b], outputs=output_label)

        with gr.TabItem("About the Model"):
            gr.HTML(ABOUT_HTML)
            gr.Image(os.path.join(ASSET_DIR, "architecture_diagram.png"), show_label=False, container=False)
            gr.Markdown("### Results per task")
            gr.Dataframe(
                headers=["Task", "Accuracy", "Recall", "Precision", "F1-Score"],
                value=METRICS_TABLE, interactive=False
            )
            gr.Markdown("### Improvement journey")
            gr.Image(os.path.join(ASSET_DIR, "training_progress.png"), show_label=False, container=False)

demo.launch(share=True, debug=True)

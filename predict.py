"""Score new URLs or HDFS log blocks with the saved detectors.

    python predict.py input.csv output.csv

The input CSV needs a column `url` (-> character-level CNN) or `events` (-> LSTM), for example
"E5 E22 E5 E11 E9". The output has the same rows plus two columns:
    score  probability-like score from 0 to 1 (1 = phishing / anomaly)
    alert  1 if score >= the threshold that was chosen on the validation split, else 0
URLs are treated as text only: nothing is ever opened or resolved.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"
PAD, UNK = 0, 1                      # index 0 = padding, index 1 = unknown character / event


class CharCNN(nn.Module):
    """Embedding -> Conv1d(kernel 5) -> ReLU -> global max pooling -> dropout -> 1 logit."""

    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x, lengths=None):
        h = self.emb(x).transpose(1, 2)              # (batch, emb, L)
        h = torch.relu(self.conv(h)).amax(dim=2)     # strongest response of every filter
        return self.out(self.drop(h)).squeeze(1)


class EventLSTM(nn.Module):
    """Embedding -> LSTM over the real (unpadded) events -> last hidden state -> 1 logit."""

    def __init__(self, vocab_size, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.out(h[-1]).squeeze(1)


def split_events(text):
    """'E5 E22 E5', 'E5,E22,E5' and '[E5,E22,E5]' all become ['E5', 'E22', 'E5']."""
    return re.findall(r"E\d+", str(text))


def encode(sequences, vocab, L):
    """Map tokens to indices, keep the first L, pad with 0. Returns (indices, lengths)."""
    x = torch.zeros(len(sequences), L, dtype=torch.long)
    lengths = torch.ones(len(sequences), dtype=torch.long)       # at least 1, also for empty input
    for i, seq in enumerate(sequences):
        ids = [vocab.get(token, UNK) for token in seq[:L]] or [UNK]
        x[i, :len(ids)] = torch.tensor(ids)
        lengths[i] = len(ids)
    return x, lengths


@torch.no_grad()
def predict_scores(model, x, lengths, batch=2048):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + batch], lengths[i:i + batch]))
                      for i in range(0, len(x), batch)]).numpy()


def load_detector(kind):
    """kind = 'url' or 'events'. The checkpoint holds the weights, vocabulary, L and threshold."""
    name, cls = {"url": ("cnn_url.pt", CharCNN), "events": ("lstm_hdfs.pt", EventLSTM)}[kind]
    ck = torch.load(MODELS / name, weights_only=True)
    model = cls(ck["vocab_size"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def score_values(values, kind):
    model, ck = load_detector(kind)
    values = ["" if pd.isna(v) else str(v).strip() for v in values]
    sequences = [split_events(v) for v in values] if kind == "events" else values
    scores = predict_scores(model, *encode(sequences, ck["vocab"], ck["L"]))
    return scores, (scores >= ck["threshold"]).astype(int), ck["threshold"]


def main(path_in, path_out):
    df = pd.read_csv(path_in, encoding="utf-8-sig")
    columns = {c.strip().lower(): c for c in df.columns}
    kind = next((k for k in ("url", "events") if k in columns), None)
    if kind is None:
        sys.exit(f"error: {path_in} needs a column 'url' or 'events', found {list(df.columns)}")
    if df.empty:
        sys.exit(f"error: {path_in} has no rows")
    df["score"], df["alert"], threshold = score_values(df[columns[kind]], kind)
    df["score"] = df["score"].round(6)
    df.to_csv(path_out, index=False)
    print(f"{path_in}: {len(df)} rows scored with the {kind} detector (threshold {threshold:.4f}) "
          f"-> {int(df['alert'].sum())} alerts, saved to {path_out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

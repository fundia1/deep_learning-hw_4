"""Toy AES 실험 스크립트.

선택한 질문:
1. 어법: 문자/단어 TF-IDF와 표면 특징을 비교한다.
2. 구체성: 반복, 숫자, 키워드 겹침 등 세부 설명 신호를 비교한다.

train으로만 학습하고 val로 모델을 선택한 뒤, 선택된 모델을 test에서 한 번 평가한다.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evaluate import TRAITS, score_subsets, table


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[가-힣A-Za-z0-9]+", text)


def custom_features(
    text: str, prompt: str = "", keywords: list | None = None
) -> list[float]:
    """어법/구체성 공통 특성과 간단한 구체성 특성."""
    keywords = keywords or []
    words = tokenize_words(text)
    sentences = [
        x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+|[。]", text) if x.strip()
    ]
    sentences = sentences or [text]

    n = max(len(text), 1)
    nw = max(len(words), 1)
    n_sent = len(sentences)

    unique_sentences = len(set(sentences))
    repeated_sentence_ratio = 1 - unique_sentences / n_sent

    bigrams = list(zip(words, words[1:]))
    trigrams = list(zip(words, words[1:], words[2:]))
    repeat_bigram_ratio = 1 - len(set(bigrams)) / max(len(bigrams), 1)
    repeat_trigram_ratio = 1 - len(set(trigrams)) / max(len(trigrams), 1)

    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    normalized_prompt = set(tokenize_words(prompt))
    normalized_words = set(words)
    prompt_overlap = len(normalized_prompt & normalized_words) / max(
        len(normalized_prompt), 1
    )

    keyword_overlap = 0.0
    if keywords:
        matched = 0
        for keyword in keywords:
            clean = re.sub(r"[()A-Za-z]", "", str(keyword)).strip()
            if clean and clean in text:
                matched += 1
            elif str(keyword) in text:
                matched += 1
        keyword_overlap = matched / len(keywords)

    sentence_lengths = [len(s) for s in sentences]
    quoted = len(re.findall(r'[“"\'][^“"\']+[”"\']', text))

    return [
        np.log1p(len(text)),
        np.log1p(n_sent),
        len(text) / n_sent,
        len(set(words)) / nw,
        repeated_sentence_ratio,
        len(numbers),
        repeat_bigram_ratio,
        repeat_trigram_ratio,
        len(set(words)) / nw,
        prompt_overlap,
        keyword_overlap,
        float(np.std(sentence_lengths)) if len(sentence_lengths) > 1 else 0.0,
        float(np.mean(sentence_lengths)),
        float(quoted),
        len(re.findall(r"[가-힣]+", text)) / n,
    ]


def hand_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        [custom_features(t, p, k) for t, p, k in zip(df.text, df.prompt, df.keywords)],
        dtype=np.float64,
    )


class NumPyMLP:
    """표준화된 특징을 받는 1-hidden-layer MLP. 순전파/역전파를 NumPy로 구현."""

    def __init__(
        self,
        hidden: int = 32,
        epochs: int = 80,
        lr: float = 0.003,
        batch_size: int = 256,
        seed: int = 42,
    ):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.W1 = rng.normal(0, np.sqrt(2 / d), (d, self.hidden))
        self.b1 = np.zeros((1, self.hidden))
        self.W2 = rng.normal(0, np.sqrt(2 / self.hidden), (self.hidden, 1))
        self.b2 = np.zeros((1, 1))

        state = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.b2)]
        sqstate = [np.zeros_like(p) for p in state]
        step = 0

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = X[idx]
                yb = y[idx].reshape(-1, 1)

                z1 = xb @ self.W1 + self.b1
                h = np.maximum(z1, 0)
                pred = h @ self.W2 + self.b2

                diff = 2 * (pred - yb) / len(idx)
                dW2 = h.T @ diff
                db2 = diff.sum(axis=0, keepdims=True)
                dh = diff @ self.W2.T
                dz1 = dh * (z1 > 0)
                dW1 = xb.T @ dz1
                db1 = dz1.sum(axis=0, keepdims=True)

                grads = [dW1, db1, dW2, db2]
                params = [self.W1, self.b1, self.W2, self.b2]
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    state[i] = 0.9 * state[i] + 0.1 * g
                    sqstate[i] = 0.999 * sqstate[i] + 0.001 * (g * g)
                    mhat = state[i] / (1 - 0.9**step)
                    vhat = sqstate[i] / (1 - 0.999**step)
                    p -= self.lr * mhat / (np.sqrt(vhat) + 1e-8)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = np.maximum(X @ self.W1 + self.b1, 0)
        return (h @ self.W2 + self.b2).reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/experiments"))
    ap.add_argument("--mlp", action="store_true", help="NumPy MLP 실험도 실행")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    train = pd.read_json(args.data / "train.jsonl", lines=True)
    val = pd.read_json(args.data / "val.jsonl", lines=True)
    test = pd.read_json(args.data / "test.jsonl", lines=True)

    # 학습 세트에서만 벡터화기를 적합한다.
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 3),
        min_df=5,
        sublinear_tf=True,
        max_features=200_000,
    )
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        max_features=100_000,
    )
    Xc_train = char_vec.fit_transform(train.text)
    Xw_train = word_vec.fit_transform(train.text)
    Xc_val, Xw_val = char_vec.transform(val.text), word_vec.transform(val.text)
    Xc_test, Xw_test = char_vec.transform(test.text), word_vec.transform(test.text)

    H_train = hand_matrix(train)
    H_val = hand_matrix(val)
    H_test = hand_matrix(test)
    hand_scaler = StandardScaler().fit(H_train)
    H_train_scaled = hand_scaler.transform(H_train)
    H_val_scaled = hand_scaler.transform(H_val)
    H_test_scaled = hand_scaler.transform(H_test)

    # Ridge 후보만 우선 실행: 각 특성은 특성마다 따로 학습한다.
    candidates = {}
    for trait in TRAITS:
        candidates[trait] = {}

        for name, Xtr, Xva, Xte in (
            ("hand", H_train_scaled, H_val_scaled, H_test_scaled),
            ("char", Xc_train, Xc_val, Xc_test),
            ("word", Xw_train, Xw_val, Xw_test),
            (
                "char+hand",
                hstack([Xc_train, H_train_scaled]),
                hstack([Xc_val, H_val_scaled]),
                hstack([Xc_test, H_test_scaled]),
            ),
            (
                "word+hand",
                hstack([Xw_train, H_train_scaled]),
                hstack([Xw_val, H_val_scaled]),
                hstack([Xw_test, H_test_scaled]),
            ),
        ):
            model = Ridge(alpha=3.0).fit(Xtr, train[trait])
            val_pred = np.clip(model.predict(Xva), 1, 5)
            candidates[trait][name] = {
                "model": model,
                "val_pred": val_pred,
                "test_pred": np.clip(model.predict(Xte), 1, 5),
            }

        if args.mlp:
            mlp = NumPyMLP(hidden=32, epochs=80, lr=0.003).fit(
                H_train_scaled, train[trait].to_numpy(float)
            )
            candidates[trait]["numpy_mlp_hand"] = {
                "model": mlp,
                "val_pred": np.clip(mlp.predict(H_val_scaled), 1, 5),
                "test_pred": np.clip(mlp.predict(H_test_scaled), 1, 5),
            }

    # val에서 특성별로 한 번만 선택한다.
    selected = {}
    val_results = {}
    for trait, options in candidates.items():
        val_results[trait] = {}
        best_name = None
        best_qwk = -1.0
        for name, result in options.items():
            p = pd.DataFrame({"id": val.id, trait: result["val_pred"]})
            metric = score_subsets(val, p)["all"][trait]
            val_results[trait][name] = metric
            if metric["qwk"] > best_qwk:
                best_name = name
                best_qwk = metric["qwk"]
        selected[trait] = best_name

    print("[val] 후보 비교")
    rows = []
    for trait in TRAITS:
        for name, metric in val_results[trait].items():
            rows.append(
                {
                    "trait": trait,
                    "model": name,
                    "qwk": metric["qwk"],
                    "mse": metric["mse"],
                    "exact": metric["exact"],
                }
            )
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\n[val 기준 선택]:", selected)

    # val로 선택한 모델만 test에서 평가한다.
    test_pred = pd.DataFrame({"id": test.id})
    for trait, name in selected.items():
        test_pred[trait] = candidates[trait][name]["test_pred"]

    test_pred.to_csv(args.out / "selected_test.csv", index=False)
    val_pred = pd.DataFrame({"id": val.id})
    for trait, name in selected.items():
        val_pred[trait] = candidates[trait][name]["val_pred"]
    val_pred.to_csv(args.out / "selected_val.csv", index=False)

    print("\n[test] 선택된 모델의 최종 평가")
    print(table({"selected": score_subsets(test, test_pred)}))
    print(f"\n예측 저장: {args.out}/selected_test.csv")


if __name__ == "__main__":
    main()

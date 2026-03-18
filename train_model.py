"""
CDS521 Spam Classification - Unified training: LR, LSTM (Word2Vec), BERT.
Includes: cleaning, stop words, AUC-ROC and full evaluation.
"""
import json
import os
import runpy
import sys
from pathlib import Path

# 项目根 = 本文件所在目录
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# 直接执行同目录下的 .py 文件并取出需要的函数（不依赖 importlib.util.spec.loader）
_data_loader = runpy.run_path(str(BASE_DIR / "data_loader.py"), run_name="data_loader")
_preprocess = runpy.run_path(str(BASE_DIR / "preprocess.py"), run_name="preprocess")
load_dataset = _data_loader["load_dataset"]
clean_text = _preprocess["clean_text"]
tokenize = _preprocess["tokenize"]
build_vocab = _preprocess["build_vocab"]
texts_to_sequences = _preprocess["texts_to_sequences"]

import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

# --- Config ---
RANDOM_STATE = 42
MAX_LEN = 256
EMBED_DIM = 100
LSTM_HIDDEN = 128
LSTM_EPOCHS = 15
BERT_EPOCHS = 3
BERT_BATCH = 16


def _evaluate(y_true, y_pred, y_proba=None):
    """Unified metrics including AUC-ROC."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Ham", "Spam"], output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        out["auc_roc"] = float(roc_auc_score(y_true, y_proba))
        out["roc_curve"] = {
            "fpr": roc_curve(y_true, y_proba)[0].tolist(),
            "tpr": roc_curve(y_true, y_proba)[1].tolist(),
        }
    else:
        out["auc_roc"] = None
    return out


def train_lr(texts, labels):
    """TF-IDF + Logistic Regression with cleaning and stop words."""
    cleaned = [clean_text(t, remove_stop_words=False) for t in texts]
    X_train, X_test, y_train, y_test = train_test_split(
        cleaned, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        stop_words="english",
    )
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=RANDOM_STATE)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)[:, 1]
    metrics = _evaluate(y_test, y_pred, y_proba)
    # Refit on full data
    X_full = vectorizer.fit_transform(cleaned)
    clf.fit(X_full, labels)
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
    joblib.dump(clf, MODEL_DIR / "classifier.joblib")
    return metrics, (vectorizer, clf, cleaned)


def train_lstm(texts, labels):
    """Word2Vec (optional) + LSTM with sequence padding."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
    except ImportError as e:
        print("LSTM skip (install torch):", e)
        return None, None
    try:
        from gensim.models import Word2Vec
    except ImportError:
        Word2Vec = None

    tokenized = [tokenize(t) for t in texts]
    word2idx = build_vocab(tokenized, min_count=2)
    vocab_size = len(word2idx)

    # Word2Vec on tokenized corpus (optional); else random init
    w2v = None
    if Word2Vec is not None:
        try:
            w2v = Word2Vec(
                sentences=tokenized,
                vector_size=EMBED_DIM,
                window=5,
                min_count=2,
                workers=2,
                epochs=10,
                seed=RANDOM_STATE,
            )
            w2v.save(str(MODEL_DIR / "word2vec.model"))
        except Exception as e:
            print("Word2Vec not used, using random init:", e)

    emb_matrix = np.random.randn(vocab_size, EMBED_DIM).astype(np.float32) * 0.02
    if w2v is not None:
        for w, i in word2idx.items():
            if w in w2v.wv:
                emb_matrix[i] = w2v.wv[w]

    X_seq = texts_to_sequences(tokenized, word2idx, MAX_LEN)
    y_arr = np.array(labels, dtype=np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X_seq, y_arr, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )

    from models.lstm_net import SpamLSTM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = SpamLSTM(
        vocab_size=vocab_size,
        embedding_dim=EMBED_DIM,
        hidden_dim=LSTM_HIDDEN,
        num_layers=1,
        dropout=0.3,
        padding_idx=0,
        embedding_weights=emb_matrix,
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    net.train()
    for _ in range(LSTM_EPOCHS):
        for xx, yy in train_loader:
            xx, yy = xx.to(device), yy.to(device)
            opt.zero_grad()
            logits = net(xx)
            loss = criterion(logits.unsqueeze(1), yy)
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(X_test, dtype=torch.long).to(device)
        logits = net(X_te_t)
        y_proba = torch.sigmoid(logits).cpu().numpy()
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = _evaluate(y_test.tolist(), y_pred.tolist(), y_proba)

    joblib.dump(word2idx, MODEL_DIR / "word2idx.joblib")
    joblib.dump({"max_len": MAX_LEN, "embed_dim": EMBED_DIM, "hidden_dim": LSTM_HIDDEN}, MODEL_DIR / "lstm_config.joblib")
    torch.save(net.state_dict(), MODEL_DIR / "lstm.pt")
    return metrics, (word2idx, net, w2v)


def train_bert(texts, labels):
    """Lightweight BERT (DistilBERT) for sequence classification."""
    try:
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            Trainer,
            TrainingArguments,
        )
        from datasets import Dataset as HFDataset
        import accelerate  # Trainer 依赖
    except ImportError as e:
        print("BERT skip (install: pip install transformers datasets accelerate):", e)
        return None, None

    model_name = "distilbert-base-uncased"
    cleaned = [clean_text(t, remove_stop_words=False) for t in texts]
    X_train, X_test, y_train, y_test = train_test_split(
        cleaned, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_len = 128

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors=None,
        )

    train_data = HFDataset.from_dict({"text": X_train, "label": y_train})
    test_data = HFDataset.from_dict({"text": X_test, "label": y_test})
    train_data = train_data.map(tokenize_fn, batched=True, remove_columns=["text"])
    test_data = test_data.map(tokenize_fn, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=str(MODEL_DIR / "bert_output"),
        num_train_epochs=BERT_EPOCHS,
        per_device_train_batch_size=BERT_BATCH,
        per_device_eval_batch_size=BERT_BATCH,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=20,
        save_strategy="no",
        seed=RANDOM_STATE,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
        acc = accuracy_score(labels, preds)
        auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
        return {"accuracy": acc, "auc_roc": auc}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=test_data,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    eval_out = trainer.evaluate()

    pred_out = trainer.predict(test_data)
    y_pred = np.argmax(pred_out.predictions, axis=-1)
    probs = torch.softmax(torch.tensor(pred_out.predictions), dim=-1).numpy()[:, 1]
    metrics = _evaluate(y_test, y_pred.tolist(), probs)
    metrics["accuracy"] = float(eval_out.get("eval_accuracy", metrics["accuracy"]))
    metrics["auc_roc"] = float(eval_out.get("eval_auc_roc", metrics.get("auc_roc") or 0))

    model.save_pretrained(MODEL_DIR / "bert")
    tokenizer.save_pretrained(MODEL_DIR / "bert")
    return metrics, (model, tokenizer, max_len)


def main():
    print("Loading dataset...")
    data_root = BASE_DIR
    texts, labels = load_dataset(str(data_root))
    if len(texts) == 0 and BASE_DIR.parent != BASE_DIR:
        data_root = BASE_DIR.parent
        texts, labels = load_dataset(str(data_root))
    if len(texts) == 0:
        ham_dir = data_root / "ham" / "hard_ham"
        spam_dir = data_root / "spam" / "spam"
        print("ERROR: No emails loaded (0 samples).")
        print(f"  Looked for ham at:  {ham_dir}")
        print(f"  Looked for spam at: {spam_dir}")
        print("  Put the dataset in the same folder as train_model.py, with:")
        print("    ham/hard_ham/  (normal emails)")
        print("    spam/spam/    (spam emails)")
        print("  Or unzip your 'archive (2).zip' into that folder.")
        raise SystemExit(1)
    print(f"Loaded {len(texts)} emails (ham={sum(1 for l in labels if l == 0)}, spam={sum(1 for l in labels if l == 1)})")

    all_metrics = {}

    print("\n--- 1. TF-IDF + Logistic Regression (cleaning + stop words) ---")
    lr_metrics, _ = train_lr(texts, labels)
    all_metrics["lr"] = lr_metrics
    print(f"LR Test accuracy: {lr_metrics['accuracy']:.4f}, AUC-ROC: {lr_metrics.get('auc_roc') or 'N/A'}")

    print("\n--- 2. LSTM + Word2Vec (sequence preprocessing) ---")
    lstm_metrics, _ = train_lstm(texts, labels)
    if lstm_metrics:
        all_metrics["lstm"] = lstm_metrics
        print(f"LSTM Test accuracy: {lstm_metrics['accuracy']:.4f}, AUC-ROC: {lstm_metrics.get('auc_roc') or 'N/A'}")

    print("\n--- 3. Lightweight BERT (DistilBERT) ---")
    bert_metrics, _ = train_bert(texts, labels)
    if bert_metrics:
        all_metrics["bert"] = bert_metrics
        print(f"BERT Test accuracy: {bert_metrics['accuracy']:.4f}, AUC-ROC: {bert_metrics.get('auc_roc') or 'N/A'}")

    # Serialize for JSON (drop non-serializable or large)
    def _serialize(m):
        m = dict(m)
        if "roc_curve" in m and m["roc_curve"]:
            # Keep curve short for JSON
            r = m["roc_curve"]
            step = max(1, len(r["fpr"]) // 50)
            m["roc_curve"] = {"fpr": r["fpr"][::step], "tpr": r["tpr"][::step]}
        return m

    with open(MODEL_DIR / "metrics_all.json", "w") as f:
        json.dump({k: _serialize(v) for k, v in all_metrics.items()}, f, indent=2)
    print(f"\nAll metrics saved to {MODEL_DIR / 'metrics_all.json'}")


if __name__ == "__main__":
    main()

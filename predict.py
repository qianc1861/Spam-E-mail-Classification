"""
CDS521 Spam Classification - Load any model (LR / LSTM / BERT) and predict.
"""
from pathlib import Path
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


def _load_lr():
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    classifier = joblib.load(MODEL_DIR / "classifier.joblib")
    return ("lr", vectorizer, classifier, None)


def _load_lstm():
    from preprocess import tokenize, texts_to_sequences
    from models.lstm_net import SpamLSTM
    import torch

    word2idx = joblib.load(MODEL_DIR / "word2idx.joblib")
    config = joblib.load(MODEL_DIR / "lstm_config.joblib")
    max_len = config["max_len"]
    embed_dim = config["embed_dim"]
    hidden_dim = config["hidden_dim"]
    vocab_size = len(word2idx)

    try:
        from gensim.models import Word2Vec
        w2v = Word2Vec.load(str(MODEL_DIR / "word2vec.model"))
    except Exception:
        w2v = None
    emb_matrix = np.zeros((vocab_size, embed_dim), dtype=np.float32)
    if w2v is not None:
        for w, i in word2idx.items():
            if w in w2v.wv:
                emb_matrix[i] = w2v.wv[w]
            else:
                emb_matrix[i] = np.random.randn(embed_dim).astype(np.float32) * 0.02
    else:
        emb_matrix = np.random.randn(vocab_size, embed_dim).astype(np.float32) * 0.02

    net = SpamLSTM(
        vocab_size=vocab_size,
        embedding_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=1,
        dropout=0.3,
        padding_idx=0,
        embedding_weights=emb_matrix,
    )
    state = torch.load(MODEL_DIR / "lstm.pt", map_location="cpu")
    net.load_state_dict(state)
    net.eval()
    return ("lstm", word2idx, net, {"max_len": max_len})


def _load_bert():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    bert_dir = MODEL_DIR / "bert"
    if not (bert_dir / "config.json").exists():
        return None
    tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
    model.eval()
    return ("bert", model, tokenizer, {"max_len": 128})


def load_model(model_type: str):
    """Load model by type: 'lr', 'lstm', 'bert'. Returns (model_type, *artifacts)."""
    if model_type == "lr":
        return _load_lr()
    if model_type == "lstm":
        try:
            return _load_lstm()
        except Exception as e:
            raise FileNotFoundError(f"LSTM model not available: {e}") from e
    if model_type == "bert":
        out = _load_bert()
        if out is None:
            raise FileNotFoundError("BERT model not found. Train with train_model.py first.")
        return out
    raise ValueError(f"Unknown model_type: {model_type}")


def predict(text: str, model_type: str = "lr", artifacts=None):
    """
    Predict spam (1) or ham (0) and P(spam).
    model_type: 'lr' | 'lstm' | 'bert'
    artifacts: optional pre-loaded tuple from load_model(model_type).
    """
    if not text or not text.strip():
        return 0, 0.5

    if artifacts is None:
        artifacts = load_model(model_type)

    kind = artifacts[0]
    if kind == "lr":
        _, vectorizer, classifier, _ = artifacts
        from preprocess import clean_text
        cleaned = clean_text(text, remove_stop_words=False)
        X = vectorizer.transform([cleaned])
        pred = classifier.predict(X)[0]
        proba = classifier.predict_proba(X)[0]
        return int(pred), float(proba[1])

    if kind == "lstm":
        _, word2idx, net, opts = artifacts
        from preprocess import tokenize, texts_to_sequences
        import torch
        max_len = opts["max_len"]
        tokens = tokenize(text)
        seq = texts_to_sequences([tokens], word2idx, max_len)
        with torch.no_grad():
            logits = net(torch.tensor(seq, dtype=torch.long))
            prob_spam = torch.sigmoid(logits).item()
        return (1 if prob_spam >= 0.5 else 0), float(prob_spam)

    if kind == "bert":
        _, model, tokenizer, opts = artifacts
        import torch
        max_len = opts["max_len"]
        from preprocess import clean_text
        cleaned = clean_text(text, remove_stop_words=False)
        enc = tokenizer(
            cleaned,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        with torch.no_grad():
            out = model(**enc)
            logits = out.logits
            probs = torch.softmax(logits, dim=-1)[0]
        prob_spam = probs[1].item()
        return (1 if prob_spam >= 0.5 else 0), float(prob_spam)

    raise ValueError("Unknown model kind")


def available_models():
    """Return list of model types that are available on disk."""
    out = []
    if (MODEL_DIR / "classifier.joblib").exists():
        out.append("lr")
    if (MODEL_DIR / "lstm.pt").exists() and (MODEL_DIR / "word2idx.joblib").exists():
        out.append("lstm")
    if (MODEL_DIR / "bert" / "config.json").exists():
        out.append("bert")
    return out

"""
CDS521 Spam Classification - Interactive web interface (LR / LSTM / BERT).
Run: streamlit run app.py
"""
import json
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


@st.cache_resource
def get_model(model_type: str):
    try:
        from predict import load_model
        return load_model(model_type)
    except Exception as e:
        return None


def main():
    st.set_page_config(
        page_title="CDS521 Spam Detector",
        page_icon="📧",
        layout="centered",
    )
    st.title("📧 Spam Email Detector")
    st.caption("CDS521 Foundation of AI — RNN/Transformer Application (LR · LSTM · BERT)")

    available = []
    try:
        from predict import available_models
        available = available_models()
    except Exception:
        pass
    if not available:
        st.error("No models found. Train the models first, then refresh this page.")
        st.markdown("**Steps:**")
        st.code(
            "# 1. 打开终端，进入项目根目录（即包含 app.py、train_model.py 的文件夹）\n"
            "cd \"" + str(BASE_DIR) + "\"\n\n"
            "# 2. 激活虚拟环境（若已创建）\n"
            "source .venv/bin/activate   # Windows: .venv\\Scripts\\activate\n\n"
            "# 3. 安装依赖（若未安装）\n"
            "pip install -r requirements.txt\n\n"
            "# 4. 训练模型（会生成 model/ 下的 LR，可选 LSTM/BERT）\n"
            "python train_model.py",
            language="bash",
        )
        st.caption(f"模型将保存到: `{MODEL_DIR}`")
        return

    model_type = st.selectbox(
        "Choose model",
        options=available,
        format_func=lambda x: {"lr": "TF-IDF + Logistic Regression", "lstm": "LSTM + Word2Vec", "bert": "DistilBERT"}.get(x, x),
        key="model_choice",
    )

    artifacts = get_model(model_type)
    if artifacts is None:
        st.warning(f"Failed to load model **{model_type}**. Ensure it is trained and files exist in `model/`.")
        return

    st.markdown("Paste the **subject + body** of an email below (or plain text).")
    user_input = st.text_area(
        "Email content",
        height=200,
        placeholder="Paste your email here...",
        label_visibility="collapsed",
        key="email_input",
    )

    col1, col2, _ = st.columns([1, 1, 2])
    with col1:
        run_btn = st.button("🔍 Classify", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("Clear", use_container_width=True)

    if clear_btn and "email_input" in st.session_state:
        st.session_state.email_input = ""
        st.rerun()

    if run_btn or user_input.strip():
        if not user_input.strip():
            st.warning("Please enter some text to classify.")
        else:
            try:
                from predict import predict
                with st.spinner("Classifying..."):
                    label, prob_spam = predict(user_input, model_type=model_type, artifacts=artifacts)
            except Exception as e:
                st.error(f"Prediction error: {e}")
                label, prob_spam = 0, 0.5
            prob_ham = 1.0 - prob_spam
            if label == 1:
                st.error(f"**Spam** — confidence: {prob_spam:.1%}")
            else:
                st.success(f"**Ham (Not Spam)** — confidence: {prob_ham:.1%}")
            st.progress(prob_spam)
            st.caption(f"P(Spam) = {prob_spam:.2%}  |  P(Ham) = {prob_ham:.2%}")

    st.divider()
    # Evaluation tab: metrics and ROC
    metrics_file = MODEL_DIR / "metrics_all.json"
    if metrics_file.exists():
        with st.expander("📊 Evaluation metrics (all models)"):
            try:
                with open(metrics_file) as f:
                    all_m = json.load(f)
                for name, m in all_m.items():
                    name_display = {"lr": "LR (TF-IDF)", "lstm": "LSTM", "bert": "BERT"}.get(name, name)
                    acc = m.get("accuracy")
                    auc = m.get("auc_roc")
                    acc_s = f"{acc:.4f}" if acc is not None else "N/A"
                    auc_s = f", AUC-ROC: {auc:.4f}" if auc is not None else ""
                    st.markdown(f"**{name_display}** — Accuracy: {acc_s}{auc_s}")
                if model_type in all_m and all_m[model_type].get("roc_curve"):
                    try:
                        import matplotlib.pyplot as plt
                        r = all_m[model_type]["roc_curve"]
                        fig, ax = plt.subplots()
                        ax.plot(r["fpr"], r["tpr"])
                        ax.set_xlabel("FPR")
                        ax.set_ylabel("TPR")
                        ax.set_title(f"ROC curve ({model_type})")
                        st.pyplot(fig)
                        plt.close(fig)
                    except Exception:
                        pass
            except Exception as e:
                st.caption(f"Could not load metrics: {e}")

    st.caption("Preprocessing: cleaning, stop words; Models: TF-IDF+LR, LSTM+Word2Vec, DistilBERT.")


if __name__ == "__main__":
    main()

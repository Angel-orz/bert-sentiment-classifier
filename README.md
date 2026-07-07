# BERT Sentiment Classifier 🎯

> **Fine-tune BERT for sentiment analysis on SST-2 — 90%+ accuracy in 10 minutes**

A complete HuggingFace workflow project: load pretrained BERT → tokenize data → fine-tune → evaluate → deploy inference.

---

## 🚀 Quick Demo

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis", model="Angel-orz/bert-sst2-sentiment")
result = classifier("This movie was absolutely fantastic!")
# [{'label': 'POSITIVE', 'score': 0.998}]
```

---

## 📂 Project Structure

```
bert-sentiment-classifier/
├── notebooks/
│   └── bert_sentiment_finetune.ipynb   # Full training walkthrough
├── src/
│   └── inference.py                    # Inference script
├── docs/
│   └── project-notes.md                # Design decisions & learnings
├── models/                             # Saved model checkpoints
├── requirements.txt
└── README.md
```

---

## 🧠 What This Project Demonstrates

| Skill | Description |
|-------|-------------|
| **HuggingFace Ecosystem** | Transformers, Datasets, Trainer API |
| **BERT Architecture** | 12-layer Transformer Encoder, [CLS] token, WordPiece tokenizer |
| **Transfer Learning** | Fine-tune pretrained BERT on custom data |
| **NLP Pipeline** | Tokenize → Train → Evaluate → Inference |
| **Production Practices** | Model saving, reloading, inference optimization |

---

## 🔬 Technical Details

### Model Architecture
```
BERT-base-uncased
├── 12 Transformer Encoder Layers
├── 768 Hidden Dimensions
├── 12 Attention Heads per Layer
├── 110M Total Parameters
└── Trained on: Wikipedia + BookCorpus (3.3B words)
```

### Fine-tuning Strategy
- **Learning Rate:** 2e-5 (standard BERT fine-tuning rate)
- **Epochs:** 3
- **Batch Size:** 16
- **Max Sequence Length:** 128 tokens
- **Optimizer:** AdamW with weight decay

### Dataset: SST-2 (Stanford Sentiment Treebank)
- 67K training samples, 872 validation samples
- Binary classification: Positive / Negative movie reviews
- GLUE benchmark standard

---

## ⚡ Setup & Run

### Install
```bash
git clone https://github.com/Angel-orz/bert-sentiment-classifier.git
cd bert-sentiment-classifier
pip install -r requirements.txt
```

### Train
```bash
jupyter lab notebooks/bert_sentiment_finetune.ipynb
```

### Inference
```python
from src.inference import SentimentClassifier

classifier = SentimentClassifier("models/bert-sst2-best")
print(classifier.predict("This product is amazing!"))
# SentimentPrediction(label='POSITIVE', confidence=0.998)
```

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Accuracy | ~92% |
| F1 Score | ~92% |
| Training Time | ~10 min (MPS) / ~15 min (CPU) |

---

## 🛠️ Tech Stack

- **PyTorch** 2.2 — Deep learning framework
- **Transformers** — HuggingFace model loading
- **Datasets** — Data loading & preprocessing
- **scikit-learn** — Evaluation metrics
- **Jupyter** — Interactive development

---

## 👤 Author

**Angel Yang** — AI Engineer in training
- M.Sc. Mechatronics & Information Engineering, KIT
- 3 years C++/C# software engineering experience
- Transitioning to AI/ML engineering

---

*Built as part of a 150-day AI Engineer career transition journey.*

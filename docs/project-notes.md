# Project Notes — BERT Sentiment Classifier

## Design Decisions

### Why BERT-base-uncased?
- 110M parameters — small enough to fine-tune on a laptop
- Uncased (lowercase) — sentiment doesn't depend on capitalization
- Standard benchmark model — easy to compare results

### Why SST-2 Dataset?
- Binary classification — simplest NLP task to validate the pipeline
- Well-studied — known baselines to compare against
- Small — trains in ~10 min, fast iteration

### Why Learning Rate 2e-5?
- Standard for BERT fine-tuning (from original paper)
- Higher rates (>5e-5) can cause catastrophic forgetting of pretrained knowledge
- Lower rates (<1e-5) converge too slowly

## What I Learned

1. Tokenizer automatically adds [CLS] (101) at start and [SEP] (102) at end
2. DataCollatorWithPadding handles dynamic batching — much faster than padding all to max_len
3. Trainer API saves best model automatically — no manual checkpoint logic needed
4. BERT fine-tuning is surprisingly fast — 10 min for 92% accuracy on SST-2
5. The [CLS] token output is a learned "sentence summary" — used for classification

## Potential Improvements

- Try other models: DistilBERT (faster), RoBERTa (better accuracy)
- Multi-class sentiment (1-5 stars instead of binary)
- Add data augmentation (back-translation)
- Export to ONNX for faster inference
- Deploy on HuggingFace Spaces as an interactive demo

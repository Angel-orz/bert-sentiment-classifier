"""Inference script for fine-tuned BERT sentiment classifier."""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dataclasses import dataclass


@dataclass
class SentimentPrediction:
    """Prediction result from sentiment classifier."""
    label: str
    confidence: float


class SentimentClassifier:
    """Load a fine-tuned BERT model and run inference.

    Usage:
        classifier = SentimentClassifier("models/bert-sst2-best")
        result = classifier.predict("This product is amazing!")
        print(f"{result.label} ({result.confidence:.1%})")
    """

    def __init__(self, model_path: str):
        """Load tokenizer and model from saved checkpoint.

        Args:
            model_path: Path to saved model directory
        """
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path
        ).to(self.device)
        self.model.eval()
        self.label_map = {0: "NEGATIVE", 1: "POSITIVE"}

    def predict(self, text: str) -> SentimentPrediction:
        """Predict sentiment for a single text.

        Args:
            text: Input text to classify

        Returns:
            SentimentPrediction with label and confidence score
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_class].item()

        return SentimentPrediction(
            label=self.label_map[pred_class],
            confidence=confidence,
        )

    def predict_batch(self, texts: list[str]) -> list[SentimentPrediction]:
        """Predict sentiment for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of SentimentPrediction objects
        """
        return [self.predict(text) for text in texts]


# ========== Quick Test ==========
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python inference.py <model_path> [text]")
        print("Example: python inference.py models/bert-sst2-best 'I love this!'")
        sys.exit(1)

    model_path = sys.argv[1]
    classifier = SentimentClassifier(model_path)

    test_texts = [
        "This movie was absolutely fantastic! I loved every minute.",
        "Terrible waste of time and money. Would not recommend.",
        "It was okay, nothing special but not bad either.",
        "The acting was brilliant and the plot kept me on edge.",
    ]

    for text in test_texts:
        result = classifier.predict(text)
        print(f"Text: {text}")
        print(f"  → {result.label} ({result.confidence:.1%})\n")

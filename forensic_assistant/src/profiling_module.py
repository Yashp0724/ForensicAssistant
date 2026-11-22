import torch
from transformers import pipeline, BertForSequenceClassification, BertTokenizer
import os

class ProfilingModule:
    def __init__(self, sentiment_model_path=None, profiling_model_path=None):
        # Load pre-trained sentiment analysis pipeline if no fine-tuned model is provided
        if sentiment_model_path and os.path.exists(sentiment_model_path):
            self.sentiment_tokenizer = BertTokenizer.from_pretrained(sentiment_model_path)
            self.sentiment_model = BertForSequenceClassification.from_pretrained(sentiment_model_path)
            self.sentiment_pipeline = pipeline("sentiment-analysis", model=self.sentiment_model, tokenizer=self.sentiment_tokenizer)
            print(f"Loaded fine-tuned sentiment model from {sentiment_model_path}")
        else:
            self.sentiment_pipeline = pipeline("sentiment-analysis")
            print("Loaded default sentiment model.")

        # Load fine-tuned psychological profiling model
        if profiling_model_path and os.path.exists(profiling_model_path):
            self.profiling_tokenizer = BertTokenizer.from_pretrained(profiling_model_path)
            self.profiling_model = BertForSequenceClassification.from_pretrained(profiling_model_path)
            print(f"Loaded fine-tuned psychological profiling model from {profiling_model_path}")
        else:
            self.profiling_tokenizer = None
            self.profiling_model = None
            print("No fine-tuned psychological profiling model found. Using placeholder.")

    def get_sentiment(self, text):
        result = self.sentiment_pipeline(text)
        return result[0]

    def get_psychological_profile(self, text):
        if self.profiling_model and self.profiling_tokenizer:
            inputs = self.profiling_tokenizer(text, return_tensors='pt', truncation=True, padding=True)
            outputs = self.profiling_model(**inputs)
            logits = outputs.logits
            predicted_class_id = logits.argmax().item()
            predicted_label = self.profiling_model.config.id2label[predicted_class_id]
            return {"traits": predicted_label, "confidence": torch.softmax(logits, dim=1)[0][predicted_class_id].item()}
        else:
            print(f"Generating psychological profile for: {text} (using placeholder)")
            return {"traits": "placeholder", "confidence": 0.0}



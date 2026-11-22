import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd

# Placeholder for a sentiment analysis dataset
# In a real scenario, you would load a proper dataset with text and sentiment labels (positive, negative, neutral).
# For demonstration, we'll create a dummy dataset.

def create_dummy_sentiment_dataset():
    data = {
        'text': [
            "This is a fantastic product! I love it.",
            "I am very disappointed with the service.",
            "The weather is neither good nor bad today.",
            "Absolutely amazing experience, highly recommend.",
            "Terrible quality, complete waste of money."
        ],
        'label': [
            'positive',
            'negative',
            'neutral',
            'positive',
            'negative'
        ]
    }
    df = pd.DataFrame(data)
    return Dataset.from_pandas(df)

class BertSentimentFineTuner:
    def __init__(self, model_name='bert-base-uncased', num_labels=3):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    def tokenize_function(self, examples):
        return self.tokenizer(examples['text'], truncation=True, padding='max_length')

    def fine_tune(self, dataset, output_dir='./results/sentiment_model'):
        # Map labels to integers
        unique_labels = dataset.unique('label')
        label_to_id = {label: i for i, label in enumerate(unique_labels)}
        id_to_label = {i: label for i, label in enumerate(unique_labels)}
        self.model.config.id2label = id_to_label
        self.model.config.label2id = label_to_id

        def map_labels_to_ids(examples):
            examples['label'] = label_to_id[examples['label']]
            return examples

        tokenized_dataset = dataset.map(self.tokenize_function, batched=True)
        tokenized_dataset = tokenized_dataset.map(map_labels_to_ids)
        tokenized_dataset = tokenized_dataset.remove_columns(["text"])
        tokenized_dataset.set_format("torch")

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=1,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=8,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
        )

        trainer.train()
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Fine-tuned sentiment model saved to {output_dir}")

if __name__ == '__main__':
    # Example usage:
    sentiment_dataset = create_dummy_sentiment_dataset()
    fine_tuner = BertSentimentFineTuner(num_labels=len(sentiment_dataset.unique('label')))
    fine_tuner.fine_tune(sentiment_dataset)



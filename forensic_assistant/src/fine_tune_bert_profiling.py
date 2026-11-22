import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd

# Placeholder for a psychological profiling dataset
# In a real scenario, you would load a proper dataset like essays labeled with Big Five traits.
# For demonstration, we'll create a dummy dataset.

def create_dummy_profiling_dataset():
    data = {
        'text': [
            "I enjoy helping others and am always willing to cooperate.",
            "I tend to be disorganized and often forget to do things.",
            "I am very outgoing and love to be around people.",
            "I worry a lot about things and get stressed easily.",
            "I am open to new experiences and enjoy intellectual discussions.",
            "I prefer to stick to my routines and don't like changes."
        ],
        'label': [
            'agreeableness',
            'low_conscientiousness',
            'extraversion',
            'neuroticism',
            'openness',
            'low_openness'
        ]
    }
    df = pd.DataFrame(data)
    return Dataset.from_pandas(df)

class BertProfilingFineTuner:
    def __init__(self, model_name='bert-base-uncased', num_labels=6):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    def tokenize_function(self, examples):
        return self.tokenizer(examples['text'], truncation=True, padding='max_length')

    def fine_tune(self, dataset, output_dir='./results/profiling_model'):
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
        print(f"Fine-tuned profiling model saved to {output_dir}")

if __name__ == '__main__':
    # Example usage:
    profiling_dataset = create_dummy_profiling_dataset()
    fine_tuner = BertProfilingFineTuner(num_labels=len(profiling_dataset.unique('label')))
    fine_tuner.fine_tune(profiling_dataset)



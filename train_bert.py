#Fine-tune bert-base-uncased as the five-class semantic urgency classifier.

#Reads data/train.csv and data/val.csv produced by generate_corpus.py and
#saves the best checkpoint (highest weighted F1 on validation) to
#./bert_semantic_classifier/best.

#Usage:  python train_bert.py

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (BertTokenizer, BertForSequenceClassification,
                          TrainingArguments, Trainer)

CATEGORIES = ["healthcare_emergency", "realtime_safety_alert",
              "information_update", "healthcare_monitoring", "routine_data"]
label_to_id = {c: i for i, c in enumerate(CATEGORIES)}

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128


class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(texts, truncation=True, padding=True,
                                   max_length=max_length)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="weighted")}


def main():
    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")

    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(CATEGORIES))

    train_ds = TextClassificationDataset(
        train_df["text"].tolist(),
        [label_to_id[l] for l in train_df["label"]], tokenizer)
    val_ds = TextClassificationDataset(
        val_df["text"].tolist(),
        [label_to_id[l] for l in val_df["label"]], tokenizer)

    args = TrainingArguments(
        output_dir="./bert_semantic_classifier",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, compute_metrics=compute_metrics)
    trainer.train()
    print(trainer.evaluate())

    trainer.save_model("./bert_semantic_classifier/best")
    tokenizer.save_pretrained("./bert_semantic_classifier/best")


if __name__ == "__main__":
    main()

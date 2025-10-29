import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments

class GrammarDataset(Dataset):
    def __init__(self, path="./dataset1.json", tokenizer=None, max_len=64):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.tokenizer = tokenizer
        self.max_len = max_len
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        wrong_text = item["wrong"] + " </s> <2mr>"
        correct_text = item["correct"]

        enc = self.tokenizer(
            wrong_text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        dec = self.tokenizer(
            correct_text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": dec["input_ids"].squeeze()
        }


model_path = "./model"     
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

# loadnig dataset
dataset_path = "./dataset1.json"
dataset = GrammarDataset(path=dataset_path, tokenizer=tokenizer)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    logging_dir="./logs",
    logging_steps=10,
    save_total_limit=2,
    save_steps=50
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)


trainer.train()


trainer.save_model("./finetuned_model")
tokenizer.save_pretrained("./finetuned_model")

print("Training complete ")

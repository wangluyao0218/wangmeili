import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from preprocess import read_data
class ToutiaoDataset(Dataset):
    def __init__(self, data, tokenizer, label2id, max_length):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        text = item["title"] + " " + item["keywords"]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        label = self.label2id[item["label_id"]]
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

def get_dataloaders(config):
    train_data = read_data(config["train_path"])
    dev_data = read_data(config["dev_path"])
    test_data = read_data(config["test_path"])

    with open(config["label_map_path"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    label2id = label_map["label2id"]
    tokenizer = BertTokenizer.from_pretrained(config["model_path"])

    train_dataset = ToutiaoDataset(
        train_data, tokenizer, label2id, config["max_length"]
    )
    dev_dataset = ToutiaoDataset(
        dev_data, tokenizer, label2id, config["max_length"]
    )
    test_dataset = ToutiaoDataset(
        test_data, tokenizer, label2id, config["max_length"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    return train_loader, dev_loader, test_loader, tokenizer, label_map
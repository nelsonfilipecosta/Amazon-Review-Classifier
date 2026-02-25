import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Dict, Optional


class Amazon_Review_Dataset(Dataset):
    "PyTorch Dataset for Amazon review classification with text embeddings, ratings and reviewer indices."

    def __init__(self, text_embeddings:Dict[str,torch.Tensor], ratings:torch.Tensor, reviewer_idx:torch.Tensor, labels:torch.Tensor) -> None:
        self.text_embeddings = text_embeddings
        self.ratings = ratings
        self.reviewer_idx = reviewer_idx
        self.labels = labels

    def __getitem__(self, idx:int) -> Dict[str,torch.Tensor]:
        item = {key: value[idx] for key, value in self.text_embeddings.items()}
        # item["input_ids"] = self.text_embeddings["input_ids"][idx]
        # item["attention_mask"] = self.text_embeddings["attention_mask"][idx]
        item["ratings"] = self.ratings[idx]
        item["reviewer_idx"] = self.reviewer_idx[idx]
        item["labels"] = self.labels[idx]
        return item

    def __len__(self) -> int:
        return self.labels.shape[0]


def create_dataloader(path:str, model_name:str, batch_size:int, tiny_subset:Optional[int]=None) -> DataLoader:
    "PyTorch DataLoader for Amazon_Review_Classification dataset."

    # read pre-processed data
    df = pd.read_csv(path)

    # initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # prepare inputs and labels
    text_embeddings = tokenizer(list(df["summary"]), list(df["reviewText"]), truncation=True, padding=True, return_tensors="pt")
    ratings = torch.tensor(df["overall"].values, dtype=torch.float32)
    reviewer_idx = torch.tensor(df["reviewer_idx"].values, dtype=torch.int64)
    labels = torch.tensor(df["helpful_binary_score"].values, dtype=torch.float32)

    # generate dataset
    dataset = Amazon_Review_Dataset(text_embeddings, ratings, reviewer_idx, labels)

    # debug code on smaller dataset
    if tiny_subset is not None:
        indices = list(range(min(tiny_subset, len(dataset))))
        dataset = Subset(dataset, indices)

    # generate dataloader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return dataloader
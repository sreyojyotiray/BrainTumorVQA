import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class VQADataset(Dataset):
    def __init__(self, vqa_csv, image_root, tokenizer, img_size=224, max_len=32):
        import pandas as pd
        self.samples = pd.read_csv(vqa_csv)
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # for grayscale MRI
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples.iloc[idx]
        img_path = os.path.join(self.image_root, row["image_path"])
        question = row["question"]
        answer = row["answer"]

        # load image
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # tokenize question
        enc = self.tokenizer(
            question,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "image": image,
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "answer": answer
        }

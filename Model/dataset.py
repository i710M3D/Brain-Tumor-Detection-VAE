import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pytorch_lightning as pl

class BrainDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.img_files = [
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith(('.jpg', '.png'))
        ]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image

class BrainDataModule(pl.LightningDataModule):
    def __init__(self, data_dir, batch_size=64, transform=None):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.transform = transform

    def setup(self, stage=None):
        full_dataset = BrainDataset(self.data_dir, transform=self.transform)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        self.traindataset, self.valdataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.traindataset, batch_size=self.batch_size, shuffle=True)
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.valdataset, batch_size=self.batch_size, shuffle=False)


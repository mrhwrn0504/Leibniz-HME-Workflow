import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
from zipfile import ZipFile
import yaml


import numpy as np
import lightning.pytorch as pl
import torch
from comer.datamodule.dataset import LHDataset
from PIL import Image
from torch import FloatTensor, LongTensor
from torch.utils.data.dataloader import DataLoader

from .vocab import vocab


MAX_SIZE = 32e4  # change here according to your GPU memory


@dataclass
class Batch:
    img_bases: List[str]  # [b,]
    imgs: FloatTensor  # [b, 1, H, W]
    mask: LongTensor  # [b, H, W]
    indices: List[List[int]]  # [b, l]
    context_features: Optional[FloatTensor] = None  # [b, c_dim]

    def __len__(self) -> int:
        return len(self.img_bases)

    def to(self, device) -> "Batch":
        return Batch(
            img_bases=self.img_bases,
            imgs=self.imgs.to(device),
            mask=self.mask.to(device),
            indices=self.indices,
            context_features=self.context_features.to(device) if self.context_features is not None else None,
        )


def collate_fn(batch):
    # assert len(batch) == 1
    heights_x = []
    widths_x = []
    fnames = []
    images_x = []
    seqs_y = []
    context_features = torch.zeros(len(batch), 2048)  # assuming context feature dim is 2048
    for i in range(len(batch)):
        # print(f'batch[{i}] len:', len(batch[i]))
        this_batch = batch[i]
        fnames.append(this_batch[0])
        images_x.append(this_batch[1])
        seqs_y.append(vocab.words2indices(this_batch[2]))
        # context_features.append(this_batch[3] if len(this_batch) > 3 else None)
        if this_batch[3] is not None:
            context_features[i, :] = this_batch[3]
        else:
            context_features = None
        heights_x.append(this_batch[1].size(1))
        widths_x.append(this_batch[1].size(2))
    n_samples = len(heights_x)
    max_height_x = max(heights_x)
    max_width_x = max(widths_x)

    x = torch.zeros(n_samples, 1, max_height_x, max_width_x)
    x_mask = torch.ones(n_samples, max_height_x, max_width_x, dtype=torch.bool)
    for idx, s_x in enumerate(images_x):
        x[idx, :, : heights_x[idx], : widths_x[idx]] = s_x
        x_mask[idx, : heights_x[idx], : widths_x[idx]] = 0

    # return fnames, x, x_mask, seqs_y
    return Batch(fnames, x, x_mask, seqs_y, context_features)


class LHDatamodule(pl.LightningDataModule):
    def __init__(
        self,
        datalist_path: str = "./exps/datalist/",
        dataroot_path: str = "./data/",
        train_batch_size: int = 8,
        eval_batch_size: int = 4,
        num_workers: int = 5,
        scale_aug: bool = False,
        context: bool = False,
        img_format: str = 'png',
    ) -> None:
        super().__init__()
        # self.zipfile_path = zipfile_path
        self.datalist_path = datalist_path
        self.dataroot_path = dataroot_path
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        self.scale_aug = scale_aug
        self.context = context
        self.img_format = img_format


        # print(f"Load data from: {self.zipfile_path}")
    def initdatasets(self, tag) -> dict:
        datalist = os.path.join(self.datalist_path, f"{tag}.txt")
        data = []
        with open(datalist, "r") as f:
            lines = f.readlines()
            for line in lines:
                items = line.strip().split('\t')
                img_name = items[0].split('.')[0]
                latex = items[1].split(' ')
                img_path = os.path.join(self.dataroot_path, 'hme_images', img_name + '.' + self.img_format)
                if self.context:
                    context_path = os.path.join(self.dataroot_path, 'context_features', img_name + '.pt')
                else:
                    context_path = None
                data.append((img_name, img_path, latex, context_path))
        return data
    
    def setup(self, stage: Optional[str] = None) -> None:
        if stage == 'fit' or stage is None:
            self.train_dataset = LHDataset(
                data=self.initdatasets('train'),
                is_train=True,
                scale_aug=self.scale_aug,
            )
            self.val_dataset = LHDataset(
                data=self.initdatasets('val'),
                is_train=False,
                scale_aug=False,
            )
        if stage == 'predict' or stage is None:
            self.test_dataset = LHDataset(
                data=self.initdatasets('test'),
                is_train=False,
                scale_aug=False,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )
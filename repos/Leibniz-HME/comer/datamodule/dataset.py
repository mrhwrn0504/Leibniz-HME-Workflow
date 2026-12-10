import torchvision.transforms as tr
from torch.utils.data.dataset import Dataset    
from PIL import Image
import torch
import os
import numpy as np

from .transforms import ScaleAugmentation, ScaleToLimitRange

K_MIN = 0.7
K_MAX = 1.4

H_LO = 16
H_HI = 256
W_LO = 16
W_HI = 1024


class LHDataset(Dataset):
    # scale_aug: scaling augmentation
    def __init__(self, data, is_train: bool, scale_aug: bool) -> None:
        super().__init__()
        self.data = data
        trans_list = []
        if is_train and scale_aug:
            # Randomly scales the image height and width by a factor between K_MIN and K_MAX
            trans_list.append(ScaleAugmentation(K_MIN, K_MAX))

        trans_list += [
            # Resizes the image to ensure its width and height are within specific bounds
            ScaleToLimitRange(w_lo=W_LO, w_hi=W_HI, h_lo=H_LO, h_hi=H_HI),
            tr.ToTensor(),
        ]
        self.transform = tr.Compose(trans_list)
        print(f"LHDataset initialized with {len(self.data)} samples. is_train={is_train}")

    def __getitem__(self, idx):
        # caption : LaTeX sequence
        # fname : filename
        # fname, img, caption = self.ds[idx]
        fname, img_path, caption, context_path = self.data[idx]
        img = Image.open(img_path).convert("L") # grayscale
        img = np.array(img)
        # load pt context features
        if context_path is None:
            context_features = None
        elif os.path.exists(context_path):
                # print("Loading context features from:", context_path)
                context_features = torch.load(context_path, map_location='cpu')
        else:
            context_features = None
        # img = [self.transform(im) for im in img]
        img = self.transform(img)
        return fname, img, caption, context_features

    def __len__(self):
        return len(self.data)

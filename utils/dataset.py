# utils/dataset.py
# Dataset: 支持 DRIVE / CHASE 格式：images/ masks/ optional ROI/
import os
from glob import glob
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    m = (m > 127).astype('uint8')
    return m

class FundusVesselDataset(Dataset):
    def __init__(self, images_dir, masks_dir, roi_dir=None, resize=(512,512), augment=False):
        self.images = sorted(glob(os.path.join(images_dir, '*')))
        self.masks = sorted(glob(os.path.join(masks_dir, '*')))
        assert len(self.images) == len(self.masks), f'image/mask count mismatch: {len(self.images)} vs {len(self.masks)}'
        self.rois = None
        if roi_dir and os.path.exists(roi_dir):
            roi_files = sorted(glob(os.path.join(roi_dir, '*')))
            if len(roi_files) == len(self.images):
                self.rois = roi_files
        self.resize = resize
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = read_image(self.images[idx])
        mask = read_mask(self.masks[idx])
        if self.rois:
            roi = read_mask(self.rois[idx])
        else:
            roi = np.ones_like(mask)

        if self.resize:
            img = cv2.resize(img, self.resize, interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, self.resize, interpolation=cv2.INTER_NEAREST)
            roi = cv2.resize(roi, self.resize, interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() > 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
                roi = np.fliplr(roi).copy()
            if random.random() > 0.5:
                img = np.flipud(img).copy()
                mask = np.flipud(mask).copy()
                roi = np.flipud(roi).copy()

        img = img.astype('float32') / 255.0
        img = np.transpose(img, (2,0,1)).astype('float32')
        mask = mask.astype('float32')[None,...]
        roi = roi.astype('float32')[None,...]

        return torch.from_numpy(img), torch.from_numpy(mask), torch.from_numpy(roi), os.path.basename(self.images[idx])
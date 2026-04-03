# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os, json, torch
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
import random
import cv2
import torchvision.transforms as T
import torch.nn.functional as F


class UltrasoundSpeckleAugmentor:
    
    def __init__(self, 
                 prob=0.5,
                 psf_sigma_range=(0.5, 2.0),
                 speckle_range=(0.05, 0.25),
                 tgc_range=(0.0, 0.4),
                 preserve_mask=True):
        self.prob = prob
        self.psf_range = psf_sigma_range
        self.speckle_range = speckle_range
        self.tgc_range = tgc_range
        self.preserve_mask = preserve_mask
        
    def __call__(self, image, mask=None):
        
        if torch.rand(1).item() > self.prob:
            return (image, mask) if mask is not None else image
            
        psf_sigma = np.random.uniform(*self.psf_range)
        speckle_scale = np.random.uniform(*self.speckle_range)
        tgc_decay = np.random.uniform(*self.tgc_range)
        


        _, H, W = image.shape
        device = image.device
        
        if psf_sigma > 0.3:
            kernel_size = int(6 * psf_sigma) | 1
            x = torch.arange(kernel_size, device=device) - kernel_size // 2
            gauss_1d = torch.exp(-x**2 / (2 * psf_sigma**2))
            gauss_2d = gauss_1d.view(1, -1) * gauss_1d.view(-1, 1)
            gauss_2d = gauss_2d / gauss_2d.sum()
            gauss_2d = gauss_2d.view(1, 1, kernel_size, kernel_size).repeat(image.size(0), 1, 1, 1)
            
            image_blur = F.conv2d(image.unsqueeze(0), gauss_2d, padding=kernel_size//2, groups=image.size(0))
            image_blur = image_blur.squeeze(0)
        else:
            image_blur = image
            
        u = torch.randn_like(image_blur) * speckle_scale
        v = torch.randn_like(image_blur) * speckle_scale
        rayleigh_noise = torch.sqrt(u**2 + v**2 + 1e-8)
        
        image_speckle = image_blur * (1.0 + rayleigh_noise)
        
        if tgc_decay > 0.05:
            depth = torch.linspace(0, 1, H, device=device).view(H, 1)
            tgc_factor = torch.exp(-tgc_decay * depth)  # [H, 1]
            image_speckle = image_speckle * tgc_factor.unsqueeze(0)
        
        image_aug = torch.clamp(image_speckle, 0.0, 1.0)
        
        if mask is not None and self.preserve_mask:
            return image_aug, mask
        return image_aug


class SegDataset(Dataset):


    IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

    def __init__(self,
                 img_dir,
                 mask_dir,
                 config,
                 img_size=512,
                 val=False):
        self.img_dir   = Path(img_dir)
        self.mask_dir  = Path(mask_dir) if mask_dir else None
        self.img_size  = img_size
        self.val       = val
        self.config    = config
        self.speckle = UltrasoundSpeckleAugmentor(prob=0.7) 

        if not val:
            self.points_dir = self.mask_dir.parent / 'points_boundary2'
            assert self.points_dir.exists(), f'Missing {self.points_dir}'

        self.ids = [p.stem for p in self.img_dir.iterdir()
                    if p.suffix.lower() in self.IMG_EXTS]

        self.to_tensor = T.Compose([T.ToTensor()])

        self.clahe_tf = A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0)

    def _augment_train(self, image, mask, points):
        image = cv2.resize(image, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  (self.img_size, self.img_size),
                           interpolation=cv2.INTER_NEAREST)
        points = cv2.resize(points, (self.img_size, self.img_size),
                            interpolation=cv2.INTER_NEAREST)

        # rotate
        if self.config["training"]["data_augmentation"]["rotate"]["enable"]:
            angle = random.randint(
                self.config["training"]["data_augmentation"]["rotate"]["range"][0],
                self.config["training"]["data_augmentation"]["rotate"]["range"][1])
            center = (self.img_size // 2, self.img_size // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            image  = cv2.warpAffine(image, M, (self.img_size, self.img_size),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
            mask   = cv2.warpAffine(mask, M, (self.img_size, self.img_size),
                                    flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            points = cv2.warpAffine(points, M, (self.img_size, self.img_size),
                                    flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # flip
        if self.config["training"]["data_augmentation"]["flip"]:
            if random.random() > 0.5:
                image  = cv2.flip(image,  1)
                mask   = cv2.flip(mask,   1)
                points = cv2.flip(points, 1)

        if self.config["training"]["data_augmentation"]["clahe"]:
            image = self.clahe_tf(image=image)['image']

        if self.config["training"]["data_augmentation"]["random_brightness"] or \
           self.config["training"]["data_augmentation"]["random_contrast"] or \
           self.config["training"]["data_augmentation"]["random_blur"]:
            aug = A.Compose([
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5)
                    if self.config["training"]["data_augmentation"]["random_brightness"] else A.NoOp(),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5)
                    if self.config["training"]["data_augmentation"]["random_contrast"] else A.NoOp(),
                A.Blur(blur_limit=3, p=0.3)
                    if self.config["training"]["data_augmentation"]["random_blur"] else A.NoOp(),
            ])
            image = aug(image=image)['image']

        return image, mask, points

    def _augment_val(self, image, mask=None):
        image = cv2.resize(image, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, (self.img_size, self.img_size),
                              interpolation=cv2.INTER_NEAREST)

        if self.config["validation"]["data_augmentation"]["clahe"]:
            image = self.clahe_tf(image=image)['image']
        return image, mask

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img_path = next(self.img_dir.glob(f'{name}.*'))

        try:
            # image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

            image = cv2.imread(str(img_path))[:, :, ::-1]
            original_h, original_w = image.shape[:2]
            size_tensor = torch.tensor([original_h, original_w], dtype=torch.long)

            mask = None
            if self.mask_dir:
                mask_path = self.mask_dir / f'{name}.png'
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if self.val:
                image, mask = self._augment_val(image, mask)
                image = self.to_tensor(image)
                if mask is not None:
                    mask = torch.from_numpy(mask).long()
                else:
                    mask = torch.zeros((self.img_size, self.img_size), dtype=torch.long)
                
                return image, mask, name, size_tensor

            else:
                points_path = self.points_dir / f'{name}.png'
                points = cv2.imread(str(points_path), cv2.IMREAD_GRAYSCALE)
                if points is None:
                    raise FileNotFoundError(f'Missing points file {points_path}')
                points = (points > 0).astype(np.uint8)

                image, mask, points = self._augment_train(image, mask, points)
                
                image = self.to_tensor(image)
                mask = torch.from_numpy(mask).long()
                points = torch.from_numpy(points).float()
                
                if hasattr(self, 'speckle') and self.speckle is not None:
                    image = self.speckle(image)

                return image, mask, points, name, size_tensor

        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return (None, None, None, None) if not self.val else (None, None, None)
        


        
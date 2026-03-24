# data_processing.py for tacc_accumGrad_augment

import os
import imageio.v2 as imageio
import torch
from torch.utils.data import Dataset
import numpy as np

import random
import torchvision.transforms.functional as F

from torch.utils.data import DataLoader


def hflip_boxes_yolo(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: (N, 5) con [cls, cx, cy, w, h] normalizado (0-1).
    Flip horizontal: cx' = 1 - cx.
    """
    if boxes.numel() == 0:
        return boxes
    out = boxes.clone()
    out[:, 1] = 1.0 - boxes[:, 1]  # cx
    return out

def vflip_boxes_yolo(boxes: torch.Tensor) -> torch.Tensor:
    """
    Flip vertical: cy' = 1 - cy.
    """
    if boxes.numel() == 0:
        return boxes
    out = boxes.clone()
    out[:, 2] = 1.0 - boxes[:, 2]  # cy
    return out

def rot90_boxes_yolo(boxes: torch.Tensor, k: int) -> torch.Tensor:
    """
    Rotaciones 90° múltiplos en sentido antihorario sobre imagen cuadrada
    (o normalizada a [0,1] en ambos ejes).

    k = 0,1,2,3 => 0°, 90°, 180°, 270° CCW.
    """
    if boxes.numel() == 0 or k % 4 == 0:
        return boxes

    k = k % 4
    out = boxes.clone()
    cx, cy, w, h = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]

    if k == 1:
        # 90° CCW: x' = y, y' = 1 - x
        cx_new = cy
        cy_new = 1.0 - cx
        w_new = h
        h_new = w
    elif k == 2:
        # 180°: x' = 1 - x, y' = 1 - y
        cx_new = 1.0 - cx
        cy_new = 1.0 - cy
        w_new = w
        h_new = h
    else:  # k == 3 => 270° CCW (90° clockwise)
        # 270° CCW: x' = 1 - y, y' = x
        cx_new = 1.0 - cy
        cy_new = cx
        w_new = h
        h_new = w

    out[:, 1] = cx_new
    out[:, 2] = cy_new
    out[:, 3] = w_new
    out[:, 4] = h_new
    return out

def clamp_boxes_yolo(boxes: torch.Tensor, min_size: float = 1e-3) -> torch.Tensor:
    """
    Clampear a [0,1] y descartar cajas con ancho/alto muy pequeños.
    """
    if boxes.numel() == 0:
        return boxes

    out = boxes.clone()
    # clamp
    out[:, 1:5] = out[:, 1:5].clamp(0.0, 1.0)

    # Filtrar por tamaño mínimo (normalizado)
    w = out[:, 3]
    h = out[:, 4]
    keep = (w >= min_size) & (h >= min_size)

    out = out[keep]
    return out



class NoduleGraphAugment:
    def __init__(
        self,
        p_hflip: float = 0.5,
        p_vflip: float = 0.0,
        p_rot90: float = 0.5,
        p_color: float = 0.5,
        brightness: tuple = (0.9, 1.1),
        contrast: tuple = (0.9, 1.1),
        gamma: tuple = (0.9, 1.1)
    ):
        self.p_hflip = p_hflip
        self.p_vflip = p_vflip
        self.p_rot90 = p_rot90
        self.p_color = p_color
        self.brightness = brightness
        self.contrast = contrast
        self.gamma = gamma

    def _apply_hflip(self, sample):
        img = sample['image']          # (C, H, W)
        mask = sample['mask']          # (1, H, W)
        spx = sample['super_pixels']   # (H, W)
        boxes = sample['boxes']

        # Imagen y máscara
        img = torch.flip(img, dims=[-1])   # flip width
        mask = torch.flip(mask, dims=[-1])
        spx = torch.flip(spx, dims=[-1])

        # Cajas
        boxes = hflip_boxes_yolo(boxes)
        boxes = clamp_boxes_yolo(boxes)

        sample['image'] = img
        sample['mask'] = mask
        sample['super_pixels'] = spx
        sample['boxes'] = boxes
        # adj_matrix se mantiene igual
        return sample

    def _apply_vflip(self, sample):
        img = sample['image']
        mask = sample['mask']
        spx = sample['super_pixels']
        boxes = sample['boxes']

        img = torch.flip(img, dims=[-2])   # flip height
        mask = torch.flip(mask, dims=[-2])
        spx = torch.flip(spx, dims=[-2])

        boxes = vflip_boxes_yolo(boxes)
        boxes = clamp_boxes_yolo(boxes)

        sample['image'] = img
        sample['mask'] = mask
        sample['super_pixels'] = spx
        sample['boxes'] = boxes
        return sample

    def _apply_rot90(self, sample):
        # k ∈ {0,1,2,3}
        k = random.randint(0, 3)
        if k == 0:
            return sample

        img = sample['image']        # (C, H, W)
        mask = sample['mask']        # (1, H, W)
        spx = sample['super_pixels'] # (H, W)
        boxes = sample['boxes']

        # Rotar tensores: dims (-2, -1) = (H,W)
        img = torch.rot90(img, k, dims=[-2, -1])
        mask = torch.rot90(mask, k, dims=[-2, -1])
        spx = torch.rot90(spx, k, dims=[-2, -1])

        boxes = rot90_boxes_yolo(boxes, k)
        boxes = clamp_boxes_yolo(boxes)

        sample['image'] = img
        sample['mask'] = mask
        sample['super_pixels'] = spx
        sample['boxes'] = boxes
        return sample

    def _apply_color_jitter(self, sample):
        img = sample['image']  # (C,H,W) normalizado 0-1

        # brillo
        if self.brightness is not None:
            b = random.uniform(*self.brightness)
            img = F.adjust_brightness(img, b)

        # contraste
        if self.contrast is not None:
            c = random.uniform(*self.contrast)
            img = F.adjust_contrast(img, c)

        # gamma
        if self.gamma is not None:
            g = random.uniform(*self.gamma)
            img = F.adjust_gamma(img, g)

        # Clampear a [0,1] por seguridad
        img = img.clamp(0.0, 1.0)

        sample['image'] = img
        return sample

    def __call__(self, sample: dict) -> dict:
        # 1) Transformaciones geométricas

        # Horizontal flip
        if random.random() < self.p_hflip:
            sample = self._apply_hflip(sample)

        # Vertical flip
        if random.random() < self.p_vflip:
            sample = self._apply_vflip(sample)

        # Rotación 0/90/180/270
        if random.random() < self.p_rot90:
            sample = self._apply_rot90(sample)

        # 2) Transformaciones fotométricas (imagen solamente)
        if random.random() < self.p_color:
            sample = self._apply_color_jitter(sample)

        # adj_matrix NO se modifica, salvo que en el futuro hagamos crops/subgrafos
        return sample




class NoduleGraphDataset(Dataset):
    def __init__(self, img_dir, mask_dir, label_dir, sp_dir, adj_dir, transform=None):
        self.img_paths = sorted(os.listdir(img_dir))
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.label_dir = label_dir
        self.sp_dir = sp_dir
        self.adj_dir = adj_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_name = self.img_paths[idx]
        name_base = img_name.replace('.png', '')

        # Imagen (RGB o Grayscale) -> (C, H, W)
        img_path = os.path.join(self.img_dir, img_name)
        img_np = imageio.imread(img_path)

        if img_np.ndim == 2:  # Grayscale
            img_tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0) / 255.0  # (1, H, W)
        elif img_np.ndim == 3 and img_np.shape[2] == 3:  # RGB
            img_tensor = torch.tensor(img_np, dtype=torch.float32).permute(2, 0, 1) / 255.0  # (3, H, W)
        else:
            raise ValueError(f"Formato de imagen no reconocido: {img_np.shape}")

        # Máscara pulmonar (1, H, W)
        lung_mask = np.load(os.path.join(self.mask_dir, name_base + ".npy"))
        if lung_mask.ndim == 2:
            lung_mask = torch.tensor(lung_mask, dtype=torch.float32).unsqueeze(0)
        else:
            raise ValueError("La máscara debe tener solo 2 dimensiones [H, W]")

        # Etiquetas tipo YOLO (N, 5)
        boxes = []
        label_path = os.path.join(self.label_dir, name_base + ".txt")
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    cls, cx, cy, w, h = map(float, line.strip().split())
                    boxes.append([cls, cx, cy, w, h])
        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5), dtype=torch.float32)

        # Superpíxeles (H, W)
        spx = np.load(os.path.join(self.sp_dir, name_base + ".npy"))
        super_pixels = torch.tensor(spx, dtype=torch.long)

        # Matriz de adyacencia (N, N)
        adj = np.load(os.path.join(self.adj_dir, name_base + ".npy"))
        adj_matrix = torch.tensor(adj, dtype=torch.float32)

        sample = {
            'image': img_tensor,            # (C, H, W)
            'mask': lung_mask,             # (1, H, W)
            'boxes': boxes,                # (N_box, 5)
            'super_pixels': super_pixels,  # (H, W)
            'adj_matrix': adj_matrix,      # (N, N)
            'filename': img_name
        }

        # <<< AQUÍ aplicamos data augmentation >>>
        if self.transform is not None:
            sample = self.transform(sample)

        return sample
        
        

def init_dataset_trainval(base_path, batch_size, num_workers, pin_memory):

    # --- AUGMENTACIÓN SOLO PARA TRAIN ---
    train_transform = NoduleGraphAugment(
        p_hflip=0.5,
        p_vflip=0.5,
        p_rot90=0.5,
        p_color=0.5,
        brightness=(0.9, 1.1),
        contrast=(0.9, 1.1),
        gamma=(0.9, 1.1)
    )

    # --- DATASET DE TRAIN (CON TRANSFORM) ---
    train_dataset = NoduleGraphDataset(
        img_dir=os.path.join(base_path, "train", "images"),
        mask_dir=os.path.join(base_path, "train", "lung_masks"),
        label_dir=os.path.join(base_path, "train", "labels"),
        sp_dir=os.path.join(base_path, "train", "super_pixels"),
        adj_dir=os.path.join(base_path, "train", "adjacency"),
        transform=train_transform
    )

    # --- DATASET DE VAL (SIN AUGMENTACIÓN) ---
    val_dataset = NoduleGraphDataset(
        img_dir=os.path.join(base_path, "val", "images"),
        mask_dir=os.path.join(base_path, "val", "lung_masks"),
        label_dir=os.path.join(base_path, "val", "labels"),
        sp_dir=os.path.join(base_path, "val", "super_pixels"),
        adj_dir=os.path.join(base_path, "val", "adjacency"),
        transform=None
    )

    # --- LOADERS ---
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )


    return train_loader, val_loader        




def init_dataset_test(base_path):
    test_dataset = NoduleGraphDataset(
        img_dir=os.path.join(base_path, "images"),
        mask_dir=os.path.join(base_path, "lung_masks"),
        label_dir=os.path.join(base_path,  "labels"),
        sp_dir=os.path.join(base_path,  "super_pixels"),
        adj_dir=os.path.join(base_path,  "adjacency"),
    )

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    return test_loader

        
        

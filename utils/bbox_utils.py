# bbox_utils.py

import torch
import torch.nn.functional as F
import numpy as np
import ast

def compute_iou(pred_boxes, gt_box):
    """
    pred_boxes: (B, 4) [xc, yc, w, h]
    gt_box: (1, 4)
    Devuelve: IoU entre cada pred_box y la gt_box
    """
    # Convertir xc, yc, w, h → x1, y1, x2, y2
    def to_corners(box):
        x, y, w, h = box.unbind(-1)
        return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=-1)

    boxes1 = to_corners(pred_boxes)
    box2 = to_corners(gt_box)

    x1 = torch.max(boxes1[:, 0], box2[:, 0])
    y1 = torch.max(boxes1[:, 1], box2[:, 1])
    x2 = torch.min(boxes1[:, 2], box2[:, 2])
    y2 = torch.min(boxes1[:, 3], box2[:, 3])

    inter_area = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    union_area = area1 + area2 - inter_area

    return inter_area / (union_area + 1e-6)




def cxcywh_to_xyxy(b):
    # b: Tensor[4] (cx, cy, w, h)
    x1 = b[0] - b[2] / 2.0
    y1 = b[1] - b[3] / 2.0
    x2 = b[0] + b[2] / 2.0
    y2 = b[1] + b[3] / 2.0
    return torch.stack([x1, y1, x2, y2])



def iou(boxA, boxB, bbox_type="xyxy", eps=1e-9):
    """
    Calcula IoU entre dos cajas.
    - boxA, boxB: [x1,y1,x2,y2] si bbox_type='xyxy'
                   [cx,cy,w,h]   si bbox_type='cxcywh'
    - Retorna: float (IoU en [0,1])
    """
    bA = torch.as_tensor(boxA, dtype=torch.float32)
    bB = torch.as_tensor(boxB, dtype=torch.float32)

    if bbox_type == "cxcywh":
        bA = cxcywh_to_xyxy(bA)
        bB = cxcywh_to_xyxy(bB)
    elif bbox_type != "xyxy":
        raise ValueError("bbox_type debe ser 'xyxy' o 'cxcywh'.")

    # Asegurar que (x1,y1) sea la esquina min y (x2,y2) la max (por si vienen invertidas)
    x1A = torch.minimum(bA[0], bA[2]); y1A = torch.minimum(bA[1], bA[3])
    x2A = torch.maximum(bA[0], bA[2]); y2A = torch.maximum(bA[1], bA[3])
    x1B = torch.minimum(bB[0], bB[2]); y1B = torch.minimum(bB[1], bB[3])
    x2B = torch.maximum(bB[0], bB[2]); y2B = torch.maximum(bB[1], bB[3])

    # Intersección
    xi1 = torch.maximum(x1A, x1B)
    yi1 = torch.maximum(y1A, y1B)
    xi2 = torch.minimum(x2A, x2B)
    yi2 = torch.minimum(y2A, y2B)

    inter_w = torch.clamp(xi2 - xi1, min=0)
    inter_h = torch.clamp(yi2 - yi1, min=0)
    inter = inter_w * inter_h

    # Áreas
    areaA = torch.clamp(x2A - x1A, min=0) * torch.clamp(y2A - y1A, min=0)
    areaB = torch.clamp(x2B - x1B, min=0) * torch.clamp(y2B - y1B, min=0)
    union = areaA + areaB - inter

    iou_val = (inter / (union + eps)).item()
    return iou_val




def compute_mean_iou(preds, gts, iou_threshold=0.1):
    """
    preds: Tensor (B, 5) - predicciones [xc, yc, w, h, conf]
    gts: List of ground-truth boxes [[xc, yc, w, h], ...]
    """
    if len(gts) == 0 or preds.numel() == 0:
        return 0.0
    
    ious = []
    for pred in preds:
        x1_pred = pred[0] - pred[2] / 2
        y1_pred = pred[1] - pred[3] / 2
        x2_pred = pred[0] + pred[2] / 2
        y2_pred = pred[1] + pred[3] / 2
        
        max_iou = 0.0
        for gt in gts:
            x1_gt = gt[0] - gt[2] / 2
            y1_gt = gt[1] - gt[3] / 2
            x2_gt = gt[0] + gt[2] / 2
            y2_gt = gt[1] + gt[3] / 2
            
            inter_x1 = max(x1_pred, x1_gt)
            inter_y1 = max(y1_pred, y1_gt)
            inter_x2 = min(x2_pred, x2_gt)
            inter_y2 = min(y2_pred, y2_gt)
            
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            pred_area = (x2_pred - x1_pred) * (y2_pred - y1_pred)
            gt_area = (x2_gt - x1_gt) * (y2_gt - y1_gt)
            union_area = pred_area + gt_area - inter_area
            
            if union_area > 0:
                iou = inter_area / union_area
                max_iou = max(max_iou, iou)
        
        ious.append(max_iou)
    
    return sum(ious) / len(ious) if ious else 0.0



def compute_iou_matrix(boxes1, boxes2):
    """
    boxes1: (N, 4), boxes2: (M, 4)
    Return: IoU matrix (N, M)
    """
    N = boxes1.shape[0]
    M = boxes2.shape[0]

    boxes1 = boxes1.unsqueeze(1).expand(N, M, 4)
    boxes2 = boxes2.unsqueeze(0).expand(N, M, 4)

    x1_1 = boxes1[..., 0] - boxes1[..., 2] / 2
    y1_1 = boxes1[..., 1] - boxes1[..., 3] / 2
    x2_1 = boxes1[..., 0] + boxes1[..., 2] / 2
    y2_1 = boxes1[..., 1] + boxes1[..., 3] / 2

    x1_2 = boxes2[..., 0] - boxes2[..., 2] / 2
    y1_2 = boxes2[..., 1] - boxes2[..., 3] / 2
    x2_2 = boxes2[..., 0] + boxes2[..., 2] / 2
    y2_2 = boxes2[..., 1] + boxes2[..., 3] / 2

    xi1 = torch.max(x1_1, x1_2)
    yi1 = torch.max(y1_1, y1_2)
    xi2 = torch.min(x2_1, x2_2)
    yi2 = torch.min(y2_1, y2_2)

    inter_w = (xi2 - xi1).clamp(min=0)
    inter_h = (yi2 - yi1).clamp(min=0)
    inter_area = inter_w * inter_h

    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)

    union_area = area1 + area2 - inter_area + 1e-6
    iou = inter_area / union_area
    return iou



def compute_node_boxes(spx_mapped, Sp, temperature=0.1): 
    """
    Calcula bounding boxes normalizados [xc, yc, w, h] para cada nodo de salida (k)
    usando asignación soft (diferenciable) de Sp.

    spx_mapped: (H, W) mapa de superpíxeles con valores de 0 a N-1.
    Sp: (N, k) matriz de asignación soft desde superpíxeles a nodos.
    """
    device = Sp.device
    H, W = spx_mapped.shape
    N, k = Sp.shape

    # Aplanar el mapa de superpíxeles para obtener un vector de superpíxeles por píxel
    spx_ids_flat = spx_mapped.view(-1)  # (H*W,)
    num_pixels = spx_ids_flat.shape[0]

    # Para cada píxel, obtener su asignación a cada nodo k a través de Sp
    weights_per_pixel = Sp[spx_ids_flat]  # (H*W, k)

    # Coordenadas normalizadas de cada píxel
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    xx = xx.flatten().float() / W
    yy = yy.flatten().float() / H

    # Expandir coordenadas para que coincidan con nodos
    xx_k = xx.unsqueeze(1).expand(-1, k)  # (H*W, k)
    yy_k = yy.unsqueeze(1).expand(-1, k)

    # Calcular centroide (media ponderada por nodo)
    sum_weights = weights_per_pixel.sum(dim=0).clamp(min=1e-6)  # (k,)
    x_mean = (weights_per_pixel * xx_k).sum(dim=0) / sum_weights  # (k,)
    y_mean = (weights_per_pixel * yy_k).sum(dim=0) / sum_weights  # (k,)

    # Calcular desviación estándar como medida de ancho y alto
    x_var = ((weights_per_pixel * (xx_k - x_mean.unsqueeze(0))**2).sum(dim=0) / sum_weights).clamp(min=1e-6)
    y_var = ((weights_per_pixel * (yy_k - y_mean.unsqueeze(0))**2).sum(dim=0) / sum_weights).clamp(min=1e-6)

    width = x_var.sqrt() * 2  # rango aprox. de la mayoría de los píxeles
    height = y_var.sqrt() * 2

    # Empaquetar cajas [xc, yc, w, h]
    boxes = torch.stack([x_mean, y_mean, width, height], dim=1)  # (k, 4)
    return boxes


def apply_nms(boxes, scores, iou_threshold=0.05):
    if len(boxes) == 0:
        return []

    boxes = torch.as_tensor(boxes)
    scores = torch.as_tensor(scores)
    keep = []

    indices = scores.argsort(descending=True)
    while indices.numel() > 0:
        i = indices[0]
        keep.append(i.item())
        if indices.numel() == 1:
            break
        ious = torch.tensor([iou(boxes[i].tolist(), boxes[j].tolist()) for j in indices[1:]])
        indices = indices[1:][ious < iou_threshold]

    return keep



# loss.py for method_graph_diffpool

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import uuid
from .bbox_utils import compute_iou, compute_iou_matrix




class LossModule(nn.Module):
    def __init__(self, loss_fns_with_weights, λ_spatial=5.0, iou_threshold=0.01, conf_threshold=0.05,
             soft_cluster_map=None, current_epoch=0, warmup_epochs=5):
        super().__init__()
        self.loss_fns_with_weights = loss_fns_with_weights
        self.λ_spatial = λ_spatial
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.soft_cluster_map = soft_cluster_map
        self.current_epoch = current_epoch
        self.warmup_epochs = warmup_epochs

    def forward(
        self,
        S_p,
        labels,
        A,
        bbox_preds=None,
        gt_boxes=None,
        node_logits=None,
        node_targets=None,
        soft_cluster_map=None
    ):
        total_loss = 0.0
        individual_losses = {}

        for name, (loss_fn, weight) in self.loss_fns_with_weights.items():
            # =======================
            # SPD / Graph-based losses
            # =======================
            if name == "entropy":
                loss = loss_fn(S_p)
            elif name == "orthogonality":
                loss = loss_fn(S_p, labels, A)
            elif name == "diversity":
                loss = loss_fn(S_p)
            elif name == "adjacency":
                loss = loss_fn(S_p, A, labels)

            # =======================
            # Bounding-box loss (CIoU)
            # =======================
            elif name == "ciou":
                if bbox_preds is None or gt_boxes is None:
                    raise ValueError("bbox_preds y gt_boxes son requeridos para loss_ciou")
                # aquí pasas los argumentos adicionales
                loss = loss_fn(bbox_preds, gt_boxes, λ_box=1.0, λ_obj=1.0, current_epoch=self.current_epoch, warmup_epochs=self.warmup_epochs)

            # =======================
            # Node classification
            # =======================
            elif name == "classification":
                if node_logits is None or node_targets is None:
                    raise ValueError("node_logits y node_targets son requeridos para loss_classification")
                loss = loss_fn(S_p, labels, node_logits)

            else:
                raise ValueError(f"Función de pérdida no soportada: {name}")

            weighted_loss = weight * loss.view(1)
            total_loss += weighted_loss
            individual_losses[name] = loss

        return total_loss, individual_losses







# def loss_entropy(S_p):
#     """
#     Calcula la entropía normalizada de cada vector de asignación en S_p y retorna el promedio.

#     Penaliza distribuciones ambiguas (vectores con asignaciones difusas) y favorece
#     asignaciones deterministas (por ejemplo, one-hot) entre nodos y clusters.
#     """
#     S_p = S_p.float()

#     # Asegura que S_p tenga gradientes si requiere entrenamiento
#     if not S_p.requires_grad:
#         S_p.requires_grad_()

#     # Entropía de Shannon por fila
#     entropy = - (S_p * torch.log(S_p + 1e-8)).sum(dim=1)

#     # Entropía máxima posible (log K)
#     max_entropy = torch.log(torch.tensor(S_p.shape[1], dtype=torch.float32, device=S_p.device))
#     entr_value = (entropy / max_entropy).mean()
#     return entr_value


def loss_entropy(S_p, beta=10.0):
    weights = torch.softmax(beta * S_p, dim=1)
    soft_max = (S_p * weights).sum(dim=1)
    return (1.0 - soft_max).mean()






# JULIO 24
# def loss_orthogonality(Sp, labels, A, p=5):
#     """
#     Penaliza similitudes entre vectores Sp de clases distintas, ponderando con la conectividad
#     geodésica del grafo (usando A + A^2 + ... + A^p binarizada).

#     Sp: tensor (N, C)
#     labels: tensor (N,)
#     A: tensor (N, N) - matriz de adyacencia binaria
#     p: profundidad de conectividad
#     """
#     Sp = torch.nn.functional.normalize(Sp, p=2, dim=1)
#     device = Sp.device
#     A = A.squeeze(0)
#     N = A.shape[0]
    
#     # Crear matriz de conectividad acumulada A_c
#     A_c = torch.zeros_like(A, dtype=torch.float32)
#     A_power = A.clone().float()
#     for _ in range(p):
#         A_c += A_power
#         A_power = torch.matmul(A_power, A)

#     A_c_bin = (A_c > 0).float()  # binariza: 1 si se alcanza en ≤ p pasos

#     unique_labels = labels.unique()
#     total_loss = 0.0
#     count = 0

#     for i in range(len(unique_labels)):
#         for j in range(i + 1, len(unique_labels)):
#             li = unique_labels[i].item()
#             lj = unique_labels[j].item()

#             mask_i = labels == li
#             mask_j = labels == lj

#             vecs_i = Sp[mask_i]       # (Ni, C)
#             vecs_j = Sp[mask_j]       # (Nj, C)
#             A_sub = A_c_bin[mask_i][:, mask_j]  # (Ni, Nj)

#             if vecs_i.numel() == 0 or vecs_j.numel() == 0:
#                 continue

#             dot_sq = torch.matmul(vecs_i, vecs_j.T).pow(2)
#             weights = 1.0 - A_sub  # penaliza si están lejos en el grafo

#             weighted_loss = (weights * dot_sq).mean()
#             total_loss += weighted_loss
#             count += 1

#     if count == 0:
#         return torch.tensor(0.0, device=device, requires_grad=True)

#     return total_loss / count



# JULIO 25
def loss_orthogonality(Sp, labels, A, p=5):
    """
    Penaliza similitud entre vectores Sp de clases distintas, sin ponderar por conectividad.

    Sp: tensor (N, C)
    labels: tensor (N,)
    """
    Sp = torch.nn.functional.normalize(Sp, p=2, dim=1)
    unique_labels = labels.unique()
    total_loss = 0.0
    count = 0

    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):
            li = unique_labels[i].item()
            lj = unique_labels[j].item()

            mask_i = labels == li
            mask_j = labels == lj

            vecs_i = Sp[mask_i]       # (Ni, C)
            vecs_j = Sp[mask_j]       # (Nj, C)

            if vecs_i.numel() == 0 or vecs_j.numel() == 0:
                continue

            dot_sq = torch.matmul(vecs_i, vecs_j.T).pow(2)
            loss = dot_sq.mean()
            total_loss += loss
            count += 1

    if count == 0:
        return torch.tensor(0.0, device=Sp.device, requires_grad=True)

    return total_loss / count






def loss_diversity(S):
    """
    Devuelve 0 si todas las columnas se usan igual (diversidad máxima),
    y 1 si solo una columna se usa (diversidad mínima).
    """
    S_mean = S.mean(dim=0)                    # (C,)
    norm = torch.sum(S_mean ** 2)             # escalar ∈ [1/C, 1]
    C = S.shape[1]
    loss = (norm * C - 1) / (C - 1)            # escalar ∈ [0, 1]
    return loss




# def loss_adjacency(Sp, A, p=5):
#     """
#     Penaliza similitudes altas entre nodos no conectados (según A acumulada).
#     Normalizada ∈ [0, 1].

#     Sp: (N, K) matriz de agrupación soft
#     A: (N, N) matriz de adyacencia binaria
#     p: profundidad de conectividad (cuántos saltos considerar)
#     """
#     device = Sp.device
#     N = A.shape[1]

    
#     # Matriz de conectividad acumulada: A + A^2 + ... + A^p
#     Ac = torch.zeros_like(A, dtype=torch.float32)
#     A_power = A.clone().float()
#     for _ in range(p):
#         Ac += A_power
#         A_power = torch.matmul(A_power, A)

    
#     # Poner la diagonal en cero
#     Ac = (Ac > 0).float()
    

#     # Similaridad entre vectores: Sc = Sp * Sp^T
#     Sc = torch.matmul(Sp, Sp.T)


#     # Penalización
#     diff = F.relu(Sc - Ac)

#     # Normalización: promedio sobre los pares no conectados
#     mask_non_connected = (Ac == 0)
#     num_pairs = mask_non_connected.sum()
#     if num_pairs == 0:
#         return torch.tensor(0.0, device=device)

    
#     loss = diff.masked_select(mask_non_connected).sum()

#     return loss



def loss_adjacency(Sp, A, labels, p=5):
    """
    Penaliza similitudes altas entre nodos no conectados (según A acumulada),
    pero solo entre nodos correspondientes a nódulos (labels ≠ 0).

    Sp: (N, K) matriz de agrupación soft
    A: (N, N) matriz de adyacencia binaria
    labels: (N,) tensor con 0 para fondo, 1-3 para nódulos
    p: profundidad de conectividad (cuántos saltos considerar)
    """
    device = Sp.device
    #print(f"Sp: {Sp.shape}. A: {A.shape}. labels: {labels.shape}")

    # Índices de nodos con nódulo (labels diferentes de 0)
    mask = labels != 0
    # if mask.sum() < 2:
    #     return torch.tensor(0.0, device=device)  # No hay pares válidos

    # Extraer subconjuntos relevantes
    Sp = Sp[mask]
    A = A[mask][:, mask]
    N = A.shape[0]

    # Matriz de conectividad acumulada: A + A^2 + ... + A^p
    Ac = torch.zeros_like(A, dtype=torch.float32)
    A_power = A.clone().float()
    for _ in range(p):
        Ac += A_power
        A_power = A_power @ A

    # Binarizar conectividad
    Ac = (Ac > 0).float()

    # Similaridad entre vectores: Sc = Sp * Sp^T
    Sc = torch.matmul(Sp, Sp.T)

    # Penalización
    diff = F.relu(Sc - Ac)

    # Máscara de nodos no conectados
    mask_non_connected = (Ac == 0)
    if mask_non_connected.sum() == 0:
        return torch.tensor(0.0, device=device)

    triu = torch.triu(torch.ones_like(A), diagonal=1).bool()
    final_mask = mask_non_connected & triu
    loss = diff.masked_select(final_mask).sum()

    return loss







# CIOU V1
# ==========================================
# DIoU: elemento a elemento y pérdida
# (usa tus helpers existentes: cxcywh_to_xyxy, pairwise_iou_xyxy)
# ==========================================
# def diou_elementwise(pred, gt, eps=1e-7):
#     """
#     DIoU elemento a elemento (pred[i] vs gt[i]) en formato cx,cy,w,h (normalizados).
#     DIoU = IoU - (distancia_centro^2 / diagonal_envolvente^2)
#     """
#     # IoU
#     p_xyxy = cxcywh_to_xyxy(pred)
#     g_xyxy = cxcywh_to_xyxy(gt)

#     # intersección
#     xi1 = torch.max(p_xyxy[:, 0], g_xyxy[:, 0])
#     yi1 = torch.max(p_xyxy[:, 1], g_xyxy[:, 1])
#     xi2 = torch.min(p_xyxy[:, 2], g_xyxy[:, 2])
#     yi2 = torch.min(p_xyxy[:, 3], g_xyxy[:, 3])
#     inter = (xi2 - xi1).clamp(min=0) * (yi2 - yi1).clamp(min=0)

#     # áreas y IoU
#     area_p = (p_xyxy[:, 2] - p_xyxy[:, 0]).clamp(min=0) * (p_xyxy[:, 3] - p_xyxy[:, 1]).clamp(min=0)
#     area_g = (g_xyxy[:, 2] - g_xyxy[:, 0]).clamp(min=0) * (g_xyxy[:, 3] - g_xyxy[:, 1]).clamp(min=0)
#     union  = (area_p + area_g - inter).clamp(min=eps)
#     iou    = inter / union

#     # distancia de centros
#     pc = pred[:, 0:2]
#     gc = gt[:, 0:2]
#     center_dist = (pc - gc).pow(2).sum(dim=-1)  # ||pc - gc||^2

#     # cuadro mínimo envolvente y su diagonal^2
#     cw1 = torch.min(p_xyxy[:, 0], g_xyxy[:, 0])
#     ch1 = torch.min(p_xyxy[:, 1], g_xyxy[:, 1])
#     cw2 = torch.max(p_xyxy[:, 2], g_xyxy[:, 2])
#     ch2 = torch.max(p_xyxy[:, 3], g_xyxy[:, 3])
#     c_w = (cw2 - cw1).clamp(min=0)
#     c_h = (ch2 - ch1).clamp(min=0)
#     c2  = (c_w**2 + c_h**2).clamp(min=eps)

#     # DIoU
#     diou = iou - (center_dist / c2)
#     return diou  # (P,)


# def diou_loss(pred_boxes, gt_boxes):
#     """
#     pred_boxes, gt_boxes: (P,4) en cx,cy,w,h
#     retorna promedio de (1 - DIoU)
#     """
#     return (1.0 - diou_elementwise(pred_boxes, gt_boxes)).mean()


# # ==========================================
# # Asignación multi-positiva por UMBRAL DE IoU
# # (no usa CIoU para asignar)
# # ==========================================
# @torch.no_grad()
# def assign_by_iou_threshold(pred_boxes, gt_boxes, iou_thresh=0.05):
#     """
#     pred_boxes: (N,4) cx,cy,w,h ; gt_boxes: (G,4)
#     Devuelve: pos_idx, gt_idx con TODOS los pares (pred,gt) cuyo IoU >= iou_thresh.
#     Requiere tus helpers: cxcywh_to_xyxy, pairwise_iou_xyxy
#     """
#     if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
#         device = pred_boxes.device
#         return (torch.empty(0, dtype=torch.long, device=device),
#                 torch.empty(0, dtype=torch.long, device=device))

#     p_xyxy = cxcywh_to_xyxy(pred_boxes)
#     g_xyxy = cxcywh_to_xyxy(gt_boxes)
#     iou_mat = pairwise_iou_xyxy(p_xyxy, g_xyxy)  # (N,G)

#     pos_mask = (iou_mat >= iou_thresh)
#     pos_idx, gt_idx = pos_mask.nonzero(as_tuple=True)
#     return pos_idx, gt_idx


# # ==========================================
# # Pérdida con DIoU + warm-up para la confianza (loss_conf)
# #   - primeros 'warmup_epochs': targets binarios (1 pos / 0 neg)
# #   - luego: targets por IoU (solo para pares positivos)
# # ==========================================
# def loss_ciou(
#     det_output, gt_boxes, λ_box=1.0, λ_obj=1.0,
#     current_epoch=0, warmup_epochs=80
# ):

#     """
#     det_output: (M, B, 6) -> [cx, cy, w, h, conf, pseudoconf]  (conf ya con sigmoid)
#     gt_boxes:   (G, 4)    -> [cx, cy, w, h]
#     current_epoch: int     -> época actual (para warm-up)
#     warmup_epochs: int     -> número de épocas con target binario en la confianza
#     """
#     import torch
#     import torch.nn.functional as F

#     # hiperparámetros internos
#     iou_thresh = 0.05   # umbral multi-positivo para asignación
#     w_pos = 10.0       # ponderar MUCHO MÁS los positivos
#     w_neg = 1.0
#     eps   = 1e-8

#     device = det_output.device
#     M, B, C = det_output.shape
#     assert C >= 5, "Se esperan al menos 5 columnas [cx,cy,w,h,conf] en det_output"

#     pred = det_output.view(-1, C)      # (N,6)
#     pred_boxes = pred[:, :4]           # (N,4)
#     pred_conf  = pred[:, 4]            # (N,) probabilidades (sigmoid hecho en forward)

#     N = pred_boxes.size(0)
#     G = gt_boxes.size(0)

#     # ---------- Caso sin GT: sólo confianza a 0 ----------
#     if G == 0 or gt_boxes.numel() == 0:
#         conf_target = torch.zeros(N, device=device)
#         weight = torch.full((N,), float(w_neg), device=device)
#         loss_conf = F.binary_cross_entropy(pred_conf, conf_target, weight=weight, reduction='sum')
#         loss_conf = loss_conf / weight.sum().clamp_min(eps)
#         return λ_obj * loss_conf

#     # ---------- Asignación multi-positiva por IoU ----------
#     pos_idx, gt_idx = assign_by_iou_threshold(pred_boxes, gt_boxes, iou_thresh=iou_thresh)

#     # ---------- DIoU (solo en positivos) ----------
#     if pos_idx.numel() > 0:
#         loss_box = diou_loss(pred_boxes[pos_idx], gt_boxes[gt_idx])
#     else:
#         loss_box = torch.tensor(0.0, device=device)

#     # ---------- Warm-up de confianza ----------
#     # Targets:
#     #   - warm-up: binario (1 para pares positivos, 0 para el resto)
#     #   - post warm-up: usar IoU como target SOLO en pares positivos, 0 en el resto
#     conf_target = torch.zeros(N, device=device)

#     if pos_idx.numel() > 0:
#         if current_epoch < warmup_epochs:
#             conf_target[pos_idx] = 1.0
#         else:
#             # IoU para cada par (pred,pos) correspondiente
#             p_xyxy = cxcywh_to_xyxy(pred_boxes[pos_idx])
#             g_xyxy = cxcywh_to_xyxy(gt_boxes[gt_idx])
#             # IoU elemento a elemento para targets de confianza
#             inter_x1 = torch.max(p_xyxy[:, 0], g_xyxy[:, 0])
#             inter_y1 = torch.max(p_xyxy[:, 1], g_xyxy[:, 1])
#             inter_x2 = torch.min(p_xyxy[:, 2], g_xyxy[:, 2])
#             inter_y2 = torch.min(p_xyxy[:, 3], g_xyxy[:, 3])
#             inter    = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
#             area_p   = (p_xyxy[:, 2] - p_xyxy[:, 0]).clamp(min=0) * (p_xyxy[:, 3] - p_xyxy[:, 1]).clamp(min=0)
#             area_g   = (g_xyxy[:, 2] - g_xyxy[:, 0]).clamp(min=0) * (g_xyxy[:, 3] - g_xyxy[:, 1]).clamp(min=0)
#             union    = (area_p + area_g - inter).clamp(min=eps)
#             iou_pos  = inter / union  # (P,)
#             conf_target[pos_idx] = iou_pos.detach()  # etiqueta suave tipo IoU

#     # ponderación fuertes para positivos
#     weight = torch.full((N,), float(w_neg), device=device)
#     if pos_idx.numel() > 0:
#         weight[pos_idx] = float(w_pos)

#     loss_conf = F.binary_cross_entropy(pred_conf, conf_target, weight=weight, reduction='sum')
#     loss_conf = loss_conf / weight.sum().clamp_min(eps)

#     total_loss = λ_box * loss_box + λ_obj * loss_conf
#     return total_loss









# import torch
# import torch.nn.functional as F

# # ---------------------------
# # Utilidades geométricas
# # ---------------------------

def cxcywh_to_xyxy(boxes):
    """
    boxes: (..., 4) en formato [cx, cy, w, h], normalizado [0,1]
    retorna: (..., 4) en [x1, y1, x2, y2]
    """
    cxy = boxes[..., 0:2]
    wh  = boxes[..., 2:4]
    xy1 = cxy - 0.5 * wh
    xy2 = cxy + 0.5 * wh
    return torch.cat([xy1, xy2], dim=-1)

def pairwise_iou_xyxy(boxes1, boxes2):
    """
    boxes1: (N,4), boxes2: (M,4) en xyxy, [0,1]
    retorna IoU: (N, M)
    """
    N = boxes1.size(0)
    M = boxes2.size(0)

    x11, y11, x12, y12 = boxes1[:,0], boxes1[:,1], boxes1[:,2], boxes1[:,3]
    x21, y21, x22, y22 = boxes2[:,0], boxes2[:,1], boxes2[:,2], boxes2[:,3]

    # intersección
    xi1 = torch.max(x11[:, None], x21[None, :])
    yi1 = torch.max(y11[:, None], y21[None, :])
    xi2 = torch.min(x12[:, None], x22[None, :])
    yi2 = torch.min(y12[:, None], y22[None, :])
    inter_w = (xi2 - xi1).clamp(min=0)
    inter_h = (yi2 - yi1).clamp(min=0)
    inter = inter_w * inter_h

    # áreas
    area1 = (x12 - x11).clamp(min=0) * (y12 - y11).clamp(min=0)
    area2 = (x22 - x21).clamp(min=0) * (y22 - y21).clamp(min=0)

    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-12)
    return iou














# # CIOU V2
def pairwise_ciou_cxcywh(pred, gt, eps=1e-7):
    """
    CIoU entre predicciones y GT en cx,cy,w,h (normalizado).
    pred: (N,4), gt: (M,4)  -> retorna (N,M)
    Referencia: Zheng et al., DIoU/CIoU (AAAI 2020).
    """
    # IoU usando xyxy
    pred_xyxy = cxcywh_to_xyxy(pred)
    gt_xyxy   = cxcywh_to_xyxy(gt)
    iou = pairwise_iou_xyxy(pred_xyxy, gt_xyxy)  # (N,M)

    # centros y distancias
    pc = pred[:, 0:2]  # (N,2)
    gc = gt[:, 0:2]    # (M,2)
    # distancia euclidiana al cuadrado entre centros
    # (N,M): ||pc - gc||^2
    center_dist = (pc[:, None, :] - gc[None, :, :]).pow(2).sum(dim=-1)

    # cuadro mínimo que cubre ambos
    x11, y11, x12, y12 = pred_xyxy[:,0], pred_xyxy[:,1], pred_xyxy[:,2], pred_xyxy[:,3]
    x21, y21, x22, y22 = gt_xyxy[:,0],   gt_xyxy[:,1],   gt_xyxy[:,2],   gt_xyxy[:,3]
    cw1 = torch.min(x11[:,None], x21[None,:])
    ch1 = torch.min(y11[:,None], y21[None,:])
    cw2 = torch.max(x12[:,None], x22[None,:])
    ch2 = torch.max(y12[:,None], y22[None,:])
    c_w = (cw2 - cw1).clamp(min=0)
    c_h = (ch2 - ch1).clamp(min=0)
    c2  = (c_w**2 + c_h**2).clamp(min=eps)  # diagonal^2 del cuadro envolvente

    # término de aspecto v y peso alpha
    pw, ph = pred[:, 2], pred[:, 3]  # (N,)
    gw, gh = gt[:,   2], gt[:,   3]  # (M,)
    # Para broadcast (N,M)
    pw_b = pw[:, None].clamp(min=eps); ph_b = ph[:, None].clamp(min=eps)
    gw_b = gw[None, :].clamp(min=eps); gh_b = gh[None, :].clamp(min=eps)

    # v = 4/pi^2 * ( arctan(gw/gh) - arctan(pw/ph) )^2
    atan_pred = torch.atan(pw_b / ph_b)
    atan_gt   = torch.atan(gw_b / gh_b)
    v = (4 / (torch.pi ** 2)) * (atan_gt - atan_pred).pow(2)

    with torch.no_grad():
        # alpha = v / (1 - IoU + v)
        alpha = v / (1.0 - iou + v).clamp(min=eps)

    # CIoU = IoU - (center_dist/c2) - alpha*v
    ciou = iou - (center_dist / c2) - alpha * v
    return ciou  # (N,M)

def ciou_loss(pred_boxes, gt_boxes):
    """
    pred_boxes, gt_boxes: (P,4) en cx,cy,w,h
    retorna promedio de (1 - CIoU)
    """
    # pairwise entre conjuntos del mismo tamaño: emparejar por índice
    # más estable: calcular CIoU elemento a elemento
    ciou_vals = ciou_elementwise(pred_boxes, gt_boxes)
    return (1.0 - ciou_vals).mean()

def ciou_elementwise(pred, gt, eps=1e-7):
    """
    CIoU elemento a elemento (pred[i] vs gt[i])
    pred, gt: (P,4) cx,cy,w,h
    """
    # IoU
    pred_xyxy = cxcywh_to_xyxy(pred)
    gt_xyxy   = cxcywh_to_xyxy(gt)
    # inter
    xi1 = torch.max(pred_xyxy[:,0], gt_xyxy[:,0])
    yi1 = torch.max(pred_xyxy[:,1], gt_xyxy[:,1])
    xi2 = torch.min(pred_xyxy[:,2], gt_xyxy[:,2])
    yi2 = torch.min(pred_xyxy[:,3], gt_xyxy[:,3])
    inter = (xi2 - xi1).clamp(min=0) * (yi2 - yi1).clamp(min=0)
    # áreas
    area_p = (pred_xyxy[:,2] - pred_xyxy[:,0]).clamp(min=0) * (pred_xyxy[:,3] - pred_xyxy[:,1]).clamp(min=0)
    area_g = (gt_xyxy[:,2] - gt_xyxy[:,0]).clamp(min=0) * (gt_xyxy[:,3] - gt_xyxy[:,1]).clamp(min=0)
    union  = (area_p + area_g - inter).clamp(min=eps)
    iou    = inter / union

    # distancia centros
    pc = pred[:, 0:2]
    gc = gt[:, 0:2]
    center_dist = (pc - gc).pow(2).sum(dim=-1)

    # cuadro mínimo envolvente
    cw1 = torch.min(pred_xyxy[:,0], gt_xyxy[:,0])
    ch1 = torch.min(pred_xyxy[:,1], gt_xyxy[:,1])
    cw2 = torch.max(pred_xyxy[:,2], gt_xyxy[:,2])
    ch2 = torch.max(pred_xyxy[:,3], gt_xyxy[:,3])
    c_w = (cw2 - cw1).clamp(min=0)
    c_h = (ch2 - ch1).clamp(min=0)
    c2  = (c_w**2 + c_h**2).clamp(min=eps)

    # aspecto
    pw = pred[:, 2].clamp(min=eps); ph = pred[:, 3].clamp(min=eps)
    gw = gt[:,   2].clamp(min=eps); gh = gt[:,   3].clamp(min=eps)
    atan_pred = torch.atan(pw / ph)
    atan_gt   = torch.atan(gw / gh)
    v = (4 / (torch.pi ** 2)) * (atan_gt - atan_pred).pow(2)

    with torch.no_grad():
        alpha = v / (1.0 - iou + v).clamp(min=eps)

    ciou = iou - (center_dist / c2) - alpha * v
    return ciou  # (P,)


# ---------------------------
# Asignación GT -> predicción (1 a 1, greedy por CIoU)
# ---------------------------

def greedy_assign_by_ciou(pred_boxes, gt_boxes):
    """
    pred_boxes: (N,4)  (N = M*B) en cx,cy,w,h
    gt_boxes:   (G,4)
    Devuelve:
      - pos_idx: índices en [0..N-1] de predicciones seleccionadas (long = P ≤ G)
      - gt_idx:  índices de GT asignados a cada pos_idx (long = P)
    Estrategia: para cada GT, busca la pred con CIoU máximo; si ya está tomada, pasa a la siguiente mejor.
    """
    device = pred_boxes.device
    N = pred_boxes.size(0)
    G = gt_boxes.size(0)
    if G == 0 or N == 0:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

    # Matriz CIoU (N, G)
    ciou_mat = pairwise_ciou_cxcywh(pred_boxes, gt_boxes)

    taken_pred = torch.zeros(N, dtype=torch.bool, device=device)
    pos_idx_list = []
    gt_idx_list  = []

    for g in range(G):
        # ordena predicciones por CIoU desc para este GT
        order = torch.argsort(ciou_mat[:, g], descending=True)
        # toma la mejor pred no tomada (si existe)
        found = False
        for p in order:
            p = p.item()
            if not taken_pred[p]:
                taken_pred[p] = True
                pos_idx_list.append(p)
                gt_idx_list.append(g)
                found = True
                break
        if not found:
            # no hay pred libre (raro si N << G), entonces no asigna ese GT
            pass

    if len(pos_idx_list) == 0:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

    pos_idx = torch.tensor(pos_idx_list, dtype=torch.long, device=device)
    gt_idx  = torch.tensor(gt_idx_list,  dtype=torch.long, device=device)
    return pos_idx, gt_idx





# ---------- utilidades geométricas ----------
def cxcywh_to_xyxy(boxes):
    cxy = boxes[..., 0:2]
    wh  = boxes[..., 2:4]
    xy1 = cxy - 0.5 * wh
    xy2 = cxy + 0.5 * wh
    return torch.cat([xy1, xy2], dim=-1)

def ciou_elementwise(pred, gt, eps=1e-7):
    # IoU
    p_xyxy = cxcywh_to_xyxy(pred)
    g_xyxy = cxcywh_to_xyxy(gt)
    xi1 = torch.max(p_xyxy[:,0], g_xyxy[:,0]); yi1 = torch.max(p_xyxy[:,1], g_xyxy[:,1])
    xi2 = torch.min(p_xyxy[:,2], g_xyxy[:,2]); yi2 = torch.min(p_xyxy[:,3], g_xyxy[:,3])
    inter = (xi2 - xi1).clamp(min=0) * (yi2 - yi1).clamp(min=0)
    area_p = (p_xyxy[:,2]-p_xyxy[:,0]).clamp(min=0) * (p_xyxy[:,3]-p_xyxy[:,1]).clamp(min=0)
    area_g = (g_xyxy[:,2]-g_xyxy[:,0]).clamp(min=0) * (g_xyxy[:,3]-g_xyxy[:,1]).clamp(min=0)
    union  = (area_p + area_g - inter).clamp(min=eps)
    iou    = inter / union

    # distancia de centros
    pc = pred[:, 0:2]; gc = gt[:, 0:2]
    center_dist = (pc - gc).pow(2).sum(dim=-1)

    # cuadro mínimo envolvente
    cw1 = torch.min(p_xyxy[:,0], g_xyxy[:,0]); ch1 = torch.min(p_xyxy[:,1], g_xyxy[:,1])
    cw2 = torch.max(p_xyxy[:,2], g_xyxy[:,2]); ch2 = torch.max(p_xyxy[:,3], g_xyxy[:,3])
    c_w = (cw2 - cw1).clamp(min=0); c_h = (ch2 - ch1).clamp(min=0)
    c2  = (c_w**2 + c_h**2).clamp(min=eps)

    # aspecto
    pw = pred[:,2].clamp(min=eps); ph = pred[:,3].clamp(min=eps)
    gw = gt[:,2].clamp(min=eps);   gh = gt[:,3].clamp(min=eps)
    atan_p = torch.atan(pw / ph);  atan_g = torch.atan(gw / gh)
    v = (4/(torch.pi**2)) * (atan_g - atan_p).pow(2)

    with torch.no_grad():
        alpha = v / (1.0 - iou + v).clamp(min=eps)

    ciou = iou - (center_dist / c2) - alpha * v
    return ciou  # (P,)


def assign_by_ciou_threshold(pred_boxes, gt_boxes, ciou_thresh=0.1):
    N, G = pred_boxes.size(0), gt_boxes.size(0)
    ciou_mat = torch.empty((N, G), device=pred_boxes.device)
    for g in range(G):
        ciou_mat[:, g] = ciou_elementwise(pred_boxes, gt_boxes[g].expand_as(pred_boxes))
    
    # Para cada GT, marcar todas las predicciones con CIoU >= umbral
    pos_mask = (ciou_mat >= ciou_thresh)
    pos_idx, gt_idx = pos_mask.nonzero(as_tuple=True)
    return pos_idx, gt_idx




def ciou_loss(pred_boxes, gt_boxes):
    # pred/gt: (P,4) en cx,cy,w,h
    return (1.0 - ciou_elementwise(pred_boxes, gt_boxes)).mean()

# ---------- asignación 1-a-1 (greedy) por CIoU ----------
def greedy_assign_by_ciou(pred_boxes, gt_boxes):
    """
    pred_boxes: (N,4)  (N = M*B) ya decodificados en [0,1]
    gt_boxes:   (G,4)  en [0,1]
    Devuelve: pos_idx (P,), gt_idx (P,)
    """
    device = pred_boxes.device
    N, G = pred_boxes.size(0), gt_boxes.size(0)
    if N == 0 or G == 0:
        return (torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device))

    # matriz CIoU (N,G) — calculamos por columnas para ahorrar RAM si hace falta
    ciou_mat = torch.empty((N, G), device=device)
    for g in range(G):
        ciou_mat[:, g] = ciou_elementwise(pred_boxes, gt_boxes[g].expand_as(pred_boxes))

    taken = torch.zeros(N, dtype=torch.bool, device=device)
    pos_idx, gt_idx = [], []
    for g in range(G):
        order = torch.argsort(ciou_mat[:, g], descending=True)
        for p in order:
            p = p.item()
            if not taken[p]:
                taken[p] = True
                pos_idx.append(p); gt_idx.append(g)
                break

    if len(pos_idx) == 0:
        return (torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device))

    return (torch.tensor(pos_idx, dtype=torch.long, device=device),
            torch.tensor(gt_idx,  dtype=torch.long, device=device))




def loss_ciou(det_output, gt_boxes, λ_box=1.0, λ_obj=1.0, 
              current_epoch=0, warmup_epochs=80):
    """
    det_output: (M, B, 6) -> [cx, cy, w, h, conf, pseudoconf]  (cx,cy,w,h normalizados [0,1])
    gt_boxes:   (G, 4)    -> [cx, cy, w, h]                    (normalizados [0,1])
    retorna: total_loss
    """
    import torch
    import torch.nn.functional as F

    # --- hiperparámetros internos (ajustables)
    ciou_thresh = 0.1      # umbral multi-positivo por CIoU
    w_pos = 10.0           # pesar MUCHO MÁS los positivos
    w_neg = 1.0
    eps   = 1e-8

    device = det_output.device
    M, B, C = det_output.shape
    

    pred = det_output.view(-1, C)      # (N,6)
    pred_boxes = pred[:, :4]           # (N,4)
    pred_obj   = pred[:, 4]            # (N,)   ya viene con sigmoid en tu forward

    N = pred_boxes.size(0)
    G = gt_boxes.size(0)

    # Caso sin GT: sólo objectness a 0 (todo negativo)
    if G == 0 or gt_boxes.numel() == 0:
        obj_target = torch.zeros(N, device=device)
        weight = torch.full((N,), float(w_neg), device=device)
        loss_obj = F.binary_cross_entropy(pred_obj, obj_target, weight=weight, reduction='sum')
        loss_obj = loss_obj / weight.sum().clamp_min(eps)
        return λ_obj * loss_obj

    # 1) Asignación multi-positiva por umbral de CIoU (no 1-a-1)
    pos_idx, gt_idx = assign_by_ciou_threshold(pred_boxes, gt_boxes, ciou_thresh=ciou_thresh)

    # 2) BBox loss (CIoU) sólo en positivos
    if pos_idx.numel() > 0:
        loss_box = ciou_loss(pred_boxes[pos_idx], gt_boxes[gt_idx])
    else:
        loss_box = torch.tensor(0.0, device=device)

    # 3) Objectness (BCE) en todas: positivos=1, resto=0, con ponderación fuerte
    obj_target = torch.zeros(N, device=device)
    if pos_idx.numel() > 0:
        obj_target[pos_idx] = 1.0

    weight = torch.full((N,), float(w_neg), device=device)
    if pos_idx.numel() > 0:
        weight[pos_idx] = float(w_pos)

    loss_obj = F.binary_cross_entropy(pred_obj, obj_target, weight=weight, reduction='sum')
    loss_obj = loss_obj / weight.sum().clamp_min(eps)

    total_loss = λ_box * loss_box + λ_obj * loss_obj
    return total_loss








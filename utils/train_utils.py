# train_utils.py for method_graph_diffpool

import os
import cv2
import torch
import wandb
import numpy as np
import matplotlib.pyplot as plt

from utils.bbox_utils import compute_mean_iou
from utils.loss import loss_ciou
from utils.bbox_utils import apply_nms, iou, cxcywh_to_xyxy

# from utils.loss import loss_rfp   # si algún día lo usas


# ============================================================
# ---------- helper: bbox con transparencia proporcional a conf
# ============================================================

def draw_transparent_edge(
    img_bgr_uint8, x1, y1, x2, y2, conf,
    color=(0, 255, 0), edge_thickness=2,
    alpha_min=0.15, alpha_max=0.95
):
    """
    Dibuja SOLO el borde del bbox con transparencia proporcional a 'conf'.
    img_bgr_uint8 es modificado IN PLACE.
    """
    h, w = img_bgr_uint8.shape[:2]

    x1 = int(np.clip(x1, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    if x2 <= x1 or y2 <= y1:
        return

    conf = float(np.clip(conf, 0.0, 1.0))
    alpha = alpha_min + (alpha_max - alpha_min) * conf

    # 1) Crear overlay con el borde
    overlay = img_bgr_uint8.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=edge_thickness)

    # 2) Máscara del borde
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=edge_thickness)

    # 3) Mezcla con alpha
    blended = cv2.addWeighted(overlay, alpha, img_bgr_uint8, 1.0 - alpha, 0.0)
    cv2.copyTo(blended, mask, img_bgr_uint8)


# ============================================================
# ---------- OCTUBRE: Helpers mAP (mínimos, sin dependencias)
# ============================================================

def _cxcywh_norm_to_xyxy_abs(box, W, H):
    x_c, y_c, w, h = box
    x1 = (x_c - w / 2.0) * W
    y1 = (y_c - h / 2.0) * H
    x2 = (x_c + w / 2.0) * W
    y2 = (y_c + h / 2.0) * H
    return [x1, y1, x2, y2]


def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9

    return inter / union


def _ap_from_dets(detections, gt_by_image, iou_thr=0.25):
    """
    detections : list de (img_id, score, [x1,y1,x2,y2]) en PIXELES
    gt_by_image : dict {img_id -> [[x1,y1,x2,y2], ...]}
    """
    # GTs marcados como no usados
    gt_used = {k: [False] * len(v) for k, v in gt_by_image.items()}

    # Ordenar por score desc
    detections = sorted(detections, key=lambda x: float(x[1]), reverse=True)

    tp, fp = [], []

    for img_id, score, box in detections:
        gts = gt_by_image.get(img_id, [])
        best_iou, best_j = 0.0, -1

        # buscar GT con mejor IoU no usado aún
        for j, gt in enumerate(gts):
            if not gt_used[img_id][j]:
                iou = _iou_xyxy(box, gt)
                if iou > best_iou:
                    best_iou, best_j = iou, j

        if best_iou >= iou_thr and best_j >= 0:
            tp.append(1.0)
            fp.append(0.0)
            gt_used[img_id][best_j] = True
        else:
            tp.append(0.0)
            fp.append(1.0)

    if len(tp) == 0:
        return 0.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = tp_cum / (sum(len(v) for v in gt_by_image.values()) + 1e-9)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-9)

    # AP con interpolación tipo VOC (envolvente superior)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    return ap


# ===================== train_val_bbox con mAP =====================
def train_val_bbox(
    exp_name,
    model,
    train_loader,
    BS_train,
    val_loader,
    optimizer,
    loss_fn,
    label_threshold,
    device,
    num_epochs=10,
    output_dir="./outputs",
    map_iou_thr=0.25,      # IoU umbral para mAP
    min_conf_for_map=0.0,  # mínimo conf para contar en mAP
    nms_iou_for_map=0.05   # IoU de NMS para mAP en validación
):
    # ---------------- PREPARAR DIRECTORIOS Y WANDB ----------------
    exp_dir = output_dir                       # output_dir YA ES la carpeta del experimento
    os.makedirs(exp_dir, exist_ok=True)

    wandb_dir = os.path.join(exp_dir, "wandb")
    os.makedirs(wandb_dir, exist_ok=True)
    wandb.init(project="tacc_LIDC", name=exp_name, dir=wandb_dir)
    model.to(device)
    best_val_map = 0.0
    best_model_path = os.path.join(output_dir, "model_best.pth")

    # ---------------- LOOP DE ÉPOCAS ----------------
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        loss_fn.current_epoch = epoch

        # ---------------- ENTRENAMIENTO ----------------
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            bboxes = batch["boxes"]
            super_pixels = batch["super_pixels"].to(device)
            adj_matrix = batch["adj_matrix"].to(device)

            spx_mapped, Sp, bbox_preds, _ = model(
                image[0].unsqueeze(0),
                mask[0].unsqueeze(0),
                super_pixels[0],
                adj_matrix[0]
            )

            H, W = spx_mapped.shape

            # GT en formato abs y norm
            bboxes_abs = []
            bboxes_norm = []
            for box in bboxes[0]:
                _, x_c, y_c, w, h = box
                bboxes_abs.append([
                    int((x_c - w / 2) * W),
                    int((y_c - h / 2) * H),
                    int((x_c + w / 2) * W),
                    int((y_c + h / 2) * H),
                ])
                bboxes_norm.append([x_c, y_c, w, h])

            labels = generate_binary_superpixel_labels(
                spx_mapped, bboxes_abs, threshold=label_threshold
            ).to(device)
            node_targets = compute_node_targets(Sp, labels)

            total_loss, _ = loss_fn(
                Sp,
                labels,
                adj_matrix[0],
                bbox_preds=bbox_preds,
                gt_boxes=torch.tensor(bboxes_norm, device=device),
                node_targets=node_targets,
                soft_cluster_map=None
            )

            # Acumulación de gradientes
            loss_accum = total_loss / BS_train
            loss_accum.backward()

            if (step + 1) % BS_train == 0 or (step + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            train_loss += total_loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # ---------------- VALIDACIÓN ----------------
        model.eval()
        val_loss = 0.0
        val_components_accum = {k: 0.0 for k in loss_fn.loss_fns_with_weights.keys()}

        # Para mAP: acumular detecciones y GT por imagen
        all_detections = []   # [(img_id, score, [x1,y1,x2,y2]), ...]
        gt_by_image = {}      # img_id -> [[x1,y1,x2,y2],...]

        # Visualización
        viz_indices = {20, 25, 30}
        viz_rows = []
        viz_conf_thresh = 0.0
        viz_max_boxes = 1100

        with torch.no_grad():
            for i_global, batch in enumerate(val_loader):
                image = batch["image"].to(device)
                mask = batch["mask"].to(device)
                bboxes = batch["boxes"]
                super_pixels = batch["super_pixels"].to(device)
                adj_matrix = batch["adj_matrix"].to(device)

                spx_mapped, Sp, bbox_preds, _ = model(
                    image[0].unsqueeze(0),
                    mask[0].unsqueeze(0),
                    super_pixels[0],
                    adj_matrix[0]
                )

                H, W = spx_mapped.shape

                # GT en abs y norm
                bboxes_abs = []
                bboxes_norm = []
                for box in bboxes[0]:
                    _, x_c, y_c, w, h = box
                    bboxes_abs.append([
                        int((x_c - w / 2) * W),
                        int((y_c - h / 2) * H),
                        int((x_c + w / 2) * W),
                        int((y_c + h / 2) * H),
                    ])
                    bboxes_norm.append([x_c, y_c, w, h])

                labels = generate_binary_superpixel_labels(
                    spx_mapped, bboxes_abs, threshold=label_threshold
                ).to(device)
                node_targets = compute_node_targets(Sp, labels)

                # ---- Loss en validación ----
                val_total_loss, val_components = loss_fn(
                    Sp,
                    labels,
                    adj_matrix[0],
                    bbox_preds=bbox_preds,
                    gt_boxes=torch.tensor(bboxes_norm, device=device),
                    node_targets=node_targets,
                    soft_cluster_map=None
                )
                val_loss += val_total_loss.item()
                for k, v in val_components.items():
                    val_components_accum[k] += v.item()

                # ---- Acumular GTs para mAP (en píxeles) ----
                gt_by_image[i_global] = [list(map(float, b)) for b in bboxes_abs]

                # ---- Acumular predicciones para mAP (con NMS) ----
                det_arr = bbox_preds.detach().cpu().numpy()  # (M,B,6)

                if det_arr.ndim == 3:
                    M, B, C = det_arr.shape

                    boxes_xyxy = []
                    scores = []

                    for m in range(M):
                        for b in range(B):
                            box = det_arr[m, b]
                            if C < 5:
                                continue

                            x, y, w, h, conf = box[:5]
                            if conf >= min_conf_for_map:
                                xyxy = _cxcywh_norm_to_xyxy_abs([x, y, w, h], W, H)
                                boxes_xyxy.append(xyxy)
                                scores.append(float(conf))

                    # Aplicar NMS antes de acumular detecciones
                    if len(boxes_xyxy) > 0:
                        keep = apply_nms(
                            boxes_xyxy,
                            scores,
                            iou_threshold=nms_iou_for_map
                        )
                        for idx in keep:
                            all_detections.append(
                                (i_global, scores[idx], boxes_xyxy[idx])
                            )
                else:
                    print("box_preds forma inesperada en validación:", det_arr.shape)

                # ---- Visualización (igual que ya lo ajustaste) ----
                if i_global in viz_indices:
                    Sp_np = Sp.detach().cpu().numpy()
                    N, K = Sp_np.shape
                    Sp_img = cv2.resize(Sp_np, (N, N), interpolation=cv2.INTER_NEAREST)
                    Sp_img = (Sp_img - Sp_img.min()) / (Sp_img.max() - Sp_img.min() + 1e-8)

                    img_tensor = image[0].cpu()
                    if img_tensor.shape[0] == 1:
                        img_np = img_tensor.squeeze(0).numpy()
                    else:
                        img_np = img_tensor.permute(1, 2, 0).numpy()

                    img_with_boxes = (img_np * 255).astype(np.uint8).copy()
                    if img_with_boxes.ndim == 2:
                        img_with_boxes = cv2.cvtColor(img_with_boxes, cv2.COLOR_GRAY2BGR)

                    val_det_out = bbox_preds.detach().cpu()
                    if val_det_out.dim() >= 2:
                        det_arr_v = val_det_out.numpy()
                        drawn = 0
                        for n in range(det_arr_v.shape[0]):
                            for b in range(det_arr_v.shape[1]):
                                box = det_arr_v[n, b]
                                if box.shape[0] < 6:
                                    continue
                                x, y, w, h, conf, pseudoConf = box
                                if conf >= viz_conf_thresh:
                                    x1 = int((x - w / 2) * W)
                                    y1 = int((y - h / 2) * H)
                                    x2 = int((x + w / 2) * W)
                                    y2 = int((y + h / 2) * H)
                                    draw_transparent_edge(
                                        img_with_boxes,
                                        x1, y1, x2, y2,
                                        conf,
                                        color=(0, 255, 0),
                                        edge_thickness=2,
                                        alpha_min=0.0,
                                        alpha_max=1.0
                                    )
                                    drawn += 1
                                    if drawn >= viz_max_boxes:
                                        break
                            if drawn >= viz_max_boxes:
                                break

                    cluster_map = get_soft_cluster_map_vizualization(spx_mapped, Sp)
                    cluster_map = cluster_map.detach().cpu().numpy()

                    # GT en primera columna
                    img_gt = (img_np * 255).astype(np.uint8).copy()
                    if img_gt.ndim == 2:
                        img_gt = cv2.cvtColor(img_gt, cv2.COLOR_GRAY2BGR)
                    for (x1, y1, x2, y2) in bboxes_abs:
                        cv2.rectangle(img_gt, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)

                    viz_rows.append((img_gt, img_with_boxes, Sp_img, cluster_map))

        # ---- mAP@thr una vez termina el loop de validación ----
        val_map = _ap_from_dets(all_detections, gt_by_image, iou_thr=map_iou_thr)

        # ---- Armar figura y log de visualización ----
        if len(viz_rows) > 0:
            n_rows = len(viz_rows)
            fig, axs = plt.subplots(n_rows, 4, figsize=(16, 4 * n_rows))
            if n_rows == 1:
                axs = axs.reshape(1, 4)

            titles = ["Imagen + GT", "BBoxes predichos", "Matriz de Agrupación", "Mapa de Agrupación"]

            for r, (img_gt, img_with_boxes, Sp_img, cluster_map) in enumerate(viz_rows):
                axs[r, 0].imshow(img_gt)
                axs[r, 0].set_title(titles[0])
                axs[r, 0].axis('off')

                axs[r, 1].imshow(img_with_boxes)
                axs[r, 1].set_title(titles[1])
                axs[r, 1].axis('off')

                im2 = axs[r, 2].imshow(Sp_img, cmap='jet')
                axs[r, 2].set_title(titles[2])
                axs[r, 2].axis('off')

                im3 = axs[r, 3].imshow(cluster_map, cmap='jet')
                axs[r, 3].set_title(titles[3])
                axs[r, 3].axis('off')

            cbar1 = fig.colorbar(im2, ax=axs[:, 2], orientation="vertical", fraction=0.02, pad=0.04)
            cbar1.set_label("Valores Sp_img", rotation=270, labelpad=15)
            cbar2 = fig.colorbar(im3, ax=axs[:, 3], orientation="vertical", fraction=0.02, pad=0.04)
            cbar2.set_label("Valores cluster_map", rotation=270, labelpad=15)

            wandb.log({"visualización": wandb.Image(fig)})
            plt.close(fig)

        avg_val_loss = val_loss / len(val_loader)
        avg_components = {k: v / len(val_loader) for k, v in val_components_accum.items()}

        # ---- Logging ----
        wandb.log({
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_mAP@{:.2f}".format(map_iou_thr): val_map,
            **{f"val_loss_{k}": v for k, v in avg_components.items()}
        }, step=epoch + 1)

        # ---- Checkpoint por mAP ----
        print(f"Epoch {epoch}  |  val_mAP@{map_iou_thr:.2f} = {val_map:.4f}")
        if val_map > best_val_map:
            best_val_map = val_map
            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
            torch.save(model.state_dict(), best_model_path)
            print(f"✅ Nuevo mejor modelo guardado (mAP@{map_iou_thr:.2f}={best_val_map:.4f})")

    wandb.finish()



def print_gpu_memory_status(etapa):
    used = torch.cuda.memory_allocated() / 1e9      # En GB
    reserved = torch.cuda.memory_reserved() / 1e9   # En GB

    # Total en GB (ajústalo si tu GPU tiene otro valor)
    total = 12.0
    free = total - reserved

    print(
        f"[{etapa}] Memoria GPU usada: {used:.2f} GB | "
        f"reservada: {reserved:.2f} GB | "
        f"libre: {free:.2f} GB de {total:.2f} GB"
    )


def generate_superpixel_labels(spx_mapped, bboxes, threshold=0.01):
    """
    Etiqueta superpíxeles como 1 si cubren al menos `threshold`
    porcentaje del área del bbox.

    spx_mapped: (H, W), mapa de IDs de superpíxeles [0, N)
    bboxes: lista de [x_min, y_min, x_max, y_max] (coordenadas absolutas)
    threshold: mínimo porcentaje del área del bbox que debe cubrir un superpíxel
    """
    N = spx_mapped.max().item() + 1
    labels = torch.zeros(N, dtype=torch.float32)

    for box in bboxes:
        x_min, y_min, x_max, y_max = map(int, box)

        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(spx_mapped.shape[1], x_max)
        y_max = min(spx_mapped.shape[0], y_max)

        region = spx_mapped[y_min:y_max, x_min:x_max]
        bbox_area = region.numel()

        spx_ids, counts = torch.unique(region, return_counts=True)

        for spx_id, count in zip(spx_ids, counts):
            bbox_fraction_covered = count.item() / bbox_area
            if bbox_fraction_covered >= threshold:
                labels[spx_id] = 1.0

    labels[0] = 0.0
    return labels


def get_soft_cluster_map(spx_mapped, Sp, H, W):
    """
    Devuelve un mapa [K, H, W] donde cada canal representa la
    pertenencia suave de cada píxel a uno de los K nodos, en base a Sp
    y el mapa de superpíxeles.

    Sp: (N, K)
    spx_mapped: (H, W) con IDs de superpíxel en [0, N)
    """
    N, K = Sp.shape

    spx_flat = spx_mapped.view(-1)      # [H*W]
    pixel_weights = Sp[spx_flat]        # [H*W, K]

    soft_maps = pixel_weights.T.view(K, H, W)  # [K, H, W]
    return soft_maps


def get_soft_cluster_map_vizualization(spx_mapped, Sp):
    """
    Devuelve cluster_map_hat ∈ [0, 1] de shape (H, W).
    Cada valor es un promedio ponderado del ID de nodo según Sp.
    """
    H, W = spx_mapped.shape
    device = Sp.device

    spx_ids = spx_mapped.view(-1)   # (H*W,)
    weights = Sp[spx_ids]           # (H*W, K)

    # Nodo "dominante" como valor esperado (ponderado)
    cluster_ids = torch.arange(Sp.shape[1], device=device).float()   # (K,)
    expected_cluster = (weights * cluster_ids).sum(dim=1)            # (H*W,)

    cluster_map = expected_cluster.view(H, W) / (Sp.shape[1] - 1)    # ∈ [0,1]

    # Centrado y normalizado para visualización
    cluster_map = torch.abs(cluster_map - torch.mean(cluster_map[0:10, 0:10]))
    cluster_map = (cluster_map - cluster_map.min()) / (cluster_map.max() - cluster_map.min() + 1e-8)

    return cluster_map


def generate_multinodule_superpixel_labels(spx_mapped, bboxes, threshold=0.01):
    """
    Etiqueta superpíxeles con un ID diferente por cada nódulo (bbox)
    si cubren al menos `threshold` porcentaje del área del bbox
    correspondiente.

    spx_mapped: (H, W), mapa de IDs de superpíxeles [0, N)
    bboxes: lista de [x_min, y_min, x_max, y_max] (coordenadas absolutas)
    threshold: mínimo porcentaje del área del bbox que debe cubrir un superpíxel
    """
    N = spx_mapped.max().item() + 1
    labels = torch.zeros(N, dtype=torch.int32)

    label_id = 1  # Comenzar etiquetas desde 1

    for box in bboxes:
        x_min, y_min, x_max, y_max = map(int, box)

        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(spx_mapped.shape[1], x_max)
        y_max = min(spx_mapped.shape[0], y_max)

        region = spx_mapped[y_min:y_max, x_min:x_max]
        bbox_area = region.numel()

        spx_ids, counts = torch.unique(region, return_counts=True)

        for spx_id, count in zip(spx_ids, counts):
            bbox_fraction_covered = count.item() / bbox_area
            if bbox_fraction_covered >= threshold:
                labels[spx_id] = label_id

        label_id += 1

    labels[0] = 0  # Fondo
    return labels


def generate_binary_superpixel_labels(spx_mapped, bboxes, threshold=0.001):
    """
    Etiqueta superpíxeles como 1 si cubren al menos `threshold` porcentaje
    de algún bbox (nódulo). El resto se etiqueta como 0 (fondo).

    spx_mapped: (H, W), mapa de IDs de superpíxeles [0, N)
    bboxes: lista de [x_min, y_min, x_max, y_max] (coordenadas absolutas)
    threshold: mínimo porcentaje del área del bbox que debe cubrir un superpíxel
    """
    N = spx_mapped.max().item() + 1
    labels = torch.zeros(N, dtype=torch.int32)

    for box in bboxes:
        x_min, y_min, x_max, y_max = map(int, box)

        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(spx_mapped.shape[1], x_max)
        y_max = min(spx_mapped.shape[0], y_max)

        region = spx_mapped[y_min:y_max, x_min:x_max]
        bbox_area = region.numel()

        spx_ids, counts = torch.unique(region, return_counts=True)

        for spx_id, count in zip(spx_ids, counts):
            bbox_fraction_covered = count.item() / bbox_area
            if bbox_fraction_covered >= threshold:
                labels[spx_id] = 1  # Marca como nódulo

    return labels


def compute_node_targets(Sp, labels):
    """
    Sp: (N, K), matriz de agrupación
    labels: (N,), etiquetas de superpíxeles (0 = fondo, >0 = distintos nódulos)

    Retorna:
        (K,) tensor con etiquetas de nodos agrupados (0 o 1)
    """
    device = Sp.device
    N, K = Sp.shape

    node_targets = torch.zeros(K, dtype=torch.float32, device=device)

    # IDs de nódulo (>0)
    nodules = torch.unique(labels)
    nodules = nodules[nodules > 0]

    for nodule_id in nodules:
        mask = (labels == nodule_id).float()   # (N,)
        node_probs = (Sp.T @ mask)             # (K,)
        node_targets[node_probs.argmax()] = 1.0

    return node_targets



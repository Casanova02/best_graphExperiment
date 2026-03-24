# utils/test_utils_densenet.py

import os
import sys
import csv
import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import models, transforms

# Importamos las herramientas originales
from .bbox_utils import apply_nms
from .test_utils import * # Heredamos el resto de funciones (CPM, FROC, etc.)

def create_results_csv(
    model, data_loader, save_csv_path,
    conf_threshold=0.01, nms_threshold=0.05,
    min_inmask_frac=0.20, conf_4or5=4,
    fpr_model_path="./densenet121_fpr_best.pth"
):
    """
    Versión CON Reductor de Falsos Positivos (DenseNet-121).
    """
    rows_for_csv = []
    device = 'cuda'
    
    # 1. Cargar Reductor de Falsos Positivos
    fpr_model = None
    if fpr_model_path and os.path.exists(fpr_model_path):
        print(f"\n[INFO] Cargando modelo FPR desde: {fpr_model_path}")
        fpr_model = models.densenet121(weights=None)
        num_ftrs = fpr_model.classifier.in_features
        fpr_model.classifier = nn.Linear(num_ftrs, 2)
        fpr_model.load_state_dict(torch.load(fpr_model_path, map_location=device))
        fpr_model.to(device)
        fpr_model.eval()
        
        fpr_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        print("\n[ADVERTENCIA] No se encontró el modelo FPR. Revisa la ruta.")

    with torch.no_grad():
        for idx, batch in enumerate(data_loader):
            image = batch["image"].to(device)[0].unsqueeze(0)
            mask  = batch["mask"].to(device)[0].unsqueeze(0)  
            super_pixels = batch["super_pixels"].to(device)[0]
            adj_matrix   = batch["adj_matrix"].to(device)[0]
            target_bboxes = batch["boxes"][0]

            gt_boxes = [[float(box[1]), float(box[2]), float(box[3]), float(box[4])] for box in target_bboxes]
            
            spx_mapped, Sp, pred_bboxes, logits = model(image, mask, super_pixels, adj_matrix) 
            pred_bboxes = pred_bboxes.view(-1, 6).cpu()   
    
            # Filtro inicial
            selected_bboxes = pred_bboxes[pred_bboxes[:, conf_4or5] > conf_threshold]
            
            # NMS
            if selected_bboxes.numel() > 0:
                nms_idx = apply_nms(selected_bboxes[:, :4], selected_bboxes[:, conf_4or5], iou_threshold=nms_threshold)
                selected_bboxes = [selected_bboxes[i].tolist() for i in nms_idx]
            else:
                selected_bboxes = []

            # Filtro por máscara
            if len(selected_bboxes) > 0:
                mask2d = (mask[0, 0] > 0.5).float()   
                H, W = mask2d.shape[-2], mask2d.shape[-1]
                kept = []
                for b in selected_bboxes:
                    xc, yc, bw, bh = b[0], b[1], b[2], b[3]
                    x1 = max(int((xc - bw / 2) * W), 0)
                    y1 = max(int((yc - bh / 2) * H), 0)
                    x2 = min(int((xc + bw / 2) * W), W)
                    y2 = min(int((yc + bh / 2) * H), H)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    frac_in = mask2d[y1:y2, x1:x2].mean().item()
                    if frac_in >= min_inmask_frac:
                        kept.append(b)
                selected_bboxes = kept

            # 3. Reducción con DenseNet
            if fpr_model is not None and len(selected_bboxes) > 0:
                img_np = image.squeeze(0).cpu().numpy()
                if img_np.ndim == 3 and img_np.shape[0] == 1:
                    img_np = img_np.squeeze(0)
                elif img_np.ndim == 3 and img_np.shape[0] == 3:
                    img_np = np.transpose(img_np, (1, 2, 0))

                refined_bboxes = []
                for b in selected_bboxes:
                    xc, yc, bw, bh = b[0], b[1], b[2], b[3]
                    det_conf = b[conf_4or5]

                    # Contexto del 30%
                    pad_w, pad_h = bw * 0.30, bh * 0.30
                    bw_new, bh_new = bw + 2 * pad_w, bh + 2 * pad_h

                    x1 = max(int((xc - bw_new / 2) * W), 0)
                    y1 = max(int((yc - bh_new / 2) * H), 0)
                    x2 = min(int((xc + bw_new / 2) * W), W)
                    y2 = min(int((yc + bh_new / 2) * H), H)

                    if x2 <= x1 or y2 <= y1:
                        refined_bboxes.append(b)
                        continue
                    
                    crop = img_np[y1:y2, x1:x2]
                    crop_uint8 = (crop * 255).astype(np.uint8)

                    if crop_uint8.ndim == 2:
                        crop_uint8 = cv2.cvtColor(crop_uint8, cv2.COLOR_GRAY2RGB)

                    input_tensor = fpr_transform(crop_uint8).unsqueeze(0).to(device)

                    logits = fpr_model(input_tensor)
                    probs = torch.softmax(logits, dim=1)
                    tp_prob = probs[0, 1].item() 

                    # Modificamos la confianza original
                    b[conf_4or5] = det_conf * tp_prob
                    refined_bboxes.append(b)

                selected_bboxes = refined_bboxes

            # Guardado CSV
            if len(selected_bboxes) == 0:
                rows_for_csv.append({"image_name": batch["filename"][0], "gt_boxes": gt_boxes, "pred_boxes": []})
            else:
                rows_for_csv.append({"image_name": batch["filename"][0], "gt_boxes": gt_boxes, "pred_boxes": selected_bboxes})

            os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
            with open(save_csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["Image_ID", "GT_BBox", "Predicted_BBox"])
                writer.writeheader()
                for row in rows_for_csv:
                    writer.writerow({
                        "Image_ID": row["image_name"],
                        "GT_BBox": str(row["gt_boxes"]),
                        "Predicted_BBox": str(row["pred_boxes"])
                    })
            
            sys.stdout.write(f"\rProcesando batch {idx+1}/{len(data_loader)}")
            sys.stdout.flush()

    print("\n✅ Proceso terminado. Archivo guardado en:", save_csv_path)
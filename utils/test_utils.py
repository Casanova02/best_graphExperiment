# test_utils.py

import os
import torch
import csv
import pandas as pd
import sys
import ast
from utils.bbox_utils import apply_nms, iou, cxcywh_to_xyxy
import json
import numpy as np
import math
import matplotlib.pyplot as plt
from tqdm import tqdm





# Sep 22
def create_results_csv(
    model, data_loader, save_csv_path,
    conf_threshold=0.01, nms_threshold=0.05,
    min_inmask_frac=0.20, conf_4or5=4
):       # ≥20% área dentro del pulmón (evita >80% en fondo)
    """
    Ejecuta inferencia del modelo y guarda predicciones en un CSV.

    Parámetros
    ----------
    model : torch.nn.Module
        Modelo entrenado que produce bboxes [xc,yc,w,h,conf1,conf2].
    data_loader : DataLoader
        Lotes con imagen, máscara, superpíxeles, adyacencia, GT y filename.
    save_csv_path : str
        Ruta de salida del CSV.
    conf_threshold : float
        Umbral mínimo de confianza (columna 4).
    nms_threshold : float
        IoU para Non-Maximum Suppression.
    min_inmask_frac : float
        Fracción mínima del área del bbox que debe caer sobre el pulmón
        según la máscara (0 = nada dentro, 1 = completamente dentro).

    Salida
    ------
    CSV con columnas:
        - Image_ID
        - GT_BBox
        - Predicted_BBox
    """
    rows_for_csv = []
    device = 'cuda'
    
    with torch.no_grad():
        for idx, batch in enumerate(data_loader):
            image = batch["image"].to(device)[0].unsqueeze(0)
            mask  = batch["mask"].to(device)[0].unsqueeze(0)  # (1,1,H,W) esperado
            super_pixels = batch["super_pixels"].to(device)[0]
            adj_matrix   = batch["adj_matrix"].to(device)[0]
            target_bboxes = batch["boxes"][0]

            gt_boxes = [[float(box[1]), float(box[2]), float(box[3]), float(box[4])] for box in target_bboxes]
            
            spx_mapped, Sp, pred_bboxes, logits = model(image, mask, super_pixels, adj_matrix) 
            pred_bboxes = pred_bboxes.view(-1, 6).cpu()   # [xc,yc,w,h,conf1,conf2]
    
            # 1) Filtrar por confianza mínima (conf1 = col 4)

            
            selected_bboxes = pred_bboxes[pred_bboxes[:, conf_4or5] > conf_threshold]
            
            # 2) NMS
            if selected_bboxes.numel() > 0:
                nms_idx = apply_nms(selected_bboxes[:, :4], selected_bboxes[:, conf_4or5], iou_threshold=nms_threshold)
                selected_bboxes = [selected_bboxes[i].tolist() for i in nms_idx]
            else:
                selected_bboxes = []

            # 2.5) Filtro por máscara pulmonar (descartar si >70% del área está fuera del pulmón)
            if len(selected_bboxes) > 0:
                mask2d = (mask[0, 0] > 0.5).float()   # 1 = pulmón, 0 = fondo
                H, W = mask2d.shape[-2], mask2d.shape[-1]

                kept = []
                for b in selected_bboxes:
                    xc, yc, bw, bh = b[0], b[1], b[2], b[3]  # normalizados [0,1]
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

            # 3) (ELIMINADO) Filtro por 'max_high_conf_per_image'
            #    Ahora simplemente guardamos las cajas resultantes tras NMS+máscara.

            # Guardar (vacío si no quedó nada tras filtros)
            if len(selected_bboxes) == 0:
                rows_for_csv.append({
                    "image_name": batch["filename"][0],
                    "gt_boxes": gt_boxes,
                    "pred_boxes": []
                })
            else:
                rows_for_csv.append({
                    "image_name": batch["filename"][0],
                    "gt_boxes": gt_boxes,
                    "pred_boxes": selected_bboxes  # [x,y,w,h,conf1,conf2]
                })

            # Guardar/actualizar CSV en cada iteración (igual que antes)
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
            
            sys.stdout.write(f"\rProcesando batch {idx}/{len(data_loader)}")
            sys.stdout.flush()

    print("\n✅ Proceso terminado.")







# Sep 21
# def create_results_csv(
#     model, data_loader, save_csv_path,
#     conf_threshold=0.01, nms_threshold=0.05,
#     high_conf_threshold=0.49, max_high_conf_per_image=7
# ):
#     """
#     Ejecuta inferencia del modelo y guarda predicciones en un CSV.

#     Parámetros
#     ----------
#     model : torch.nn.Module
#         Modelo entrenado que produce bboxes [xc,yc,w,h,conf1,conf2].
#     data_loader : DataLoader
#         Lotes con imagen, máscara, superpíxeles, adyacencia, GT y filename.
#     save_csv_path : str
#         Ruta de salida del CSV.
#     conf_threshold : float
#         Umbral mínimo de confianza (columna 4).
#     nms_threshold : float
#         IoU para Non-Maximum Suppression.
#     high_conf_threshold : float
#         Umbral para considerar una predicción de alta confianza.
#     max_high_conf_per_image : int
#         Si se superan estas predicciones de alta confianza en una imagen,
#         se descartan todas.

#     Salida
#     ------
#     CSV con columnas:
#         - Image_ID
#         - GT_BBox
#         - Predicted_BBox
#     """
#     rows_for_csv = []
#     device = 'cuda'
    
#     with torch.no_grad():
#         for idx, batch in enumerate(data_loader):
#             image = batch["image"].to(device)[0].unsqueeze(0)
#             mask = batch["mask"].to(device)[0].unsqueeze(0)
#             super_pixels = batch["super_pixels"].to(device)[0]
#             adj_matrix = batch["adj_matrix"].to(device)[0]
#             target_bboxes = batch["boxes"][0]

#             gt_boxes = [[float(box[1]), float(box[2]), float(box[3]), float(box[4])] for box in target_bboxes]
            
#             spx_mapped, Sp, pred_bboxes, logits = model(image, mask, super_pixels, adj_matrix) 
#             pred_bboxes = pred_bboxes.view(-1, 6).cpu()   # [xc,yc,w,h,conf1,conf2]
    
#             # 1) Filtrar por confianza mínima (conf1 = col 4)
#             selected_bboxes = pred_bboxes[pred_bboxes[:, 4] > conf_threshold]
            
#             # 2) NMS
#             if selected_bboxes.numel() > 0:
#                 nms_idx = apply_nms(selected_bboxes[:, :4], selected_bboxes[:, 4], iou_threshold=nms_threshold)
#                 selected_bboxes = [selected_bboxes[i].tolist() for i in nms_idx]
#             else:
#                 selected_bboxes = []

#             # 3) Filtro DESPUÉS del NMS (ahora sí)
#             #    Si hay demasiadas predicciones de alta confianza, ignorar toda la imagen
#             high_conf_count = sum(1 for b in selected_bboxes if b[4] >= high_conf_threshold)
#             if high_conf_count > max_high_conf_per_image:
#                 rows_for_csv.append({
#                     "image_name": batch["filename"][0],
#                     "gt_boxes": gt_boxes,
#                     "pred_boxes": []  # ignoramos esta imagen por ser ruidosa
#                 })
#             else:
#                 # Si no hay nada tras el filtro/NMS, guardar lista vacía
#                 if len(selected_bboxes) == 0:
#                     rows_for_csv.append({
#                         "image_name": batch["filename"][0],
#                         "gt_boxes": gt_boxes,
#                         "pred_boxes": []
#                     })
#                 else:
#                     rows_for_csv.append({
#                         "image_name": batch["filename"][0],
#                         "gt_boxes": gt_boxes,
#                         "pred_boxes": selected_bboxes  # [x,y,w,h,conf1,conf2]
#                     })

#             # Guardar/actualizar CSV en cada iteración (igual que antes)
#             os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
#             with open(save_csv_path, "w", newline="") as f:
#                 writer = csv.DictWriter(f, fieldnames=["Image_ID", "GT_BBox", "Predicted_BBox"])
#                 writer.writeheader()
#                 for row in rows_for_csv:
#                     writer.writerow({
#                         "Image_ID": row["image_name"],
#                         "GT_BBox": str(row["gt_boxes"]),
#                         "Predicted_BBox": str(row["pred_boxes"])
#                     })
            
#             sys.stdout.write(f"\rProcesando batch {idx}/{len(data_loader)}")
#             sys.stdout.flush()

#     print("\n✅ Proceso terminado.")






### Sep 3 2025
# def create_results_csv(model, data_loader, save_csv_path, conf_threshold=0.01, nms_threshold=0.05):        
#     rows_for_csv = []
#     device = 'cuda'
    
#     with torch.no_grad():
#         for idx, batch in enumerate(data_loader):
            
#             image = batch["image"].to(device)[0].unsqueeze(0)
#             mask = batch["mask"].to(device)[0].unsqueeze(0)
#             super_pixels = batch["super_pixels"].to(device)[0]
#             adj_matrix = batch["adj_matrix"].to(device)[0]
#             target_bboxes = batch["boxes"][0]
    
#             gt_boxes = [[float(box[1]), float(box[2]), float(box[3]), float(box[4])] for box in target_bboxes]
            
#             spx_mapped, Sp, pred_bboxes, logits = model(image, mask, super_pixels, adj_matrix) 
            
#             # pred_bboxes.shape [1024, 1, 6]
#             pred_bboxes = pred_bboxes.view(-1, 6).cpu()       # [xc,yc,w,h,conf1,conf2]
    
                    
#             # filtrar por confianza (conf1 = columna 4)
#             selected_bboxes = pred_bboxes[pred_bboxes[:, 4] > conf_threshold]
        
                                     
#             nms_idx = apply_nms(selected_bboxes[:,:4], selected_bboxes[:,4], iou_threshold=nms_threshold);
#             selected_bboxes = [selected_bboxes[i].tolist() for i in nms_idx];
       
    
#             # Si no hay nada tras el filtro, guardamos lista vacía
#             if len(selected_bboxes) == 0:
#                 image_name = batch["filename"][0]
#                 rows_for_csv.append({
#                     "image_name": image_name,
#                     "gt_boxes": gt_boxes,
#                     "pred_boxes": []  # sin preds
#                 })
#                 continue
    
    
#             rows_for_csv.append({
#                 "image_name": batch['filename'][0],
#                 "gt_boxes": gt_boxes,
#                 "pred_boxes": selected_bboxes       # [x,y,w,h,conf1,conf2]
#             })
                
            
#             # Se crea el CSV
#             os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
#             with open(save_csv_path, "w", newline="") as f:
#                 writer = csv.DictWriter(f, fieldnames=["Image_ID", "GT_BBox", "Predicted_BBox"])
#                 writer.writeheader()
#                 for row in rows_for_csv:
#                     writer.writerow({
#                         "Image_ID": row["image_name"],
#                         "GT_BBox": str(row["gt_boxes"]),
#                         "Predicted_BBox": str(row["pred_boxes"])  # guarda los 6 valores por bbox
#                     })
            
#             sys.stdout.write(f"\rProcesando batch {idx}/{len(data_loader)}")
#             sys.stdout.flush()

#     print("\n✅ Proceso terminado.")




# ---- helpers ----
def parse_bboxes(bbox_str):
    if isinstance(bbox_str, str) and bbox_str.strip():
        return ast.literal_eval(bbox_str)
    return []
    

def extract_patient_and_slice(image_id):
    parts = image_id.split('_')
    patient_id = parts[0]
    slice_id = int(parts[1].split('.')[0])
    return patient_id, slice_id
    

def cxcywh_to_xyxy_list(b):   # versión sin torch
    cx, cy, w, h = map(float, b)
    return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
    

def iou_xyxy(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    areaB = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-9)


# ---- GT: agrupar por paciente y slices cercanos ----
def group_gt_nodules_catalog(df, slice_window=1, iou_threshold=0.0):
    """
    Devuelve dict: patient -> lista de grupos, 
    donde cada grupo = {"boxes": [xyxy...], "slices": [int,...]}
    """
    entries = []  # [(patient,slice,xyxy)]
    for _, row in df.iterrows():
        patient, slc = row["patient"], row["slice"]
        for b in row["gt_parsed"]:     # [cx,cy,w,h]
            entries.append((patient, slc, cxcywh_to_xyxy_list(b[:4])))

    # BFS por paciente
    from collections import defaultdict, deque
    by_patient = defaultdict(list)
    for i, (p, s, box) in enumerate(entries):
        by_patient[p].append({"slice": s, "box": box, "group": -1})

    patient_groups = {}
    for p, items in by_patient.items():
        visited = [False]*len(items)
        gid = 0
        groups = []
        for i in range(len(items)):
            if visited[i]: continue
            visited[i] = True
            items[i]["group"] = gid
            q = deque([i])
            group_boxes, group_slices = [items[i]["box"]], [items[i]["slice"]]
            while q:
                u = q.popleft()
                base = items[u]
                for j in range(len(items)):
                    if visited[j]: continue
                    cand = items[j]
                    if abs(base["slice"] - cand["slice"]) > slice_window: 
                        continue
                    if iou_xyxy(base["box"], cand["box"]) > iou_threshold:
                        visited[j] = True
                        cand["group"] = gid
                        q.append(j)
                        group_boxes.append(cand["box"])
                        group_slices.append(cand["slice"])
            groups.append({"boxes": group_boxes, "slices": group_slices})
            gid += 1
        patient_groups[p] = groups
    return patient_groups


# ---- Preds: cluster por paciente y slices cercanos, 1 representante por grupo ----
def group_pred_clusters_and_pick_representatives(df, slice_window=1, iou_threshold=0.0):
    """
    Devuelve:
      - pred_groups_patient: dict patient -> lista de grupos (cada grupo tiene sus miembros)
      - kept_by_row: dict row_index -> lista de bboxes cxcywh(+conf) seleccionados como representantes
    """
    rows = []
    for idx, row in df.iterrows():
        p, s = row["patient"], row["slice"]
        for b in row["pred_parsed"]:  # [cx,cy,w,h,conf,...]
            cxcywh = list(map(float, b[:4]))
            conf = float(b[4]) if len(b) > 4 else 0.0
            rows.append({
                "row_idx": idx,
                "patient": p,
                "slice": s,
                "cxcywh": cxcywh,
                "xyxy": cxcywh_to_xyxy_list(cxcywh),
                "conf": conf
            })
    if not rows:
        return {}, {i: [] for i in df.index}

    import numpy as np
    from collections import defaultdict, deque
    boxes_df = pd.DataFrame(rows).sort_values(["patient","slice"]).reset_index(drop=True)

    # cluster BFS por paciente
    pred_groups_patient = {}
    for p, grp in boxes_df.groupby("patient"):
        grp = grp.reset_index(drop=True)
        visited = [False]*len(grp)
        group_id = 0
        members = []  # lista de grupos; cada elemento: list de indices locales
        for i in range(len(grp)):
            if visited[i]: continue
            visited[i] = True
            q = deque([i])
            current = [i]
            while q:
                u = q.popleft()
                base = grp.loc[u]
                # candidatos en slices cercanos
                mask = grp["slice"].between(base["slice"]-slice_window, base["slice"]+slice_window)
                cand_idx = grp.index[mask].tolist()
                for j in cand_idx:
                    if visited[j]: 
                        continue
                    if iou_xyxy(base["xyxy"], grp.loc[j,"xyxy"]) > iou_threshold:
                        visited[j] = True
                        q.append(j)
                        current.append(j)
            members.append(current)
            group_id += 1

        # construir objetos de grupo (con info de centro y representante)
        groups = []
        for inds in members:
            sub = grp.loc[inds]
            slices_sorted = sorted(sub["slice"].tolist())
            center_slice = slices_sorted[len(slices_sorted)//2]
            sub_center = sub[sub["slice"] == center_slice]
            # representante: mayor conf en el slice centro (si empata, cualquiera)
            rep = sub_center.iloc[sub_center["conf"].values.argmax()]
            groups.append({
                "center_slice": int(center_slice),
                "rep_row_idx": int(rep["row_idx"]),
                "rep_cxcywh": list(map(float, rep["cxcywh"])),
                "rep_conf": float(rep["conf"]),
                "members": [{
                    "row_idx": int(r.row_idx),
                    "slice": int(r.slice),
                    "cxcywh": list(map(float, r.cxcywh)),
                    "conf": float(r.conf)
                } for _, r in sub.iterrows()]
            })
        pred_groups_patient[p] = groups

    # Para cada fila original, recolectar los representantes cuyo rep_row_idx == esa fila
    kept_by_row = {i: [] for i in df.index}
    for p, groups in pred_groups_patient.items():
        for g in groups:
            ridx = g["rep_row_idx"]
            # guardamos el bbox representativo (en el mismo formato que escribes: [cx,cy,w,h,conf])
            kept_by_row[ridx].append(g["rep_cxcywh"] + [g["rep_conf"]])

    return pred_groups_patient, kept_by_row


# ---- Función principal: agrega columnas y guarda ----
def make_grouped_csv(input_csv, out_csv, slice_window=1, gt_iou_thr=0.0, pred_iou_thr=0.0):
    df = pd.read_csv(input_csv)
    df["gt_parsed"]   = df["GT_BBox"].apply(parse_bboxes)            # [cx,cy,w,h]
    df["pred_parsed"] = df["Predicted_BBox"].apply(parse_bboxes)     # [cx,cy,w,h,conf]
    df["patient"], df["slice"] = zip(*df["Image_ID"].apply(extract_patient_and_slice))

    # Catálogo de GT agrupados por paciente
    gt_groups_patient = group_gt_nodules_catalog(df, slice_window=slice_window, iou_threshold=gt_iou_thr)

    # Clusters de predicciones y representantes por fila
    pred_groups_patient, kept_by_row = group_pred_clusters_and_pick_representatives(
        df, slice_window=slice_window, iou_threshold=pred_iou_thr
    )

    # Nueva columna con GT agrupado (por paciente) y predicciones agrupadas (representantes por fila)
    # Serializamos en JSON para no perder tipos
    df["GT_Grouped"] = df["patient"].apply(lambda p: json.dumps(gt_groups_patient.get(p, [])))
    df["grouped_bboxes"] = df.index.map(lambda i: json.dumps(kept_by_row.get(i, [])))

    # Limpieza columnas auxiliares
    df = df.drop(columns=["gt_parsed","pred_parsed"])

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print("✅ CSV con columnas agrupadas guardado en:", out_csv)



def _loads_flex(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return ast.literal_eval(x)
    return x if x is not None else []

    
def recalls_precisions_FPs_grouped3D(df, iou_threshold=0.25):
    """
    Evalúa FROC a nivel de NÓDULO 3D (grupos GT) usando:
      - df['GT_Grouped']      -> grupos por paciente (cada grupo trae boxes en XYXY)
      - df['grouped_bboxes']  -> predicciones agrupadas por fila: [cx,cy,w,h,conf]
      - df['patient']         -> id de paciente

    Retorna listas (por umbral de confianza): Recalls, Precisions, FPs.
    """
    #confidences = np.linspace(0.01, 0.99, 99)

    data = df.copy()
    data['GT_Grouped']     = data['GT_Grouped'].apply(_loads_flex)
    data['grouped_bboxes'] = data['grouped_bboxes'].apply(_loads_flex)

    # --- Catálogo de GT agrupados por paciente ---
    gt_by_patient = {}
    for _, row in data.iterrows():
        p = row['patient']
        if p not in gt_by_patient:
            # Esperado: lista de grupos, cada grupo: {"boxes":[xyxy,...], "slices":[...]}
            gt_by_patient[p] = row['GT_Grouped']

    total_groups = sum(len(grps) for grps in gt_by_patient.values())

    # --- Lista global de predicciones (paciente, box_xyxy, conf) ---
    preds_all = []
    for _, row in data.iterrows():
        p = row['patient']
        for b in row['grouped_bboxes']:               # [cx,cy,w,h,conf]
            if len(b) < 5:
                continue
            box_xyxy = cxcywh_to_xyxy(torch.tensor(b[:4], dtype=torch.float32)).tolist()
            preds_all.append((p, box_xyxy, float(b[4])))


    # --- Umbrales de confianza únicos (ordenados desc) ---
    unique_confidences = sorted(
        {c for (_, _, c) in preds_all},
        reverse=True
    )

    # Añadir un umbral alto artificial para forzar FP=0
    unique_confidences = [max(unique_confidences) + 1e-6] + unique_confidences
    print(f"[FROC] Number of unique confidence thresholds: {len(unique_confidences)}")


    Recalls, Precisions, FPs = [], [], []

    for conf_thresh in tqdm(unique_confidences, desc="Evaluando Umbrales FROC"):
        # Filtrar por confianza
        preds_thr = [(p, box, c) for (p, box, c) in preds_all if c >= conf_thresh]

        # Estado de cobertura por grupo (por paciente)
        covered = {p: [False]*len(grps) for p, grps in gt_by_patient.items()}

        TP_total = 0
        FP_total = 0

        # Greedy: cada pred cubre a lo sumo 1 grupo no cubierto del MISMO paciente
        for p, pred_box, _ in preds_thr:
            matched = False
            groups = gt_by_patient.get(p, [])
            cov    = covered.get(p, [])
            for gi, g in enumerate(groups):
                if cov[gi]:
                    continue
                # g["boxes"] están en XYXY
                for gt_box in g["boxes"]:
                    if iou(pred_box, gt_box, bbox_type="xyxy") >= iou_threshold:
                        cov[gi] = True
                        TP_total += 1
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                FP_total += 1

        # FN: grupos no cubiertos
        FN_total = total_groups - TP_total

        Recall    = TP_total / (TP_total + FN_total) if (TP_total + FN_total) else 0.0
        Precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) else 0.0

        Recalls.append(Recall)
        Precisions.append(Precision)
        FPs.append(FP_total)

    return Recalls, Precisions, FPs


def compute_CPM(df, Recalls, FPs, min_fp=0.125):
    
    min_pow = math.log(min_fp, 2)
    objetivo = [2**(x) for x in range(int(min_pow), int(min_pow+7))]   
        
    recalls = np.array(Recalls)
    scans_number = len(df['patient'].unique())
    print(f"Number of scans: {scans_number}")
    falsos_positivos = np.array(FPs)/scans_number
    
    # Encontrar el índice del valor más cercano para cada objetivo
    #indices_mas_cercanos = [np.argmin(np.abs(falsos_positivos - valor)) for valor in objetivo]
    

    recalls_seleccionados = []
    falsos_positivos_seleccionados = []

    for t in objetivo:
        valid = np.where(falsos_positivos <= t)[0]
        if len(valid) == 0:
            # No se alcanza ese FP → sensibilidad 0 (caso correcto)
            recalls_seleccionados.append(0.0)
            falsos_positivos_seleccionados.append(t)
        else:
            best_idx = valid[np.argmax(recalls[valid])]
            recalls_seleccionados.append(recalls[best_idx])
            falsos_positivos_seleccionados.append(falsos_positivos[best_idx])

    recalls_seleccionados = np.array(recalls_seleccionados)
    falsos_positivos_seleccionados = np.array(falsos_positivos_seleccionados)


    
    np.set_printoptions(precision=3)
        
    # Crear un dataframe para mostrar los resultados
    result = pd.DataFrame({
        'FP': objetivo,
        'Recall': recalls_seleccionados
    })
    
    CPM = np.mean(recalls_seleccionados)
    std_dev = np.std(recalls_seleccionados)
    
    np.set_printoptions(precision=3)
    print(f'CPM: {CPM:.3f} \u00B1 {std_dev:.3f}')

    return (CPM, recalls_seleccionados, falsos_positivos_seleccionados) 



    
def compute_FROC_curve(CPM, recalls_seleccionados, falsos_positivos_seleccionados, min_fp=0.125):

    min_pow = math.log(min_fp, 2)
    objetivo = [2**(x) for x in range(int(min_pow), int(min_pow+7))]   
    x_tick_labels = [str(n) if n >= 1 else f"1/{int(1/n)}" for n in objetivo]                         
      
    # Crear un dataframe para mostrar los resultados
    result = pd.DataFrame({
        'FP': objetivo,
        'Recall': recalls_seleccionados
    })
          
    num_points = len(x_tick_labels)
    
    # Crear posiciones equidistantes para el eje X
    x_positions = range(num_points)
    
    # Graficar Recall vs posiciones equidistantes en el eje X
    fig = plt.figure(figsize=(7, 5)) 
    #plt.figure(figsize=(7, 5))
    plt.plot(x_positions, result['Recall'], marker='o', label=f"CPM = {CPM:.3f}")
    
    # Añadir etiquetas y título
    plt.xlabel('FPs / scan')
    plt.ylabel('Recall')
    plt.title('FROC Curve')
    plt.grid(True)
    
    # Configurar las marcas en el eje X con posiciones equidistantes y etiquetas personalizadas
    plt.xticks(x_positions, labels=x_tick_labels)
    
    # Mostrar leyenda
    plt.legend(loc='lower right')
    plt.ylim(0.0, 1.0)
    
    # Mostrar la gráfica
    plt.show()
    return fig  


def compute_map_and_plot_pr(recalls, precisions, title='PR Curve', show=True):
    """
    Calcula mAP (AP para una sola clase) y plotea la curva Precision-Recall.
    - recalls, precisions: listas/arrays alineadas por umbral (salida de recalls_precisions_FPs_grouped3D)
    Retorna: (mAP, fig)
    """
    r = np.asarray(recalls, dtype=float)
    p = np.asarray(precisions, dtype=float)

    # Sanitizar y ordenar por recall ascendente
    m = np.isfinite(r) & np.isfinite(p)
    r, p = r[m], p[m]
    idx = np.argsort(r)
    r, p = r[idx], p[idx]
    r = np.clip(r, 0, 1)
    p = np.clip(p, 0, 1)

    # AP con interpolación a la VOC (envolvente monótona)
    mrec = np.concatenate(([0.0], r, [1.0]))
    mpre = np.concatenate(([0.0], p, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i-1] = max(mpre[i-1], mpre[i])
    # Sumar solo donde cambia recall
    i_change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[i_change + 1] - mrec[i_change]) * mpre[i_change + 1]))

    # Plot PR
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(r, p, marker='o', lw=1.5, label=f'AP = {ap:.3f}')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc='lower left')

    if show:
        plt.show()

    # mAP = AP (una sola clase)
    return ap, fig


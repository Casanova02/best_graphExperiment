# metrics.py

import numpy as np
import pandas as pd
import torch
from typing import List, Tuple
from utils.bbox_utils import iou, cxcywh_to_xyxy
from utils.test_utils import parse_bboxes



def recalls_precisions_FPs(data, iou_threshold=0.25):
    confidences = np.linspace(0.01, 0.99, 99)

    Recalls, Precisions, FPs = [], [], []

    data['bbox_pred_parsed'] = data['Predicted_BBox'].apply(parse_bboxes)  # -> [cx,cy,w,h,conf]
    data['bbox_true_parsed'] = data['GT_BBox'].apply(parse_bboxes)         # -> [cx,cy,w,h]

    for conf_thresh in confidences:
        TP_total, FP_total, FN_total = 0, 0, 0

        for _, row in data.iterrows():
            scan_id = row['Image_ID']  # incluye slice si te conviene

            # Preds filtradas y en xyxy
            pred_all  = [b for b in row['bbox_pred_parsed'] if b[4] >= conf_thresh]
            pred_xyxy = [cxcywh_to_xyxy(torch.tensor(b[:4], dtype=torch.float32)) for b in pred_all]
            
            # GT en xyxy
            gt_xyxy = [cxcywh_to_xyxy(torch.tensor(b[:4], dtype=torch.float32))
                       for b in row['bbox_true_parsed']]


            matched_pred = [False] * len(pred_xyxy)
            matched_true = [False] * len(gt_xyxy)

            # Greedy matching (GT → Pred)
            for i, g in enumerate(gt_xyxy):
                for j, p in enumerate(pred_xyxy):
                    if matched_pred[j]: 
                        continue
                    if iou(p, g, bbox_type="xyxy") >= iou_threshold: # boxA, boxB, bbox_type="xyxy"
                        matched_pred[j] = True
                        matched_true[i] = True
                        break

            tp_i = sum(matched_true)
            fp_i = len(pred_xyxy) - sum(matched_pred)
            fn_i = len(gt_xyxy) - tp_i

            TP_total += tp_i
            FP_total += fp_i
            FN_total += fn_i

        Recall = TP_total / (TP_total + FN_total) if (TP_total + FN_total) else 0.0
        Precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) else 0.0

        Recalls.append(Recall)
        Precisions.append(Precision)
        FPs.append(FP_total)

    return Recalls, Precisions, FPs

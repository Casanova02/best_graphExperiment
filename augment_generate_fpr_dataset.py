# augment_generate_fpr_dataset.py

import os
import yaml
import torch
import argparse
from tqdm import tqdm
from torchvision.utils import save_image

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "7" 
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from utils import (
    GraphNoduleDetector_bbox,
    DarknetFPNx3,
    init_dataset_trainval,
    apply_nms,
    iou
)

def process_loader(model, loader, device, output_base_dir, split_name, conf_thresh, nms_thresh, tp_iou_thresh=0.1):
    model.eval()
    
    tp_dir = os.path.join(output_base_dir, split_name, "1_TP")
    fp_dir = os.path.join(output_base_dir, split_name, "0_FP")
    os.makedirs(tp_dir, exist_ok=True)
    os.makedirs(fp_dir, exist_ok=True)

    tp_count, fp_count = 0, 0
    is_train = (split_name == "train")

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Procesando {split_name} (Conf: {conf_thresh})"):
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)[0].unsqueeze(0)
            super_pixels = batch["super_pixels"].to(device)[0]
            adj_matrix = batch["adj_matrix"].to(device)[0]
            
            target_bboxes = batch["boxes"][0].cpu().numpy()
            filename = batch["filename"][0].replace(".png", "")

            _, _, bbox_preds, _ = model(image, mask, super_pixels, adj_matrix)
            pred_bboxes = bbox_preds.view(-1, 6).cpu()

            selected_bboxes = pred_bboxes[pred_bboxes[:, 4] > conf_thresh]

            if selected_bboxes.numel() == 0:
                continue

            nms_idx = apply_nms(selected_bboxes[:, :4], selected_bboxes[:, 4], iou_threshold=nms_thresh)
            selected_bboxes = selected_bboxes[nms_idx].numpy()

            gt_boxes = target_bboxes[:, 1:5] if len(target_bboxes) > 0 else []
            _, C, img_H, img_W = image.shape

            for i, pred_box in enumerate(selected_bboxes):
                xc, yc, bw, bh = pred_box[:4]
                
                is_tp = False
                if len(gt_boxes) > 0:
                    ious = [iou(pred_box[:4].tolist(), gt.tolist(), bbox_type="cxcywh") for gt in gt_boxes]
                    if max(ious) >= tp_iou_thresh:
                        is_tp = True

                pad_w, pad_h = bw * 0.30, bh * 0.30
                bw_new, bh_new = bw + 2 * pad_w, bh + 2 * pad_h

                x1 = max(int((xc - bw_new / 2) * img_W), 0)
                y1 = max(int((yc - bh_new / 2) * img_H), 0)
                x2 = min(int((xc + bw_new / 2) * img_W), img_W)
                y2 = min(int((yc + bh_new / 2) * img_H), img_H)

                if x2 <= x1 or y2 <= y1:
                    continue

                crop_tensor = image[0, :, y1:y2, x1:x2]
                if C == 1:
                    crop_tensor = crop_tensor.repeat(3, 1, 1)

                if is_tp:
                    # Siempre guardamos 1 solo Verdadero Positivo
                    save_path = os.path.join(tp_dir, f"{filename}_pred{i}.png")
                    save_image(crop_tensor, save_path)
                    tp_count += 1
                else:
                    if is_train:
                        # HÍBRIDO: Aumentamos los Falsos Positivos Difíciles (x6 variaciones)
                        augs = {
                            "orig": crop_tensor,
                            "hf": torch.flip(crop_tensor, [2]),                                   # Espejado H
                            "vf": torch.flip(crop_tensor, [1]),                                   # Espejado V
                            "r90": torch.rot90(crop_tensor, k=1, dims=[1, 2]),                    # Rot 90°
                            "r180": torch.rot90(crop_tensor, k=2, dims=[1, 2]),                   # Rot 180°
                            "r270": torch.rot90(crop_tensor, k=3, dims=[1, 2]),                   # Rot 270°
                        }
                        
                        for aug_name, aug_tensor in augs.items():
                            save_path = os.path.join(fp_dir, f"{filename}_pred{i}_{aug_name}.png")
                            save_image(aug_tensor, save_path)
                            fp_count += 1
                    else:
                        # En validación no se aumenta para mantener la realidad
                        save_path = os.path.join(fp_dir, f"{filename}_pred{i}.png")
                        save_image(crop_tensor, save_path)
                        fp_count += 1

    print(f"\n[{split_name.upper()}] Conf={conf_thresh} -> TP (Clase 1): {tp_count} | FP Balanceados (Clase 0): {fp_count}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_used.yaml")
    parser.add_argument("--conf", type=float, default=0.0005, help="Umbral de confianza para propuestas")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(config["device"])
    output_dataset_dir = os.path.join(os.path.dirname(config["dataset_base_path"]), "fpr_augment_dataset")

    print("Inicializando modelo...")
    feature_extractor = DarknetFPNx3(
        model_name=config["model_encoder_name"],
        in_channels=config["model_in_channels"],
        pretrained=False,
        out_channels=config["model_out_channels"],
        keep_reductions=tuple(config["keep_reductions"]),
        return_level=config["return_level"]
    )

    model = GraphNoduleDetector_bbox(
        feature_extractor=feature_extractor,
        d=config["graph_feature_dim"],
        B=config["detection_num_bboxes"]
    )

    model_path = config.get("pretrained_model_path", "./model_best.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    print("Cargando datasets...")
    train_loader, val_loader = init_dataset_trainval(
        base_path=config["dataset_base_path"],
        batch_size=1,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"]
    )

    print(f"\n--- Generando dataset HÍBRIDO (Hard Mining + Augmentation) en: {output_dataset_dir} ---")
    nms_test = config.get("nms_threshold_test", 0.05)
    
    process_loader(model, train_loader, device, output_dataset_dir, "train", args.conf, nms_test)
    process_loader(model, val_loader, device, output_dataset_dir, "val", args.conf, nms_test)

if __name__ == "__main__":
    main()
# test_fpr.py for method_graph_diffpool (Con Reductor DenseNet)

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yaml
import argparse

# Importamos EXPLÍCITAMENTE la versión con DenseNet
from utils.test_utils_densenet import create_results_csv

from utils import (
    make_grouped_csv,
    recalls_precisions_FPs_grouped3D,
    init_dataset_test,
    compute_CPM,
    compute_FROC_curve,
    compute_map_and_plot_pr,
    GraphNoduleDetector_bbox,
    DarknetFPNx3,
)

def main():
    # -------------------------------
    # Cargar configuración
    # -------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("\n[MODO] Inferencia DEDICADA CON Reductor de Falsos Positivos (DenseNet-121)")

    exp_name   = config["experiment_name"]
    output_dir = os.path.join(config["experiment_output_dir"], exp_name)
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device(config["device"])

    dataset_base_path = config["dataset_base_path"]
    test_root         = os.path.join(dataset_base_path, "test")

    # Rutas de modelo y CSVs (Añadimos _FPR para no borrar los originales)
    model_path    = config.get("pretrained_model_path", os.path.join(output_dir, "model_best.pth"))
    save_csv_path = os.path.join(output_dir, "PREDICTIONS_1_5_FPR.csv")              
    predCSV_path  = save_csv_path
    out_path      = os.path.join(output_dir, "PREDICTIONS_vol_grouped_2_4_FPR.csv")  

    # -------------------------------
    # Dataset de test
    # -------------------------------
    test_loader = init_dataset_test(test_root)

    # -------------------------------
    # Modelo
    # -------------------------------
    feature_extractor = DarknetFPNx3(
        model_name=config["model_encoder_name"],
        in_channels=config["model_in_channels"],
        pretrained=False,
        out_channels=config["model_out_channels"],
        keep_reductions=tuple(config["keep_reductions"]),
        return_level=config["return_level"],
        trainable_backbone=config["trainable_backbone"],
        return_dict=False,
    )

    model = GraphNoduleDetector_bbox(
        feature_extractor=feature_extractor,
        d=config["graph_feature_dim"],
        B=config["detection_num_bboxes"],
    )

    # Cargar pesos del detector
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # -------------------------------
    # 1) Crear CSV inicial con predicciones por slice y DenseNet
    # -------------------------------
    create_results_csv(
        model=model,
        data_loader=test_loader,
        save_csv_path=save_csv_path,
        conf_threshold=config["conf_threshold_test"],
        nms_threshold=config["nms_threshold_test"],
        min_inmask_frac=config["min_inmask_frac"],
        conf_4or5=config["conf_4or5"],
        fpr_model_path="./densenet121_fpr_best.pth" # Ruta de nuestra DenseNet
    )

    # -------------------------------
    # 2) Agrupar predicciones por volumen
    # -------------------------------
    make_grouped_csv(
        input_csv=predCSV_path,
        out_csv=out_path,
        slice_window=config["slice_window"],
        gt_iou_thr=config["gt_iou_thr_group"],
        pred_iou_thr=config["pred_iou_thr_group"],
    )

    # -------------------------------
    # 3) Calcular métricas (CPM, FROC, mAP)
    # -------------------------------
    df = pd.read_csv(out_path)

    Recalls, Precisions, FPs = recalls_precisions_FPs_grouped3D(df, iou_threshold=config["map_iou_thr"])

    froc_results = []

    for min_fp in config["froc_min_fp_list"]:
        CPM, selected_recalls, selected_fps = compute_CPM(df, Recalls, FPs, min_fp=min_fp)
        fig_froc = compute_FROC_curve(CPM, selected_recalls, selected_fps, min_fp=min_fp)

        fp_tag = str(min_fp).replace(".", "_")
        froc_path = os.path.join(output_dir, f"FROC_minFP{fp_tag}_FPR.png")

        fig_froc.savefig(froc_path, bbox_inches="tight")
        plt.close(fig_froc)

        froc_results.append((min_fp, CPM, froc_path))

    # --- mAP y curva PR ---
    mAP, fig_pr = compute_map_and_plot_pr(
        Recalls,
        Precisions,
        title=f"Precision-Recall (exp={exp_name}_FPR)",
        show=False,
    )
    pr_path = os.path.join(output_dir, "PR_curve_FPR.png")
    fig_pr.savefig(pr_path, bbox_inches="tight")
    plt.close(fig_pr)

    # -------------------------------
    # 4) Guardar resumen de métricas
    # -------------------------------
    metrics_txt = os.path.join(os.getcwd(), "fpr_metrics_summary.txt")
    with open(metrics_txt, "w") as f:
        f.write(f"Experiment: {exp_name}\n")
        f.write(f"Model path: {model_path}\n")
        f.write("FPR Model used: Yes (DenseNet121)\n\n")
        f.write("=== FROC / CPM ===\n")
        for min_fp, CPM, froc_path in froc_results:
            f.write(f"CPM (min_fp={min_fp}): {CPM:.4f}\n")
        f.write("\n")
        f.write("=== mAP ===\n")
        f.write(f"mAP: {mAP:.4f}\n")
        f.write("\nFigures:\n")
        for min_fp, CPM, froc_path in froc_results:
            f.write(f" - FROC (min_fp={min_fp}): {froc_path}\n")
        f.write(f" - PR curve:            {pr_path}\n")

    print("\n* Test FPR completado. Resultados guardados en:")
    print(f"   {output_dir}")

if __name__ == "__main__":
    main()
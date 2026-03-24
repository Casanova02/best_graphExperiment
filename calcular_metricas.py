# calcular_metricas.py

import os
import yaml
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    recalls_precisions_FPs_grouped3D,
    compute_CPM,
    compute_FROC_curve,
    compute_map_and_plot_pr
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    exp_name   = config["experiment_name"]
    output_dir = os.path.join(config["experiment_output_dir"], exp_name)
    
    # Apuntamos directamente al CSV que ya tienes generado
    out_path = os.path.join(output_dir, "PREDICTIONS_vol_grouped_2_4_FPR.csv")
    
    print(f"Leyendo predicciones desde: {out_path}")
    df = pd.read_csv(out_path)

    print("\nCalculando métricas 3D...")
    Recalls, Precisions, FPs = recalls_precisions_FPs_grouped3D(df, iou_threshold=config["map_iou_thr"])

    froc_results = []
    
    print("Generando curvas FROC...")
    for min_fp in config["froc_min_fp_list"]:
        CPM, selected_recalls, selected_fps = compute_CPM(df, Recalls, FPs, min_fp=min_fp)
        fig_froc = compute_FROC_curve(CPM, selected_recalls, selected_fps, min_fp=min_fp)

        fp_tag = str(min_fp).replace(".", "_")
        froc_path = os.path.join(output_dir, f"FROC_minFP{fp_tag}_FPR.png")

        fig_froc.savefig(froc_path, bbox_inches="tight")
        plt.close(fig_froc)

        froc_results.append((min_fp, CPM, froc_path))

    print("Calculando mAP...")
    mAP, fig_pr = compute_map_and_plot_pr(
        Recalls,
        Precisions,
        title=f"Precision-Recall (exp={exp_name}_FPR)",
        show=False,
    )
    pr_path = os.path.join(output_dir, "PR_curve_FPR.png")
    fig_pr.savefig(pr_path, bbox_inches="tight")
    plt.close(fig_pr)

    metrics_txt = os.path.join(output_dir, "metrics_summary_FPR.txt")
    with open(metrics_txt, "w") as f:
        f.write(f"Experiment: {exp_name}\n")
        f.write("FPR Model used: Yes (DenseNet121)\n\n")
        f.write("=== FROC / CPM ===\n")
        for min_fp, CPM, froc_path in froc_results:
            f.write(f"CPM (min_fp={min_fp}): {CPM:.4f}\n")
        f.write("\n")
        f.write("=== mAP ===\n")
        f.write(f"mAP: {mAP:.4f}\n")

    print(f"\n✅ Métricas calculadas con éxito. Revisa el archivo: {metrics_txt}")

if __name__ == "__main__":
    main()

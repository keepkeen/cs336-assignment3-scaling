from __future__ import annotations

import argparse
import json
from pathlib import Path

from cs336_scaling.analysis import fit_isoflops_scaling_law, load_isoflops_runs
from cs336_scaling.analysis.isoflops import select_isoflops_optima
from cs336_scaling.analysis.plotting import PlotPoint, write_power_law_svg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit Chinchilla-style IsoFLOPs scaling laws on synthetic runs."
    )
    parser.add_argument("--input", default="data/isoflops_curves.json")
    parser.add_argument("--output-dir", default="docs/figures")
    parser.add_argument(
        "--prediction-flops",
        nargs="+",
        type=float,
        default=[1e23, 1e24],
        help="Compute budgets to print predictions for.",
    )
    args = parser.parse_args()

    runs = load_isoflops_runs(args.input)
    optima = select_isoflops_optima(runs)
    scaling_law = fit_isoflops_scaling_law(optima)

    output_dir = Path(args.output_dir)
    write_power_law_svg(
        output_dir / "isoflops_model_size.svg",
        title="IsoFLOPs Scaling Law: Model Size",
        x_label="Training compute budget C (FLOPs)",
        y_label="Optimal model size N (parameters)",
        points=[
            PlotPoint(
                optimum.compute_budget,
                float(optimum.parameters),
                f"C={optimum.compute_budget:.3e}, N={optimum.parameters:.3e}, loss={optimum.final_loss:.4f}",
            )
            for optimum in optima
        ],
        fit=scaling_law.parameter_fit,
        x_min=min(optimum.compute_budget for optimum in optima),
        x_max=1e24,
    )
    write_power_law_svg(
        output_dir / "isoflops_dataset_size.svg",
        title="IsoFLOPs Scaling Law: Dataset Size",
        x_label="Training compute budget C (FLOPs)",
        y_label="Optimal dataset size D (tokens)",
        points=[
            PlotPoint(
                optimum.compute_budget,
                optimum.dataset_tokens,
                f"C={optimum.compute_budget:.3e}, D={optimum.dataset_tokens:.3e}, loss={optimum.final_loss:.4f}",
            )
            for optimum in optima
        ],
        fit=scaling_law.dataset_fit,
        x_min=min(optimum.compute_budget for optimum in optima),
        x_max=1e24,
    )

    summary = scaling_law.as_dict()
    summary["predictions"] = [
        {
            "compute_budget": compute,
            "predicted_parameters": scaling_law.predict_parameters(compute),
            "predicted_dataset_tokens": scaling_law.predict_dataset_tokens(compute),
            "predicted_loss": scaling_law.predict_loss(compute),
        }
        for compute in args.prediction_flops
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "isoflops_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    print("Selected IsoFLOPs optima:")
    for optimum in optima:
        print(
            f"  C={optimum.compute_budget:.3e} "
            f"N={optimum.parameters:.6g} "
            f"D={optimum.dataset_tokens:.6g} "
            f"loss={optimum.final_loss:.6f}"
        )
    print()
    print(
        "Model-size fit: "
        f"N = {scaling_law.parameter_fit.coefficient:.6g} "
        f"* C^{scaling_law.parameter_fit.exponent:.6f} "
        f"(log-RMSE={scaling_law.parameter_fit.rmse_log:.4f}, "
        f"R^2={scaling_law.parameter_fit.r_squared_log:.4f})"
    )
    print(
        "Dataset-size fit: "
        f"D = {scaling_law.dataset_fit.coefficient:.6g} "
        f"* C^{scaling_law.dataset_fit.exponent:.6f} "
        f"(log-RMSE={scaling_law.dataset_fit.rmse_log:.4f}, "
        f"R^2={scaling_law.dataset_fit.r_squared_log:.4f})"
    )
    print()
    for prediction in summary["predictions"]:
        print(
            f"For C={prediction['compute_budget']:.3e}: "
            f"N_opt={prediction['predicted_parameters']:.6g}, "
            f"D_opt={prediction['predicted_dataset_tokens']:.6g}, "
            f"loss={prediction['predicted_loss']:.6f}"
        )
    print()
    print(f"Wrote figures and summary to {output_dir}")


if __name__ == "__main__":
    main()

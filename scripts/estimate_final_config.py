from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cs336_scaling.analysis import fit_scaling_from_completed_runs, load_completed_runs
from cs336_scaling.schemas import FinalSubmissionRequest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit scaling laws from completed experiments and emit a candidate "
            "48 B200-hour final configuration."
        )
    )
    parser.add_argument(
        "--input",
        help="JSON file containing API experiments, completed run records, or IsoFLOPs records.",
    )
    parser.add_argument(
        "--input-format",
        default="auto",
        choices=["auto", "api", "completed-runs", "isoflops"],
    )
    parser.add_argument("--target-b200-hours", type=float, default=48.0)
    parser.add_argument(
        "--target-flops",
        type=float,
        help="Override target FLOPs. Required when records do not include runtime.",
    )
    parser.add_argument(
        "--output-json",
        help="Optional path to write the final estimate JSON.",
    )
    parser.add_argument(
        "--fetch-api",
        action="store_true",
        help="Fetch experiments from the hosted API using A3_API_KEY.",
    )
    parser.add_argument(
        "--export-api-experiments",
        help="Optional path to save fetched API experiments before fitting.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit the predicted final config to /final_submission. Off by default.",
    )
    args = parser.parse_args()

    if args.fetch_api:
        from cs336_scaling.client import list_experiments

        experiments = [
            experiment.model_dump(mode="json") for experiment in list_experiments()
        ]
        if args.export_api_experiments:
            export_path = Path(args.export_api_experiments)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text(
                json.dumps(experiments, indent=2, sort_keys=True) + "\n"
            )
        input_path = None
        from cs336_scaling.analysis.experiments import completed_runs_from_api_payload

        runs = completed_runs_from_api_payload(experiments)
    else:
        if not args.input:
            parser.error("--input is required unless --fetch-api is set")
        input_path = args.input
        runs = load_completed_runs(input_path, input_format=args.input_format)

    estimate = fit_scaling_from_completed_runs(
        runs,
        target_b200_hours=args.target_b200_hours,
        target_flops=args.target_flops,
    )
    payload = estimate.as_dict()

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    if args.submit:
        from cs336_scaling.client import save_final_submission_json

        request = FinalSubmissionRequest(
            training_config=estimate.training_config,
            predicted_final_loss=estimate.predicted_loss,
        )
        response = save_final_submission_json(request)
        payload["api_submission"] = response.model_dump(mode="json")

    print(json.dumps(payload, indent=2, sort_keys=True))
    if input_path is not None:
        print(
            f"Loaded {len(runs)} completed/scaling records from {input_path}",
            file=sys.stderr,
        )
    else:
        print(f"Loaded {len(runs)} completed API experiments", file=sys.stderr)


if __name__ == "__main__":
    main()

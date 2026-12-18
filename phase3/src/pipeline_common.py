import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"


def run_command(script, *args):
    command = [
        sys.executable,
        str(ROOT / script),
        *map(str, args)
    ]

    print("[RUNNING]", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_pipeline(dataset):
    parser = argparse.ArgumentParser(
        description=f"Evaluate saved models on {dataset}"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384
    )

    args = parser.parse_args()

    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")

    graph_dir = DATA / f"graphs_{dataset}"
    start = time.perf_counter()

    experiments = []

    for algorithm in ("pcra", "getrans"):
        graph = graph_dir / f"{dataset}_{algorithm}_pp_graph.pt"
        model = graph_dir / f"{dataset}_{algorithm}_pp_model.pth"

        for path in (graph, model):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required experimental artefact missing: {path}"
                )

        experiments.append((algorithm, graph, model))

    run_id = str(time.time_ns())

    for algorithm, graph, model in experiments:
        output = (
            ROOT.parent / "runs" /
            dataset / run_id / algorithm
        )

        output.mkdir(parents=True, exist_ok=False)

        command_args = [
            "--graph", graph,
            "--model", model,
            "--output", output,
            "--metrics_csv", output / "eval_times.csv",
            "--batch_size", args.batch_size
        ]

        if args.threshold is not None:
            command_args.extend([
                "--threshold", args.threshold
            ])

        if algorithm == "getrans":
            command_args.extend([
                "--probs_out",
                output / "whole_graph_probs.csv"
            ])

        run_command(
            f"evaluate_{algorithm}_pp.py",
            *command_args
        )

    print(
        f"[FINISHED] {dataset}: "
        f"{time.perf_counter() - start:.2f} seconds"
    )
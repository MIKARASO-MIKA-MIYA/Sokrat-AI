import argparse
import json
from pathlib import Path


def plot(source, output, title, *, recorded_log=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = []
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if recorded_log:
                continue
            raise
        if isinstance(row, dict) and "step" in row:
            records.append(row)
    if not records:
        raise ValueError("No recorded metrics were found")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, primary, fallback, label in zip(axes, ("loss", "eval_loss"), ("train_loss", "selected_loss"),
                                              ("Training loss", "Validation loss"), strict=True):
        points = [(row["step"], row[primary]) for row in records if primary in row]
        if not points:
            points = [(row["step"], row[fallback]) for row in records if fallback in row]
            if primary == "loss" and points:
                label += " (run mean)"
        if points:
            steps, values = zip(*points)
            axis.plot(steps, values, marker="o")
            if len(set(steps)) == 1:
                axis.set_xticks([steps[0]])
        axis.set(xlabel="Optimizer step", ylabel="Loss", title=label)
        axis.grid(alpha=0.2)
    figure.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--recorded-log", action="store_true")
    args = parser.parse_args()
    plot(args.metrics, args.output, args.title, recorded_log=args.recorded_log)


if __name__ == "__main__":
    main()

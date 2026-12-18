"""Time the three trained models on the same RTX with the validation inputs."""

import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import generator, training


def load_model(folder):
    path = ROOT / "runs" / folder / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = training.build_model(checkpoint["config"], torch.device("cuda"))
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def main():
    # Load the models and transfer the tokens before starting the clock.
    models = [load_model(name) for name in ("full_rtx", "full_L4_d64", "full_L4_d32")]
    tokens = generator.make_tokens(training.validation_batch("full"))
    inputs = torch.from_numpy(tokens[:256]).cuda()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["device", "width", "batch", "median_ms_per_sequence", "q25_ms", "q75_ms"])

    for size in (1, 256):
        batch = inputs[:size]
        for model in models:
            for _ in range(20):
                model(batch)

        # Rotate the order so a given model is not always timed first.
        measurements = {model: [] for model in models}
        for i in range(21):
            start_index = i % len(models)
            order = models[start_index:] + models[:start_index]
            for model in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                # Synchronize each single request to measure its latency.
                repeats = 1 if size == 1 else 10
                for _ in range(repeats):
                    model(batch)
                torch.cuda.synchronize()
                elapsed_ms = 1000 * (time.perf_counter() - start)
                measurements[model].append(elapsed_ms / (repeats * size))

        for model, samples in measurements.items():
            width = model.input_projection.out_features
            low, median, high = np.percentile(samples, [25, 50, 75])
            writer.writerow([torch.cuda.get_device_name(), width, size, median, low, high])


if __name__ == "__main__":
    main()

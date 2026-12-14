"""Local synthetic throughput benchmark; never writes scientific results."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from model import SmallCNN, n_params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='experiments/benchmark.json')
    args = p.parse_args()
    torch.set_num_interop_threads(1)
    measurements = []
    for threads in [1, 2, 4, 6, 8]:
        torch.set_num_threads(threads)
        model = SmallCNN().to(memory_format=torch.channels_last)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        x = torch.randn(64, 1, 64, 173).to(memory_format=torch.channels_last)
        y = torch.arange(64) % 10
        times = []
        for step in range(7):
            start = time.perf_counter()
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            if step >= 2:
                times.append(time.perf_counter() - start)
        record = {'threads': threads, 'median_batch_seconds': statistics.median(times)}
        measurements.append(record)
        print(record, flush=True)
    best = min(measurements, key=lambda r: r['median_batch_seconds'])
    torch.set_num_threads(best['threads'])
    estimates = []
    for name, ch in [('baseline', [16, 32, 64, 128]), ('depth3', [16, 32, 64]),
                     ('depth5', [16, 32, 64, 128, 256]), ('widthHalf', [8, 16, 32, 64]),
                     ('widthDouble', [32, 64, 128, 256])]:
        model = SmallCNN(channels=ch).to(memory_format=torch.channels_last)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        train, evaluate = [], []
        for step in range(5):
            model.train()
            start = time.perf_counter()
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            elapsed = time.perf_counter() - start
            model.eval()
            start = time.perf_counter()
            with torch.no_grad():
                model(x)
            forward = time.perf_counter() - start
            if step:
                train.append(elapsed)
                evaluate.append(forward)
        # About 110 training + 110 training-eval + 14 validation batches per epoch.
        epoch = 110 * statistics.median(train) + 124 * statistics.median(evaluate)
        record = {'config_id': name, 'n_params': n_params(model),
                  'train_batch_seconds': statistics.median(train),
                  'eval_batch_seconds': statistics.median(evaluate),
                  'estimated_epoch_seconds': epoch,
                  'estimated_10fold_100epoch_hours': epoch * 1000 / 3600}
        estimates.append(record)
        print(record, flush=True)
    baseline = estimates[0]['estimated_10fold_100epoch_hours']
    hours = sum(r['estimated_10fold_100epoch_hours'] for r in estimates) + 4 * baseline
    result = {'synthetic_timing_only': True, 'torch_version': torch.__version__,
              'batch_size': 64, 'memory_format': 'channels_last',
              'threads': best['threads'], 'thread_measurements': measurements,
              'configurations': estimates, 'estimated_total_hours': hours}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Estimated 90 runs: {hours:.1f} hours (synthetic estimate)', flush=True)


if __name__ == '__main__':
    main()

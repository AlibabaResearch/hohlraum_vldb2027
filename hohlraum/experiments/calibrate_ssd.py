"""CPU-only Linux SSD calibration: python -m hohlraum.experiments.calibrate_ssd --help."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import shutil
import sys
import threading
import time


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def workers(value):
    try:
        return sorted({positive(v) for v in value.split(',')})
    except (ValueError, argparse.ArgumentTypeError) as exc:
        raise argparse.ArgumentTypeError('expected comma-separated positive integers') from exc


def cold(fd):
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def write_page(path, data, fsync=False):
    temporary = path.with_suffix('.tmp')
    try:
        _write_page(temporary, data, fsync)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_page(path, data, fsync):
    with open(path, 'wb', buffering=0) as stream:
        view = memoryview(data)
        while view:
            count = stream.write(view)
            if not count:
                raise OSError('short write')
            view = view[count:]
        if fsync:
            stream.flush()
            getattr(os, 'fdatasync', os.fsync)(stream.fileno())
        cold(stream.fileno())


def read_page(path, buffer):
    with open(path, 'rb', buffering=0) as stream:
        cold(stream.fileno())
        view = memoryview(buffer)
        while view:
            count = stream.readinto(view)
            if not count:
                raise OSError('short read')
            view = view[count:]
        cold(stream.fileno())


def measure(root, r, w, size, ops, mixed_seconds=6.0, fsync=False, write_ops=None):
    # Unique files per operation avoid concurrent cache hits and overwrites.
    data = os.urandom(size)
    paths = [[root / f'{i}-{j}' for j in range(ops if i < r else (write_ops or ops))]
             for i in range(r+w)]
    stop_event = threading.Event()
    window = [0.0, float('inf')]
    def start_window():
        window[0] = time.perf_counter()
    barrier = threading.Barrier(r+w+1, action=start_window)

    def run(index):
        buffer = bytearray(size) if index < r else data
        samples = []
        barrier.wait()
        index_op = 0
        while not stop_event.is_set() and (r and w or index_op < len(paths[index])):
            path = paths[index][index_op % len(paths[index])]
            start = time.perf_counter()
            if index < r:
                read_page(path, buffer)
            else:
                write_page(path, buffer, fsync)
            end = time.perf_counter()
            if start >= window[0] and end <= window[1]:
                samples.append(end-start)
            index_op += 1
        return samples

    try:
        for group in paths[:r]:
            for path in group:
                write_page(path, data, fsync=True)
        with ThreadPoolExecutor(max_workers=r+w) as pool:
            futures = [pool.submit(run, i) for i in range(r+w)]
            barrier.wait()
            if r and w:
                stop_event.wait(mixed_seconds)
                window[1] = time.perf_counter()
                stop_event.set()
            samples = [f.result() for f in futures]
            elapsed = (window[1] if r and w else time.perf_counter())-window[0]
        read_bytes = sum(map(len, samples[:r]))*size
        write_bytes = sum(map(len, samples[r:]))*size
        return [read_bytes/elapsed/1e9, write_bytes/elapsed/1e9], {
            'elapsed_s': elapsed, 'read_bytes': read_bytes,
            'write_bytes': write_bytes,
            'mean_op_s': [statistics.mean(s) if s else 0.0 for s in samples]}
    finally:
        for group in paths:
            for path in group:
                path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', required=True, type=Path,
                        help='new temporary directory on the SSD; removed on exit')
    parser.add_argument('--page-bytes', type=positive, default=37748736)
    parser.add_argument('--read-workers', type=workers, default=workers('1,2,4,8'))
    parser.add_argument('--write-workers', type=workers, default=workers('1,2,4'))
    parser.add_argument('--ops-per-worker', type=positive, default=8)
    parser.add_argument('--write-ops', type=positive, default=16)
    parser.add_argument('--mixed-seconds', type=float, default=6.0)
    parser.add_argument('--write-mode', choices=('sustained', 'buffered'), default='sustained',
                        help='sync device writeback before replace, or measure buffered acceptance')
    parser.add_argument('--tp-size', type=positive, default=1,
                        help='workers per logical worker; page-bytes is per rank')
    parser.add_argument('--repeats', type=positive, default=1)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not 0 < args.mixed_seconds < float('inf'):
        parser.error('--mixed-seconds must be finite and positive')
    if not sys.platform.startswith('linux') or not hasattr(os, 'posix_fadvise'):
        parser.error('Linux posix_fadvise is required for cold-cache measurements')
    if args.dir.exists():
        parser.error('--dir must not already exist')
    if args.output.resolve().is_relative_to(args.dir.resolve()):
        parser.error('--output must be outside the temporary directory')
    args.dir.parent.mkdir(parents=True, exist_ok=True)
    args.dir.mkdir()
    try:
        pairs = ([(r, 0) for r in args.read_workers] +
                 [(0, w) for w in args.write_workers] +
                 [(r, w) for r in args.read_workers for w in args.write_workers])
        table, measurements = {}, {}
        def repeated_measure(r, w, size):
            runs = [measure(args.dir, r * args.tp_size, w * args.tp_size,
                            size, args.ops_per_worker, args.mixed_seconds,
                            fsync=args.write_mode == 'sustained', write_ops=args.write_ops)
                    for _ in range(args.repeats)]
            throughput = [statistics.median(run[0][i] for run in runs) for i in range(2)]
            return throughput, runs[0][1] if args.repeats == 1 else {'repeats': [run[1] for run in runs]}

        for r, w in pairs:
            key = f'{r},{w}'
            table[key], measurements[key] = repeated_measure(r, w, args.page_bytes)
        # Small cold physical operations estimate fixed service overhead.
        probes = [repeated_measure(r, w, 4096)
                  for r, w in ((1, 0), (0, 1))]
    finally:
        shutil.rmtree(args.dir)
    result = {'ssd_calibration': table,
              'disk_read_bandwidth_gb': max(table[f'{r},0'][0] for r in args.read_workers),
              'disk_write_bandwidth_gb': max(table[f'0,{w}'][1] for w in args.write_workers),
              'disk_read_latency_s': 0.0,
              'disk_write_latency_s': 0.0,
              'diagnostics': {'latency_probes': [p[1] for p in probes]},
              'metadata': {'timestamp': datetime.now(timezone.utc).isoformat(),
                           'page_bytes': args.page_bytes, 'ops_per_worker': args.ops_per_worker,
                           'directory': str(args.dir.resolve()), 'measurements': measurements,
                           'latency_probe_bytes': 4096,
                           'mixed_seconds': args.mixed_seconds, 'fsync': args.write_mode == 'sustained',
                           'write_mode': args.write_mode, 'tp_size': args.tp_size,
                           'write_ops': args.write_ops, 'repeats': args.repeats,
                           'method': 'unbuffered temporary writes + replace; DONTNEED; shared overlap window GB/s'}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

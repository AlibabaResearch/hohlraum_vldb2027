# Hohlraum

This artifact accompanies the Hohlraum paper. It provides the Hohlraum
implementation, prepared reference workloads, and commands for evaluating
serving performance and cache policy. Hohlraum divides host KV memory between
a read cache and a staging region that can avoid SSD writes.

## Run a reference serving workload

Use Linux, Python 3.10 or newer, a C++17 compiler, Ninja, and OpenSSL development
headers. The default configuration targets Qwen3-8B on two NVIDIA H20 GPUs with
about 300 GB of host KV memory. Point `--ssd` at a directory on the SSD used for
the experiments. The runner installs dependencies and downloads model weights
on first use when needed.

```bash
./run.sh --ssd /path/on/ssd
```

To run one reference load with local model weights, select a dataset, seed,
and load preset.

```bash
./run.sh --model /path/to/Qwen3-8B --ssd /path/on/ssd \
  --datasets playing --seeds 94266 --loads medium
```

The runner checks and extracts the serving bundles from `data/bundles/`. They
contain processed requests, dependencies, arrival plans, and scoring priors.
Use `--data` to select another prepared input directory. The three supplied
seeds select reference workloads. The concurrency values below are starting
points for the low, medium, and high load presets. Use `--concurrency` to set
the session limit for your hardware. For an override outside the listed
concurrencies, the runner uses that seed's medium arrival plan.

| Dataset | Reference seed | Low | Medium | High |
|---|---:|---:|---:|---:|
| AgentX | 94266 | 6 | 29 | 30 |
| AgentX | 94267 | 3 | 31 | 32 |
| AgentX | 94268 | 13 | 33 | 34 |
| Playing | 94266 | 19 | 37 | 39 |
| Playing | 94267 | 19 | 38 | 39 |
| Playing | 94268 | 19 | 36 | 37 |

Each load point compares unlimited writes, a 640 GB baseline, admission-only,
and staging with dynamic capacity enabled by default (`--dynamic-capacity`),
starting from `--staging-gb 30` with `--capacity-controller throughput`.
For fixed staging, pass `--policies staging --staging-gb 30 --no-dynamic-capacity`;
use `--staging-gb 0 --no-dynamic-capacity` for zero staging capacity.
Both dynamic capacity controllers are included:

- **Unified marginal-throughput controller (`--capacity-controller throughput`, default)**:
  `hohlraum/core/unified_capacity_controller.py` (`capacity_control` in
  `hohlraum/experiments/protocol.json`), with `period_s=300`,
  `step_fraction=0.05`, `min_read_fraction=0.25`, and `max_staging_gb=100.0`.
  It compares read pressure and write-saving residency in GPU
  prefill-equivalent tokens/s.
- **Paper's tiered controller (`--capacity-controller tiered`)**:
  `hohlraum/core/capacity_controller.py` (`tiered_capacity_control` in
  `hohlraum/experiments/protocol.json`), the five-minute, eight-window
  trend-history tiered controller described in the paper.

See `./run.sh --help` for workload and runtime options.

Each run starts with empty caches and uses full admission during a one-hour
warmup. The four-hour measurement retains the warmup KV and resets the write
budget. Writes during the budget cutover are reported separately from budgeted
writes and included in total physical writes. Staging writes from the head and
discards from the tail.

### Measurement scope

The workload models online scheduling in a multi-machine cluster, scaled to
the compute capacity of one two-GPU node. Active-root limits and client
backpressure (a 10-second median engine queue-wait threshold and a 16-request
waiting-queue limit) represent upstream cluster routing and throttling.
Overloaded instances stop admitting new bursts. External client queue wait
therefore reflects that upstream policy as well as engine speed.

The primary 10-second goodput counts input tokens from requests whose serving
latency is at most 10 seconds, divided by the measurement duration. It excludes
external client queue wait. In native runs, this latency runs from client
admission to response completion. This scope measures single-node serving
capacity and KV-storage behavior under the cluster-scaled workload. End-to-end
TTFT includes external client queue wait and is kept for inspecting queueing
and backpressure. Results and resolved settings are saved under `results/`;
`summary.csv` reports input throughput, 10-second goodput, and diagnostic P90
end-to-end TTFT. Native SSD write counters are in each run's
`client/server-final.json`.

## Dynamic capacity control and storage I/O

The unified controller (`--capacity-controller throughput`, default) is an
iterative upgrade to the dynamic capacity algorithm. It does not affect the
paper's content, claims, or conclusions. The paper's original tiered controller
remains available via `--capacity-controller tiered`. The unified controller is
designed to keep staging capacity stable through controlled resizing across
machines with different SSD read/write bandwidth and read/write interference.
Its design is independent of the dataset and requires no per-dataset tuning.
It adjusts very large or very small initial staging pools, shrinks staging under
host-memory pressure, and releases all staging capacity when the write budget
runs out.

Its read-side cost combines two components: a one-step eviction ghost estimates
the cost of displacing useful read-cache pages, and a global host-capacity
shortfall term (`fail_rate × p_fail`) accounts for failed read admission even
when no ghost hit occurs. Write-saving marginals use measured staging
dwell-to-decision and rejection slack.

Normal resizing begins with one controller period of cold-start observation
before marginal decisions. A one-page-per-period sampling noise floor rejects
discrete quantization noise, and a 20% relative hysteresis deadband rejects near
ties. First and
same-direction steps are immediate; reversals require two consecutive qualifying
periods with no pending resize. Normal expansion is capped at 100 GB per node:
50 GB per rank in two-GPU native runs and 100 GB aggregate in HiSim. At least
25% of host KV memory is reserved for the read cache. Larger initial staging
pools are allowed if they preserve that reserve; they cannot expand and may
shrink under read pressure.

The controller is in `hohlraum/core/unified_capacity_controller.py`.
`hohlraum/core/read_pressure.py` measures exposed SSD read wait;
`hohlraum/core/parallel_file_io.py` provides the native storage I/O hooks.
Native SGLang runs via `./run.sh` or `python3 -m hohlraum.experiments.run
--backend sglang ...` enable the VLDB 2027 real-hardware configuration by
default: zero-copy `O_DIRECT`, a cross-process preemptive read-priority gate
with 4 MiB write chunks and two-state high/low watermarks of `0.75`/`0.50`,
and an 8 GB/rank asynchronous write bounce buffer (decimal GB).

The runner applies these defaults with `env.setdefault`, preserving explicit
environment variable overrides:

| Environment variable | Native default |
|---|---:|
| `SGLANG_HICACHE_FILE_EXACT_INDEX` | `1` |
| `SGLANG_HICACHE_FILE_DIRECT_IO` | `1` |
| `SGLANG_HICACHE_FILE_PREEMPT_RW` | `1` |
| `SGLANG_HICACHE_FILE_PREEMPT_CHUNK_MB` | `4.0` |
| `SGLANG_HICACHE_FILE_PREEMPT_HIGH_WATER` | `0.75` |
| `SGLANG_HICACHE_FILE_PREEMPT_LOW_WATER` | `0.50` |
| `SGLANG_HICACHE_FILE_WRITE_BOUNCE_GB` | `8.0` |
| `SGLANG_HICACHE_FILE_EXCLUSIVE_RW` | `0` |
| `SGLANG_HICACHE_FILE_WRITE_FSYNC` | `0` |
| `SGLANG_HICACHE_FILE_IO_WORKERS` | `8` |
| `SGLANG_HICACHE_FILE_WRITE_WORKERS` | `1` |
| `SGLANG_HICACHE_FILE_READ_PRIORITY` | `0` |

The preemptive gate supplies read priority; the separate legacy exclusive gate
and per-process read-priority mode are disabled. Explicitly setting
`SGLANG_HICACHE_FILE_EXCLUSIVE_RW=1` automatically disables the default
preemptive gate, unless `SGLANG_HICACHE_FILE_PREEMPT_RW` is also explicitly set.
For filesystems without
`O_DIRECT`, use `SGLANG_HICACHE_FILE_DIRECT_IO=0 ./run.sh --ssd /path/on/ssd`.
Each native case records the resolved `SGLANG_HICACHE*` settings in
`environment.json`. These launcher defaults leave low-level unit defaults and
`third_party/` unchanged.

For hosts with less free SSD space than the combined one-hour warmup and
four-hour formal writes (about 1.4 TB), optionally enable bounded-disk LRU
eviction. Set `SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE` to a per-rank storage cap
that fits the available space across all ranks, together with
`SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO=0.99` and
`SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=80G` to retain free-space headroom.
These eviction settings are opt-in.

`hohlraum/experiments/calibrate_ssd.py` measures the local SSD's concurrent
read/write profile using `O_DIRECT` by default, with a buffered I/O fallback
when direct I/O is unavailable or unsupported. Pass `--no-direct-io` to disable
direct I/O. Buffered I/O uses `posix_fadvise` where supported to evict cached
pages. `hohlraum/core/virtual_io_runtime.py` models calibrated I/O service and
overlap for HiSim.

### Expected behavior on different SSDs

Staging capacity and its benefit depend on effective SSD read bandwidth under
concurrent writes and on whether reads overlap with GPU compute. Low bandwidth
or strong read/write interference increases exposed SSD read wait, making host
DRAM more valuable as read cache. The controller then tends to keep staging
small, with smaller gains. Higher bandwidth and little read/write interference
can allow reads to overlap with GPU compute. The default preemptive gate and
write bounce buffer can also reduce interference. Lower exposed read
wait favors larger staging pools, up to the 100 GB expansion cap, and larger
gains. Workload reuse and write-budget pressure also affect the result.
Use `python3 -m hohlraum.experiments.calibrate_ssd --help` to measure the local
SSD's concurrent read/write profile before interpreting performance numbers.

## Verify with HiSim

```bash
./run.sh --verify
```

The CPU-only check uses the bundled simulator profile and predictor with a
fixed synthetic workload. It checks the empty SSD index, resident warmup,
staging activation, formal budget reset, and request completion through the
measurement window. It saves `validation.json` and logs under the results
directory. Initial dependency setup may need network access. The performance
measurements above require real GPUs and model weights.

## Generate the policy replay figures

```bash
./run.sh --policy-replay
```

This uses a C++17 compiler and Make. It builds fixed request streams from the
bundled seeds and their medium-load presets. The replay applies the reference
arrival plans and dependency delays with instantaneous request completion.
For each stream, it computes the smallest DRAM capacities at which LRU serves
at least 80%, 90%, or 99% of theoretical prefix reuse (C80, C90, and C99).
All policies use the same requests and timestamps. It writes hit–write frontiers, policy
ablations, and capacity-sensitivity plots in PNG and PDF under `figures/`,
following the evaluation procedures of Figures 8–10 in the paper. The replay
measures logical SSD writes and prefix hit rates.

The first run extracts the serving bundles and installs NumPy and Matplotlib
if needed. Use `--jobs` to adjust CPU parallelism (default four) and `--output`
to set the results directory. Use `--data` to point to an extracted copy of
the bundled workloads, containing `processed/` and `runtime/priors/`.

## Rebuild the Playing inputs

Input provenance and checksums are recorded in
[the input manifest](hohlraum/experiments/inputs.json). Serving uses synthetic
token IDs with trace-derived request lengths and prefix sharing. Playing uses
independent hourly cache sessions with dependencies across hours. Its
reconstruction maps GPT and Kimi cache counts into Qwen token units and uses
Claude's original cache counts. Verified appends preserve matching complete
pages. The last padded page is specific to its request. The source inputs come
from [Playing](https://huggingface.co/datasets/nacloos/machine-playing-paper) and
[AgentX](https://inferencex.semianalysis.com/agentx).

To rebuild Playing from its original logs with the bundled arrival plans and
priors, first extract the serving bundles with `--policy-replay` or a serving
run, or pass `--published-data` pointing to an already extracted data directory.
Use a Python environment with the
[preprocessing dependencies](hohlraum/experiments/preprocessing/requirements.txt)
and a local copy of the Qwen3 tokenizer.

```bash
python3 -m hohlraum.experiments.preprocessing.prepare_hourly_playing \
  --raw /path/to/playing-logs --tokenizer /path/to/qwen3-tokenizer \
  --output /path/to/rebuilt-playing --seeds 94266 94267 94268 \
  --published-data data/serving-94266-94268
```

Use the generated request rows, dependency graphs, and priors together.
To serve the rebuilt inputs, pass `--datasets playing --data /path/to/rebuilt-playing`.

Hohlraum is licensed under Apache-2.0. SGLang and HiSim are bundled with their
original licenses and notices. [third_party/UPSTREAM.json](third_party/UPSTREAM.json)
records their source revisions and integration changes.

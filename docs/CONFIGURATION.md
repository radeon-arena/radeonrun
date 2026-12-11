# Composable run configuration

RadeonRun models a benchmark as five independent axes:

```text
Run = Device × Model × Launch × Benchmark × Matrix
```

The configuration directories are:

| Axis | Location | Owns |
|---|---|---|
| Device | `devices/<id>.yaml` | GPU identity, architecture, runner labels and available runner capacity |
| Model | `models/catalog.yaml` or `models/<id>.yaml` | Artifact path, Hugging Face source/revision, quantization, served name and model metadata patches |
| Launch | `launches/catalog.yaml` or `launches/<id>.yaml` | Runtime, OCI image policy, defaults, environment, mods and serve command template |
| Benchmark | `benchmarking/<id>.yaml` | Prompt/decode sizes, context depths, concurrency, warmups, repetitions and schedule |
| Matrix | `matrices/catalog.yaml` or `matrices/<id>.yaml` | References that select and override the other four axes |

`run-recipe.py <id>` resolves a matrix first. If no matrix exists it loads the
legacy `recipes/<id>.yaml` and normalizes it to the same internal contract.
This keeps old links and third-party integrations working while new
configurations avoid copying model, launch and workload fields into one file.

## Matrix example

```yaml
matrices:
  qwen36-bf16-w7900-v2:
    model: qwen3.6-35b-a3b-bf16-vllm
    launch:
      ref: vllm-bf16-triton-no-gmu
      defaults:
        ctx: 131072
    device: w7900
    benchmark: halo-arena-v2
```

A matrix can override any model or launch field without changing the reusable
base spec:

```yaml
launch:
  ref: vllm-bf16-triton
  overrides:
    image:
      ref: quay.io/acme/optimized-vllm:v2
    env:
      MY_KERNEL_TOGGLE: "1"
```

Both `overrides:` and direct sibling fields are accepted; direct fields are a
compact shorthand.

## OCI images are registry-neutral

Images are not required to live in Radeon Arena GitHub Packages. A launch may
use any complete OCI reference:

```yaml
image:
  ref: docker.io/vllm/vllm-openai-rocm:latest
```

```yaml
image:
  ref: quay.io/acme/vllm@sha256:0123456789abcdef...
```

```yaml
image:
  by_device:
    halo: {tag: f5fa386fe}
    w7900: {ref: harbor.example.com/rocm/vllm:gfx1100}
  build:
    framework: vllm
```

Resolution precedence is:

1. CLI `--image <full-ref>`
2. launch `image.ref`
3. launch `image.repository` + tag
4. logical runtime fallback under `--registry`, `$RADEONRUN_IMAGE_REGISTRY`, or
   finally `ghcr.io/radeon-arena`

Explicit external images are pulled or used locally. A failed pull never causes
RadeonRun to build its own Dockerfile under the external image name. A launch
must explicitly declare `image.build` (or use the logical-runtime fallback) to
allow local building.

Pull behavior is controlled by:

```text
--pull-policy missing   # default: use local, else pull, else declared build
--pull-policy always    # refresh first; keep a present local image if refresh fails
--pull-policy never     # local image only
```

The runner records:

- `image_requested`: reference selected by configuration/CLI
- `image_resolved`: immutable repository digest returned by Docker, when present
- `image_digest`: digest portion of the resolved reference
- `image_id`: local Docker content ID
- `image_commit`: runtime source commit embedded by the image, when present

## Command templates

Launch commands may reference model fields and runtime defaults:

```yaml
command: >-
  vllm serve {model.path}
  --served-model-name {model.served_name}
  --host {host} --port {port}
  --max-num-seqs {nseq} --max-model-len {ctx}
```

Dotted spec placeholders such as `{model.path}` are resolved when the matrix is
loaded. Runtime placeholders such as `{port}`, `{nseq}` and `{ctx}` are resolved
later after CLI overrides and benchmark context limits have been applied.
The final rendered command—not only the template—is saved in new result files.

## Client settings and extra container options

Most runtimes (llama.cpp, vLLM) are benchmarked through `POST /v1/completions` with no key. A launch
can change that with `client`, and pass extra `docker run` options with `docker_args`:

```yaml
strata-docker:
  runtime: strata
  client: {api: chat, api_key: radeonrun-local-bench, ready_timeout_s: 7200}
  docker_args: ["--ulimit", "memlock=-1:-1", "--shm-size", "2g"]
```

- `client.api: chat` sends each request to `POST /v1/chat/completions` as one user message (the
  prompt text is the same; the chat template adds a few prompt tokens, and decode tokens include
  reasoning tokens). The result records it in `methodology.api`.
- `client.api_key` is sent as `Authorization: Bearer` on the readiness check and every request.
- `client.ready_timeout_s` raises the default 30-minute wait for `/v1/models` (Strata prepares and
  tunes on its first start).
- Strata ([github.com/Niko1221/Strata](https://github.com/Niko1221/Strata)) runs from its own
  digest-pinned ROCm images (`ghcr.io/niko1221/strata:<version>-rocm-gfx1151|gfx120x|gfx110x`),
  configured by environment variables and started with `/opt/strata/entrypoint.sh run`; it has no
  `/v1/completions` or `/tokenize`, so prompts are sized by the built-in estimate and prompt tokens
  come from the server's usage report.
- `PARALLEL` is left to Strata (it fits the slots to the card); `MODEL_PATH` comes from the model's
  `strata.path` (a pack file, a GGUF, or a folder of split GGUF shards).

The Strata runs are generated by `scripts/gen-strata-matrices.py`: every model family and pack
Strata ships for AMD GPUs (Qwen3.8-Flash-Next from ISTA-DASLab, Unsloth, Swift 1.5 and Gyro;
Qwen3.6-35B-A3B; Ornith-1.5-35B-A3B; Inkling-2-Mini; Tencent Hy4-Flash) on Strix Halo, one
R9700 and one W7900 where the pack fits, plus llama.cpp on the same GGUF file where mainline llama.cpp loads it (not the GSQ-RCO files, whose tensor type 42 it rejects)
(`*-llamacpp-vs-strata`; models larger than the card keep the experts in system RAM with
`r9700-llamacpp-hip-cpumoe` (over 32 GB) or `w7900-llamacpp-hip-cpumoe` (Qwen3.8-Flash-Next on
48 GB)). Matrix names end in `-r9700` or `-w7900` for the dGPUs. Model specs
for these can list several repo `files` for one model directory (a Hy4 pack plus its Engram
shard), may be `.strata` files, and set `cleanup: true` so the runner deletes them after the run.

On Strix Halo the larger Qwen3.8-Flash-Next sets start at 16k context with Strata's standard
settings (`strata-docker-longload`: `TUNE=skip` and a 30-minute start wait). The ones that had not
run yet use `strata-docker-longload-uma`, which also passes `STRATA_UMA_RESERVE_GIB=24` and a 2 GiB conversation cache (`conversation-cache-mib=2048`, setup's default is 31 GiB): the GPU's
expert cache and the experts in RAM share the 128 GB, and `--expert-cache auto` left too little for
the buffers allocated after it (UD-Q3_K_XL, 12-04).

## Other GPU users during a run

`.github/workflows/reproduce.yml` makes sure a result is measured on a card nobody else is using:

- before the run, on the shared dGPU hosts (R9700, W7900) `scripts/check_gpu_idle.py --pick N`
  chooses as many idle cards as the launch needs (in five readings 2 s apart: `rocm-smi` use at
  most 10%, VRAM allocated at most 5%, and no process holding 256 MiB or more on the card in
  `/sys/class/kfd`; `rocm-smi` numbers the cards by PCI address and HIP / ROCr by KFD node, so
  its readings are matched to the HIP index through the card GUID), taking the highest-numbered cards first and never a card another team reserves (`RADEONRUN_EXCLUDE_GPUS`, or the card `/etc/ci-gpu-guard.conf` protects); while a manual benchmark holds the host (its live PID first in `/tmp/radeonrun-hold`) no card is picked and the job waits, and the run is pinned to them with
  `--visible-devices`, so other users on other cards do not block it. For a launch with `backend: Vulkan` the same HIP
  indices are used, but the pin is applied by passing the container only the `/dev/dri/renderD*` nodes of
  those cards (from `/sys/class/kfd`), because Vulkan numbers the cards by PCI address, not like HIP. With no idle card the job
  checks again every 2 minutes for up to 90 minutes before giving up; on Halo `scripts/gpu_watch.py check` requires that no process holds the GPU;
- on the shared dGPU hosts the job then waits (checking every minute, up to 60 minutes) until the
  1-minute host load is below a quarter of the CPU count, because other jobs on the same host can
  saturate the CPUs for minutes at a time;
- during the run, `scripts/gpu_watch.py run` samples every 15 s which processes hold the GPU
  (`/sys/class/kfd/kfd/proc`), the busy percentage and the 1-minute host load; processes in the
  `radeonrun_<recipe>` container this job created are ours (another user's container started
  during the run is not);
- afterwards `gpu_watch.py report` lists any other process that held 256 MiB or more on a card the run
  used (user, host or container, samples seen, VRAM). If there was one, the result is discarded.
  The result is also discarded when, while our server held the GPU, the 1-minute host load
  exceeded half the CPU count (`--max-load 0.5`): on the eight-card R9700 host such load from
  other jobs halved llama.cpp concurrency results.

A run that finds no idle card, whose card another process used, or that ran under high host load ends as skipped rather than
failed: the job succeeds with a "Not run: …" warning and summary, and nothing is committed. Re-run
it when the card is free. Real failures (download, server start, benchmark) still fail the job.
Runs are named "<recipe> on <runner or device>".

Each job also prints disk usage first and clears the runner user's hf_xet chunk cache. A model download is tried three times: first with `hf download` (xet), then with resumable `curl` from the `resolve/<revision>` URL, because xet can fail a very large file with a 401 on every attempt and hf 2.x will not fetch such a file without xet. Strata runs keep `/data` (its installs and the packs it converts from the GGUF) in a named volume `radeonrun_strata_<recipe>` that is removed only after a successful run: the first start on Strix Halo can outlast Strata's start timeout for the large Qwen3.8 sets, and a re-run then continues from the finished conversion instead of starting over. Containers are always removed with their anonymous volumes (`docker rm -f -v`): the Strata image keeps its installs and converted packs in an anonymous `/data` volume, which otherwise stays behind after every run (12-02: 18 such volumes held about 190 GB on halo3). Docker
images and build cache are shared with other users on these hosts and are not pruned.

## Device and result keys

The CLI device IDs and result directories intentionally differ for Halo:

| Device ID | Result key | Architecture |
|---|---|---|
| `halo` | `strix` | `gfx1151` |
| `w7900` | `w7900` | `gfx1100` |
| `r9700` | `r9700` | `gfx1201` (`gfx1200` retained only as a compatibility alias) |

`device.topology.runner_capacity` describes how many GPUs are allocated to the
runner, not how many a result used. Actual tensor parallelism, visible-device
selection and multi-GPU flags belong to the Launch axis and are captured by the
rendered command/environment.

### R9700 / gfx1201

R9700 runs use dedicated matrices and digest-pinned InferStation runtime images;
do not take a Halo matrix and only override `--device r9700`. Current launch
specs are:

| Launch | GPUs | Runtime |
|---|---:|---|
| `r9700-llamacpp-hip` | 1 | llama.cpp HIP |
| `r9700-vllm-tp1` | 1 | vLLM |
| `r9700-vllm-tp2` | 2 | vLLM TP2 |
| `r9700-vllm-tp4` | 4 | vLLM TP4 |

Every R9700 launch declares `topology.node_count`, `gpu_count` and
`tensor_parallel_size`. TP>1 also requires:

```yaml
env:
  NCCL_PROTO: Simple
  NCCL_P2P_DISABLE: "1"
```

The workflow rejects R9700 jobs whose matrix targets another device, or whose
effective image is not pinned with `@sha256:`. Models are retained under
`$HOME/radeonrun-models-r9700` on the runner so large checkpoints and Triton caches are
not downloaded/compiled again for every run (a runner can move this with
`RADEONRUN_MODELS_DIR` in its `.env`). When that disk has under 160 GB free, the job
first removes the least recently used model folders in this directory, and nothing
else, until 160 GB is free. On every host, `run-recipe.py` first asks `hf download --dry-run` how
much the model download needs; if that plus 20 GB is more than the free space it exits with
code 75 and the job ends as not run, so a shared disk is never filled. The runner user may lack direct
Docker socket access; scripts automatically fall back to `sudo -n docker`, or
accept an explicit `RADEONRUN_DOCKER` command.

## Validation

Run all schema, compatibility, result and bundle checks with:

```bash
python3 scripts/build-results-bundle.py
python3 scripts/validate-configs.py
```

CI additionally runs:

```bash
python3 scripts/build-results-bundle.py --check
```

The check ignores only volatile generator metadata (`generated_at`, `commit`,
`short_commit`) and requires device lists, records, axes and provenance to match.

## Bundle v2

Every browser record in `results/bundle.json` contains:

```text
record
├── device
├── model
├── launch
├── benchmark
├── spec_files
├── data.measurements
├── recipe       # normalized compatibility view
└── data         # native result compatibility view
```

The website consumes these structured axes directly. It no longer needs to
infer a model source, image registry, device architecture or benchmark matrix
from a monolithic recipe string.

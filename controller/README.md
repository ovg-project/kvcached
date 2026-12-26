# kvcached Multi-LLM Controller & Router

This directory contains a complete example of a **multi-LLM serving stack** built on top of kvcached.
It exposes unified **OpenAI-compatible** HTTP endpoints that transparently route requests to one of many backend model servers (SGLang or vLLM).

## Features

* **Declarative YAML configuration** – Define engines, ports, environment overrides, virtual-envs, and router settings in a single place.
* **OpenAI API compatibility** – Supports both `/v1/completions` and `/v1/chat/completions` with streaming and non-streaming responses.
* **Multi-model routing** – Provides a unified IP and port as frontend. All requests can be sent to this unified frontend. The router will route the request to the corresponding backend based on the model named in the request.
* **tmux-based process management** – Every engine instance, the router, and optional benchmark clients run in isolated *tmux* sessions.
* **Traffic monitoring** – Monitors the request status of each model, e.g., request rate, idle time.
* **Sleep and wakeup** – Idle models can be deactivated to release model weights, and waked up upon receiving requests.

---

## Quick Start

### 1. Create/adjust your configuration

Change `example-config.yaml` to match your hardware and model choices.

### 2. Launch everything (engines + frontend with router)

```bash
python launch.py --config example-config.yaml
```

`launch.py` will:
1. Create one *tmux* session per engine (`kvcached-<name>`).
2. Optionally create a `kvcached-frontend` session that runs the router (if `enable_router: true`).

Attach with `tmux attach -t kvcached-<name>` or `tmux ls` to inspect logs.

### 2.1 Stand-alone router (skip `launch.py`)
Already have your engines running?  Spin up only the router:

```bash
python frontend.py --config example-config.yaml --port 8080
```

`frontend.py` will parse the YAML, extract the host/port for each instance, and start routing immediately.

### 2.2 Session Management

For managing tmux sessions created by `launch.py`:

```bash
# List all running kvcached tmux sessions
python launch.py --list-sessions

# Kill all running kvcached tmux sessions (useful for clean restarts)
python launch.py --kill-all
```

### 3. Talk to the router

```bash
curl http://localhost:8080/v1/completions \
     -H "Content-Type: application/json" \
     -d '{"model": "meta-llama/Llama-3.2-1B", "prompt": "Hello"}'
```

### Health & introspection

```bash
# Router health
curl http://localhost:8080/health

# Per-model health (URL-*encode* slashes)
curl "http://localhost:8080/health/meta-llama%2FLlama-3.2-1B"

# Check every configured model
curl http://localhost:8080/health/all

# See which models the router currently knows about
curl http://localhost:8080/models

# Get server information
curl http://localhost:8080/get_server_info
```

### Traffic Monitoring Examples

```bash
# Get traffic statistics for all models
curl http://localhost:8080/traffic/stats

# Get traffic statistics for specific model with 120-second window
curl "http://localhost:8080/traffic/stats/meta-llama%2FLlama-3.2-1B?window=120"

# Get idle models (idle for more than 5 minutes)
curl "http://localhost:8080/models/idle?threshold=300"

# Get active models with 60-second rate calculation window
curl "http://localhost:8080/models/active?threshold=300&window=60"
```

### Sleep Management Examples

```bash
# Get sleep status of all models
curl http://localhost:8080/sleep/status

# Put a model to sleep
curl "http://localhost:8080/action/sleep/meta-llama%2FLlama-3.2-1B" -X POST

# Wake up a sleeping model
curl "http://localhost:8080/action/wakeup/meta-llama%2FLlama-3.2-1B" -X POST

# Get sleep candidates
curl http://localhost:8080/sleep/candidates
```

To let running vLLM requests finish before sleep, configure:

```yaml
sleep_manager:
  vllm_sleep_mode: wait
  vllm_sleep_timeout_seconds: 120
```

These settings apply to all vLLM models in the controller; defaults are `abort` and a 30-second HTTP timeout. `frontend.py --vllm-sleep-mode wait` overrides the YAML mode.

`wait` requires vLLM >= 0.17.0 with V1 multiprocessing and [sleep mode enabled](https://docs.vllm.ai/en/latest/features/sleep_mode/#online-serving). It drains running requests, not queued ones. Allow enough timeout for draining and offload; an HTTP timeout does not cancel remote sleep.

For fast SGLang swapping, launch each model with `--enable-memory-saver` and
`--enable-weights-cpu-backup`. The frontend detects the CPU backup flag in
`engine_args` and skips the disk reload after resume. Models without the flag
still reload weights from disk. CPU backup uses host RAM roughly proportional
to model weights. Keep CUDA IPC weight caching disabled for sleeping models.

With the SGLang integration enabled, the controller records the instance ID
returned by a successful release. A request, explicit wake, or model health
check uses `/model_info` to identify the instance at the same address. Only
a different instance is probed on the configured health path (default
`/health`), which may generate a token. If that check returns HTTP 200 with
the same replacement ID, the controller clears the old sleep without resuming
memory or reloading weights. A failed check or missing ID keeps the sleep
record for a later retry. Engines that omit the ID on release keep the
original wake path.

When using `SleepManager` directly, match the engine's actual configuration:

```python
sleep_manager.add_sglang_model(
    "Qwen/Qwen2.5-0.5B-Instruct", "localhost", "30000",
    weights_cpu_backup=True,
)
```

### Returning idle PyTorch cache

After a load burst, an awake vLLM model can keep many GiB in the PyTorch caching allocator. kvcached does not own this memory, and PyTorch returns it only when one of its own allocations fails, so other models on the GPU get less (#713). To return it once a model has been idle:

```yaml
sleep_manager:
  idle_empty_cache_enabled: true
  idle_empty_cache_seconds: 30
```

The controller then calls `torch.cuda.empty_cache()` on every worker of an awake vLLM model that has had no routed requests for `idle_empty_cache_seconds`, once per idle period. It goes through `/collective_rpc`, so the instance needs `VLLM_SERVER_DEV_MODE=1` and `KVCACHED_AUTOPATCH=1`. Requests sent to the engine directly, not through the router, do not count as activity.

The next burst has to grow the cache again. If another model has taken the memory by then, that burst can fail to allocate, so this is off by default. SGLang has its own option: `--sleep-on-idle` with `SGLANG_EMPTY_CACHE_INTERVAL` set to a number of seconds.

### Note: URL Encoding for Model Names
When using endpoints with model names containing slashes (e.g., `meta-llama/Llama-3.2-1B`), URL encode the slashes:
* Original: `meta-llama/Llama-3.2-1B`
* Encoded: `meta-llama%2FLlama-3.2-1B`

---

## Benchmarking

```bash
python benchmark.py --config example-config.yaml
```

A separate *tmux* session (`benchmark-<name>`) is created for every model so you can watch latency/throughput side by side.

---

## Testing

```bash
cd tests
python test_sleep_manager.py
python test_traffic_monitor.py
```

---

## API Endpoints

### Core OpenAI-Compatible
| Endpoint | Description |
| --- | --- |
| `/v1/completions` | Text completion API |
| `/v1/chat/completions` | Chat completion API |
| `/health` | Router health check |
| `/models` | List all configured models |
| `/health/{model_name}` | Specific model health check (URL encode model names) |
| `/get_server_info` | Server information |

### Traffic Monitoring
| Endpoint | Description |
| --- | --- |
| `/traffic/stats?window=60` | All models' traffic statistics (window: time window in seconds for rate calculation) |
| `/traffic/stats/{model_name}?window=60` | Specific model statistics (URL encode model names, window: time window in seconds) |
| `/models/idle?threshold=300` | Models idle longer than threshold (threshold: idle time threshold in seconds) |
| `/models/active?threshold=300&window=60` | Currently active models (threshold: idle time threshold, window: time window for rate calculation) |

### Sleep Management
| Endpoint | Description |
| --- | --- |
| `/sleep/status` | Current sleep status of all models |
| `/action/sleep/{model_name}` | Manually put a model to sleep |
| `/action/wakeup/{model_name}` | Manually wake up a sleeping model |
| `/sleep/candidates` | Models that are candidates for sleep mode |

### kvcached Ledger Status & Controls
| Endpoint | Description |
| --- | --- |
| `/kv/status` | Read-only kvcached ledger status for all configured instances |
| `/kv/status/{model_name}` | Read-only kvcached ledger status for one model (URL encode model names) |
| `/kv/action/{model_name}` | Update `max`, `min`, `priority`, `headroom`, `allow_running_reclaim`, `prefix_cache_retention`, or `{"policy": "auto"}` (`POST` JSON) |

#### Traffic-Driven Policy (`kvcached_policy`, Opt-In)
When `kvcached_policy.enabled` is `true` in YAML (see `example-config.yaml`), the controller periodically reconciles each instance's `kvcached_control` bounds (`max`, `min`, `priority`, `headroom`, `allow_running_reclaim`) and switches between `prefix_cache_retention` (when active within `request_rate_window_seconds`) and `idle_prefix_cache_retention` (when idle; requires `prefix_cache_retention` to also be set).

If an external writer (such as `kvctl` or a manual `POST /kv/action/{model_name}`) modifies an instance's ledger `revision`, the policy yields ownership of that instance so manual changes are not overwritten. Post `{"policy": "auto"}` to `/kv/action/{model_name}` to hand control back to the policy.

The controller serves management and inference requests on the same port without authentication. Keep the listener on a trusted network and block direct access from inference clients. At the proxy, allow clients to call `POST /v1/completions` and `POST /v1/chat/completions`. Restrict `/kv/*` and `/action/*` to operators.

An instance is managed by these endpoints when it sets `kvcached_control` or an effective `KVCACHED_IPC_NAME` in `engine_env`, `kvcached_env`, global `kvcached`, or the inherited process environment. `kvcached_control.ipc_name` takes precedence over `KVCACHED_IPC_NAME`.

All managed instances must use the same `KVCACHED_PHYSICAL_GROWTH_LOCK_DIR`: YAML or instance overrides win, an absent setting inherits the process environment, and an explicit empty value resets the directory to `/dev/shm`. The frontend applies the same directory.

`max` sets an instance's memory limit and `min` sets its reclaim floor. They are independent controls: `min` may exceed `max`, and the native ledger clamps the effective floor to the limit.

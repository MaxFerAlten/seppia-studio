#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"
MODEL_INCLUDE="*UD-IQ4_XS*"
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/Qwen4-35B-A3B/UD-IQ4_XS}"
DEFAULT_MODEL="$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL="${MODEL:-}"
HOST="${HOST:-}"
PORT="${PORT:-}"
CTX="${CTX:-}"
DRAFTER="${DRAFTER:-}"
KV="${KV:-}"
EXTRA_ARGS="${EXTRA_ARGS:-${SEPPIA_EXTRA_ARGS:-}}"
STATE_FILE="${SEPPIA_STATE_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/seppia/srun.state}"
USE_UI="${SEPPIA_UI:-1}"
ALLOW_UNSUPPORTED="${SEPPIA_ALLOW_UNSUPPORTED:-0}"
# Families with a runtime under src/models/<family>/ (registry probes match by substring).
SUPPORTED_ARCH_RE="qwen4|inkling|^mistral5$"
LOG_DIR="${SEPPIA_LOG_DIR:-$ROOT_DIR/logs}"
LOG_FILE="$LOG_DIR/seppia.log"
PID_FILE="$LOG_DIR/seppia.pid"
START_TIMEOUT="${SEPPIA_START_TIMEOUT:-600}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

usage() {
  cat <<USAGE
Usage: ./srun.sh [command] [options]

Commands:
  build                Configure and build the HIP seppia server, then exit
  start                Build if needed, open the model/options chooser (on a
                       terminal), stop stale seppia processes, and start the
                       server in the background (default)
  config               Open the chooser and save the choices without starting
  cmd                  Print the 'seppia serve' command built from saved state
  stop                 Stop the server and kill all associated seppia processes
  restart              Same as start (stops the old server after the chooser)
  status               Show server PID and health
  logs                 Follow the server log
  download             Download the Qwen4-35B-A3B UD-IQ4_XS GGUF into MODEL_DIR
  -h, --help           Show this help

Chooser:
  On an interactive terminal 'start' opens a dialog menu: pick a model
  directory, pick a model found in it (.gguf files, first shard of split
  GGUFs, or Safetensors directories), and set every 'seppia serve' option.
  Empty options are not passed (seppia default). Choices are saved to
  \$SEPPIA_STATE_FILE and preselected on the next start; Enter on
  "Avvia" starts immediately with the remembered setup.

Options (start):
  --no-ui              Skip the chooser and start from the saved state
  --host ADDR          Bind address (saved default: 127.0.0.1)
  --port PORT          Listen port (saved default: 8003)
  --ctx N              Context length (saved default: 131072)
  --model PATH         Model .gguf file or Safetensors directory
  --drafter KIND       Drafter (saved default: mtp)
  --kv FMT             KV cache format (saved default: fp8)
  These override the saved state for this run (and are saved when
  started from the chooser).

Environment:
  SEPPIA_UI            Set to 0 to never open the chooser (default: 1)
  SEPPIA_ALLOW_UNSUPPORTED  Set to 1 to start a model whose architecture has no
                       seppia runtime (default: 0, refused before stopping
                       the running server)
  SEPPIA_STATE_FILE    Saved choices (default:
                       \${XDG_CONFIG_HOME:-~/.config}/seppia/srun.state)
  GPU_ARCH             HIP target architecture (auto-detected via rocminfo,
                       default: gfx1151)
  ROCM_PATH            ROCm install root (default: /opt/rocm)
  SEPPIA_CXX           Host C++ compiler (default: \$ROCM_PATH/lib/llvm/bin/clang++;
                       ROCm 7.2 HIP headers need clang host builtins)
  SEPPIA_BUILD_TESTS   Build tests during './srun.sh build' (default: OFF)
  SEPPIA_LOG_DIR       Log/PID directory (default: <repo>/logs)
  SEPPIA_START_TIMEOUT Seconds to wait for /health (default: 600)
  SEPPIA_AUTO_DOWNLOAD Set to 0 to refuse automatic model download (default: 1)
  EXTRA_ARGS           Extra arguments appended to 'seppia serve'

Default model (31 GB on disk, two shards; pass the first shard to seppia):
  $DEFAULT_MODEL
USAGE
}

die() {
  echo "srun.sh: error: $*" >&2
  exit 1
}

ensure_rocm() {
  [[ -d "$ROCM_PATH" ]] || die "ROCm not found at ROCM_PATH=$ROCM_PATH"
  if [[ -d "$ROCM_PATH/core/bin" ]]; then
    PATH="$ROCM_PATH/core/bin:$PATH"
  elif [[ -d "$ROCM_PATH/bin" ]]; then
    PATH="$ROCM_PATH/bin:$PATH"
  fi
  export PATH
}

detect_gpu_arch() {
  if [[ -n "${GPU_ARCH:-}" ]]; then
    printf '%s\n' "$GPU_ARCH"
    return 0
  fi
  local arch=""
  local rocminfo_bin=""
  if command -v rocminfo >/dev/null 2>&1; then
    rocminfo_bin="$(command -v rocminfo)"
  elif [[ -x "$ROCM_PATH/bin/rocminfo" ]]; then
    rocminfo_bin="$ROCM_PATH/bin/rocminfo"
  fi
  if [[ -n "$rocminfo_bin" ]]; then
    arch="$("$rocminfo_bin" 2>/dev/null | grep -oE 'gfx[0-9]{3,4}' | sort -u | head -n1 || true)"
  fi
  printf '%s\n' "${arch:-gfx1151}"
}

server_bin() {
  printf '%s\n' "$ROOT_DIR/build/$(detect_gpu_arch)/seppia"
}

build_server() {
  ensure_rocm
  local arch
  arch="$(detect_gpu_arch)"
  local build_dir="$ROOT_DIR/build/$arch"
  local tests="${SEPPIA_BUILD_TESTS:-OFF}"
  local cxx="${SEPPIA_CXX:-$ROCM_PATH/lib/llvm/bin/clang++}"
  if [[ ! -x "$cxx" ]]; then
    cxx="$(command -v clang++ || command -v g++ || true)"
  fi
  [[ -n "$cxx" ]] || die "no C++ compiler found (install ROCm clang++ or set SEPPIA_CXX)"

  echo "srun.sh: configuring HIP build (arch=$arch, tests=$tests, cxx=$cxx)"
  cmake -S "$ROOT_DIR" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$cxx" \
    -DSEPPIA_ENABLE_CUDA=OFF \
    -DSEPPIA_ENABLE_HIP=ON \
    -DSEPPIA_BUILD_CLI=ON \
    -DSEPPIA_BUILD_TESTS="$tests" \
    -DCMAKE_HIP_ARCHITECTURES="$arch"

  echo "srun.sh: building seppia (-j $JOBS)"
  cmake --build "$build_dir" --target seppia -j "$JOBS"

  local bin="$build_dir/seppia"
  [[ -x "$bin" ]] || die "build finished but binary is missing: $bin"
  echo "srun.sh: built $bin"
}

flatten_downloaded_model() {
  local nested="$MODEL_DIR/UD-IQ4_XS"
  [[ -d "$nested" ]] || return 0
  shopt -s nullglob
  local files=("$nested"/*.gguf)
  shopt -u nullglob
  local f
  for f in "${files[@]}"; do
    mv -f -- "$f" "$MODEL_DIR/$(basename -- "$f")"
  done
  rmdir -- "$nested" 2>/dev/null || true
}

download_model() {
  if ! command -v hf >/dev/null 2>&1; then
    die "hf CLI not found; install huggingface_hub or download the model manually into $MODEL_DIR"
  fi
  mkdir -p "$MODEL_DIR"
  echo "srun.sh: downloading $MODEL_REPO ($MODEL_INCLUDE) into $MODEL_DIR (~31 GB)"
  hf download "$MODEL_REPO" --include "$MODEL_INCLUDE" --local-dir "$MODEL_DIR"
  flatten_downloaded_model
}

ensure_model() {
  # The HF repo nests the GGUFs under a UD-IQ4_XS/ subfolder, so `hf download
  # --local-dir` lands them one level deep. Flatten first so *every* shard is
  # checked at its final location, not just the first one (a split GGUF whose
  # shards end up in different directories fails to load inside seppia).
  flatten_downloaded_model
  if [[ ! -e "$MODEL" ]]; then
    if [[ "$MODEL" != "$DEFAULT_MODEL" ]]; then
      die "model not found: $MODEL (pick another one with './srun.sh config')"
    fi
    if [[ "${SEPPIA_AUTO_DOWNLOAD:-1}" != "1" ]]; then
      die "model not found: $MODEL (set MODEL=/path/to/model.gguf or run './srun.sh download')"
    fi
    echo "srun.sh: model not found at $MODEL; downloading"
    download_model
    [[ -f "$MODEL" ]] || die "download finished but model is missing: $MODEL"
  fi
  # Verify every shard of a split GGUF sits next to the first one, so a missing
  # or misplaced shard fails here with a clear message instead of a confusing
  # load error inside seppia.
  local model_dir base_name prefix total i shard
  model_dir="$(dirname -- "$MODEL")"
  base_name="$(basename -- "$MODEL")"
  if [[ "$base_name" =~ -[0-9]{5}-of-([0-9]{5})\.gguf$ ]]; then
    total=$((10#${BASH_REMATCH[1]}))
    prefix="$(sed -E 's/-[0-9]{5}-of-[0-9]{5}\.gguf$//' <<< "$base_name")"
    for (( i = 1; i <= total; i++ )); do
      shard="$(printf '%s/%s-%05d-of-%05d.gguf' "$model_dir" "$prefix" "$i" "$total")"
      [[ -f "$shard" ]] || die "split GGUF incomplete: missing shard $shard (re-run './srun.sh download')"
    done
  fi
}

# ------------------------------------------------------------------- stop ---

is_protected_pid() {
  local candidate="$1"
  [[ "$candidate" == "$$" || "$candidate" == "${BASHPID:-}" || "$candidate" == "${PPID:-}" ]] && return 0
  local pid="$$"
  local parent
  while [[ -n "$pid" && "$pid" =~ ^[0-9]+$ && "$pid" != "0" && "$pid" != "1" ]]; do
    [[ "$candidate" == "$pid" ]] && return 0
    parent="$(ps -o ppid= -p "$pid" 2>/dev/null | awk '{print $1}' || true)"
    [[ -z "$parent" || "$parent" == "$pid" ]] && break
    pid="$parent"
  done
  return 1
}

filter_pids() {
  local raw="$1"
  local out=""
  local pid
  for pid in $raw; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    is_protected_pid "$pid" && continue
    out="$out $pid"
  done
  if [[ -n "$out" ]]; then
    printf '%s\n' $out | sort -u
  fi
}

stop_pids() {
  local label="$1"
  local pids
  pids="$(filter_pids "${2:-}")"
  [[ -n "$pids" ]] || return 0
  echo "srun.sh: stopping $label (PIDs: $(echo $pids))"
  kill -TERM $pids 2>/dev/null || true
  local i alive pid
  for i in 1 2 3 4 5 6 7 8 9 10; do
    alive=""
    for pid in $pids; do
      kill -0 "$pid" 2>/dev/null && alive="$alive $pid"
    done
    [[ -z "$alive" ]] && return 0
    sleep 0.5
  done
  alive=""
  for pid in $pids; do
    kill -0 "$pid" 2>/dev/null && alive="$alive $pid"
  done
  if [[ -n "$alive" ]]; then
    echo "srun.sh: force-killing $label (PIDs:$alive)"
    kill -KILL $alive 2>/dev/null || true
  fi
}

port_pids() {
  local port="$1"
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null | sort -u || true
    return 0
  fi
  if command -v fuser >/dev/null 2>&1; then
    fuser -n tcp "$port" 2>/dev/null | tr ' ' '\n' | awk 'NF' | sort -u || true
    return 0
  fi
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp "sport = :$port" 2>/dev/null |
      sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' |
      sort -u || true
  fi
}

stop_pidfile() {
  [[ -f "$PID_FILE" ]] || return 0
  local pid
  pid="$(tr -dc '0-9' < "$PID_FILE" || true)"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PID_FILE"
    return 0
  fi
  local cmdline=""
  if [[ -r "/proc/$pid/cmdline" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  fi
  if [[ "$cmdline" != *seppia* ]]; then
    echo "srun.sh: stale PID file (PID $pid is not seppia); removing $PID_FILE"
    rm -f "$PID_FILE"
    return 0
  fi

  local pgid
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
  echo "srun.sh: stopping seppia (PID $pid${pgid:+, PGID $pgid})"
  if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi

  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.25
  done
  if kill -0 "$pid" 2>/dev/null; then
    if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
      kill -KILL -- "-$pid" 2>/dev/null || true
    else
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE"
}

stop_seppia_patterns() {
  local pattern pids
  for pattern in '(^|/)seppia( |$)'; do
    pids="$(pgrep -f -- "$pattern" 2>/dev/null || true)"
    pids="$(filter_pids "$pids")"
    [[ -n "$pids" ]] && stop_pids "seppia ($pattern)" "$pids"
  done
  return 0
}

stop_port() {
  local proxy_pids pid cmdline associated=""
  proxy_pids="$(port_pids "$PORT" || true)"
  for pid in $proxy_pids; do
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    if [[ "$cmdline" == *seppia* ]]; then
      associated="$associated $pid"
    else
      echo "srun.sh: port $PORT is used by a non-seppia process (PID $pid: ${cmdline:-unknown}); leaving it" >&2
    fi
  done
  if [[ -n "$associated" ]]; then
    stop_pids "seppia listener on port $PORT" "$associated"
  fi
}

stop_all() {
  stop_pidfile
  stop_seppia_patterns
  stop_port
  rm -f "$PID_FILE"
}

# ------------------------------------------------------------------ start ---

check_host() {
  local pid
  for pid in $(port_pids "$PORT" || true); do
    local cmdline
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    if [[ "$cmdline" == *seppia* ]]; then
      die "port $PORT is still occupied by seppia (PID $pid)"
    fi
    die "port $PORT is occupied by another process (PID $pid: ${cmdline:-unknown})"
  done
}

# ----------------------------------------------------------------- state ---

# One entry per 'seppia serve' option: key|flag|kind|choices|group|help.
# kind: quant (one COMP of --quant COMP=FMT), enum (fixed choices), combo
# (choices or a typed value), value (typed), flag (bare switch, on/off).
# An empty saved value means "not passed": seppia applies its own default.
SERVE_OPTS=(
  "quant.dense|dense|quant|bf16 fp8 int8 int4|engine|Dense weight format"
  "quant.exl3_dense|exl3_dense|quant|native q8_0|engine|EXL3 dense weight format"
  "quant.draft|draft|quant|int4 int8 bf16|engine|Drafter weight format"
  "quant.kv|kv|quant|bf16 fp8 int8 k8v4 int4 fp4 tq4 tq3 seal4 seal42 seal3 seal2|engine|KV cache format"
  "quant.vision|vision|quant|auto bf16 fp8 int8 int4 w4a8|engine|Vision tower weight format"
  "ctx|--ctx|combo|auto 8192 16384 32768 65536 131072 262144|engine|Maximum context tokens (N or auto)"
  "drafter|--drafter|enum|auto none dspark dflash2 mtp suffix hybrid|engine|Speculative drafter"
  "drafter-path|--drafter-path|value||engine|Drafter weights path (default: <MODEL>/dflash2 or <MODEL>-DFlash2)"
  "suffix-corpus|--suffix-corpus|value||engine|Tier-2 suffix corpus .bin from 'seppia suffix-build'"
  "vision|--vision|combo|auto on off|engine|Vision tower: auto, on, off or a mmproj-*.gguf / Safetensors path"
  "embed-host|--embed-host|enum|auto on off|engine|BF16 embedding table in pinned host RAM"
  "kv-grow|--kv-grow|enum|on off|engine|Grow the KV cache on demand via VMM"
  "kv-host-budget|--kv-host-budget|combo|auto off|engine|Pinned host-RAM KV parking budget (SIZE, auto, off)"
  "vram-budget|--vram-budget|combo|auto 8gb 16gb 32gb 64gb 96gb|engine|VRAM cap; MoE experts spill to pinned host RAM"
  "kv-disk|--kv-disk|combo|off auto|engine|NVMe KV parking (off, auto or a directory)"
  "kv-disk-budget|--kv-disk-budget|value||engine|NVMe KV parking budget (default 16gb with --kv-disk)"
  "device|--device|value||engine|GPU device index (default 0)"
  "loop-adapter|--loop-adapter|value||engine|Looped adapter .safetensors (required when --loop-passes > 1)"
  "loop-passes|--loop-passes|value||engine|Loop passes T (1 = stock single pass)"
  "loop-coda|--loop-coda|enum|universal compact|engine|Coda LoRA profile"
  "profile|--profile|enum|auto 3090 4090 5090 none|advanced|GPU serving profile"
  "prefill-chunk|--prefill-chunk|value||advanced|Prompt tokens per prefill chunk"
  "moe-host-mb|--moe-host-mb|combo|auto off|advanced|MoE expert bytes kept in pinned host RAM (MiB, SIZE, auto, off)"
  "min-confidence|--min-confidence|value||advanced|Minimum draft token probability [0, 1] (0 = no adaptive cutoff)"
  "draft-tokens|--draft-tokens|value||advanced|Max speculative draft tokens per round [1, 16]"
  "draft-shortlist|--draft-shortlist|value||advanced|Custom uint32 draft shortlist binary for DSpark"
  "ple-path|--ple-path|value||advanced|External PLE n-gram table checkpoint"
  "layer-policy|--layer-policy|value||advanced|Per-layer dense weight policy override"
  "quant-override-dir|--quant-override-dir|value||advanced|Directory with GPTQ INT4 safetensors overrides"
  "ablate|--ablate|value||advanced|Ablation safetensors path"
  "steer|--steer|value||advanced|Steering vector safetensors path"
  "steer-scale|--steer-scale|value||advanced|Multiplier for steering alphas (default 1.0)"
  "min-park-tokens|--min-park-tokens|value||advanced|Minimum prompt length for KV parking (default 256)"
  "qcache-dir|--qcache-dir|value||advanced|On-disk quantized dense weight cache directory"
  "no-qcache|--no-qcache|flag||advanced|Disable the on-disk quantized dense weight cache"
  "no-cuda-graphs|--no-cuda-graphs|flag||advanced|Disable GPU graph capture and replay"
  "host|--host|value||serve|Address to bind"
  "port|--port|value||serve|Port to listen on"
  "api-key-file|--api-key-file|value||serve|File holding the API key required on /v1/* (keeps it out of ps)"
  "max-queue|--max-queue|value||serve|Waiting requests allowed behind the active job (default 4)"
  "max-model-len|--max-model-len|value||serve|Override the API context limit"
  "model-id|--model-id|value||serve|Model name reported by the API"
  "log-level|--log-level|enum|TRACE DEBUG INFO WARN ERROR OFF|serve|Log level"
  "no-banner|--no-banner|flag||serve|Suppress the startup banner"
  "hud|--hud|flag||serve|Live console panel instead of per-request log lines"
  "cors-origin|--cors-origin|value||serve|CORS Access-Control-Allow-Origin (default *, 'off' disables)"
  "temperature|--temperature|value||serve|Default sampling temperature [0, 2]"
  "top-p|--top-p|value||serve|Default nucleus top_p (0, 1]"
  "top-k|--top-k|value||serve|Default top_k (0 = off)"
  "min-p|--min-p|value||serve|Default min_p [0, 1] (0 = off)"
  "presence-penalty|--presence-penalty|value||serve|Default presence_penalty [-2, 2]"
  "frequency-penalty|--frequency-penalty|value||serve|Default frequency_penalty [-2, 2]"
  "repeat-penalty|--repeat-penalty|value||serve|Default repeat_penalty (> 0, 1 = off)"
  "repeat-last-n|--repeat-last-n|value||serve|Default repeat_last_n (-1 = prompt+gen, 0 = all gen, >0 = window)"
  "structured-outputs|--structured-outputs|enum|on off|serve|Enforce response_format JSON schemas via XGrammar"
  "image-max-tokens|--image-max-tokens|value||serve|Max tokens per single image (default 4096)"
  "max-images|--max-images|value||serve|Max images per request (default 16)"
  "max-image-tokens|--max-image-tokens|value||serve|Max total image tokens per request (default 32768)"
)

declare -A ST=()
MODELS=()
SERVE_ARGS=()

state_defaults() {
  ST=(
    [model_dir]="$(dirname -- "$MODEL_DIR")"
    [model]="$DEFAULT_MODEL"
    [opt.host]="127.0.0.1"
    [opt.port]="8003"
    [opt.ctx]="131072"
    [opt.drafter]="mtp"
    [opt.quant.kv]="fp8"
    [opt.vision]="off"
  )
}

load_state() {
  state_defaults
  [[ -f "$STATE_FILE" ]] || return 0
  # A saved state is complete: options cleared in the chooser stay cleared.
  ST=()
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" == \#* || "$line" != *=* ]] && continue
    ST["${line%%=*}"]="${line#*=}"
  done < "$STATE_FILE"
}

save_state() {
  mkdir -p -- "$(dirname -- "$STATE_FILE")"
  local tmp="$STATE_FILE.tmp.$$" key
  {
    echo "# srun.sh saved choices; edit with './srun.sh config'"
    for key in $(printf '%s\n' "${!ST[@]}" | sort); do
      if [[ -n "${ST[$key]}" ]]; then printf '%s=%s\n' "$key" "${ST[$key]}"; fi
    done
  } > "$tmp"
  mv -f -- "$tmp" "$STATE_FILE"
}

apply_overrides() {
  [[ -n "$MODEL" ]] && ST[model]="$(realpath -m -- "$MODEL")"
  [[ -n "$HOST" ]] && ST[opt.host]="$HOST"
  [[ -n "$PORT" ]] && ST[opt.port]="$PORT"
  [[ -n "$CTX" ]] && ST[opt.ctx]="$CTX"
  [[ -n "$DRAFTER" ]] && ST[opt.drafter]="$DRAFTER"
  [[ -n "$KV" ]] && ST[opt.quant.kv]="$KV"
  return 0
}

resolve_runtime() {
  MODEL="${ST[model]:-}"
  HOST="${ST[opt.host]:-127.0.0.1}"
  PORT="${ST[opt.port]:-8003}"
}

opt_label() {
  local key flag kind choices group help
  IFS='|' read -r key flag kind choices group help <<< "$1"
  if [[ "$kind" == quant ]]; then
    printf -- '--quant %s=' "$flag"
  else
    printf -- '%s' "$flag"
  fi
}

build_serve_args() {
  SERVE_ARGS=(serve "${ST[model]:-}")
  local spec key flag kind choices group help value
  local quant=()
  for spec in "${SERVE_OPTS[@]}"; do
    IFS='|' read -r key flag kind choices group help <<< "$spec"
    value="${ST[opt.$key]:-}"
    [[ -n "$value" ]] || continue
    case "$kind" in
      quant) quant+=("$flag=$value") ;;
      flag) if [[ "$value" == on ]]; then SERVE_ARGS+=("$flag"); fi ;;
      *) SERVE_ARGS+=("$flag" "$value") ;;
    esac
  done
  if (( ${#quant[@]} > 0 )); then
    SERVE_ARGS+=(--quant "$(IFS=,; printf '%s' "${quant[*]}")")
  fi
  if [[ -n "$EXTRA_ARGS" ]]; then
    local extra
    read -r -a extra <<< "$EXTRA_ARGS"
    SERVE_ARGS+=("${extra[@]}")
  fi
}

serve_cmdline() {
  build_serve_args
  printf '%q ' "$(server_bin)" "${SERVE_ARGS[@]}"
  echo
}

# ---------------------------------------------------------------- models ---

scan_models() {
  local dir="$1" path base
  local found=()
  MODELS=()
  [[ -d "$dir" ]] || return 0
  while IFS= read -r -d '' path; do
    base="${path##*/}"
    case "$base" in
      *.gguf)
        [[ "${base,,}" == mmproj* ]] && continue
        if [[ "$base" =~ -([0-9]{5})-of-[0-9]{5}\.gguf$ && "${BASH_REMATCH[1]}" != 00001 ]]; then
          continue
        fi
        found+=("$path")
        ;;
      config.json)
        if compgen -G "${path%/*}/*.safetensors" >/dev/null; then found+=("${path%/*}"); fi
        ;;
    esac
  done < <(find -L "$dir" -mindepth 1 -maxdepth 6 -name '.*' -prune -o -type f \
             \( -name '*-00001-of-*.gguf' -o -name '*.gguf' -size +64M -o -name config.json \) \
             -print0 2>/dev/null)
  (( ${#found[@]} > 0 )) || return 0
  mapfile -d '' -t MODELS < <(printf '%s\0' "${found[@]}" | sort -z -u)
}

model_bytes() {
  local model="$1"
  if [[ -d "$model" ]]; then
    du -sLb -- "$model" 2>/dev/null | cut -f1
    return 0
  fi
  local base="${model##*/}" shards=("$model")
  if [[ "$base" =~ ^(.*)-[0-9]{5}-of-([0-9]{5})\.gguf$ ]]; then
    shopt -s nullglob
    shards=("${model%/*}/${BASH_REMATCH[1]}"-[0-9][0-9][0-9][0-9][0-9]-of-"${BASH_REMATCH[2]}".gguf)
    shopt -u nullglob
  fi
  stat -Lc %s -- "${shards[@]}" 2>/dev/null | awk '{s += $1} END {print s + 0}'
}

model_arch() {
  local model="$1"
  if [[ -d "$model" ]]; then
    grep -oE '"(model_type|architecture)"[[:space:]]*:[[:space:]]*"[^"]+"' "$model/config.json" 2>/dev/null |
      head -n1 | sed -E 's/.*"([^"]+)"$/\1/' || true
    return 0
  fi
  # GGUF KV: key string, u32 type, u64 length, then the value bytes.
  head -c 65536 -- "$model" 2>/dev/null |
    LC_ALL=C grep -aoP 'general\.architecture[\s\S]{12}\K[A-Za-z0-9_.-]+' | head -n1 || true
}

arch_supported() {
  [[ "${1,,}" =~ $SUPPORTED_ARCH_RE ]]
}

model_label() {
  local model="$1" dir="$2" rel kind size arch
  rel="${model#"$dir"/}"
  [[ "$model" == "$dir" ]] && rel="."
  kind="gguf"
  [[ -d "$model" ]] && kind="safetensors"
  size="$(numfmt --to=iec --suffix=B --format=%.1f "$(model_bytes "$model")" 2>/dev/null || echo "?")"
  arch="$(model_arch "$model")"
  printf '%s  [%s, %s, %s]' "$rel" "$kind" "${arch:-arch ?}" "$size"
  if ! arch_supported "$arch"; then printf '  !! non supportato'; fi
}

check_arch() {
  local arch
  arch="$(model_arch "$MODEL")"
  arch_supported "$arch" && return 0
  [[ "$ALLOW_UNSUPPORTED" == "1" ]] && return 0
  die "architecture '${arch:-unknown}' of $MODEL has no seppia runtime (supported: qwen4, inkling2, mistral5); running server left untouched (SEPPIA_ALLOW_UNSUPPORTED=1 to try anyway)"
}

# ---------------------------------------------------------------- chooser ---

UI_H=24
UI_W=80
UI_LIST=14

ui_available() {
  [[ "$USE_UI" == "1" && -t 0 && -t 1 ]] || return 1
  if ! command -v dialog >/dev/null 2>&1; then
    echo "srun.sh: 'dialog' not installed; starting from saved state (apt install dialog)" >&2
    return 1
  fi
}

ui() {
  dialog --stdout --backtitle "seppia - srun.sh    stato: $STATE_FILE" "$@"
}

ui_dims() {
  local rows cols
  read -r rows cols < <(stty size < /dev/tty 2>/dev/null || echo "24 80")
  UI_H=$(( rows - 4 ))
  UI_W=$(( cols - 6 ))
  (( UI_W > 150 )) && UI_W=150
  UI_LIST=$(( UI_H - 8 ))
  (( UI_LIST < 4 )) && UI_LIST=4
  return 0
}

ui_msg() {
  ui_dims
  ui --title "$1" --msgbox "$2" 12 "$UI_W" || true
}

group_summary() {
  local want="$1" spec key flag kind choices group help value out="" count=0
  for spec in "${SERVE_OPTS[@]}"; do
    IFS='|' read -r key flag kind choices group help <<< "$spec"
    [[ "$group" == "$want" ]] || continue
    value="${ST[opt.$key]:-}"
    [[ -n "$value" ]] || continue
    count=$(( count + 1 ))
    out+=" ${key#quant.}=$value"
  done
  (( count == 0 )) && out=" (tutte default seppia)"
  printf '%s' "${out# }"
}

ui_pick_dir() {
  local cur="${ST[model_dir]:-$ROOT_DIR}" choice typed sub
  [[ -d "$cur" ]] || cur="$ROOT_DIR"
  while true; do
    ui_dims
    local subs=() items=(use "[ usa questa directory ]" up "[ .. directory superiore ]" type "[ digita un percorso... ]")
    shopt -s nullglob
    for sub in "$cur"/*/; do
      sub="${sub%/}"
      subs+=("${sub##*/}")
    done
    shopt -u nullglob
    local i
    for i in "${!subs[@]}"; do
      items+=("$i" "${subs[$i]}/")
    done
    choice="$(ui --title " Directory modelli " --no-tags --cancel-label "Indietro" \
      --menu "$cur" "$UI_H" "$UI_W" "$UI_LIST" "${items[@]}")" || return 1
    case "$choice" in
      use)
        ST[model_dir]="$cur"
        return 0
        ;;
      up) cur="$(dirname -- "$cur")" ;;
      type)
        typed="$(ui --title " Directory modelli " --inputbox "Percorso della directory:" 8 "$UI_W" "$cur")" || continue
        typed="${typed/#\~/$HOME}"
        if [[ -d "$typed" ]]; then
          cur="$(realpath -- "$typed")"
        else
          ui_msg " Errore " "Directory non trovata:\n$typed"
        fi
        ;;
      *) cur="$(realpath -- "$cur/${subs[$choice]}")" ;;
    esac
  done
}

ui_pick_model() {
  local dir="${ST[model_dir]:-$ROOT_DIR}" choice i current=""
  while true; do
    scan_models "$dir"
    if (( ${#MODELS[@]} == 0 )); then
      ui_msg " Nessun modello " "Nessun .gguf o directory Safetensors trovato in:\n$dir\n\nScegli un'altra directory."
      ui_pick_dir || return 1
      dir="${ST[model_dir]}"
      continue
    fi
    ui_dims
    local items=(chdir "[ cambia directory... ]")
    current="chdir"
    for i in "${!MODELS[@]}"; do
      items+=("$i" "$(model_label "${MODELS[$i]}" "$dir")")
      if [[ "${MODELS[$i]}" == "${ST[model]:-}" ]]; then current="$i"; fi
    done
    choice="$(ui --title " Modello " --no-tags --default-item "$current" --cancel-label "Indietro" \
      --menu "Modelli in $dir" "$UI_H" "$UI_W" "$UI_LIST" "${items[@]}")" || return 1
    if [[ "$choice" == chdir ]]; then
      ui_pick_dir || continue
      dir="${ST[model_dir]}"
      continue
    fi
    ST[model]="${MODELS[$choice]}"
    return 0
  done
}

ui_edit_option() {
  local key flag kind choices group help label cur choice c
  IFS='|' read -r key flag kind choices group help <<< "${SERVE_OPTS[$1]}"
  label="$(opt_label "${SERVE_OPTS[$1]}")"
  cur="${ST[opt.$key]:-}"
  ui_dims
  case "$kind" in
    flag)
      if [[ "$cur" == on ]]; then ST[opt.$key]=""; else ST[opt.$key]="on"; fi
      ;;
    value)
      choice="$(ui --title " $label " --inputbox "$help\n\nVuoto = default seppia (opzione non passata)." \
        11 "$UI_W" "$cur")" || return 0
      ST[opt.$key]="$(printf '%s' "$choice" | sed -E 's/^[[:space:]]+|[[:space:]]+$//g')"
      ;;
    *)
      local items=(__default "(default seppia: non passare)") selected="__default"
      for c in $choices; do
        items+=("$c" "$c")
        if [[ "$c" == "$cur" ]]; then selected="$c"; fi
      done
      if [[ "$kind" == combo ]]; then
        items+=(__custom "altro valore...")
        [[ -n "$cur" && "$selected" == __default ]] && selected="__custom"
      fi
      choice="$(ui --title " $label " --no-tags --default-item "$selected" --cancel-label "Indietro" \
        --menu "$help\nAttuale: ${cur:-(default seppia)}" "$UI_H" "$UI_W" "$UI_LIST" "${items[@]}")" || return 0
      case "$choice" in
        __default) ST[opt.$key]="" ;;
        __custom)
          choice="$(ui --title " $label " --inputbox "$help" 9 "$UI_W" "$cur")" || return 0
          ST[opt.$key]="$(printf '%s' "$choice" | sed -E 's/^[[:space:]]+|[[:space:]]+$//g')"
          ;;
        *) ST[opt.$key]="$choice" ;;
      esac
      ;;
  esac
  save_state
}

ui_edit_group() {
  local want="$1" title="$2" last="" choice i spec key flag kind choices group help value
  while true; do
    ui_dims
    local items=()
    for i in "${!SERVE_OPTS[@]}"; do
      spec="${SERVE_OPTS[$i]}"
      IFS='|' read -r key flag kind choices group help <<< "$spec"
      [[ "$group" == "$want" ]] || continue
      value="${ST[opt.$key]:-}"
      [[ -n "$value" ]] || value="."
      [[ "$kind" == flag && "$value" == on ]] && value="[x]"
      [[ "$kind" == flag && "$value" == . ]] && value="[ ]"
      items+=("$i" "$(printf '%-24s %s' "$(opt_label "$spec")" "$value")" "$help")
    done
    items+=(clear "[ tutte a default seppia ]" "Rimuove ogni opzione di questo gruppo dal comando")
    choice="$(ui --title " $title " --no-tags --item-help --default-item "$last" --cancel-label "Indietro" \
      --menu "Invio modifica. '.' = default seppia (non passata)." "$UI_H" "$UI_W" "$UI_LIST" \
      "${items[@]}")" || return 0
    last="$choice"
    if [[ "$choice" == clear ]]; then
      for spec in "${SERVE_OPTS[@]}"; do
        IFS='|' read -r key flag kind choices group help <<< "$spec"
        if [[ "$group" == "$want" ]]; then ST[opt.$key]=""; fi
      done
      save_state
      continue
    fi
    ui_edit_option "$choice"
  done
}

ui_main() {
  local mode="$1" choice="start" model dir mlabel go_label
  go_label=">> Avvia seppia"
  [[ "$mode" == config ]] && go_label=">> Salva ed esci"
  while true; do
    ui_dims
    dir="${ST[model_dir]:-$ROOT_DIR}"
    model="${ST[model]:-}"
    mlabel="(nessuno)"
    [[ -n "$model" ]] && mlabel="$(model_label "$model" "$dir")"
    [[ -n "$model" && ! -e "$model" ]] && mlabel="$mlabel  !! non trovato"
    choice="$(ui --title " seppia " --no-tags --default-item "$choice" --cancel-label "Esci" \
      --menu "Invio su \"${go_label#>> }\" usa le scelte memorizzate." "$UI_H" "$UI_W" "$UI_LIST" \
      start "$go_label" \
      dir "Directory modelli   $dir" \
      model "Modello             $mlabel" \
      engine "Opzioni motore      $(group_summary engine)" \
      advanced "Opzioni avanzate    $(group_summary advanced)" \
      serve "Opzioni server      $(group_summary serve)" \
      preview "Anteprima comando" \
      reset "Ripristina impostazioni iniziali")" || { clear; return 1; }
    case "$choice" in
      start)
        if [[ -n "$model" && -e "$model" ]]; then
          if ! arch_supported "$(model_arch "$model")"; then
            ui --title " Architettura non supportata " --defaultno --yesno \
              "Architettura '$(model_arch "$model")' senza runtime seppia (supportate: qwen4, inkling2).\nIl caricamento quasi certamente fallira'.\n\nAvviare comunque?" \
              10 "$UI_W" || continue
            ALLOW_UNSUPPORTED=1
          fi
          save_state
          clear
          return 0
        fi
        ui_msg " Modello " "Nessun modello valido selezionato."
        ui_pick_model && save_state
        ;;
      dir)
        if ui_pick_dir; then
          save_state
          [[ "${ST[model]:-}" == "${ST[model_dir]}"/* || "${ST[model]:-}" == "${ST[model_dir]}" ]] ||
            { ui_pick_model && save_state; }
        fi
        ;;
      model) ui_pick_model && save_state ;;
      engine) ui_edit_group engine "Opzioni motore" ;;
      advanced) ui_edit_group advanced "Opzioni avanzate" ;;
      serve) ui_edit_group serve "Opzioni server" ;;
      preview) ui_msg " Comando " "$(serve_cmdline)" ;;
      reset)
        if ui --title " Ripristina " --yesno "Tornare a modello e opzioni iniziali di srun.sh?" 7 "$UI_W"; then
          state_defaults
          save_state
        fi
        ;;
    esac
  done
}

configure() {
  load_state
  apply_overrides
  ui_available || die "'config' needs an interactive terminal with 'dialog' installed"
  if ui_main config; then
    echo "srun.sh: choices saved to $STATE_FILE"
  else
    echo "srun.sh: chooser closed; saved choices kept in $STATE_FILE"
  fi
}

health_url() {
  local check_host="$HOST"
  if [[ "$check_host" == "0.0.0.0" || "$check_host" == "::" || -z "$check_host" ]]; then
    check_host="127.0.0.1"
  fi
  if [[ "$check_host" == *:* && "$check_host" != \[*\] ]]; then
    check_host="[$check_host]"
  fi
  printf 'http://%s:%s/health\n' "$check_host" "$PORT"
}

start_server() {
  local bin
  bin="$(server_bin)"
  if [[ ! -x "$bin" ]]; then
    echo "srun.sh: binary not found at $bin; building first"
    build_server
    bin="$(server_bin)"
  fi

  load_state
  apply_overrides
  if ui_available; then
    if ! ui_main start; then
      echo "srun.sh: chooser closed; nothing started"
      return 0
    fi
  fi
  resolve_runtime
  ensure_model
  check_arch

  stop_all
  check_host
  mkdir -p "$LOG_DIR"

  build_serve_args
  local args=("${SERVE_ARGS[@]}")

  : > "$LOG_FILE"
  echo "srun.sh: starting seppia on http://$HOST:$PORT"
  echo "srun.sh: model  $MODEL"
  echo "srun.sh: args   ${args[*]:2}"
  echo "srun.sh: state  $STATE_FILE"
  echo "srun.sh: log    $LOG_FILE"

  if command -v setsid >/dev/null 2>&1; then
    setsid "$bin" "${args[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &
  else
    nohup "$bin" "${args[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &
  fi
  local pid=$!
  echo "$pid" > "$PID_FILE"

  if [[ "${SEPPIA_WAIT:-1}" == "0" ]]; then
    echo "srun.sh: seppia started (PID $pid); not waiting for health"
    return 0
  fi

  local url
  url="$(health_url)"
  echo "srun.sh: waiting for $url (timeout ${START_TIMEOUT}s)"
  local deadline=$((SECONDS + START_TIMEOUT))
  while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "srun.sh: seppia exited during startup; last log lines:" >&2
      tail -n 80 "$LOG_FILE" 2>/dev/null || true
      rm -f "$PID_FILE"
      exit 1
    fi
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      echo "srun.sh: seppia is healthy (PID $pid)"
      echo "srun.sh: chat UI  http://$HOST:$PORT"
      echo "srun.sh: OpenAI   http://$HOST:$PORT/v1"
      echo "srun.sh: logs     $LOG_FILE"
      return 0
    fi
    sleep 1
  done

  echo "srun.sh: seppia did not become healthy within ${START_TIMEOUT}s; last log lines:" >&2
  tail -n 80 "$LOG_FILE" 2>/dev/null || true
  echo "srun.sh: process still running (PID $pid); use './srun.sh stop' to stop it" >&2
  exit 1
}

status_server() {
  local pid=""
  if [[ -f "$PID_FILE" ]]; then
    pid="$(tr -dc '0-9' < "$PID_FILE" || true)"
  fi
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "seppia: RUNNING (PID $pid)"
    if curl -fsS --max-time 2 "$(health_url)" 2>/dev/null; then
      echo
    else
      echo "health: not ready at $(health_url)"
    fi
  else
    echo "seppia: NOT RUNNING"
    local pids
    pids="$(pgrep -f -- '(^|/)seppia( |$)' 2>/dev/null || true)"
    pids="$(filter_pids "$pids")"
    [[ -n "$pids" ]] && echo "related seppia processes: $(echo $pids)"
    return 1
  fi
}

# ---------------------------------------------------------------- dispatch ---

if [[ $# -eq 0 ]]; then
  set -- start
elif [[ "$1" == -* && "$1" != "-h" && "$1" != "--help" ]]; then
  set -- start "$@"
fi

case "$1" in
  build)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for build: $*"
    build_server
    ;;
  download)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for download: $*"
    download_model
    ;;
  stop)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for stop: $*"
    stop_all
    echo "srun.sh: seppia stopped"
    ;;
  config)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for config: $*"
    configure
    ;;
  cmd)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for cmd: $*"
    load_state
    apply_overrides
    serve_cmdline
    ;;
  status)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for status: $*"
    load_state
    apply_overrides
    resolve_runtime
    status_server
    ;;
  logs)
    shift
    [[ $# -eq 0 ]] || die "unexpected arguments for logs: $*"
    [[ -f "$LOG_FILE" ]] || die "log file not found: $LOG_FILE"
    tail -n 100 -f "$LOG_FILE"
    ;;
  start|serve|restart)
    shift
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host) HOST="${2:?missing --host value}"; shift 2 ;;
        --port) PORT="${2:?missing --port value}"; shift 2 ;;
        --ctx) CTX="${2:?missing --ctx value}"; shift 2 ;;
        --model) MODEL="${2:?missing --model value}"; shift 2 ;;
        --drafter) DRAFTER="${2:?missing --drafter value}"; shift 2 ;;
        --kv) KV="${2:?missing --kv value}"; shift 2 ;;
        --no-ui) USE_UI=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option for start: $1" ;;
      esac
    done
    start_server
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    die "unknown command: $1"
    ;;
esac

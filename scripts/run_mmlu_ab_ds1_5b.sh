#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/minsoo3.kim/dev/CROPI"
cd "${REPO_ROOT}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

export GROUP_VOLUME="${GROUP_VOLUME:-/data1}"
export RL_PROJECT_NAME="cropi_rl_mmlu_ds1_5b"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-/rdata/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export TRAIN_DATA_NAMES="${TRAIN_DATA_NAMES:-mmlu}"
export VALID_DATA_NAMES="${VALID_DATA_NAMES:-mmlu}"
export RL_VAL_DATA_NAMES="${RL_VAL_DATA_NAMES:-mmlu}"
export PROMPT_TYPE="${PROMPT_TYPE:-qwen25-math-cot}"
export SEED="${SEED:-0}"
export TEMPERATURE="${TEMPERATURE:-0.5}"
export N_SAMPLES="${N_SAMPLES:-4}"
export N_SAMPLES_VAL="${N_SAMPLES_VAL:-4}"
export RL_MAX_RESPONSE_LENGTH="${RL_MAX_RESPONSE_LENGTH:-1024}"
export RL_MAX_PROMPT_LENGTH="${RL_MAX_PROMPT_LENGTH:-1024}"
export RL_TP_SIZE="${RL_TP_SIZE:-2}"
export RL_NUM_GPUS="${RL_NUM_GPUS:-2}"
export RL_GPU_MEMORY_UTILIZATION="${RL_GPU_MEMORY_UTILIZATION:-0.5}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
export RL_PARAM_OFFLOAD="True"
export RL_OPTIMIZER_OFFLOAD="True"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1="0"
export NUM_PARALLEL="${NUM_PARALLEL:-2}"
export SELECT_RATIO="${SELECT_RATIO:-0.1}"
export RL_TRAIN_BATCH_SIZE="${RL_TRAIN_BATCH_SIZE:-32}"
export RL_PPO_MINI_BATCH_SIZE="${RL_PPO_MINI_BATCH_SIZE:-32}"
export RL_PPO_MICRO_BATCH_SIZE_PER_GPU="${RL_PPO_MICRO_BATCH_SIZE_PER_GPU:-2}"
export RL_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${RL_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-2}"
export RL_TOTAL_TRAINING_STEPS="${RL_TOTAL_TRAINING_STEPS:-150}"
export RL_SAVE_FREQ="${RL_SAVE_FREQ:-150}"
export RL_TEST_FREQ="${RL_TEST_FREQ:-50}"
export NUM_RL_ROUNDS="${NUM_RL_ROUNDS:-1}"
export CUSTOM_REWARD_PATH="${CUSTOM_REWARD_PATH:-${REPO_ROOT}/cropi/rewards/choice.py}"
export CUSTOM_REWARD_NAME="${CUSTOM_REWARD_NAME:-compute_score}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CROPI_RUN="${CROPI_RUN:-}"
export PATH="/data1/minsoo3.kim/cropi/venvs/cropi/bin:${PATH}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/setup_env.sh" >/dev/null 2>&1

export IT_DATASETS="${IT_DATASETS:-${CROPI_WORK}/raw_datasets}"
RAW_MMLU="${RAW_MMLU:-${IT_DATASETS}/mmlu}"
MODEL_NAME="${MODEL_NAME:-DeepSeek_1_5B_mmlu_curriculum}"
INFER_NOTE="${PROMPT_TYPE}_-1_seed${SEED}_t${TEMPERATURE}_n${N_SAMPLES}_s0_e-1"
VALID_INFER_NOTE="${PROMPT_TYPE}_-1_seed${SEED}_t${TEMPERATURE}_n${N_SAMPLES_VAL}_s0_e-1"
PROJ_NOTE="${PROJ_NOTE:-trak_norm_seed${SEED}_mid0_projdim32768_sparse15000000}"
SCORE_METHOD="${SCORE_METHOD:-inf_valid_uniform}"
MODEL_SIZE_SUFFIX="${MODEL_SIZE_SUFFIX:-model}"

RESULTS_DIR="${RESULTS_DIR:-${CROPI_WORK}/results}"
LOG_ROOT="${LOG_ROOT:-${CROPI_WORK}/logs/mmlu_ab_${RUN_ID}}"
REPORT_HTML="${REPORT_HTML:-${RESULTS_DIR}/mmlu_ab_report_${RUN_ID}.html}"
TIMINGS_TSV="${LOG_ROOT}/timings.tsv"
mkdir -p "${RESULTS_DIR}" "${LOG_ROOT}" "${DATA_ROOT}/mmlu/${MODEL_NAME}" "${RAW_MMLU}"

A_EXP_NAME="${A_EXP_NAME:-mmlu_full_ds1_5b}"
A_CKPT_ROOT="${A_CKPT_ROOT:-${CKPT_ROOT}/${RL_PROJECT_NAME}/${A_EXP_NAME}}"
A_CKPT="${A_CKPT:-${A_CKPT_ROOT}/global_step_${RL_TOTAL_TRAINING_STEPS}/actor/huggingface}"
B_CKPT_ROOT="${B_CKPT_ROOT:-${CKPT_ROOT}/${RL_PROJECT_NAME}/iter0}"
B_CKPT="${B_CKPT:-${B_CKPT_ROOT}/global_step_${RL_TOTAL_TRAINING_STEPS}/actor/huggingface}"
EVAL_PARQUET="${EVAL_PARQUET:-${DATA_ROOT}/mmlu/test_qwen.parquet}"
A_RESULT="${A_RESULT:-${RESULTS_DIR}/mmlu_armA_full_ds1_5b_step${RL_TOTAL_TRAINING_STEPS}.json}"
B_RESULT="${B_RESULT:-${RESULTS_DIR}/mmlu_armB_cropi10_ds1_5b_step${RL_TOTAL_TRAINING_STEPS}.json}"

TRAIN_JSONL="${DATA_ROOT}/mmlu/${MODEL_NAME}/train_${INFER_NOTE}.jsonl"
VALID_JSONL="${DATA_ROOT}/mmlu/${MODEL_NAME}/valid_${VALID_INFER_NOTE}.jsonl"
POOL="${POOL:-2000}"
VPOOL="${VPOOL:-256}"
MMLU_N_TRAIN="${MMLU_N_TRAIN:-8000}"
MMLU_N_VALID="${MMLU_N_VALID:-500}"
MMLU_N_TEST="${MMLU_N_TEST:-2000}"

SCORE_NOTE="max_valid_inf_${PROJ_NOTE}_train_${TRAIN_DATA_NAMES}_valid_${VALID_DATA_NAMES}"
SELECT_NOTE="${SCORE_NOTE}_valid_uniform_ratio${SELECT_RATIO}_${MODEL_SIZE_SUFFIX}"
SCORE_PATH="${DATA_ROOT}/${MODEL_NAME}/train_valid_score_${SCORE_NOTE}.json"
SELECTED_STABLE="${DATA_ROOT}/mmlu/${MODEL_NAME}/train_qwen_selected_${SELECT_NOTE}.parquet"
SELECTED_ITER="${DATA_ROOT}/mmlu/${MODEL_NAME}/train_qwen_selected_${SELECT_NOTE}_iter0.parquet"
SELECTED_STABLE_STAT="${SELECTED_STABLE%.parquet}_stat.json"
SELECTED_ITER_STAT="${SELECTED_ITER%.parquet}_stat.json"

echo -e "phase\tstatus\tstart_iso\tend_iso\tseconds\tlog" > "${TIMINGS_TSV}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

have_hf_model() {
  local dir="$1"
  [[ -f "${dir}/config.json" && ( -f "${dir}/model.safetensors" || -f "${dir}/model.safetensors.index.json" ) ]]
}
old_have_hf_model() {
  local dir="$1"
  [[ -f "${dir}/config.json" && -f "${dir}/model.safetensors.index.json" ]]
}

have_mmlu_raw() {
  [[ -f "${RAW_MMLU}/dataset_dict.json" ]] && return 0
  [[ -f "${RAW_MMLU}/all/auxiliary_train-00000-of-00001.parquet" ]] || return 1
  [[ -f "${RAW_MMLU}/all/validation-00000-of-00001.parquet" ]] || return 1
  [[ -f "${RAW_MMLU}/all/test-00000-of-00001.parquet" ]] || return 1
  return 0
}

run_phase() {
  local phase="$1"
  shift
  local log_file="${LOG_ROOT}/${phase}.log"
  local start_iso end_iso start_s end_s rc
  start_iso="$(date --iso-8601=seconds)"
  start_s="$(date +%s)"
  log "START ${phase}: $*"
  set +e
  "$@" 2>&1 | tee "${log_file}"
  rc="${PIPESTATUS[0]}"
  set -e
  end_s="$(date +%s)"
  end_iso="$(date --iso-8601=seconds)"
  if [[ "${rc}" -eq 0 ]]; then
    echo -e "${phase}\tok\t${start_iso}\t${end_iso}\t$((end_s-start_s))\t${log_file}" >> "${TIMINGS_TSV}"
    log "DONE ${phase} in $((end_s-start_s))s"
  else
    echo -e "${phase}\tfailed:${rc}\t${start_iso}\t${end_iso}\t$((end_s-start_s))\t${log_file}" >> "${TIMINGS_TSV}"
    log "FAILED ${phase} with rc=${rc}; see ${log_file}"
    exit "${rc}"
  fi
}

skip_phase() {
  local phase="$1"
  local reason="$2"
  local now
  now="$(date --iso-8601=seconds)"
  echo -e "${phase}\tskipped:${reason}\t${now}\t${now}\t0\t-" >> "${TIMINGS_TSV}"
  log "SKIP ${phase}: ${reason}"
}

zero_phase() {
  local phase="$1"
  local reason="$2"
  local now
  now="$(date --iso-8601=seconds)"
  echo -e "${phase}\tok\t${now}\t${now}\t0\t${reason}" >> "${TIMINGS_TSV}"
  log "ZERO ${phase}: ${reason}"
}

download_mmlu() {
  mkdir -p "${RAW_MMLU}"
  if command -v hf >/dev/null 2>&1; then
    for f in all/auxiliary_train-00000-of-00001.parquet all/validation-00000-of-00001.parquet all/test-00000-of-00001.parquet; do env HF_HUB_DISABLE_SSL_VERIFICATION=1 hf download cais/mmlu "$f" --repo-type dataset --local-dir "${RAW_MMLU}"; done
  elif command -v huggingface-cli >/dev/null 2>&1; then
    for f in all/auxiliary_train-00000-of-00001.parquet all/validation-00000-of-00001.parquet all/test-00000-of-00001.parquet; do env HF_HUB_DISABLE_SSL_VERIFICATION=1 huggingface-cli download cais/mmlu "$f" --repo-type dataset --local-dir "${RAW_MMLU}"; done
  else
    "${RL_PYTHON}" - "${RAW_MMLU}" <<'PY'
import sys
from datasets import load_dataset

out = sys.argv[1]
ds = load_dataset("cais/mmlu", "all")
ds.save_to_disk(out)
print(out)
PY
  fi
}

prep_mmlu() {
  "${RL_PYTHON}" "${REPO_ROOT}/cropi/data_prep/prep_mmlu.py" \
    --raw_dir "${RAW_MMLU}" \
    --out_dir "${DATA_ROOT}/mmlu" \
    --seed "${SEED}" \
    --n_train "${MMLU_N_TRAIN}" \
    --n_valid "${MMLU_N_VALID}" \
    --n_test "${MMLU_N_TEST}" \
    ${FORCE_PREP:+--overwrite}
}

score_b() {
  bash "${REPO_ROOT}/cropi/scripts/get_popi_score.sh" \
    "${DATA_ROOT}" \
    "${MODEL_NAME}" \
    "${PROJ_NOTE}" \
    "${TRAIN_DATA_NAMES}" \
    "${VALID_DATA_NAMES}" \
    "${PROMPT_TYPE}" \
    "${TEMPERATURE}" \
    "${N_SAMPLES}" \
    "${N_SAMPLES_VAL}" \
    "${SEED}" \
    "${NUM_PARALLEL}"
}

select_b() {
  cropi-select \
    --data_root "${DATA_ROOT}" \
    --score_method "${SCORE_METHOD}" \
    --score_path "${SCORE_PATH}" \
    --select_ratio "${SELECT_RATIO}" \
    --train_data_names "${TRAIN_DATA_NAMES}" \
    --valid_data_names "${VALID_DATA_NAMES}" \
    --model_name "${MODEL_NAME}" \
    --proj_note "${PROJ_NOTE}" \
    --infer_note "${INFER_NOTE}" \
    --num_parallel "${NUM_PARALLEL}" \
    --i_iter 0

  if [[ -f "${SELECTED_STABLE}" && ! -f "${SELECTED_ITER}" ]]; then
    cp "${SELECTED_STABLE}" "${SELECTED_ITER}"
  fi
  if [[ -f "${SELECTED_STABLE_STAT}" && ! -f "${SELECTED_ITER_STAT}" ]]; then
    cp "${SELECTED_STABLE_STAT}" "${SELECTED_ITER_STAT}"
  fi
  [[ -f "${SELECTED_ITER}" ]] || { echo "missing selected parquet: ${SELECTED_ITER}" >&2; return 2; }
}

log "Run ID: ${RUN_ID}"
log "Raw MMLU: ${RAW_MMLU}"
log "A checkpoint: ${A_CKPT}"
log "B checkpoint: ${B_CKPT}"
log "Eval parquet: ${EVAL_PARQUET}"
log "Logs: ${LOG_ROOT}"
log "Report: ${REPORT_HTML}"

[[ -d "${BASE_MODEL_PATH}" ]] || { echo "missing base model: ${BASE_MODEL_PATH}" >&2; exit 2; }

if ! have_mmlu_raw; then
  run_phase download_mmlu download_mmlu
else
  skip_phase download_mmlu exists
fi

if [[ "${FORCE_PREP:-0}" == "1" || ! -f "${DATA_ROOT}/mmlu/train_qwen.parquet" || ! -f "${DATA_ROOT}/mmlu/valid_qwen.parquet" || ! -f "${DATA_ROOT}/mmlu/test_qwen.parquet" ]]; then
  run_phase prep_mmlu prep_mmlu
else
  skip_phase prep_mmlu exists
fi

[[ -f "${DATA_ROOT}/mmlu/train_qwen.parquet" ]] || { echo "missing train parquet" >&2; exit 2; }
[[ -f "${DATA_ROOT}/mmlu/valid_qwen.parquet" ]] || { echo "missing valid parquet" >&2; exit 2; }
[[ -f "${EVAL_PARQUET}" ]] || { echo "missing eval parquet: ${EVAL_PARQUET}" >&2; exit 2; }

zero_phase a_score not_applicable_full_data
zero_phase a_select not_applicable_full_data
if [[ "${FORCE_A:-0}" == "1" ]] || ! have_hf_model "${A_CKPT}"; then
  run_phase a_train env BASELINE_EXP_NAME="${A_EXP_NAME}" bash "${REPO_ROOT}/cropi/scripts/run_cropi.sh" baseline-full "${DATA_ROOT}" "${MODEL_NAME}"
else
  skip_phase a_train a_checkpoint_exists
fi

if [[ "${FORCE_B:-0}" == "1" || ! -s "${TRAIN_JSONL}" ]]; then
  run_phase b_rollout_train "${RL_PYTHON}" "${REPO_ROOT}/cropi/inference/generate_rollouts.py" \
    --parquet "${DATA_ROOT}/mmlu/train_qwen.parquet" \
    --model "${BASE_MODEL_PATH}" \
    --output "${TRAIN_JSONL}" \
    --n "${N_SAMPLES}" \
    --temperature "${TEMPERATURE}" \
    --reward choice \
    --max_tokens "${RL_MAX_RESPONSE_LENGTH}" \
    --max_prompt_tokens "${RL_MAX_PROMPT_LENGTH}" \
    --tp_size "${RL_TP_SIZE}" \
    --seed "${SEED}" \
    --limit "${POOL}"
else
  skip_phase b_rollout_train exists
fi

if [[ "${FORCE_B:-0}" == "1" || ! -s "${VALID_JSONL}" ]]; then
  run_phase b_rollout_valid "${RL_PYTHON}" "${REPO_ROOT}/cropi/inference/generate_rollouts.py" \
    --parquet "${DATA_ROOT}/mmlu/valid_qwen.parquet" \
    --model "${BASE_MODEL_PATH}" \
    --output "${VALID_JSONL}" \
    --n "${N_SAMPLES_VAL}" \
    --temperature "${TEMPERATURE}" \
    --reward choice \
    --max_tokens "${RL_MAX_RESPONSE_LENGTH}" \
    --max_prompt_tokens "${RL_MAX_PROMPT_LENGTH}" \
    --tp_size "${RL_TP_SIZE}" \
    --seed "${SEED}" \
    --limit "${VPOOL}"
else
  skip_phase b_rollout_valid exists
fi

if [[ "${FORCE_B:-0}" == "1" || ! -f "${SCORE_PATH}" ]]; then
  run_phase b_grad bash "${REPO_ROOT}/cropi/scripts/run_cropi.sh" grad-only "${DATA_ROOT}" "${MODEL_NAME}"
  run_phase b_score score_b
else
  skip_phase b_grad score_exists
  skip_phase b_score score_exists
fi

if [[ "${FORCE_B:-0}" == "1" || ! -f "${SELECTED_ITER}" ]]; then
  run_phase b_select select_b
else
  skip_phase b_select selected_exists
fi

if [[ "${FORCE_B:-0}" == "1" ]] || ! have_hf_model "${B_CKPT}"; then
  run_phase b_train bash "${REPO_ROOT}/cropi/scripts/run_cropi.sh" rl-only "${DATA_ROOT}" "${MODEL_NAME}"
else
  skip_phase b_train b_checkpoint_exists
fi

if ! have_hf_model "${A_CKPT}"; then
  echo "A HF checkpoint is missing or incomplete: ${A_CKPT}" >&2
  exit 3
fi
if ! have_hf_model "${B_CKPT}"; then
  echo "B HF checkpoint is missing or incomplete: ${B_CKPT}" >&2
  exit 3
fi

run_phase eval_a "${RL_PYTHON}" "${REPO_ROOT}/cropi/eval/eval_math.py" \
  --parquet "${EVAL_PARQUET}" \
  --reward choice \
  --model "${A_CKPT}" \
  --tag "mmlu_armA_full_ds1_5b_step${RL_TOTAL_TRAINING_STEPS}" \
  --out "${A_RESULT}" \
  --max_tokens "${RL_MAX_RESPONSE_LENGTH}" \
  --max_prompt_tokens "${RL_MAX_PROMPT_LENGTH}" \
  --tp_size "${RL_TP_SIZE}" \
  --gpu_mem "${EVAL_GPU_MEM:-0.85}" \
  --overwrite

run_phase eval_b "${RL_PYTHON}" "${REPO_ROOT}/cropi/eval/eval_math.py" \
  --parquet "${EVAL_PARQUET}" \
  --reward choice \
  --model "${B_CKPT}" \
  --tag "mmlu_armB_cropi10_ds1_5b_step${RL_TOTAL_TRAINING_STEPS}" \
  --out "${B_RESULT}" \
  --max_tokens "${RL_MAX_RESPONSE_LENGTH}" \
  --max_prompt_tokens "${RL_MAX_PROMPT_LENGTH}" \
  --tp_size "${RL_TP_SIZE}" \
  --gpu_mem "${EVAL_GPU_MEM:-0.85}" \
  --overwrite

run_phase make_report python3 "${REPO_ROOT}/scripts/make_ab_report.py" \
  --dataset mmlu \
  --results-dir "${RESULTS_DIR}" \
  --timings "${TIMINGS_TSV}" \
  --out "${REPORT_HTML}" \
  --a-result "${A_RESULT}" \
  --b-result "${B_RESULT}" \
  --a-ckpt-root "${A_CKPT_ROOT}" \
  --b-ckpt-root "${B_CKPT_ROOT}" \
  --b-data-dir "${DATA_ROOT}/mmlu/${MODEL_NAME}" \
  --eval-parquet "${EVAL_PARQUET}" \
  --run-id "${RUN_ID}" \
  --repo "${REPO_ROOT}" \
  --model-label "DeepSeek-R1-1.5B" \
  --a-label "Full-data GRPO on MMLU train pool" \
  --b-label "CROPI 10% selection on MMLU train pool"

log "A result: ${A_RESULT}"
log "B result: ${B_RESULT}"
log "HTML report: ${REPORT_HTML}"
log "timings: ${TIMINGS_TSV}"

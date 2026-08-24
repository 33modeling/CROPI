# CROPI 사용 방법 (USAGE)

환경 준비부터 실험 실행, 설정 변경, 재현, 문제 해결까지를 다룬다.
모든 명령과 기본값은 저장소 스크립트에서 직접 확인한 것이다.

구조와 설계 배경은 [`docs/ARCHITECTURE.md`](ARCHITECTURE.md),
파일·함수 단위 상세는 [`docs/CODE.md`](CODE.md)를 참고한다.

> 이 문서의 경로는 모두 환경 변수로 표기한다. 하드웨어 프로파일 스크립트
> (`scripts/setup_env_a100.sh`, `scripts/setup_env_h100.sh`)에는 특정 클러스터를 겨냥한
> 기본 경로가 들어 있으니, 다른 환경에서는 아래 4.2절의 변수를 미리 export 해서
> 덮어쓰면 된다.

---

## 1. 요구 사항

| 항목 | 요구 |
|---|---|
| Python | 3.10 이상 (`pyproject.toml`의 `requires-python`) |
| GPU | NVIDIA CUDA 12.x. gradient 투영은 CPU 대체 경로가 없다 |
| CUDA toolkit | `nvcc` 필요. `fast_jl`이 설치 시 CUDA extension을 컴파일한다 |
| 디스크 | 기본 모델 1개 + 체크포인트 + venv 2개 + HF 캐시 기준 80GB 이상 권장 |
| 네트워크 | PyPI, `download.pytorch.org`, Hugging Face, (선택) NVIDIA CUDA redist |

환경은 두 개로 나뉜다. 하나로 합칠 수 없다.

| 환경 | 핀 | 담당 |
|---|---|---|
| `cropi` | `torch==2.4.0` (cu124), `traker==0.3.2`, `fast_jl`, `transformers<5` | 점수 계산·선택·gradient |
| `verl` | `torch==2.6.0` (cu124) → `vllm==0.8.5` → `verl==0.4.1` → `tensordict==0.6.2` | 롤아웃·RL·평가 |

verl 쪽 설치 **순서가 중요하다**. torch를 먼저 고정하지 않으면 의존성 해석기가
드라이버가 실행할 수 없는 CUDA 빌드를 끌어온다.

현재 매트릭스는 언제든 확인할 수 있다.

```bash
bash scripts/vm_compat.sh print
```

---

## 2. 환경 준비

두 경로 중 하나를 고른다.

### 2.1 경로 A — `uv` 사용 (일반 클라우드 VM)

```bash
git clone <저장소 URL> && cd CROPI

# 작업 공간 지정 (큰 디스크를 가리키게 한다)
export GROUP_VOLUME=/mnt/data
# 또는 직접:  export CROPI_WORK=/workspace/cropi

source scripts/setup_env.sh        # 경로·venv 위치·HF 캐시·기본값 설정
bash scripts/install.sh all        # uv 부트스트랩 후 cropi + verl 환경 생성
```

`install.sh`는 `uv`가 없으면 `curl -LsSf https://astral.sh/uv/install.sh | sh`를 시도하고,
실패하면 `python3 -m pip install --user uv`로 폴백한다. 둘 다 막히면 경로 B를 쓴다.

`cropi`만 / `verl`만 만들려면 인자를 바꾼다.

```bash
bash scripts/install.sh cropi
bash scripts/install.sh verl
```

이미 동작하는 verl 환경이 있으면 두 번째 설치를 건너뛰고 인터프리터만 가리킨다.

```bash
export RL_PYTHON=/path/to/verl-env/bin/python
```

### 2.2 경로 B — `venv` + `pip` (uv 설치가 막힌 환경)

```bash
source scripts/setup_env_a100.sh 4     # 또는 setup_env_h100.sh 8
bash scripts/install_venv.sh cropi
bash scripts/setup_cuda_venv.sh        # 시스템 nvcc가 없을 때만
bash scripts/install_venv.sh verl
```

`install_venv.sh`는 `PYTHON_BIN`(기본 `python3`)의 `venv` 모듈을 쓴다.
`PYTHON_BIN=python3.11`처럼 지정할 수 있다.

verl 설치는 길다. `tmux` 등에서 실행하는 편이 안전하다.

### 2.3 `fast_jl` 빌드

`fast_jl`은 설치된 torch에 대해 CUDA extension을 컴파일하므로 진짜 toolkit(`nvcc`)이 필요하다.
런타임 라이브러리만 있는 컨테이너에서는 실패한다.

시스템 toolkit이 없으면 `setup_cuda_venv.sh`가 NVIDIA 공식 redistributable 타르볼에서
`cuda_nvcc`와 `cuda_cudart`만 받아 `$CROPI_WORK/venvs/cuda12_home`에 CUDA_HOME을 조립하고
`fast_jl`을 빌드한다.

```bash
source scripts/setup_env_a100.sh 4     # 또는 h100
bash scripts/setup_cuda_venv.sh
```

성공하면 마지막에 다음이 출력된다.

```
projection shape: (4, 512)
fast_jl + trak OK
```

CUDA 버전은 `CUDA_REDIST_VER`로 바꾼다. A100 프로파일은 기본 `12.2.2`,
H100 프로파일은 드라이버가 CUDA 12.4 이상을 알리면 `12.4.0`, 아니면 `12.2.2`를 쓴다.

```bash
export CUDA_REDIST_VER=12.4.0
export TORCH_CUDA_ARCH_LIST=9.0        # H100. A100은 8.0
bash scripts/setup_cuda_venv.sh
```

이 스크립트는 매번 다운로드·조립 디렉터리를 지우고 다시 만들므로 반복 실행해도 안전하다.

### 2.4 기본 모델 내려받기

```bash
source scripts/setup_env.sh
cropi_activate
huggingface-cli download "$HFID_BASE_MODEL" --local-dir "$BASE_MODEL_PATH"
```

이미 로컬 사본이 있으면 source 하기 **전에** `BASE_MODEL_PATH`를 그쪽으로 export 한다.

### 2.5 설치 확인

```bash
source scripts/setup_env_a100.sh 4     # 사용하는 프로파일
cropi_activate
bash scripts/preflight.sh
```

`preflight.sh`가 확인하는 것:

- 데이터셋 디렉터리와 모델 경로 존재 여부
- 작업 공간 쓰기 가능 여부
- 보이는 GPU 수와 `NUM_PARALLEL` 일치 여부 (**불일치하면 `[FAIL]`**)
- 활성 호환 매트릭스
- 모델 config, safetensors shard 수, chat template의 thinking 마커,
  `eos_token_id`
- cropi venv에서 `AutoConfig` 파싱 및 `traker`/`fast_jl` import
- `$RL_PYTHON`에서 `verl`/`vllm`/`transformers`/`torch` 버전과 CUDA 가용성

코드 자체만 빠르게 확인하려면 다음으로 충분하다.

```bash
python -m compileall cropi
bash -n cropi/scripts/*.sh cropi/inference/*.sh scripts/*.sh
cropi-select --help
cropi-compute-inf-score --help
cropi-get-grad --help
```

---

## 3. 실험 실행

### 3.1 한 줄 실행 (권장)

GSM8K와 MMLU에 대해 "전체 데이터 GRPO(Arm A)" 대 "CROPI 10% 커리큘럼(Arm B)"를
같은 총 스텝 예산으로 비교하는 러너가 준비돼 있다.

```bash
source scripts/setup_env_a100.sh 4     # 또는 setup_env_h100.sh 8
cropi_activate

DRY_RUN=1 bash scripts/run_gsm8k.sh    # 먼저 명령 체인만 확인
bash scripts/run_gsm8k.sh              # 실제 실행
```

MMLU도 동일하다.

```bash
bash scripts/run_mmlu.sh
```

두 러너는 7개 phase로 나뉘고 모든 phase가 skip-if-done이라 중단 후 재실행하면 이어진다.

| phase | 하는 일 | 걸리는 자원 |
|---|---|---|
| `preflight` | 사전 점검 (실패해도 계속 진행) | 없음 |
| `prep` | 원본 데이터를 parquet 3개로 변환 | CPU |
| `baseline` | Arm A: 전체 데이터 GRPO, `TOTAL_STEPS` 스텝 | GPU 전체 |
| `rollout` | 기본 모델로 train/valid 롤아웃 생성 | GPU (vLLM) |
| `grad` | 라운드 0 투영 gradient | GPU × `NUM_PARALLEL` |
| `cropi` | Arm B: `NUM_RL_ROUNDS`회 select → RL 커리큘럼 | GPU 전체 |
| `eval` | 두 체크포인트를 test셋에서 greedy 평가 | GPU (vLLM) |
| `compare` | 한국어 비교 리포트 생성 | CPU |

일부만 돌리려면 `PHASES`를 준다.

```bash
PHASES=prep,rollout bash scripts/run_gsm8k.sh
PHASES=eval,compare bash scripts/run_gsm8k.sh
```

결과는 `$RESULTS_DIR`(기본 `$CROPI_WORK/results`)에 쌓인다.

```
$RESULTS_DIR/gsm8k_full.json      Arm A 요약 + 예제별 기록
$RESULTS_DIR/gsm8k_cropi10.json   Arm B 요약 + 예제별 기록
$RESULTS_DIR/gsm8k_report.md      한국어 비교 리포트
```

### 3.2 단계별 수동 실행

러너를 쓰지 않고 직접 돌리는 경우다.

#### (1) 데이터 준비

```bash
python cropi/data_prep/prep_gsm8k.py \
  --raw_dir "$IT_DATASETS/gsm8k" --out_dir "$DATA_ROOT/gsm8k" --seed 0
```

`train_qwen.parquet`, `valid_qwen.parquet`, `test_qwen.parquet`가 생긴다.
검증셋은 train에서 잘라 낸 hold-out이며 `min(--n_valid, len(train)//10)`행이다(기본 500).
세 파일이 모두 있으면 행 수만 출력하고 종료한다. 다시 만들려면 `--overwrite`.

MMLU는 다음과 같다.

```bash
python cropi/data_prep/prep_mmlu.py \
  --raw_dir "$IT_DATASETS/mmlu" --out_dir "$DATA_ROOT/mmlu" \
  --n_train 8000 --n_valid 500 --n_test 2000 --seed 0
```

다른 데이터셋을 쓰려면 아래 스키마를 만족하는 parquet를 직접 만들면 된다.

```json
{
  "data_source": "<verl 보상 매니저 키>",
  "prompt": [{"role":"system","content":"..."},{"role":"user","content":"<질문>"}],
  "ability": "math",
  "reward_model": {"style":"rule","ground_truth":"<정답>"},
  "answer": "<정답>",
  "extra_info": {"split":"train","index":0}
}
```

**`prompt[1]["content"]`가 파이프라인 전체의 조인 키다.** 이 문자열이 바뀌면
롤아웃·gradient·점수·선택이 서로 연결되지 않는다.

#### (2) 오프라인 롤아웃 (verl 환경)

```bash
MODEL_NAME=Qwen2.5-7B-Instruct_curriculum
INFER_NOTE="${PROMPT_TYPE}_-1_seed${SEED}_t${TEMPERATURE}_n${N_SAMPLES}_s0_e-1"
VALID_INFER_NOTE="${PROMPT_TYPE}_-1_seed${SEED}_t${TEMPERATURE}_n${N_SAMPLES_VAL}_s0_e-1"

"$RL_PYTHON" cropi/inference/generate_rollouts.py \
  --parquet "$DATA_ROOT/gsm8k/train_qwen.parquet" \
  --model   "$BASE_MODEL_PATH" \
  --output  "$DATA_ROOT/gsm8k/$MODEL_NAME/train_${INFER_NOTE}.jsonl" \
  --n "$N_SAMPLES" --temperature "$TEMPERATURE" \
  --max_tokens "$RL_MAX_RESPONSE_LENGTH" --max_prompt_tokens "$RL_MAX_PROMPT_LENGTH" \
  --tp_size "$RL_TP_SIZE" --seed "$SEED"

"$RL_PYTHON" cropi/inference/generate_rollouts.py \
  --parquet "$DATA_ROOT/gsm8k/valid_qwen.parquet" \
  --model   "$BASE_MODEL_PATH" \
  --output  "$DATA_ROOT/gsm8k/$MODEL_NAME/valid_${VALID_INFER_NOTE}.jsonl" \
  --n "$N_SAMPLES_VAL" --temperature "$TEMPERATURE" \
  --max_tokens "$RL_MAX_RESPONSE_LENGTH" --max_prompt_tokens "$RL_MAX_PROMPT_LENGTH" \
  --tp_size "$RL_TP_SIZE" --seed "$SEED"
```

파일명의 `infer_note`가 이후 단계와 정확히 일치해야 한다. 4지선다 태스크는
`--reward choice`를 추가한다. 이어하기가 되므로 중단 후 같은 명령을 다시 실행하면 된다.

#### (3) 라운드 0 gradient

```bash
bash cropi/scripts/run_cropi.sh grad-only "$DATA_ROOT" "$MODEL_NAME"
```

내부적으로 shard를 나누고(`split_files.py`) GPU 하나당 하나씩 `cropi-get-grad`를
백그라운드로 띄운 뒤 `wait` 한다. 진행 로그는 shard마다
`<jsonl>.grad.rank<N>.log`에 남는다.

가장 오래 걸리는 단계다. 진행 확인은 다음과 같이 한다.

```bash
tail -f "$DATA_ROOT/gsm8k/$MODEL_NAME/train_${INFER_NOTE}.jsonl.0.grad.rank0.log"
wc -l "$DATA_ROOT/gsm8k/$MODEL_NAME/"train_*_grad_*.jsonl.*
```

#### (4) 점수 계산 + 선택

```bash
bash cropi/scripts/run_cropi.sh select-only "$DATA_ROOT" "$MODEL_NAME"
```

두 명령이 순서대로 실행된다.

1. `get_popi_score.sh` → `cropi-compute-inf-score`
2. `cropi-select`

산출물:

```
$DATA_ROOT/$MODEL_NAME/train_valid_score_max_valid_inf_<...>.json
$DATA_ROOT/gsm8k/$MODEL_NAME/train_qwen_selected_<select_note>_iter0.parquet
$DATA_ROOT/gsm8k/$MODEL_NAME/train_qwen_selected_<select_note>_iter0_stat.json
```

`_stat.json`을 열어 보면 선택된 prompt들의 pass rate 분포, 난이도 분포,
어느 검증셋이 최고 점수를 준 prompt가 몇 개인지 확인할 수 있다.

#### (5) RL 학습

한 라운드만:

```bash
BASE_MODEL_PATH="$BASE_MODEL_PATH" RL_PYTHON="$RL_PYTHON" \
  bash cropi/scripts/run_cropi.sh rl-only "$DATA_ROOT" "$MODEL_NAME"
```

전체 커리큘럼:

```bash
BASE_MODEL_PATH="$BASE_MODEL_PATH" RL_PYTHON="$RL_PYTHON" \
NUM_RL_ROUNDS=3 RL_TOTAL_TRAINING_STEPS=20 \
  bash cropi/scripts/run_cropi.sh full "$DATA_ROOT" "$MODEL_NAME"
```

비교용 baseline(선택 없이 전체 풀):

```bash
BASE_MODEL_PATH="$BASE_MODEL_PATH" RL_PYTHON="$RL_PYTHON" \
RL_TOTAL_TRAINING_STEPS=60 RL_SAVE_FREQ=60 BASELINE_EXP_NAME=full \
  bash cropi/scripts/run_cropi.sh baseline-full "$DATA_ROOT" "$MODEL_NAME"
```

`full` 모드는 라운드 0의 gradient가 이미 있다고 가정한다. `grad-only`를 먼저 돌려야 한다.

체크포인트 위치:

```
$CKPT_ROOT/$RL_PROJECT_NAME/iter<i>/global_step_<RL_TOTAL_TRAINING_STEPS>/actor/
$CKPT_ROOT/$RL_PROJECT_NAME/iter<i>/global_step_<RL_TOTAL_TRAINING_STEPS>/actor/huggingface/
$CKPT_ROOT/$RL_PROJECT_NAME/full/global_step_<TOTAL_STEPS>/actor/huggingface/
```

`huggingface/` 디렉터리가 다음 라운드의 정책 모델이자 평가 대상이다.

#### (6) 평가와 리포트

```bash
"$RL_PYTHON" cropi/eval/eval_math.py \
  --parquet "$DATA_ROOT/gsm8k/test_qwen.parquet" \
  --model   "$CKPT_ROOT/gsm8k/full/global_step_60/actor/huggingface" \
  --tag gsm8k_full --out "$RESULTS_DIR/gsm8k_full.json"

"$RL_PYTHON" cropi/eval/eval_math.py \
  --parquet "$DATA_ROOT/gsm8k/test_qwen.parquet" \
  --model   "$CKPT_ROOT/gsm8k/iter2/global_step_20/actor/huggingface" \
  --tag gsm8k_cropi10 --out "$RESULTS_DIR/gsm8k_cropi10.json"

"$RL_PYTHON" cropi/eval/make_report.py \
  --results-dir "$RESULTS_DIR" --dataset gsm8k \
  --steps 60 --rounds 3 --select-ratio 10 \
  --out "$RESULTS_DIR/gsm8k_report.md"
```

평가는 greedy(온도 0, 응답 1개)라 결정적이다. 결과 JSON이 이미 있으면 건너뛰므로
다시 돌리려면 `--overwrite`를 준다. `make_report.py`는 두 arm 중 하나만 있어도
그쪽만으로 리포트를 만든다.

### 3.3 체크포인트를 Hugging Face 포맷으로 직접 변환

`run_cropi.sh`가 자동으로 하지만 수동 실행도 가능하다.

```bash
python cropi/utils/model_merger.py \
  --local_dir "$CKPT_ROOT/$RL_PROJECT_NAME/iter0/global_step_20/actor"
```

`--local_dir`는 `huggingface`로 끝나면 안 된다(assert). 해당 디렉터리 아래
`huggingface/`에 config가 이미 있어야 하며, 결과가 그 자리에 저장된다.
`--hf_upload_path <repo_id>`를 주면 허브에 업로드한다. FSDP + TP 조합은 지원하지 않는다.

---

## 4. 설정 변경 포인트

### 4.1 계층 구조

```
1. 사용자 export              (가장 강함)
2. setup_env_{a100,h100}.sh   프로파일 기본값
3. setup_env.sh               공통 기본값
4. run_cropi.sh 내부 ${VAR:-...}   (가장 약함)
```

모든 스크립트가 `${VAR:-기본값}` 형태만 쓰므로 미리 export 한 값이 항상 이긴다.
반대로 **셸에 남아 있는 오래된 export가 새 기본값을 가려 버린다.** 값이 바뀌지 않을 때는
`unset`하거나 새 셸을 연다.

```bash
unset BASE_MODEL_PATH MODELS_DIR DATA_ROOT CROPI_WORK
source scripts/setup_env_a100.sh 4
```

### 4.2 경로

| 변수 | 기본값 | 설명 |
|---|---|---|
| `GROUP_VOLUME` | `/group-volume` | 큰 디스크 마운트 지점 |
| `CROPI_WORK` | `$GROUP_VOLUME/$CROPI_USER/cropi` (h100 프로파일은 `-h100` 접미사) | 모든 무거운 산출물의 뿌리 |
| `DATA_ROOT` | `$CROPI_WORK/data` | parquet·롤아웃·gradient·선택 결과 |
| `MODELS_DIR` | `$CROPI_WORK/models` | 로컬 모델 |
| `BASE_MODEL_PATH` | `$MODELS_DIR/<모델명>` | 첫 라운드 정책이자 behavior policy |
| `CKPT_ROOT` | `$CROPI_WORK/checkpoints` | verl 체크포인트 |
| `RESULTS_DIR` | `$CROPI_WORK/results` | 평가 JSON·리포트 (프로파일에서 export) |
| `IT_DATASETS` | 프로파일에서 자동 탐색 | 원본 데이터셋 루트 |
| `CROPI_VENV` / `VERL_VENV` | `$CROPI_WORK/venvs/{cropi,verl}` | 두 환경 |
| `RL_PYTHON` | `$VERL_VENV/bin/python` | verl 인터프리터 |
| `CROPI_RUN` | `uv run` 또는 빈 문자열 | cropi 콘솔 스크립트 실행자 |
| `HF_HOME` 등 | `$CROPI_WORK/cache/huggingface` | HF 캐시 재배치 |

### 4.3 하드웨어

| 변수 | 의미 | 주의 |
|---|---|---|
| `NUM_PARALLEL` | gradient shard 수 | **반드시 보이는 GPU 수와 같아야 한다.** `gpu = rank % NUM_PARALLEL`로 배정한다. 이미 만들어진 shard를 채점만 할 때는 그 shard 개수로 맞춘다 |
| `RL_NUM_GPUS` | verl FSDP world size | 보통 GPU 수 |
| `RL_TP_SIZE` | vLLM tensor parallel | 모델이 GPU 한 장에 들어가면 1 |
| `RL_GPU_MEMORY_UTILIZATION` | vLLM 메모리 비율 | 기본 0.6 (h100 프로파일 0.72) |
| `RL_PPO_MICRO_BATCH_SIZE_PER_GPU` | actor micro batch | OOM 시 가장 먼저 줄인다 |
| `RL_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU` | log-prob micro batch | 위와 같이 조정 |
| `GRAD_PROCESS_BATCH_SIZE` | gradient 투영 배치 | 기본 1. 늘리면 GPU 메모리를 더 쓴다 |
| `TORCH_CUDA_ARCH_LIST` | `fast_jl` 컴파일 대상 | A100 8.0 / H100 9.0. 바꾸면 재빌드 필요 |

### 4.4 실험 설계

| 변수 | 기본값 | 설명 |
|---|---|---|
| `TRAIN_DATA_NAMES` | `gsm_math_dsr_test` (러너가 데이터셋 이름으로 덮음) | 학습 풀 |
| `VALID_DATA_NAMES` | `gsm8k,math` | influence 목표 |
| `RL_VAL_DATA_NAMES` | `$VALID_DATA_NAMES` | verl 검증셋 |
| `SELECT_RATIO` | `0.1` | 선택 비율. **표기 그대로 파일명에 들어간다** |
| `SCORE_METHOD` | `inf_valid_uniform` | 선택 기준 |
| `NUM_RL_ROUNDS` | `2` (프로파일 3) | 커리큘럼 라운드 수 |
| `RL_TOTAL_TRAINING_STEPS` | `10` (프로파일 60) | 라운드당 스텝. 러너는 총 예산을 라운드로 나눈다 |
| `RL_TRAIN_BATCH_SIZE` / `RL_PPO_MINI_BATCH_SIZE` | 128 / 128 | |
| `RL_MAX_PROMPT_LENGTH` | `2048` (프로파일 1024) | |
| `RL_MAX_RESPONSE_LENGTH` | `2048` | thinking 모델이면 늘려야 한다 |
| `N_SAMPLES` / `N_SAMPLES_VAL` | 8 / 32 (프로파일 8 / 8) | 롤아웃 수 |
| `TEMPERATURE` | `0.5` | 롤아웃 온도 |
| `SEED` | `0` | sparse 좌표·projector·데이터 셔플 |
| `PROJ_DIM` | `32768` | 투영 차원. **512의 배수여야 한다** |
| `SPARSE_DIM` | `15000000` | 투영 전 남길 좌표 수 |
| `PROJECTION_METHOD` | `trak_norm` | `trak_norm` 또는 `trak_redemacher` |
| `RL_SAVE_FREQ` | `$RL_TOTAL_TRAINING_STEPS` | 마지막 스텝이 저장돼야 내보내기가 된다 |
| `RL_TEST_FREQ` | `10` | verl 중간 검증 주기 |
| `RL_USE_WANDB` | `0` | 1이면 `WANDB_API_KEY` 필요 |
| `RL_PROJECT_NAME` | `cropi_rl` (러너는 데이터셋 이름) | 체크포인트 네임스페이스 |
| `CUSTOM_REWARD_PATH` / `CUSTOM_REWARD_NAME` | 빈 값 / `compute_score` | verl 커스텀 보상 |
| `RL_MAIN` | `verl.trainer.main_ppo` | verl 진입 모듈 |
| `DRY_RUN` | `0` | 1이면 명령만 출력 |

### 4.5 바꿀 때 함께 손봐야 하는 것

- **`SELECT_RATIO` 표기.** 파일명에 문자열 그대로 들어간다. Python은 `0.1`을
  `"0.1"`로 렌더링하므로 `SELECT_RATIO=0.10`처럼 쓰면 셸이 기대하는 경로
  (`_ratio0.10_`)와 실제 저장 경로(`_ratio0.1_`)가 어긋나 RL이 parquet를 찾지 못한다.
  `0.1`, `0.22`처럼 Python `str(float)`과 같은 표기를 쓴다.

- **`SCORE_METHOD` 변경.** `run_cropi.sh`의 `select_note()`는 `_valid_uniform`을
  무조건 붙인다. `SCORE_METHOD=inf`나 `random`으로 바꾸면 `select.py`가 만드는
  파일명에 그 접미사가 없어 `full`/`rl-only`가 parquet를 못 찾는다.
  `select-only`로 선택만 할 때는 문제가 없다.

- **`SCORE_METHOD=inf_acg_valid_uniform`.** 파일명에는 `_valid_uniform`이 붙지만
  reciprocal rank fusion은 수행되지 않는다(`select.py`의 두 조건 분기가 다르다).
  의도한 결과가 아닐 수 있다.

- **`SCORE_METHOD=diversity`.** argparse choices에는 있으나 구현이 없어 `ValueError`가 난다.

- **모델 크기 접미사.** 모델 디렉터리 이름에 `1.5b`/`7b`/`9b`가 없으면 접미사가
  `_model`이 된다. `select.py`와 `run_cropi.sh`가 같은 규칙을 각자 계산하므로
  새 크기를 추가하려면 양쪽 모두 수정해야 한다
  (`select.py:154-162`, `run_cropi.sh:152-165`).

- **note 구성 요소.** `PROMPT_TYPE`, `TEMPERATURE`, `N_SAMPLES`, `N_SAMPLES_VAL`,
  `SEED`, `PROJECTION_METHOD`, `PROJ_DIM`, `MODEL_ID`, `SPARSE_DIM` 중 하나만 바꿔도
  파일명이 달라진다. 롤아웃 생성 시점과 점수 계산 시점의 값이 같아야 한다.

- **`--ignore_valid_names`.** 검증 gradient 캐시
  (`$DATA_ROOT/<model_name>/valid_grad_feature_*.json`)가 있으면 무시된다.
  필터를 바꾸려면 캐시 파일을 지운다.

- **`PROJ_DIM`.** TRAK projector가 512의 배수를 요구한다
  (`setup_cuda_venv.sh`의 검증 코드 주석에도 명시돼 있다).

- **thinking 모델.** chat template에 `<think>` 등의 마커가 있으면
  `RL_MAX_RESPONSE_LENGTH` 2048로는 추론이 잘린다. `preflight.sh`가 이를 알려 준다.

---

## 5. 재현 절차

### 5.1 결정성의 근거

| 요소 | 고정 방식 |
|---|---|
| sparse 좌표 집합 | `torch.Generator().manual_seed(--seed)` 기반 `randperm` (CPU generator) |
| TRAK projector | 생성자에 `seed=--seed` 전달 |
| 검증 gradient 추출 | `torch.manual_seed(0)` — **`args.seed`가 아니라 0으로 하드코딩** |
| 데이터 분할 | `pandas.DataFrame.sample(random_state=--seed)` |
| `random`/`difficulty_random` 선택 | `random.seed(--seed)`, `np.random.seed(--seed)` |
| 롤아웃 샘플링 | vLLM `LLM(seed=...)` + `SamplingParams(seed=...)` |
| 평가 디코딩 | `temperature=0.0`, `n=1` (greedy) |

RL 학습(verl) 자체의 결정성은 이 저장소가 통제하지 않는다. 분산 학습과 vLLM 롤아웃이
개입하므로 스텝 단위로 완전히 동일한 재현은 기대하기 어렵다. 반면 **선택 단계는
같은 gradient 파일에 대해 완전히 결정적**이다.

### 5.2 최소 재현 절차

```bash
# 1. 환경
source scripts/setup_env_a100.sh 4        # 또는 h100
cropi_activate
bash scripts/preflight.sh

# 2. 파이프라인 전체 (idempotent)
bash scripts/run_gsm8k.sh

# 3. 결과 확인
cat "$RESULTS_DIR/gsm8k_report.md"
```

같은 결과를 다시 만들려면 다음 값을 기록해 두면 된다.

- `git rev-parse HEAD`
- `bash scripts/vm_compat.sh print` 출력
- `SEED`, `TEMPERATURE`, `N_SAMPLES`, `N_SAMPLES_VAL`, `PROMPT_TYPE`
- `PROJECTION_METHOD`, `PROJ_DIM`, `SPARSE_DIM`, `MODEL_ID`
- `SELECT_RATIO`, `SCORE_METHOD`, `NUM_RL_ROUNDS`, `RL_TOTAL_TRAINING_STEPS`
- `BASE_MODEL_PATH`가 가리키는 모델의 리비전
- 생성된 `<select_note>` 문자열 (선택 parquet 파일명에 그대로 들어 있다)

### 5.3 선택 결과만 재현하기

gradient 파일이 이미 있으면 GPU 없이도 점수·선택을 다시 계산할 수 있다
(cosine similarity는 CUDA가 없으면 CPU로 떨어진다).

```bash
bash cropi/scripts/get_popi_score.sh \
  "$DATA_ROOT" "$MODEL_NAME" "$PROJ_NOTE" \
  "$TRAIN_DATA_NAMES" "$VALID_DATA_NAMES" \
  "$PROMPT_TYPE" "$TEMPERATURE" "$N_SAMPLES" "$N_SAMPLES_VAL" "$SEED" "$NUM_PARALLEL"

cropi-select --data_root "$DATA_ROOT" --score_method inf_valid_uniform \
  --score_path "$DATA_ROOT/$MODEL_NAME/train_valid_score_max_valid_inf_<...>.json" \
  --select_ratio 0.1 --train_data_names "$TRAIN_DATA_NAMES" \
  --valid_data_names "$VALID_DATA_NAMES" --model_name "$MODEL_NAME" \
  --proj_note "$PROJ_NOTE" --infer_note "$INFER_NOTE" --i_iter 0
```

`select.py`는 산출물이 이미 있으면 건너뛴다. 다시 만들려면 parquet과 `_stat.json`을
먼저 지운다.

### 5.4 baseline 비교 실험

같은 gradient·같은 점수 파일을 쓰면서 선택 기준만 바꿔 비교할 수 있다.

```bash
for m in inf random difficulty difficulty_random; do
  cropi-select --data_root "$DATA_ROOT" --score_method "$m" \
    --score_path "$SCORE_PATH" --select_ratio 0.1 \
    --train_data_names "$TRAIN_DATA_NAMES" --valid_data_names "$VALID_DATA_NAMES" \
    --model_name "$MODEL_NAME" --proj_note "$PROJ_NOTE" --infer_note "$INFER_NOTE"
done
```

각 기준이 서로 다른 `select_note`를 만들므로 산출물이 덮어써지지 않는다.
`random`과 `difficulty` 계열도 `--score_path`를 요구한다(prompt 목록을 그 파일에서 얻는다).
이 결과를 RL에 그대로 넣으려면 4.5절의 `select_note()` 주의사항을 함께 처리해야 한다.

---

## 6. 문제 해결

### 6.1 설치·환경

| 증상 | 원인 | 조치 |
|---|---|---|
| `uv` 설치가 403으로 실패 | 프록시가 `astral.sh`를 막음 | `bash scripts/install_venv.sh`로 전환. 파이프라인은 `CROPI_RUN=""`로 uv 없이 동작한다 |
| `fast_jl` 빌드에서 `CUDA_HOME not set` | 컨테이너에 toolkit이 없음 | `bash scripts/setup_cuda_venv.sh` |
| `fast_jl` 빌드가 헤더 오류로 실패 | `cuda_cccl`의 libcu++가 시스템 헤더를 가림 | `setup_cuda_venv.sh`가 이미 회피한다. 수동 빌드 중이면 같은 방식으로 네임스페이스 하위 트리만 넣는다 |
| A100에서는 되던 `fast_jl`이 H100에서 실패 | `sm_80`으로 빌드된 확장 | `source scripts/setup_env_h100.sh N` 후 `bash scripts/setup_cuda_venv.sh` 재실행 |
| `pip install fast_jl` 후 torch가 바뀜 | `--force-reinstall`이 의존성까지 재설치 | 반드시 `--no-deps`를 함께 준다 |
| `NVIDIA driver too old` | 해석기가 드라이버보다 높은 CUDA 빌드를 설치 | `bash scripts/repair_vm_libs.sh <profile> verl` |
| vLLM import 시 `cannot import ForkingPickler` | `tensordict` 버전 불일치 | `tensordict==0.6.2` 설치 |
| `verl.trainer.main_ppo`가 `run_headless`를 찾음 | 최신 verl + 구버전 vLLM | `verl==0.4.1` + `vllm==0.8.5`로 되돌린다 |
| `source scripts/setup_env.sh` 후에도 값이 그대로 | 기존 export가 우선 | `unset <VAR>` 후 재source, 또는 새 셸 |

### 6.2 데이터·경로

| 증상 | 원인 | 조치 |
|---|---|---|
| `No training gradients found under ...` | `proj_note`나 `infer_note` 불일치 | 실제 파일명과 조립 규칙을 대조한다. `ls "$DATA_ROOT/<ds>/<model>/"`로 확인 |
| `Missing rollout file for gradient computation` | 롤아웃 JSONL 없음 또는 이름 불일치 | `N_SAMPLES`, `TEMPERATURE`, `PROMPT_TYPE`, `SEED`가 생성 시와 같은지 확인 |
| `missing validation parquet for <name>` | `test_qwen_split_valid.parquet`도 `valid_qwen.parquet`도 없음 | 전처리를 먼저 돌린다 |
| `No data selected for <name> with ratio ...` | 점수의 prompt와 parquet의 prompt가 매칭 안 됨 | `prompt[1]["content"]`가 그대로 보존됐는지 확인 |
| RL이 선택 parquet를 못 찾음 | `select_note` 불일치 | 4.5절의 `SELECT_RATIO` 표기와 `SCORE_METHOD` 항목을 확인 |
| `Actor directory does not exist` | `RL_SAVE_FREQ`가 마지막 스텝과 맞지 않음 | `RL_SAVE_FREQ=$RL_TOTAL_TRAINING_STEPS`로 둔다 |
| 검증셋 필터가 적용되지 않음 | gradient 캐시 재사용 | `$DATA_ROOT/<model_name>/valid_grad_feature_*.json`을 지운다 |

### 6.3 실행 중

| 증상 | 원인 | 조치 |
|---|---|---|
| `cropi-get-grad`가 멈추거나 죽음 | `NUM_PARALLEL`이 GPU 수보다 큼 | `bash scripts/preflight.sh`로 확인 후 맞춘다 |
| gradient 단계 OOM | fp32 전체 gradient 버퍼 | `--offload_gradient`가 붙었는지 확인(`run_cropi.sh`는 항상 붙인다). `GRAD_PROCESS_BATCH_SIZE=1` 유지, `--max_tokens_per_forward`를 낮춘다 |
| RL OOM | micro batch·응답 길이 | `RL_PPO_MICRO_BATCH_SIZE_PER_GPU`와 `RL_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU`를 낮추고, 필요하면 `RL_MAX_RESPONSE_LENGTH`를 줄이거나 `actor_rollout_ref.actor.fsdp_config.param_offload=True`로 바꾼다 |
| gradient 로그가 디스크를 채움 | 디버그 출력이 매우 많다 | shard 로그(`*.grad.rank*.log`)를 주기적으로 정리한다 |
| `TRAK projection currently requires CUDA` | CPU에서 gradient 계산 시도 | GPU 노드에서 실행한다. 대체 경로는 없다 |
| gradient가 전부 0이라 건너뜀 | 응답이 없거나 보상이 모두 같아 advantage가 0 | `_stat.json`과 롤아웃의 `rewards` 분포를 확인한다. 전부 정답/전부 오답인 prompt는 GRPO 신호가 없다 |
| 평가 결과가 이미 있어 건너뜀 | idempotent 설계 | `--overwrite`를 준다 |
| 리포트에 "결과 파일을 찾지 못했다" | 태그 불일치 | `--full-tag`/`--cropi-tag`를 실제 JSON 이름에 맞춘다 |

### 6.4 진단 요령

```bash
# 실행 없이 명령 체인만 확인
DRY_RUN=1 bash cropi/scripts/run_cropi.sh full "$DATA_ROOT" "$MODEL_NAME"
DRY_RUN=1 bash scripts/run_gsm8k.sh

# 현재 매트릭스와 프로파일
bash scripts/vm_compat.sh print

# 실제 만들어진 파일 이름 확인 (note 불일치 진단의 출발점)
ls -la "$DATA_ROOT/<dataset>/<model_name>/"
ls -la "$DATA_ROOT/<model_name>/"

# 선택 결과 통계
python -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1])), ensure_ascii=False, indent=2))" \
  "$DATA_ROOT/<dataset>/<model_name>/train_qwen_selected_<note>_iter0_stat.json"

# gradient shard 진행 상황
wc -l "$DATA_ROOT/<dataset>/<model_name>/"*_grad_*.jsonl.*
```

`DRY_RUN=1`은 GPU를 잡기 전에 경로 규약 오류를 잡아내는 가장 값싼 수단이다.
새 데이터셋이나 새 모델 이름으로 처음 돌릴 때는 항상 먼저 실행한다.

### 6.5 긴 작업 유지

gradient 계산과 RL 라운드는 오래 걸린다. 접속이 끊겨도 살아남도록 실행한다.

```bash
tmux new -s cropi
# 세션 안에서
source scripts/setup_env_a100.sh 4 && cropi_activate
bash scripts/run_gsm8k.sh
# 분리: Ctrl-b d / 재접속: tmux attach -t cropi
```

일시적 저장소에서 작업한다면 종료 전에 다음을 다른 곳으로 복사한다.

- `$CKPT_ROOT/**/huggingface/` — 내보낸 모델
- `$DATA_ROOT/**/train_qwen_selected_*.parquet`와 `_stat.json` — 선택 결과
- `$RESULTS_DIR/` — 평가 JSON과 리포트
- `$DATA_ROOT/**/*_grad_*.jsonl.*` — 다시 만들려면 가장 비싼 산출물

---

## 7. 알아 두면 좋은 제약

- **테스트 스위트가 없다.** 검증 수단은 `compileall`, `bash -n`, `preflight.sh`,
  `DRY_RUN=1`이다.
- **컴포넌트 사이 계약이 파일명이다.** 타입 검사나 스키마 검증이 없으므로,
  note 문자열이 어긋나면 조용히 "파일 없음"으로 실패한다.
- **`select-only`가 기본 모드다.** 인식되지 않는 첫 인자는 모드로 소비되지 않고
  `select-only`로 폴백한다. 오타를 낸 모드 이름은 오류 없이 선택 단계만 돌린다.
- **`grad-only`와 `baseline-full`은 루트 README에 없다.** 실제로는 두 실험 러너가
  이 두 모드를 호출한다.
- **`cropi/scripts/run_qwen2.5_gsm_math_dsr_rl.sh`는 쓰지 않는다.** 어느 스크립트도
  참조하지 않고, 최상위 스코프의 `return`과 존재하지 않는 파일 `cat` 때문에
  직접 실행하면 오류가 난다.
- **`cropi/inference/infer_*.sh`도 파이프라인에서 쓰지 않는다.** 외부
  Qwen2.5-Math 평가 스크립트를 감싸는 래퍼이며, `generate_rollouts.py`가 그 역할을 대체했다.
- **영향도 추정용 loss에는 KL 항이 없다.** `--beta`를 넘겨도 gradient에 영향이 없다.
  RL 학습 쪽(verl)에는 KL이 켜져 있으므로 두 목적함수가 다르다.
- **`pip install cropi`만으로는 부족하다.** `torch`, `fast_jl`, `vllm`이 의존성에
  없으므로 설치 스크립트를 거쳐야 한다.
- **데이터·체크포인트·롤아웃은 저장소에 포함되지 않는다.** 직접 준비해야 한다.

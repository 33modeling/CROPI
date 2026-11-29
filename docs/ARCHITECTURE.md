# CROPI 설계 구조 (ARCHITECTURE)

이 문서는 저장소에 실제로 들어 있는 코드만 근거로 CROPI 구현의 설계 구조를 정리한다.
논문 *Data-Efficient RLVR via Off-Policy Influence Guidance* (arXiv:2510.26491)의 파이프라인을
이 저장소가 어떤 컴포넌트로 나누어 구현했는지, 각 단계가 어떤 파일 계약(file contract)으로
연결되는지, 그리고 왜 그런 구조를 택했는지를 다룬다.

문서에 적힌 수치·기본값·동작은 모두 소스에서 직접 확인한 것이다. 실행 로그나 실험 결과에
근거한 서술은 포함하지 않는다.

---

## 1. 저장소 규모 (실측)

`git ls-files` 기준으로 추적 중인 파일은 **47개**다.

| 분류 | 파일 수 | 총 라인 수 |
|---|---:|---:|
| Python (`*.py`) | 18 | 2,635 |
| Shell (`*.sh`) | 16 | 2,386 |
| Markdown (`*.md`) | 4 | 751 |
| 빌드 설정 (`pyproject.toml`) | 1 | 33 |
| 잠금 파일 (`uv.lock`) | 1 | — |
| 그림 (`figures/*.png`) | 6 | — |
| 기타 (`.gitignore`) | 1 | — |

Python 코드의 `def` 정의는 총 **78개**다. 파일별 함수 수는 `select.py` 11개,
`rl_utils.py` / `make_report.py` / `prep_mmlu.py` 각 9개, `get_grad.py` 8개,
`prep_gsm8k.py` / `compute_inf_score.py` 각 7개, `generate_rollouts.py` 6개,
`split_files.py` / `model_merger.py` / `choice.py` / `eval_math.py` 각 3개다.

테스트 디렉터리는 존재하지 않는다. 저장소 루트의 `.pytest_cache/v/cache/nodeids`는 `[]`
(빈 배열)이며, 이는 pytest가 한 번 실행됐지만 수집된 테스트가 0건이었다는 뜻이다.
즉 **자동화된 테스트 스위트는 없다**. 검증 수단은 `python -m compileall`,
`bash -n`, `scripts/preflight.sh`, 그리고 각 스크립트의 `DRY_RUN=1` 모드다.

`.gitignore`가 `logs`, `outputs`, `wandb`, `archives`, `local`, `.venv`,
`*.jsonl.[0-9]*`를 제외하므로 데이터·체크포인트·gradient shard는 저장소에 포함되지 않는다.

---

## 2. 전체 파이프라인

CROPI는 "롤아웃을 미리 모아 두고, 그 롤아웃으로 계산한 policy gradient를 검증셋 방향과
비교해 유용한 prompt만 골라 RL을 돌린다"는 구조다. 코드에서는 7개 단계로 나뉜다.

```
[0] 데이터 전처리      prep_gsm8k.py / prep_mmlu.py
        -> train_qwen.parquet, valid_qwen.parquet, test_qwen.parquet

[1] 오프라인 롤아웃    generate_rollouts.py  (vLLM, verl 환경)
        -> <dataset>/<model_name>/train_<infer_note>.jsonl
           {prompt, answer, responses[], rewards[]}

[2] shard 분할         utils/split_files.py
        -> train_<infer_note>.jsonl.0 ... .{NUM_PARALLEL-1}

[3] 투영 gradient      core/get_grad.py     (cropi 환경, GPU당 1 shard)
        -> train_<infer_note>_grad_<proj_note>.jsonl.<rank>
           {prompt, grad[proj_dim], clipped_tokens, total_tokens}

[4] influence score    core/compute_inf_score.py
        -> <model_name>/train_valid_score_max_valid_inf_<...>.json
           {train_set: {prompt: {score, valid_name, all_scores{}}}}

[5] 부분집합 선택      core/select.py
        -> <dataset>/<model_name>/train_qwen_selected_<select_note>_iter<i>.parquet
           + _stat.json

[6] RL 학습            verl.trainer.main_ppo (verl 환경, GRPO)
        -> checkpoints/<project>/iter<i>/global_step_<N>/actor/
[6b] HF 내보내기       utils/model_merger.py
        -> .../actor/huggingface/     <- 다음 라운드의 정책 모델

[7] 평가/리포트        eval/eval_math.py -> eval/make_report.py
```

`full` 모드는 `[4] -> [5] -> [6] -> [6b] -> (롤아웃 복사) -> [3] -> [4] ...`를 `NUM_RL_ROUNDS`번
반복한다. 라운드가 넘어갈 때 **롤아웃은 재생성하지 않고 그대로 복사한다**
(`prepare_rollout_jsonls`). 새 정책 체크포인트에 대해 gradient만 다시 계산한다.
이것이 "off-policy influence"의 운영상 핵심이다. 롤아웃 생성이 파이프라인에서 가장 비싼
단계이므로, 라운드마다 그것을 반복하지 않는 것이 곧 비용 절감이다.

### 두 개의 실행 환경

저장소는 Python 환경을 두 개로 분리하는 것을 전제로 설계됐다.

| 환경 | 핵심 패키지 | 담당 단계 |
|---|---|---|
| `cropi` | `torch==2.4.0` (cu124), `traker==0.3.2`, `fast_jl`, `transformers<5` | [2] [3] [4] [5] |
| `verl` | `torch==2.6.0` (cu124), `vllm==0.8.5`, `verl==0.4.1`, `tensordict==0.6.2` | [1] [6] [7] |

분리 이유는 `scripts/vm_compat.sh`와 `scripts/install*.sh` 주석에 명시돼 있다.
`fast_jl`은 설치된 torch에 대해 CUDA extension을 컴파일하므로 torch 버전에 강하게 묶이고,
`vllm`은 torch/torchvision/xformers를 정확히 핀(pin)한다. 두 요구를 한 환경에서 동시에
만족시킬 수 없다. 그래서 스크립트 레이어는 `RL_PYTHON`(verl 인터프리터 경로)과
`CROPI_RUN`(cropi 환경 실행자)을 별도 변수로 두고, 하나의 셸 파이프라인에서 두 인터프리터를
번갈아 호출한다.

---

## 3. 컴포넌트와 책임

### 3.1 `cropi/` 패키지 (라이브러리 + CLI)

| 모듈 | 책임 | 콘솔 스크립트 |
|---|---|---|
| `core/get_grad.py` | 오프라인 롤아웃으로 GRPO loss의 policy gradient를 계산하고, sparse 인덱싱 후 TRAK random projection으로 저차원 특징을 만든다 | `cropi-get-grad` |
| `core/compute_inf_score.py` | 학습 prompt의 투영 gradient와 검증셋 평균 gradient 사이 cosine similarity를 계산한다 | `cropi-compute-inf-score` |
| `core/select.py` | 점수 파일을 읽어 상위 비율만 남긴 parquet를 만든다. 여러 선택 기준(baseline 포함)을 지원한다 | `cropi-select` |
| `utils/split_files.py` | JSONL을 N개 shard로 나눈다 (GPU 병렬화 단위) | `cropi-split-jsonl` |
| `utils/model_merger.py` | verl의 FSDP sharded 체크포인트를 Hugging Face 포맷으로 병합·저장한다 | `cropi-merge-checkpoint` |
| `utils/rl_utils.py` | GRPO/RFT loss, log-prob 계산, 완성 마스크, math-verify 보상 함수 | — |
| `data_prep/prep_gsm8k.py` | GSM8K 원본을 train/valid/test parquet로 변환 | — |
| `data_prep/prep_mmlu.py` | MMLU 원본을 4지선다 parquet로 변환 | — |
| `inference/generate_rollouts.py` | vLLM으로 prompt당 N개 응답을 샘플링하고 보상을 붙여 JSONL로 기록 | — |
| `rewards/choice.py` | A/B/C/D 정답 문자 일치 보상 (rollout / verl / eval 세 곳에서 공유) | — |
| `eval/eval_math.py` | 체크포인트를 greedy 디코딩으로 평가하고 예제 단위 기록을 남긴다 | — |
| `eval/make_report.py` | 두 arm의 평가 JSON을 읽어 한국어 Markdown 리포트를 생성 | — |

`pyproject.toml`의 `[project.scripts]`에 5개 콘솔 스크립트가 등록돼 있다. 다만 실제
셸 파이프라인은 `cropi-get-grad`, `cropi-compute-inf-score`, `cropi-select` 세 개만 쓰고,
`cropi-split-jsonl`과 `cropi-merge-checkpoint`는 `python <파일 경로>` 형태로 직접 호출한다
(`run_cropi.sh:321`, `run_cropi.sh:360`).

### 3.2 `cropi/scripts/` (파이프라인 오케스트레이션)

- `run_cropi.sh` (556줄) — 단일 진입점. 5개 모드(`select-only`, `rl-only`, `full`,
  `grad-only`, `baseline-full`)를 제공한다. 파일명 규약 생성, Hydra 인자 조립,
  shard별 GPU 배정, 체크포인트 내보내기까지 전부 여기서 한다.
- `get_popi_score.sh` (46줄) — `cropi-compute-inf-score`의 얇은 래퍼. 위치 인자 11개를
  받아 그대로 전달한다.
- `run_qwen2.5_gsm_math_dsr_rl.sh` (177줄) — 상위 저장소 유래의 RL 실행 스크립트.
  **어느 스크립트에서도 참조되지 않는다** (`grep` 결과 0건). 6개 수학 벤치마크 경로가
  하드코딩돼 있고 GPU 8장을 가정한다. 아래 6.3절 참고.

### 3.3 `scripts/` (환경 구성 레이어)

fork에서 추가된 계층으로, 파이프라인 자체는 건드리지 않고 환경 변수만 채워 준다.

```
vm_compat.sh          하드웨어 프로파일 감지 + 라이브러리 핀 매트릭스 (공통 진실 원천)
  ├─ setup_env.sh          작업 공간/경로/HF 캐시/보수적 기본값/cropi_activate
  ├─ setup_env_a100.sh     A100 프로파일 -> setup_env.sh 로 위임
  └─ setup_env_h100.sh     H100 프로파일 -> setup_env.sh 로 위임

install.sh            uv 기반 두 환경 생성
install_venv.sh       venv+pip 기반 두 환경 생성 (uv 차단 환경용)
setup_cuda_venv.sh    시스템 CUDA toolkit이 없는 노드에서 nvcc 조립 후 fast_jl 빌드
repair_vm_libs.sh     드리프트된 환경 재핀
preflight.sh          읽기 전용 사전 점검
run_gsm8k.sh          GSM8K 전체 실험 (7단계, Arm A vs Arm B)
run_mmlu.sh           MMLU 전체 실험 (동일 구조 + 문자 일치 보상)
```

핵심 설계 원칙은 **모든 프로파일 스크립트가 `${VAR:-default}` 형태로만 값을 채운다**는
것이다. 사용자가 미리 export 한 값이 항상 이긴다. `setup_env_a100.sh`가 프로파일 고유
값을 export 한 뒤 `setup_env.sh`를 source 하는 순서도 같은 이유다. 나중에 실행되는
`setup_env.sh`는 이미 설정된 변수를 덮어쓰지 않는다.

---

## 4. 데이터 흐름과 파일 계약

이 저장소에서 컴포넌트 간 인터페이스는 함수 시그니처가 아니라 **파일 경로와 파일명**이다.
Python 쪽과 셸 쪽이 같은 문자열 규약을 각자 조립하므로, 규약이 어긋나면 조용히
"파일 없음"으로 실패한다. `select.py:152-165`와 `run_cropi.sh:152-174`에 서로를 가리키는
주석("keep this in lockstep")이 달려 있는 이유다.

### 4.1 디렉터리 레이아웃

```
$DATA_ROOT/
  <dataset>/
    train_qwen.parquet                  전체 학습 prompt 풀
    valid_qwen.parquet                  influence 목표(검증) prompt
    test_qwen.parquet                   최종 평가셋
    <model_name>/
      train_<infer_note>.jsonl                          롤아웃
      train_<infer_note>.jsonl.<rank>                   shard
      train_<infer_note>_grad_<proj_note>.jsonl.<rank>  투영 gradient
      valid_<valid_infer_note>.jsonl
      valid_<valid_infer_note>_grad_<proj_note>.jsonl.<rank>
      train_qwen_selected_<select_note>_iter<i>.parquet 선택 결과
      train_qwen_selected_<select_note>_iter<i>_stat.json
  <model_name>/
    valid_grad_feature_<proj_note>_<valid_names>.json          검증 gradient 캐시
    train_valid_inf_score_<...>.json                           전체 점수(밀집)
    train_valid_score_max_valid_inf_<...>.json                 max 집계 점수
```

주의: `<model_name>` 디렉터리가 두 층위에 존재한다. 데이터셋 하위(`<dataset>/<model_name>/`)에는
롤아웃·gradient·선택 결과가, `$DATA_ROOT` 바로 아래(`$DATA_ROOT/<model_name>/`)에는
점수 파일과 검증 gradient 캐시가 놓인다.

### 4.2 이름 규약(note) 조립 규칙

| note | 조립 위치 | 형식 | 기본값 예시 |
|---|---|---|---|
| `infer_note` | `run_cropi.sh:80` | `<PROMPT_TYPE>_-1_seed<SEED>_t<TEMPERATURE>_n<N_SAMPLES>_s0_e-1` | `qwen25-math-cot_-1_seed0_t0.5_n8_s0_e-1` |
| `valid_infer_note` | `run_cropi.sh:81` | 같은 형식, `n`만 `N_SAMPLES_VAL` | `..._n32_s0_e-1` (프로파일에선 `n8`) |
| `proj_note` | `run_cropi.sh:79` | `<PROJECTION_METHOD>_seed<SEED>_mid<MODEL_ID>_projdim<PROJ_DIM>_sparse<SPARSE_DIM>` | `trak_norm_seed0_mid0_projdim32768_sparse15000000` |
| `score_note` | `run_cropi.sh:167` | `max_valid_inf_<proj_note>_train_<TRAIN>_valid_<VALID>` | — |
| `select_note` | `run_cropi.sh:171` | `<score_note>_valid_uniform_ratio<SELECT_RATIO>_<size>` | `..._ratio0.1_7b` |

`proj_note`는 셸에서 명시적으로 만들지만 `cropi-get-grad`에는 전달하지 않는다.
`get_grad.py:70-82`가 인자들로부터 같은 문자열을 재조립한다. 두 경로가 일치하는지
확인했다: 셸이 `--projection_method trak_norm --seed 0 --model_id 0 --proj_dim 32768
--sparse_dim 15000000`을 주면 Python이 만드는 접미사는
`trak_norm_seed0_mid0_projdim32768_sparse15000000`으로 셸의 `PROJ_NOTE` 기본값과 같다.

출력 경로 파생에는 미묘한 부분이 있다. `get_grad.py:82`는
`rollout_data_path.replace(".json", f"_grad_{proj_note}.json")`를 쓴다. 입력이
`train_<infer_note>.jsonl.3`이면 문자열 `.json`이 `.jsonl`의 일부와 매칭되어 결과는
`train_<infer_note>_grad_<proj_note>.jsonl.3`이 된다. shard 번호가 보존되고 확장자도
`.jsonl`로 유지된다. 실제로 실행해 확인했다. 의도된 동작이지만 `.json`으로 끝나는
입력 파일에는 다른 결과가 나오므로 확장자 규약을 벗어나면 안 된다.

### 4.3 prompt 매칭 키

파이프라인 전체가 **`prompt[1]["content"]` 문자열 자체를 조인 키로 쓴다.**
parquet의 `prompt` 컬럼은 `[{role: system, ...}, {role: user, content: <질문>}]` 형태이고,
인덱스 1의 `content`(사용자 발화)가 키다.

- `generate_rollouts.py:88` — `user = chat[1]["content"]`를 JSONL의 `"prompt"`로 기록
- `compute_inf_score.py:61` — `{row["prompt"][1]["content"] for row in valid_prompt_data}`
- `select.py:42, 192, 204` — 같은 인덱싱

해시나 ID가 아니라 원문 문자열이므로, 전처리 단계에서 질문 텍스트를 조금이라도 바꾸면
이후 모든 조인이 깨진다. 반대로 말하면 데이터 준비 스크립트를 교체해도 이 규약만
지키면 나머지 파이프라인이 그대로 동작한다.

---

## 5. 방법과 구현의 대응

### 5.1 오프폴리시 gradient 추정

`get_grad.py:119`가 핵심이다.

```python
rollout_model = ref_model if use_offline_responses else model
```

`main()`에서 `model`은 `--model_name_or_path`(현재 정책, 라운드가 진행되면 RL 체크포인트),
`ref_model`은 `--base_model`(롤아웃을 생성한 기준 모델)이다. `compute_gradient_single_sample`은
항상 `use_offline_responses=True`로 호출되므로 `rollout_model = ref_model`이다.

따라서 GRPO의 importance ratio는

```
ratio = exp( log pi_theta(y|x) - log pi_base(y|x) )
```

가 된다. 분모가 롤아웃을 실제로 만든 behavior policy이므로 이것이 off-policy 보정이다.
라운드 0에서는 `model == ref_model`이라 ratio가 1에 가깝고, 라운드가 진행될수록
현재 정책이 base에서 멀어지면서 ratio가 의미를 갖는다.

### 5.2 GRPO advantage

`rl_utils.py:264-285`.

```
rewards -> (batch_size, num_generations)
baseline = 그룹 평균, std = 그룹 표준편차   (호출자가 미리 계산해 전달)
advantages = (r - baseline) / (std + 1e-4)
```

`get_grad.py:158`에서 `torch.std_mean(rewards_tensor)`로 그 prompt의 **전체 응답 집합**에
대해 평균/표준편차를 먼저 구하고, 이후 micro-batch로 쪼개 계산할 때 그 값을 고정 baseline으로
넘긴다. 응답을 여러 forward로 나눠도 그룹 정규화 기준이 흔들리지 않게 하려는 설계다.

`--reweight_group_adv`를 켜면 `get_grad.py:146-156`이 sequence 단위 확률비
`prob_ratio = exp(mean log pi_theta - mean log pi_base)`로 가중한 평균/표준편차를 쓴다.
이는 그룹 통계 자체에도 importance weighting을 적용하는 옵션이다. 다만
**`run_cropi.sh`는 이 플래그를 전달하지 않는다** (`--cancel_ppo_clip`만 전달).

### 5.3 PPO 클리핑 해제

`run_cropi.sh:333`은 `--cancel_ppo_clip`을 항상 넘긴다. `rl_utils.py:287-298`에서

```python
surr1 = ratio * advantages
if not cancel_ppo_clip:
    surr2 = torch.clamp(ratio, 1-eps, 1+eps) * advantages
    surrogate_loss = torch.min(surr1, surr2)
else:
    surrogate_loss = surr1          # clipped_tokens = 0
```

클리핑을 끄는 이유는 gradient를 **학습용이 아니라 추정용**으로 쓰기 때문이다.
`min` 연산은 클립 구간에서 gradient를 0으로 만들어 버리므로, 영향도 추정에서는
편향 없는 policy gradient가 필요하다. `get_grad.py:76-77`의 주석도 같은 취지로
`cancel_ppo_clip and reweight_group_adv`를 동시에 켠 조합을 "accurate gradient estimation"
이라 부르고 파일명에 `_acg` 접미사를 붙인다. 앞서 적은 대로 파이프라인은 둘 중 하나만
켜므로 실제 산출물에 `_acg`는 붙지 않는다.

### 5.4 KL 항 (구현 불일치)

`rl_utils.py:301-303`:

```python
# kl = torch.exp(ref_log_probs - token_log_probs) - (ref_log_probs - token_log_probs) - 1
# per_token_loss = surrogate_loss - beta * kl   # NOTE: remove kl loss
per_token_loss = surrogate_loss
```

**KL penalty가 주석 처리돼 있다.** 결과적으로:

- `grpo_loss(beta=...)` 인자는 받기만 하고 쓰이지 않는다.
- `run_cropi.sh:333`이 `--beta 0.001`을 넘기지만 gradient에 아무 영향이 없다.
- `rollout_data["ref_log_probs"]`도 `grpo_loss` 안에서 읽히기만 하고 쓰이지 않는다.
- 그런데 `generate_rollout_data`(`rl_utils.py:188-189`)는 `rollout_model`과 `ref_model`
  양쪽으로 log-prob forward를 돈다. `use_offline_responses=True`일 때 두 모델은
  **같은 객체**이므로 동일한 forward를 두 번 수행한다. 즉 gradient 계산 단계에서
  no-grad forward 한 번 분량이 순수한 낭비다.

한편 **RL 학습 쪽(verl)에서는 KL이 켜져 있다.** `run_cropi.sh:400-402, 415`가
`use_kl_loss=True`, `kl_loss_coef=0.001`, `kl_loss_type=low_var_kl`,
`algorithm.kl_ctrl.kl_coef=0.001`을 넘긴다. 따라서 **영향도 추정에 쓰는 목적함수와
실제 RL 목적함수가 KL 항 유무에서 다르다.** 추정용 gradient는 KL 없는 순수
policy-gradient surrogate, 학습은 KL 정규화가 걸린 GRPO다.

### 5.5 차원 축소: sparse 인덱싱 + random projection

전체 gradient 차원 `d`(7B급이면 약 7.6e9)를 그대로 다루지 않는다. 2단계로 줄인다.

1. **sparse 인덱싱** — `get_grad.py:86-99, 493-496`.
   `torch.randperm(d, generator=g)[:sparse_dim]`으로 고정 시드(`--seed`) 하에
   `SPARSE_DIM`(기본 파이프라인 값 15,000,000)개 좌표를 무작위로 뽑아 그 성분만 남긴다.
   시드가 같으면 모든 shard·모든 라운드에서 **동일한 좌표 집합**이 선택되므로 비교 가능성이
   유지된다. 이것이 README가 말하는 "sparse random projection"의 첫 단계다.

2. **TRAK random projection** — `get_grad.py:364-385, 543-546`.
   `trak.projectors.CudaProjector`로 `sparse_dim -> PROJ_DIM`(기본 32,768 = 8192×4)
   차원 축소를 한다. `--projection_method`가
   `trak_redemacher`이면 `ProjectionType.rademacher`, `trak_norm`이면
   `ProjectionType.normal`이다. 투영 입력은 fp16으로 캐스팅한다(`get_grad.py:539`).

파이프라인 기본값은 `trak_norm`(정규분포 투영)이다. 반면 `get_grad.py`의 argparse 기본값은
`trak_redemacher`다. 셸이 항상 명시적으로 넘기므로 실제 실행에는 영향이 없지만,
CLI를 직접 쓸 때는 서로 다른 값이 기본이 된다는 점에 유의해야 한다.

`--projection_method identity`는 선택지에는 있으나 **완주하지 않는다.**
`get_grad.py:505-513`이 샘플별 pickle을 저장한 뒤, 배치 투영 단계인
`get_grad.py:526-529`에서 `raise NotImplementedError()`가 발생한다. 즉 첫 배치 처리 후
반드시 예외로 끝난다.

### 5.6 influence score

`compute_inf_score.py:161-174`.

```
valid_grad(D)  = mean over (최대 max_valid_grads 개) 검증 prompt의 투영 gradient
score(x, D)    = cosine_similarity( proj_grad(x), valid_grad(D) )
score(x)       = max over D  of  score(x, D)      # 어느 검증셋에 가장 잘 맞는가
```

검증 gradient 은행은 검증 데이터셋별로 하나의 평균 벡터를 만든다
(`compute_inf_score.py:106-116`). `--max_valid_grads`(기본 100)가 양수면
`torch.manual_seed(0)` 후 `randperm`으로 그만큼만 무작위 추출해 평균한다.
여기서 쓰는 시드는 `args.seed`가 아니라 **하드코딩된 0**이다.

`--use_sign`을 켜면 양쪽 gradient에 `.sign()`을 적용한 뒤 cosine을 구한다
(부호만 보는 유사도).

구현상의 성격을 정확히 적으면 이렇다. 1차 influence 근사는 보통
`-lr * <grad_valid, grad_train>` 형태의 **내적**인데, 이 코드는 **cosine similarity**를 쓴다.
즉 gradient 크기(norm)를 정규화해 버린다. 결과적으로 "검증 목표와 방향이 얼마나 정렬돼
있는가"만 남고 "얼마나 큰 갱신을 만드는가"는 점수에서 빠진다. 학습률 `--learning_rate`
인자는 `training_config`에 담기지만 어디서도 곱해지지 않는다. 랭킹만 쓰는 용도에서는
단조 변환 차이라 순위가 크게 달라지지 않을 수 있으나, 내적과 cosine은 일반적으로 서로
다른 순서를 만든다. 논문 수식과의 정합 여부는 이 저장소 코드만으로 판정할 수 없으므로
여기서는 **구현이 cosine similarity라는 사실**만 확정해 둔다.

부호 규약은 일관적이다. 저장되는 gradient는 `loss = -(surrogate)`의 gradient이고,
학습셋과 검증셋 모두 같은 함수로 계산하므로 cosine이 클수록 "이 학습 prompt로 loss를
낮추는 방향이 검증 loss도 낮추는 방향"이라는 해석이 성립한다.

### 5.7 선택 규칙

`select.py`의 `--score_method`는 7개 값을 선언하지만 실제 동작은 다음과 같다.

| 값 | 동작 | 상태 |
|---|---|---|
| `inf` | max-valid 점수 그대로 정렬해 상위 비율 선택 | 동작 |
| `inf_valid_uniform` | 검증셋별 상위 N개를 따로 뽑아 reciprocal rank fusion으로 합침 | 동작 (파이프라인 기본값) |
| `inf_acg_valid_uniform` | 아래 6.1절 참고 | 부분 동작 |
| `random` | `random.uniform(0,1)` 점수 | 동작 (baseline) |
| `difficulty` | `pass_rate * (1 - pass_rate)` (0.5에서 최대) | 동작 (baseline) |
| `difficulty_random` | 난이도 > 0 인 prompt 중 무작위 | 동작 (baseline) |
| `diversity` | `build_prompt_scores`에 분기가 없음 -> `ValueError` | **미구현** |

`inf_valid_uniform`의 융합 규칙은 `select.py:122-147`이다. 검증셋 `D`마다 상위
`num_select`개 목록을 만들고, prompt가 목록 `D`에서 `rank`위였다면 `1/rank`를 더한다.

```
fused(x) = sum over D:  1 / rank_D(x)     (목록에 없으면 기여 0)
```

여러 검증셋에서 동시에 상위권인 prompt가 유리해진다. "uniform"이라는 이름은 특정 검증셋에
점수가 쏠리는 것을 완화한다는 의미다. 최종적으로 융합 점수 상위 `num_select`개를 남긴다.
`num_select = int(len(train_qwen.parquet) * select_ratio)`로, **점수가 있는 prompt 수가 아니라
원본 parquet 행 수 기준**이다.

선택 결과와 함께 `_stat.json`이 저장된다(`select.py:210-216`). pass rate 분포, 난이도 분포,
`data_source` 분포, 어느 검증셋이 max를 차지했는지의 분포를 담는다. 커리큘럼이 라운드마다
어떤 난이도 대역으로 이동하는지 사후에 확인하기 위한 것이다.

### 5.8 커리큘럼 루프

`run_cropi.sh:430-453`.

```
current_model_name = INITIAL_MODEL_NAME
current_model_path = BASE_MODEL_PATH
for round in 0 .. NUM_RL_ROUNDS-1:
    run_score_and_select(current_model_name, round)      # [4][5]
    run_rl_round(round, current_model_path, ...)          # [6][6b]
    if 마지막 라운드가 아니면:
        next_name = <base>_curriculum_<SCORE_METHOD>_step<STEPS>_<round+1>
        next_path = <ckpt>/iter<round>/global_step_<STEPS>/actor/huggingface
        prepare_rollout_jsonls(current_model_name -> next_name)   # 롤아웃 복사
        compute_gradients_for_model(next_path, next_name)         # [3] 재계산
        current = next
```

라운드마다 새 verl 학습 잡을 시작하며 `total_training_steps`는 라운드당 값이다.
따라서 총 스텝은 `NUM_RL_ROUNDS × RL_TOTAL_TRAINING_STEPS`다. `run_gsm8k.sh:34-36`이
이를 이용해 두 arm의 총 스텝을 맞춘다. baseline은 `TOTAL_STEPS`(기본 60)을 한 번에,
CROPI는 `TOTAL_STEPS / NUM_RL_ROUNDS`(기본 60/3 = 20)씩 3라운드로 나눈다.

라운드 0의 gradient는 루프 안에서 만들어지지 않는다. `grad-only` 모드로 미리 계산해
두어야 한다. `run_gsm8k.sh`의 Phase 4가 그 역할이다.

---

## 6. 실측한 불일치와 미사용 코드

여기 적힌 항목은 모두 소스를 직접 읽고 확인한 것이다.

### 6.1 `inf_acg_valid_uniform`의 반쪽 동작

`select.py:90`의 점수 로딩 분기는
`score_method.startswith("inf_") and score_method.endswith("valid_uniform")`이므로
`inf_acg_valid_uniform`을 받아들이고, note에 `_valid_uniform`을 붙인다.
그런데 실제 융합을 수행하는 분기는 `select.py:180`의
`score_method.startswith("inf_valid_uniform")`이다. 문자열 검사 결과를 실행해 확인했다:

```
"inf_acg_valid_uniform".startswith("inf_valid_uniform")  -> False
```

따라서 `inf_acg_valid_uniform`을 쓰면 **파일명에는 `_valid_uniform`이 붙지만
reciprocal rank fusion은 수행되지 않고** max-valid 점수로 선택된다. 결과 자체는 나오므로
조용히 잘못된 실험이 될 수 있다.

### 6.2 `--ignore_valid_names`가 캐시에 무력화됨

`compute_inf_score.py:64-121`의 검증 gradient 은행은
`valid_grad_feature_<proj_note>_<args.valid_data_names><dpp>.json`에 캐시된다.
파일명에는 **필터링 전 원본 문자열** `args.valid_data_names`가 들어간다.
그리고 `compute_scores`는 캐시를 읽은 뒤

```python
valid_name2grad_feature, _ = build_valid_gradient_bank(...)
valid_data_names = list(valid_name2grad_feature.keys())
```

로 목록을 캐시 내용으로 덮어쓴다(`compute_inf_score.py:142-143`).
즉 **캐시가 이미 있으면 `--ignore_valid_names`로 제외한 데이터셋이 다시 살아난다.**
필터를 바꾸려면 캐시 JSON을 지워야 한다.

### 6.3 미사용/도달 불가 코드

- `cropi/scripts/run_qwen2.5_gsm_math_dsr_rl.sh` — 참조하는 곳이 없다. 추가로
  최상위 스코프에 `return 0`(134행)이 있어 `bash`로 직접 실행하면 함수 밖 `return`
  오류가 난다(`source`로 불러야 의도대로 동작한다). 방금 `mkdir -p`로 만든 디렉터리에서
  `latest_checkpointed_iteration.txt`를 `cat` 하므로 첫 실행 시 그 앞줄도 실패한다.
- `--projection_method identity` — 5.5절에서 적은 대로 `NotImplementedError`로 끝난다.
- `--score_method diversity` — argparse `choices`에는 있으나 구현 분기가 없어 `ValueError`.
- `--valid_dpp`, `--n_valid_dpp_select` — help 문구 자체가 "Reserved flag kept for
  compatibility"이며 파일명 접미사에만 영향을 준다.
- `select.py --num_parallel` — "Reserved compatibility flag". 코드에서 읽지 않는다.
- `get_grad.py`의 `compute_gradient_single_sample(micro_batch_size=...)` 파라미터 —
  전달만 되고 함수 본문에서 쓰이지 않는다. 실제 배치 분할은
  `--max_tokens_per_forward`(기본 80,000) 기반 그리디 빈 패킹(`create_batches`)이 한다.
  즉 `--micro_batch_size_for_grad_compute`(기본 2)는 무효 인자다.
- `training_config`의 `learning_rate`, `mu`, `num_iterations` — 딕셔너리에 담기지만
  읽히지 않는다. 실제로 읽히는 키는 `max_completion_length`, `beta`(그마저 미사용),
  `epsilon`, `num_generations`뿐이다.
- `get_grad.py`의 미사용 import — `random`, `math`, `torch.nn as nn`,
  `collections.abc.Sequence`. `copy`는 주석 안에서만 등장한다.
- `compute_inf_score.py`가 쓰는 `--temperature`, `--n_samples`, `--n_samples_val`,
  `--prompt_type`, `--seed`는 **연산이 아니라 파일명 조립에만** 쓰인다. 샘플링을 하지
  않는 모듈이므로 당연하지만, 값이 롤아웃 생성 시와 다르면 파일을 찾지 못한다.
- 밀집 점수 파일 `train_valid_inf_score_<...>.json`은 저장만 되고
  `select.py`는 `train_valid_score_max_valid_inf_<...>.json`만 읽는다.

### 6.4 README 스테일 항목

- README "Repository structure"는 `cropi/core`, `cropi/utils`, `cropi/scripts`,
  `cropi/inference`, `figures`만 나열한다. 실제로 존재하는
  **`cropi/data_prep`, `cropi/eval`, `cropi/rewards`가 빠져 있다.**
- README §5는 `run_cropi.sh`가 `select-only`, `rl-only`, `full`을 지원한다고 적었지만
  실제 모드는 **5개**다. `grad-only`와 `baseline-full`이 문서화돼 있지 않다.
  두 모드 모두 `scripts/run_gsm8k.sh`·`run_mmlu.sh`가 실제로 호출한다.
- README §5 "Important runtime knobs"의 `RL_NUM_GPUS` 기본값 `8`,
  `RL_TP_SIZE` 기본값 `2`는 `run_cropi.sh:88-89`와 일치한다. 다만
  `scripts/setup_env.sh`를 source 하면 `RL_NUM_GPUS`는 감지된 GPU 수,
  `RL_TP_SIZE`는 1로 덮여 쓰인다. 두 값이 문서상 서로 다른 이유는 계층이 다르기 때문이다.
- `cropi/README.md`는 "The shell wrappers in `scripts/` call the same Python entry
  points through `uv run`"이라고 적었으나, 현재 `run_cropi.sh:11-13`과
  `get_popi_score.sh:22-24`는 `uv`가 없으면 `CROPI_RUN`을 빈 문자열로 두고 활성화된
  venv의 콘솔 스크립트를 직접 부른다. `uv` 전용이 아니다.
- `scripts/setup_env_a100.sh`의 헤더 주석은 모델 경로로 `Qwen3.5-9B`를 적었지만
  실제 `BASE_MODEL_PATH` 기본값은 `Qwen2.5-7B-Instruct`다(65행). 커밋 이력에도
  "Switch to Qwen2.5-7B-Instruct"가 남아 있으나 주석이 따라가지 않았다.
  `scripts/preflight.sh`의 헤더 주석도 같은 이유로 9B를 언급한다.

### 6.5 그 밖에 알아 둘 구현 세부

- **chat template 비대칭.** 롤아웃 생성(`generate_rollouts.py:136`)은
  `tokenizer.apply_chat_template(...)`을 적용한 프롬프트로 샘플링한다. 반면 gradient
  계산(`rl_utils.py:103`)은 `tokenizer(prompts, ...)`로 **템플릿 없는 원문 사용자 발화**를
  토크나이즈한다. 즉 gradient는 롤아웃 시점과 다른 입력 형식 아래에서 계산된다.
- **pad token = eos token에 의존.** `get_grad.py:326`이
  `tokenizer.pad_token = tokenizer.eos_token`으로 설정한다. 오프라인 응답을 오른쪽 패딩으로
  토크나이즈하면(`rl_utils.py:132`) 패딩 토큰이 곧 EOS이고,
  `create_completion_mask`(`rl_utils.py:48-70`)가 "첫 EOS까지"를 유효로 표시하므로
  패딩이 자동으로 마스크된다. 두 설정 중 하나만 바뀌어도 마스크가 무너진다.
- **micro-batch 평균의 합.** `grpo_loss`는 배치 내부에서 sequence 평균을 내고
  (`rl_utils.py:304`), `compute_gradient_single_sample`은 배치별 loss를 각각
  `backward()` 해 gradient를 누적한다. 한 prompt의 응답이 여러 배치로 쪼개지면
  최종 gradient는 "배치별 평균들의 합"이 되어, 한 배치로 처리했을 때의 전체 평균과
  스케일이 달라진다. cosine similarity를 쓰므로 전역 스케일은 상쇄되지만,
  응답 길이 분포에 따라 배치 분할이 달라지면 응답 간 상대 가중치가 달라진다.
- **fp32 전체 gradient 실체화.** `get_grad.py:264`가
  `torch.zeros(param_count, dtype=torch.float32)`를 만든다. sparse 인덱싱은 **그 다음**에
  일어난다. 7B 모델이면 약 30GB, 9B면 약 36GB다. `run_cropi.sh:330-332`가
  `--offload_gradient`를 필수로 넘기는 이유이며, 이 플래그를 빼면 정책·참조 모델과 함께
  80GB GPU에서도 OOM이 난다.
- **shard와 GPU의 1:1 고정.** `run_cropi.sh:329`가 `gpu = rank % NUM_PARALLEL`로
  배정한다. `rank`가 `0..NUM_PARALLEL-1`이므로 나머지 연산은 항등이다. 결국
  `NUM_PARALLEL`이 보이는 GPU 수와 정확히 같아야 한다. 크면 없는 장치를 가리키고,
  작으면 GPU를 놀린다. `preflight.sh:40-41`이 이 조건을 검사한다.
- **`cropi/inference`에만 `__init__.py`가 없다.** 다른 서브패키지는 모두 있다.
  Python 3의 namespace package로 해석되어 `from cropi.inference.generate_rollouts import ...`
  (`eval_math.py:25`)는 정상 동작한다. `importlib.util.find_spec("cropi.inference")`가
  `_NamespacePath`를 반환하는 것을 확인했다. 동작에는 문제가 없으나 일관성이 없다.
- **`SELECT_RATIO` 문자열 표기 민감성.** 파일명에 비율이 그대로 들어간다.
  Python은 `0.1`을 `"0.1"`로 렌더링하지만 셸은 사용자가 준 문자열을 그대로 쓴다.
  `SELECT_RATIO=0.10`처럼 표기하면 셸이 만드는 경로(`_ratio0.10_`)와 Python이 저장하는
  경로(`_ratio0.1_`)가 어긋나 RL이 parquet를 찾지 못한다.
- **`SCORE_METHOD`와 셸 `select_note()`의 결합.** `run_cropi.sh:171-174`는
  `_valid_uniform`을 **무조건** 붙인다. `SCORE_METHOD=inf`나 `random`으로 바꾸면
  `select.py`가 만드는 note에는 그 접미사가 없어 경로가 어긋난다. 즉 `full`/`rl-only`
  모드에서 선택 기준을 바꾸려면 셸의 `select_note()`도 함께 손봐야 한다.

---

## 7. 설계 결정과 근거

| 결정 | 근거 |
|---|---|
| 롤아웃을 라운드 간 재사용하고 gradient만 재계산 | 롤아웃 생성이 가장 비싼 단계다. `prepare_rollout_jsonls`가 JSONL을 복사만 하고 `compute_gradients_for_model`이 새 정책으로 gradient를 다시 만든다. off-policy 보정이 이 재사용을 정당화한다 |
| cropi / verl 환경 분리 | `fast_jl`은 설치 시 torch에 대해 CUDA extension을 컴파일하고, `vllm`은 torch/torchvision/xformers를 정확히 핀한다. 두 요구가 충돌한다 |
| 파일명 규약을 인터페이스로 사용 | 단계마다 인터프리터가 바뀌고 GPU 프로세스가 분리되므로, 공유 가능한 상태는 디스크뿐이다. 대신 규약 불일치가 주된 실패 원인이 된다 |
| sparse 인덱싱을 random projection **앞에** 배치 | TRAK projector는 `grad_dim`을 생성자에 고정 받는다. 전체 차원으로 projector를 만들면 메모리가 감당되지 않으므로 먼저 좌표를 솎아 낸다. 고정 시드로 좌표 집합의 재현성을 확보한다 |
| gradient를 CPU로 offload | 정책 모델 + 참조 모델 + fp32 전체 gradient가 동시에 GPU에 있으면 OOM. `--offload_gradient`가 fp32 벡터를 CPU에 둔다 |
| 이어하기(resume)를 파일 기반으로 | `get_grad.py:402-427`은 기존 출력에서 유효한 gradient가 있는 prompt를 건너뛴다. `generate_rollouts.py:96-107`은 응답이 이미 있는 prompt를 건너뛴다. `select.py:172-174`, `eval_math.py:59-61`, `prep_*.py`는 산출물이 있으면 그대로 종료한다. 긴 GPU 작업이 중간에 끊겨도 재실행으로 이어진다 |
| `DRY_RUN=1` 전면 지원 | `run_cropi.sh`, `run_gsm8k.sh`, `run_mmlu.sh` 모두 실행 대신 명령을 출력한다. 경로 규약 오류를 GPU를 잡기 전에 잡아낸다 |
| 보상 함수 3중 공유 | `rewards/choice.py`의 `compute_score`는 verl의 `custom_reward_function` 규약에 맞춰져 있어, 롤아웃 채점·RL 학습·최종 평가가 같은 함수를 쓴다. arm 간 채점 기준 불일치를 원천적으로 없앤다 |
| 프로파일 스크립트가 `${VAR:-default}`만 사용 | 사용자 override가 항상 우선한다. 반대로 셸에 남은 오래된 export가 새 기본값을 덮어써 혼란을 주는 부작용이 있다(README의 gotcha 표에도 적혀 있다) |
| verl 버전 고정(0.4.1 + vllm 0.8.5) | `run_cropi.sh`가 `verl.trainer.main_ppo`를 호출한다. verl 0.5/0.8의 `main_ppo`는 vllm>=0.9의 async server(`run_headless`)를 요구한다. `vm_compat.sh`가 이 매트릭스를 한 곳에서 관리한다 |
| 평가에 greedy 디코딩 사용 | `eval_math.py:76`이 `temperature=0.0, n=1`. 샘플링 분산을 제거해 arm 간 비교를 결정적으로 만든다. 대신 `make_report.py`가 "표본 분산은 반영돼 있지 않다"는 한계를 리포트에 명시한다 |

---

## 8. 확장 지점

새 태스크를 붙일 때 건드려야 하는 곳은 다음과 같다.

1. **전처리 스크립트 추가** — `cropi/data_prep/`에 `prep_<task>.py`를 만들고
   `data_source`, `prompt`(system + user 2턴), `reward_model.ground_truth`, `answer`,
   `extra_info`, `ability` 필드를 채운 parquet 3개를 쓴다. `prompt[1]["content"]`가
   조인 키라는 규약만 지키면 된다.
2. **보상 함수 추가** — `cropi/rewards/`에 모듈을 만들고
   `compute_score(data_source, solution_str, ground_truth, extra_info)` 시그니처를
   제공한다. `generate_rollouts.py:53-57`의 `pick_reward`에 분기를 추가하고,
   RL 쪽은 `CUSTOM_REWARD_PATH`/`CUSTOM_REWARD_NAME` 환경 변수로 연결한다
   (`run_mmlu.sh:28-29`가 예시).
3. **실험 러너 추가** — `scripts/run_mmlu.sh`를 복사해 `DATASET`, 전처리 호출,
   `--reward` 인자만 바꾸면 된다. 7개 phase 구조(`preflight, prep, baseline, rollout,
   grad, cropi, eval, compare`)와 skip-if-done 규칙은 그대로 재사용된다.
4. **선택 기준 추가** — `select.py`의 `--score_method` choices에 값을 넣고
   `build_prompt_scores`에 분기를 추가한다. note 문자열을 바꾼다면
   `run_cropi.sh`의 `select_note()`도 함께 수정해야 한다(6.5절 마지막 항목).
5. **하드웨어 프로파일 추가** — `scripts/vm_compat.sh`의
   `cropi_detect_vm_profile` / `cropi_apply_vm_compat`에 분기를 넣고,
   `setup_env_<arch>.sh`를 만들어 `setup_env.sh`에 위임한다.

---

## 9. 함께 볼 문서

- [`docs/CODE.md`](CODE.md) — 파일·함수 단위 상세와 의존 관계
- [`docs/USAGE.md`](USAGE.md) — 환경 준비부터 재현·문제 해결까지
- 저장소 루트의 `README.md`, `SETUP.md`, `VM_COMPAT.md` — 기존 문서
  (스테일 항목은 6.4절 참고)

## 구현 구조와 검증 경로

[ACL'26] Official Repository for for paper "Data-Efficient RLVR via Off-Policy Influence Guidance"


### 실행과 구성

`pyproject.toml`, `cropi/__init__.py`, `scripts/install.sh`, `scripts/install_venv.sh`, `scripts/preflight.sh`, `scripts/repair_vm_libs.sh`, `scripts/run_gsm8k.sh`, `scripts/run_mmlu.sh`

### 코드에서 찾을 수 있는 동작

| 구현 위치 | 함수 또는 타입 |
|---|---|
| `scripts/preflight.sh` | `load` |

### 소스 배치

추적 파일이 있는 주요 경로는 `cropi/`, `scripts/`, `figures/`, `docs/`입니다.

### 적용 문서

- `docs/ARCHITECTURE.md` (610행)

검토 기준 커밋은 `28e34003ed6402ae578204ceaf18421743edf89a`입니다.

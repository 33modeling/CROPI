# CROPI 코드 구조 (CODE)

파일별·함수별 역할과 핵심 로직을 정리한다. 라인 수, 기본값, 수식은 모두 소스에서 직접
확인한 값이다. 인용한 행 번호는 문서 작성 시점의 소스 기준이다.

설계 배경과 파이프라인 전체 그림은 [`docs/ARCHITECTURE.md`](ARCHITECTURE.md),
실행 절차는 [`docs/USAGE.md`](USAGE.md)를 참고한다.

---

## 0. 규모와 구성

추적 파일 47개. 실측 라인 수는 다음과 같다.

### Python (18 파일 / 2,635 라인)

| 라인 | 파일 | `def` |
|---:|---|---:|
| 594 | `cropi/core/get_grad.py` | 8 |
| 397 | `cropi/utils/rl_utils.py` | 9 |
| 266 | `cropi/core/select.py` | 11 |
| 253 | `cropi/eval/make_report.py` | 9 |
| 215 | `cropi/core/compute_inf_score.py` | 7 |
| 194 | `cropi/utils/model_merger.py` | 3 |
| 179 | `cropi/data_prep/prep_mmlu.py` | 9 |
| 157 | `cropi/data_prep/prep_gsm8k.py` | 7 |
| 156 | `cropi/inference/generate_rollouts.py` | 6 |
| 140 | `cropi/eval/eval_math.py` | 3 |
| 46 | `cropi/utils/split_files.py` | 3 |
| 33 | `cropi/rewards/choice.py` | 3 |
| 3 | `cropi/__init__.py` | 0 |
| 1 | `cropi/core/__init__.py` | 0 |
| 1 | `cropi/utils/__init__.py` | 0 |
| 0 | `cropi/data_prep/__init__.py` | 0 |
| 0 | `cropi/eval/__init__.py` | 0 |
| 0 | `cropi/rewards/__init__.py` | 0 |

`cropi/inference/`와 `cropi/scripts/`에는 `__init__.py`가 없다. 전자는 Python 3의
namespace package로 해석되어 `from cropi.inference.generate_rollouts import ...`가
정상 동작한다(`importlib.util.find_spec`이 `_NamespacePath`를 반환하는 것을 확인).

### Shell (16 파일 / 2,386 라인)

| 라인 | 파일 |
|---:|---|
| 556 | `cropi/scripts/run_cropi.sh` |
| 196 | `scripts/setup_env.sh` |
| 177 | `cropi/scripts/run_qwen2.5_gsm_math_dsr_rl.sh` |
| 156 | `scripts/setup_env_a100.sh` |
| 138 | `scripts/setup_cuda_venv.sh` |
| 137 | `scripts/preflight.sh` |
| 137 | `scripts/setup_env_h100.sh` |
| 135 | `scripts/vm_compat.sh` |
| 131 | `scripts/repair_vm_libs.sh` |
| 127 | `scripts/install.sh` |
| 124 | `scripts/run_gsm8k.sh` |
| 116 | `scripts/install_venv.sh` |
| 116 | `scripts/run_mmlu.sh` |
| 47 | `cropi/inference/infer_trainset.sh` |
| 47 | `cropi/inference/infer_validset.sh` |
| 46 | `cropi/scripts/get_popi_score.sh` |

전 파일 `bash -n` 통과, 전 Python 파일 `py_compile` 통과를 확인했다.

### 빌드 설정 (`pyproject.toml`, 33줄)

- 빌드 백엔드 `hatchling>=1.24.0`, 패키지 `cropi`, 버전 `0.1.0`, Python `>=3.10`
- 기본 의존성: `numpy>=1.26`, `pandas>=2.2`, `pyarrow>=15.0.0`, `tqdm>=4.66`
- `[full]` 추가 의존성: `math-verify`, `traker>=0.3.2`, `transformers>=4.46,<5`
- 콘솔 스크립트 5개:
  `cropi-compute-inf-score`, `cropi-get-grad`, `cropi-merge-checkpoint`,
  `cropi-select`, `cropi-split-jsonl`

주의: `torch`, `fast_jl`, `vllm`은 의존성에 없다. 셸 설치 스크립트가 별도 인덱스에서
버전을 지정해 넣는다. `pip install cropi`만으로는 `cropi-get-grad`가 동작하지 않는다.

---

## 1. `cropi/core/get_grad.py` (594줄) — 투영 gradient 계산

파이프라인에서 가장 무겁고 가장 복잡한 모듈이다. 오프라인 롤아웃 JSONL 한 shard를 읽어
prompt마다 GRPO loss의 policy gradient를 구하고, sparse 인덱싱 + TRAK random projection을
거쳐 `PROJ_DIM` 차원 벡터로 저장한다.

### 함수 목록

| 함수 | 행 | 역할 |
|---|---:|---|
| `parse_args` | 26 | CLI 인자 정의 및 출력 경로 자동 파생 |
| `get_random_indices` | 86 | sparse 좌표 집합 생성 (고정 시드 `randperm`) |
| `get_vectorized_grads` | 101 | 모델 gradient를 1차원으로 연결 (**미사용**) |
| `compute_gradient_single_sample` | 109 | prompt 1개의 누적 gradient 계산 |
| `create_batches` | 164 | 토큰 예산 기반 응답 그리디 빈 패킹 (중첩 함수) |
| `enable_gradient_checkpointing` | 303 | `gradient_checkpointing_enable()` 호출 |
| `main` | 309 | 모델 로드, projector 준비, 배치 루프, 저장 |
| `check_grad_valid` | 390 | NaN/Inf/전0 검사 (중첩 함수) |

`get_vectorized_grads`는 정의만 되어 있고 호출되지 않는다. 같은 일을
`compute_gradient_single_sample` 내부(267~290행)가 offload 처리와 함께 직접 수행한다.

### CLI 인자와 기본값

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--model_name_or_path` | (필수) | 현재 정책 모델 |
| `--base_model` | (필수) | 롤아웃을 생성한 기준 모델 = behavior policy |
| `--rollout_data_path` | (필수) | 롤아웃 JSONL shard |
| `--projection_method` | `trak_redemacher` | `identity` / `trak_norm` / `trak_redemacher` |
| `--output_path` | 자동 파생 | 82행에서 입력 경로로부터 생성 |
| `--recompute` | off | 켜면 기존 출력 무시 |
| `--process_batch_size` | 4 | 한 번에 투영할 prompt 수 (파이프라인은 1) |
| `--micro_batch_size_for_grad_compute` | 2 | **함수 본문에서 미사용** |
| `--use_valid_responses` | off | `\boxed` 포함 응답만 남김 |
| `--offload_gradient` | off | fp32 gradient 버퍼를 CPU에 배치 |
| `--offload_ref_model` | off | **선언만 되고 참조되지 않음** |
| `--max_tokens_per_forward` | 80000 | 배치 패킹 토큰 예산 |
| `--model_id` | 0 | TRAK projector의 model id |
| `--block_size` | 128 | projector 블록 크기 |
| `--max_batch_size` | 8 | projector 최대 배치 |
| `--seed` | 0 | sparse 좌표 + projector 시드 |
| `--proj_dim` | `8192*4` = 32768 | 투영 후 차원 |
| `--sparse_dim` | `None` | 지정 시 그 개수 좌표만 사용 |
| `--loss_type` | `grpo` | `grpo` / `rft` |
| `--num_generations` | 5 | 샘플별 실제 응답 수로 덮어씀 (469행) |
| `--max_completion_length` | 2048 | |
| `--beta` | 0.001 | KL 계수 — **loss에서 미사용** |
| `--learning_rate` | 1e-6 | **미사용** |
| `--epsilon` | 0.2 | PPO 클립 폭 |
| `--mu` | 1 | **미사용** |
| `--cancel_ppo_clip` | off | 클리핑 해제 |
| `--reweight_group_adv` | off | 그룹 통계에 importance weighting |
| `--proj_note` | `""` | 비우면 다른 인자로 자동 조립 |
| `--debug` | off | 앞쪽 `--debug_num` 샘플만, 저장 생략 |
| `--debug_num` | 50 | |
| `--save_dir` | 없음 | `identity` 모드의 pkl 저장 위치 |

`parse_args`는 `model_name_or_path`와 `rollout_data_path`의 존재를 `assert`로 검사한다.

### 출력 경로 파생 (70~82행)

```python
proj_note = args.proj_note or f"{method}_seed{seed}_mid{model_id}_projdim{proj_dim}"
if cancel_ppo_clip and reweight_group_adv:
    proj_note += "_acg"                    # 두 플래그 동시 사용 시에만
if sparse_dim is not None:
    proj_note += f"_sparse{sparse_dim}"
output_path = rollout_data_path.replace(".json", f"_grad_{proj_note}.json")
```

`.replace(".json", ...)`가 `.jsonl.3`에 적용되면 `.jsonl` 안의 `.json`이 치환되어
`..._grad_<note>.jsonl.3`이 된다. shard 번호가 보존된다. 실행해 확인했다.

`_acg` 접미사는 두 플래그를 **동시에** 켤 때만 붙는다. `run_cropi.sh`는
`--cancel_ppo_clip`만 넘기므로 실제 산출물에는 붙지 않는다.

### `get_random_indices(total_dim, sparse_dim, seed)` (86행)

```python
g = torch.Generator(); g.manual_seed(seed)
random_indices = torch.randperm(total_dim, generator=g)[:sparse_dim]
```

CPU generator를 명시적으로 만들어 쓰므로 장치·프로세스와 무관하게 결정적이다.
모든 shard가 같은 `--seed`를 받으므로 좌표 집합이 동일하고, 라운드가 바뀌어도 같다.
이것이 라운드 간 gradient 비교 가능성의 근거다. 함수 앞부분의
`torch.manual_seed(seed)` / `torch.cuda.manual_seed_all(seed)`는 전역 상태도 함께
고정한다.

### `compute_gradient_single_sample` (109~301행)

한 prompt의 응답 전체에 대해 gradient를 누적한다. 흐름은 다음과 같다.

1. **모델 배정** (119행) — `rollout_model = ref_model if use_offline_responses else model`.
   `main`에서 항상 `use_offline_responses=True`로 호출되므로 behavior policy는 base 모델이다.

2. **토크나이즈** (132~139행) — `generate_completions(..., load_offline_generation=True)`로
   prompt와 오프라인 응답을 각각 토크나이즈해 이어 붙인다. `logits_to_keep`은 완성 길이다.

3. **그룹 통계** (146~158행)
   - `--reweight_group_adv` + 오프라인 응답: sequence 평균 log-prob 차이로
     `prob_ratio = exp(mean log pi_theta - mean log pi_base)`를 구하고,
     `rewards_mean = sum(r * w) / sum(w)`,
     `rewards_std = sqrt( sum((r - mean)^2 * w) / sum(w) )`로 가중 통계를 쓴다.
   - 그 외: `torch.std_mean(rewards_tensor)` (비가중).

4. **배치 분할** (164~188행) — 중첩 함수 `create_batches`.
   응답을 토큰 수 내림차순으로 정렬한 뒤,
   `max(현재 최대 길이, 새 길이) * (배치 크기 + 1) <= max_tokens` 를 만족하는 동안
   같은 배치에 넣는다. 패딩 낭비를 줄이는 그리디 빈 패킹이다.
   기본 예산은 80,000 토큰.

5. **누적 backward** (196~256행) — 배치마다 `generate_rollout_data`로 log-prob을 만들고
   `grpo_loss` 또는 `sft_loss`를 계산해 `loss.backward()`. gradient는 `model.zero_grad()`를
   중간에 호출하지 않으므로 자동 누적된다. `loss is None`인 배치는 건너뛴다
   (`sft_loss`가 양의 보상 응답이 없으면 `None`을 돌려준다).

6. **gradient 실체화** (259~294행)
   ```python
   param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
   _device = 'cpu' if args.offload_gradient else 'cuda'
   vectorized_grads = torch.zeros(param_count, dtype=torch.float32, device=_device)
   ```
   `named_parameters()` 순서대로 offset을 밀며 fp32로 채운다. 앞 5개 파라미터의
   gradient norm과 첫 5개 값을 디버그 출력한다.
   **sparse 인덱싱은 여기서 하지 않는다.** 전체 차원 fp32 벡터를 먼저 만든 뒤,
   호출부(`main`, 493~496행)에서 인덱싱한다. 7B급이면 이 버퍼만 30GB 규모다.

7. 반환값은 `(vectorized_grads, None, clipped_tokens, total_tokens)`.

### `main` (309~591행)

- 정책 모델과 참조 모델을 각각 `bfloat16`, `use_cache=False`로 로드하고 GPU로 옮긴다
  (313~320행). 두 모델이 동시에 상주한다.
- gradient checkpointing 활성화(316행).
- tokenizer는 `padding_side='left'`, `pad_token = eos_token`, config의
  `pad_token_id`/`eos_token_id`를 eos로 맞춘다(325~328행).
- `d_grad`를 전체 파라미터 수로 잡고, `--sparse_dim`이 있으면
  `sparse_dim < d_grad`를 assert 한 뒤 `d_grad = sparse_dim`으로 바꾼다(352~357행).
  이 값이 projector의 `grad_dim`이 된다.
- CUDA가 아니면 TRAK 계열 투영에서 `RuntimeError`를 던진다(361~362행). CPU 대체 경로는 없다.
- projector 생성(364~385행) — `CudaProjector(grad_dim, proj_dim, seed, proj_type,
  device, dtype=model.dtype, block_size, max_batch_size)`.
- **이어하기** (402~427행) — `--recompute`가 없고 출력 파일이 있으면, 각 줄의 `grad`를
  `check_grad_valid`로 검사해 유효한 것만 남겨 파일을 다시 쓰고 그 prompt들을 입력에서 제외한다.
  손상된 줄은 자동으로 버려진다.
- 배치 루프(440~588행)
  - `--use_valid_responses`면 `'\\boxed' in response`인 응답만 남긴다(456~464행).
  - 응답이 0개면 건너뛴다.
  - `training_config["num_generations"]`를 실제 응답 수로 갱신한다(469행).
  - gradient 계산 후 sparse 인덱싱, CPU 이동(493~498행).
  - `identity` 모드면 prompt·gradient(fp16)·토큰 통계를 pkl로 저장(505~513행).
  - 배치 투영(530~547행) — `torch.stack` → `fp16` → `cuda` → `proj.project(...)`.
    `identity` 모드는 526~529행에서 `NotImplementedError`를 던진다.
  - 저장(556~583행) — prompt, `grad`(파이썬 리스트), `clipped_tokens`, `total_tokens`를
    한 줄 JSON으로 append. NaN/Inf/전0이면 건너뛴다. `--debug`면 저장하지 않는다.

### 알려진 코드 냄새

- **루프 변수 섀도잉** — 바깥 배치 루프가 `for i in tqdm(range(num_batch))`,
  저장 루프가 `for i in range(len(batch))`로 같은 이름을 쓴다(440행, 556행).
  바깥 루프가 매 반복마다 이터레이터에서 값을 다시 바인딩하므로 실동작에는 문제가 없다.
  다만 `identity` 모드의 pkl 파일명 `f"{i}_{idx_sample}_grad.pkl"`은 섀도잉 이전에
  만들어지므로 배치 인덱스가 맞는다.
- 미사용 import — `random`, `math`, `torch.nn as nn`, `collections.abc.Sequence`.
  `copy`는 주석에서만 등장한다.
- `--offload_ref_model` 플래그는 선언만 되어 있고 사용처가 없다.
- 디버그 출력이 매우 많다. prompt마다 배치 수, 배치별 loss, GPU 메모리,
  gradient 앞 1000개 값까지 찍는다(491행). 대규모 실행에서는 로그 파일이 빠르게 커진다.
  `run_cropi.sh:333`이 shard별 로그 파일로 리다이렉트하는 이유다.

---

## 2. `cropi/utils/rl_utils.py` (397줄) — GRPO loss와 log-prob 유틸

`get_grad.py`가 쓰는 계산 커널을 모아 둔 모듈이다. 외부에서 이 모듈을 직접 실행하지 않는다.

| 함수 | 행 | 역할 |
|---|---:|---|
| `selective_log_softmax` | 5 | logits에서 실제 토큰의 log-prob만 gather |
| `compute_log_probs` | 24 | 모델 forward 후 마지막 `logits_to_keep` 토큰의 log-prob |
| `create_completion_mask` | 48 | 첫 EOS까지를 1로 표시하는 마스크 |
| `generate_completions` | 72 | 온라인 생성 또는 오프라인 응답 토크나이즈 |
| `generate_rollout_data` | 145 | GRPO 갱신에 필요한 텐서 묶음 구성 |
| `grpo_loss` | 216 | GRPO surrogate loss |
| `sft_loss` | 308 | RFT/REINFORCE 방식 loss (양의 보상 응답만) |
| `compute_score` | 362 | math-verify 기반 정답 판정 |
| `reward_fn_mathverify` | 378 | 배치 보상 계산 |

### `compute_log_probs` (24~46행)

```python
logits = model(input_ids, attention_mask).logits[:, :-1, :]
input_ids = input_ids[:, -logits_to_keep:]
logits    = logits[:, -logits_to_keep:, :]
return selective_log_softmax(logits, input_ids)
```

마지막 위치의 logits를 버리고(다음 토큰이 없으므로) 완성 구간만 남긴다.

### `create_completion_mask` (48~70행)

각 행에서 첫 EOS 위치를 찾아 그 위치까지(포함) 1을 준다. EOS가 없으면 전부 1이다.
`get_grad.py`가 `pad_token = eos_token`으로 설정하고 오프라인 응답을 오른쪽 패딩으로
토크나이즈하므로, 패딩 토큰이 곧 EOS가 되어 자동으로 마스크된다. 이 두 설정은
서로 의존한다.

### `generate_completions` (72~143행)

- 오프라인 모드에서 `offline_responses_list`가 `None`이 아니고 prompt 수와 길이가 같으며,
  첫 항목의 길이가 `num_generations`와 같은지 assert 한다.
- prompt는 왼쪽 패딩(`padding_side="left"`)으로 토크나이즈한 뒤
  `repeat_interleave(num_generations)`로 복제한다.
- 온라인 모드는 `model.generate(do_sample=True, temperature=1.0, ...)`를 쓴다.
  파이프라인에서는 이 경로가 사용되지 않는다(항상 오프라인).
- 오프라인 모드는 응답을 오른쪽 패딩으로 토크나이즈하고 `create_completion_mask`를 적용한다.
- 장치는 `cuda:0` 고정이다(102행). 멀티 GPU 배치는 프로세스 분리 +
  `CUDA_VISIBLE_DEVICES`로 처리하므로 각 프로세스에서 `cuda:0`이 자기 GPU를 가리킨다.

### `generate_rollout_data` (145~214행)

반환 딕셔너리 키: `input_ids`, `attention_mask`, `completion_mask`, `old_log_probs`,
`ref_log_probs`, `formatted_completions`, `repeated_prompts`, `repeated_answers`,
`logits_to_keep`, `batch_size`, `num_generations`, 그리고 샘플에 `rewards`가 있으면 `rewards`.

`old_log_probs = compute_log_probs(rollout_model, ...)`,
`ref_log_probs = compute_log_probs(ref_model, ...)` (188~189행).
`get_grad.py`의 호출 경로에서는 `rollout_model is ref_model`이므로 **같은 forward를
두 번 수행한다.** 게다가 `ref_log_probs`는 `grpo_loss`에서 쓰이지 않는다(4.4절 참고).
gradient 계산 시간에서 no-grad forward 한 번 분량이 낭비된다.

### `grpo_loss` (216~306행)

```
ratio       = exp(log pi_theta - old_log_probs)                # 토큰 단위
rewards     = rollout_data["rewards"] 또는 reward_function(...)
rewards     = rewards.view(batch_size, num_generations)
baseline    = 인자로 받은 값, 없으면 rewards.mean(dim=1)
std         = 인자로 받은 값, 없으면 rewards.std(dim=1)
advantages  = (rewards.view(-1) - baseline_expanded) / (std_expanded + 1e-4)

surr1 = ratio * advantages
surr2 = clamp(ratio, 1-eps, 1+eps) * advantages          # cancel_ppo_clip이 아니면
surrogate_loss = min(surr1, surr2)                       # 또는 surr1
clipped_tokens = ((surr2 < surr1) * completion_mask).sum()

per_token_loss = surrogate_loss                          # KL 항 주석 처리됨
loss = -mean over rows of ( sum(per_token_loss * mask, dim=1) / sum(mask, dim=1) )
```

- 안정화 상수는 표준편차 분모의 `1e-4`다.
- `cancel_ppo_clip`이면 `clipped_tokens = 0`으로 고정된다.
- `total_tokens = completion_mask.sum()`.
- **KL penalty는 301~302행에 주석으로 남아 있고 실행되지 않는다.**
  `beta` 인자(기본 0.01)와 `ref_log_probs`가 모두 미사용 상태다.
- 시퀀스별로 완성 토큰 평균을 낸 뒤 행 평균을 취한다. 길이가 긴 응답이 과도한 가중치를
  받지 않도록 하는 표준적인 처리다.

### `sft_loss` (308~354행)

보상이 양수인 응답만 골라 negative log-likelihood를 최소화한다(RFT/REINFORCE).
양의 보상이 하나도 없으면 `(None, avg_reward)`를 반환한다. 반환값이 2-튜플이라
`get_grad.py`의 `rft` 분기도 2개만 언패킹한다(234~240행). 이 경로에서는
`clipped_tokens`/`total_tokens`가 갱신되지 않고 0으로 남는다.

### 보상 함수 (356~397행)

`math_verify` import를 `try/except ImportError`로 감싸고, 실패 시 안내 문구만 출력한다
(356~360행). 이 경우 `compute_score` 호출 시 `NameError`가 난다. 다만
`get_grad.py` 경로에서는 롤아웃 JSONL에 `rewards`가 이미 들어 있어
`grpo_loss`가 `reward_function`을 호출하지 않으므로 실제로는 도달하지 않는다.

`compute_score(model_output, ground_truth)`는 정답을 `\boxed{...}`로 감싼 뒤
`math_metric(gold_extraction_target=(LatexExtractionConfig(),),
pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()))`로 검증한다.
예외는 삼키고 0.0을 반환한다.

---

## 3. `cropi/core/compute_inf_score.py` (215줄) — influence score

| 함수 | 행 | 역할 |
|---|---:|---|
| `parse_args` | 11 | CLI 인자 |
| `load_jsonl_grad_shards` | 33 | `<base>.0 ... <base>.N-1` shard를 읽어 텐서로 |
| `load_valid_prompt_strings` | 58 | `valid_qwen.parquet`의 사용자 발화 집합 |
| `build_valid_gradient_bank` | 64 | 검증셋별 평균 gradient 생성/캐시 |
| `check_tensor` | 124 | NaN/Inf/영행 검사 |
| `compute_scores` | 133 | cosine similarity 계산과 저장 |
| `main` | 209 | 진입점 |

### CLI 기본값

| 인자 | 기본값 |
|---|---|
| `--model_name` | `Qwen2.5-1.5B-Instruct` |
| `--proj_note` | `trak_norm_seed0_mid0_projdim32768` |
| `--num_parallel` | 8 |
| `--temperature` | 0.5 |
| `--n_samples` / `--n_samples_val` | 5 / 5 |
| `--seed` | 0 |
| `--use_sign` | off |
| `--valid_data_names` | `gsm8k,math,gaokao2023en,aime24,amc23,olympiadbench` |
| `--train_data_names` | `gsm8k,math` |
| `--ignore_valid_names` | `""` |
| `--max_valid_grads` | 100 |
| `--prompt_type` | `qwen25-math-cot` |
| `--valid_dpp` / `--n_valid_dpp_select` | off / 8 (호환용, 파일명에만 영향) |
| `--grad_feature_subroot` | `None` → `model_name` 사용 |

`--temperature`, `--n_samples`, `--n_samples_val`, `--prompt_type`, `--seed`는
**샘플링에 쓰이지 않는다.** 오직 gradient 파일명을 재조립하는 데만 쓰인다.
`get_popi_score.sh`가 `run_cropi.sh`에서 받은 값을 그대로 넘기므로 롤아웃 생성 때와
같은 값을 유지해야 파일을 찾는다.

### `load_jsonl_grad_shards` (33~55행)

- 없는 shard, 크기 0인 shard는 조용히 건너뛴다.
- `grad.abs().sum() < 1e-6`인 항목은 버린다.
- NaN/Inf가 있으면 `ValueError`로 즉시 중단한다.
- 반환은 `(prompts, grads)` 두 리스트.

### `build_valid_gradient_bank` (64~121행)

파일명 규칙:

```
검증 gradient  : valid_<prompt_type>_-1_seed<seed>_t<temp>_n<n_val>_s0_e-1_grad_<proj_note>.jsonl.<rank>
폴백           : valid_<prompt_type>_-1_seed<seed>_t<temp>_n<n_val>_log_probs_s0_e-1_grad_<proj_note>.jsonl.<rank>
캐시           : <data_root>/<model_name>/valid_grad_feature_<proj_note>_<valid_data_names><dpp>.json
```

첫 이름으로 못 찾으면 `_log_probs`가 들어간 폴백 이름으로 한 번 더 시도한다(96~99행).
상위 저장소의 산출물 이름과의 호환을 위한 장치다.

로드한 gradient 중 `valid_qwen.parquet`에 실제로 존재하는 prompt만 남기고(101행),
`--max_valid_grads > 0`이면 `torch.manual_seed(0)` 후 `randperm`으로 그 개수만 뽑는다
(107~111행). 시드는 `args.seed`가 아니라 **0으로 하드코딩**돼 있다.
그다음 `mean(dim=0)`으로 검증셋 하나당 벡터 하나를 만든다.

캐시가 존재하면 즉시 반환한다(79~86행). 캐시 파일명에는 필터링 전 원본
`args.valid_data_names` 문자열이 들어가고, 호출부에서
`valid_data_names = list(valid_name2grad_feature.keys())`로 목록을 덮어쓰므로
**`--ignore_valid_names`가 캐시 존재 시 무력화된다.**

### `compute_scores` (133~206행)

```
학습 gradient : train_<prompt_type>_-1_seed<seed>_t<temp>_n<n>_s0_e-1_grad_<proj_note>.jsonl.<rank>
```

학습 gradient가 하나도 없으면 `FileNotFoundError`를 던진다(155~156행).

핵심 계산(161~174행):

```python
valid_grad   = valid_name2grad_feature[valid_name].view(1, -1)
grad_feature_ = grad_features_tensor.sign() if use_sign else grad_features_tensor
valid_grad_   = valid_grad.sign()          if use_sign else valid_grad
cos_sims = F.cosine_similarity(grad_feature_, valid_grad_, dim=1)
```

브로드캐스팅으로 `(N, D)` 대 `(1, D)`의 cosine similarity를 한 번에 구한다.
`check_tensor`가 NaN/Inf/영행을 사전 검사한다.

저장물 2개(176~206행):

1. `train_valid_inf_score_<proj_note>_train_<train>_valid_<valid><sign><dpp>.json`
   — `{train_set: {prompt: {valid_name: score}}}` 밀집 형태.
   **`select.py`가 읽지 않는다.**
2. `train_valid_score_max_valid_inf_<proj_note>_train_<train>_valid_<valid><sign><dpp>.json`
   — `{train_set: {prompt: {"score": max값, "valid_name": argmax, "all_scores": {...}}}}`.
   이것이 선택 단계의 입력이다.

`run_cropi.sh:183-186`의 `score_path_for_model()`이 2번 파일의 경로를 그대로 재구성한다.

---

## 4. `cropi/core/select.py` (266줄) — 부분집합 선택

| 함수 | 행 | 역할 |
|---|---:|---|
| `parse_args` | 10 | CLI 인자 |
| `load_scores_from_path` | 34 | 점수 JSON 로드 |
| `load_prompts_from_raw_path` | 39 | parquet에서 사용자 발화 목록 |
| `stat_list` | 45 | 값별 개수 집계 |
| `build_train_raw_paths` | 52 | `train_qwen[_r1].parquet` 경로 조립 |
| `load_pass_rate_and_difficulty_maps` | 57 | 롤아웃에서 pass rate·난이도 계산 |
| `build_prompt_scores` | 82 | 선택 기준별 점수 딕셔너리 생성 |
| `select_prompts_valid_uniform` | 122 | 검증셋별 상위 목록 + reciprocal rank fusion |
| `save_selected_dataset` | 150 | 상위 비율 추출과 parquet/통계 저장 |
| `valid_prompt` | 191 | 행 필터 (중첩 함수) |
| `main` | 226 | 진입점 |

### CLI 기본값

| 인자 | 기본값 |
|---|---|
| `--score_method` | `inf` (파이프라인은 `inf_valid_uniform`) |
| `--select_ratio` | **0.22** (파이프라인은 0.1) |
| `--train_data_names` | `gsm8k,math` |
| `--valid_data_names` | `gsm8k,math,gaokao2023en,olympiadbench` |
| `--seed` | 0 |
| `--infer_note` | `qwen25-math-cot_-1_seed0_t0.5_n8_s0_e-1` |
| `--proj_note` | `trak_norm_seed0_mid0_projdim32768` |
| `--model_name` | `Qwen2.5-1.5B-Instruct` |
| `--num_parallel` | 8 (**미사용**) |
| `--load_from_cache` | off |
| `--i_iter` | `None` |

`main`에서 `random.seed(args.seed)`, `np.random.seed(args.seed)`를 호출한다(228~229행).

### `build_train_raw_paths` (52~54행)

```python
extra = "_r1" if "r1" in model_name.lower() else ""
f"{data_root}/{name}/train_qwen{extra}.parquet"
```

DeepSeek-R1 계열 모델은 별도 포맷 parquet(`train_qwen_r1.parquet`)를 쓴다는 규약이다.

### `load_pass_rate_and_difficulty_maps` (57~79행)

`score_method`에 `difficulty`가 없고 `inf`로 시작하지도 않으면 빈 맵을 반환한다.
그 외에는 `<data_root>/<name>/<model_name>/train_<infer_note>.jsonl`을 읽어

```
pass_rate(x)  = mean(rewards)
difficulty(x) = pass_rate * (1 - pass_rate)
```

를 계산한다. 난이도는 pass rate 0.5에서 최대(0.25), 0이나 1에서 0이다.
전부 맞히거나 전부 틀리는 prompt는 학습 신호가 없다는 GRPO의 성질을 그대로 반영한다.

### `build_prompt_scores` (82~119행)

| 조건 | 반환 점수 | note |
|---|---|---|
| `inf` | 점수 파일 그대로 | `<basename에서 train_valid_score_와 .json 제거>` |
| `startswith("inf_") and endswith("valid_uniform")` | 점수 파일 그대로 | 위 note + `_valid_uniform` |
| `random` | `random.uniform(0, 1)` | `random` |
| `"difficulty" in method` | 난이도 값, `random` 포함 시 난이도>0인 것만 `uniform(0,1)+1e-3` | `score_method` |
| 그 외 | — | `ValueError` |

`diversity`는 `choices`에 있으나 여기에 분기가 없어 `ValueError`가 난다.

### `select_prompts_valid_uniform` (122~147행)

```python
for valid_data_name in valid_data_names:
    prompt2score_valid = {p: d[p]["all_scores"][valid_data_name] for p in d}
    선택 = 상위 num_select개 prompt (내림차순)
    -> 캐시 JSON에 저장 (--load_from_cache면 읽어서 재사용)

merged[prompt][valid_data_name] = rank (1부터)
fused(prompt) = sum(1 / rank)
```

캐시 경로는
`<data_root>/<train>/<model_name>/train_<infer_note>_valid_uniform_selected_<valid>_n<num_select>_<score_note>.json`.

reciprocal rank fusion이므로 여러 검증셋에서 동시에 상위권인 prompt가 유리하다.
1위 하나만 있으면 1.0, 4개 검증셋에서 각각 5위면 4 × 0.2 = 0.8이다.

### `save_selected_dataset` (150~223행)

1. **note 조립** (151~162행)
   ```
   select_note = f"{score_note}_ratio{select_ratio}" + 모델 크기 접미사
   접미사: "1.5b" in name -> _1.5b / "7b" -> _7b / "9b" -> _9b / 그 외 -> _model
   ```
   소스에 `run_cropi.sh:model_size_suffix()`와 lockstep을 유지하라는 주석이 달려 있다.

2. **경로** (164~171행)
   ```
   기본 : <raw_path에서 .parquet -> _selected_<note>.parquet>
   i_iter가 있으면:
        <같은 디렉터리>/<model_name>/<파일명>_iter<i>.parquet
   통계 : 같은 이름의 _stat.json
   ```

3. **idempotent 종료** (172~174행) — parquet과 stat이 모두 있으면 아무것도 하지 않는다.

4. **개수 결정** (177~178행)
   ```
   num_select = int(len(train_qwen.parquet) * select_ratio)
   ```
   점수가 있는 prompt 수가 아니라 **원본 parquet 행 수**가 기준이다.
   점수 목록이 더 짧으면 그 길이로 줄인다(184~185행).

5. **선택** (183~194행) — 점수 내림차순 상위 `num_select`개의 prompt 문자열 집합을 만들고,
   parquet 행의 `prompt[1]["content"]`가 그 집합에 있는지로 필터링한다.
   선택 결과가 0행이면 `ValueError`.

6. **통계** (198~216행) — pass rate 분포, 난이도 분포, `data_source` 분포,
   max를 차지한 검증셋 분포를 `stat_list`로 집계해 저장한다.

### `main` (226~262행)

- 첫 prompt의 점수 항목이 딕셔너리인지 검사하고, `all_scores` 키가 있으면
  검증셋 목록을 그 키 목록으로 대체한다(243~249행). CLI의 `--valid_data_names`보다
  점수 파일 내용이 우선한다.
- `prompt2score = {prompt: float(item["score"])}`로 스칼라 점수 맵을 만들어 넘긴다.
  `inf_valid_uniform`인 경우 `save_selected_dataset` 안에서 이 값이 융합 점수로 교체된다.

---

## 5. `cropi/inference/generate_rollouts.py` (156줄) — 오프라인 롤아웃

`verl` 환경(vLLM 보유)에서 실행한다.

| 함수 | 행 | 역할 |
|---|---:|---|
| `parse_args` | 34 | CLI 인자 |
| `pick_reward` | 53 | `auto`면 `data_source`에 `mmlu` 포함 시 문자 보상 |
| `math_reward` | 60 | math-verify 판정, 실패 시 `\boxed` 정규식 폴백 |
| `load_prompts` | 82 | parquet에서 chat/user/gold/data_source 추출 |
| `already_done` | 96 | 출력에 응답이 있는 prompt 집합 |
| `main` | 110 | vLLM 생성과 append 저장 |

기본값: `--n 8`, `--temperature 0.5`, `--top_p 1.0`, `--max_tokens 2048`,
`--max_prompt_tokens 1024`, `--tp_size $RL_TP_SIZE`(없으면 1), `--gpu_mem 0.85`,
`--seed 0`, `--reward auto`, `--limit -1`.

핵심 규약:

- vLLM `max_model_len = max_prompt_tokens + max_tokens`(132행).
- 생성 입력은 `tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)`
  로 만든 문자열(136행). 즉 **모델은 chat template이 적용된 프롬프트를 본다.**
- 저장되는 `"prompt"` 값은 `chat[1]["content"]`, 즉 **템플릿 없는 사용자 발화**(146행).
  이 비대칭이 의도적이다. 조인 키는 원문이어야 parquet와 맞고, 생성 품질을 위해서는
  템플릿이 필요하다.
- gold는 `row["answer"]`가 없으면 `row["reward_model"]["ground_truth"]`(88~90행).
- append 모드로 열고 `flush()`를 매 줄 호출하므로(140~151행) 중간에 죽어도 남은 줄은 유효하다.
- `already_done`은 `responses`가 비어 있지 않은 줄만 완료로 본다.

`math_reward`의 폴백 경로(74~79행)는 `re.findall(r"\\boxed\{([^}]*)\}", response)`의
마지막 매치를 쓰고 콤마와 `$`를 제거해 문자열 비교한다. 중첩 중괄호를 처리하지 못하므로
`\boxed{\frac{1}{2}}` 같은 답은 `\frac{1`로 잘린다. math-verify가 설치돼 있으면
이 경로를 타지 않는다.

---

## 6. `cropi/rewards/choice.py` (33줄) — 4지선다 보상

| 함수 | 역할 |
|---|---|
| `extract_choice(text)` | 마지막 `\boxed{}`부터 역순으로 훑어 A~D 문자를 찾는다. 없으면 전체 텍스트를 대문자화해 `\b([ABCD])\b`의 마지막 매치 |
| `choice_reward(response, gold)` | 추출 문자 == gold(대문자·공백 제거)면 1.0, 아니면 0.0 |
| `compute_score(data_source, solution_str, ground_truth, extra_info)` | verl의 `custom_reward_function` 규약 진입점 |

세 곳에서 공유된다: 롤아웃 채점(`generate_rollouts.py`), RL 학습
(`custom_reward_function.path=<이 파일> .name=compute_score`), 평가(`eval_math.py`).
폴백 정규식은 추론 본문 중의 대문자 A~D도 잡을 수 있으므로, `\boxed{}` 없이 끝난 응답에서는
오탐이 가능하다.

---

## 7. `cropi/data_prep/prep_gsm8k.py` (157줄)

| 함수 | 역할 |
|---|---|
| `parse_args` | `--raw_dir`(기본 `$IT_DATASETS/gsm8k`), `--out_dir`(기본 `$DATA_ROOT/gsm8k`), `--data_source gsm8k`, `--n_valid 500`, `--seed 0`, `--overwrite` |
| `_read_any` | parquet / json / jsonl 자동 판별 로드 |
| `load_split` | 3단계 탐색: HF `load_from_disk` → 이름 glob → `main`/`socratic`/`.` 하위 |
| `get_question` | `question`/`problem`/`query`/`input`/`prompt` 순으로 탐색 |
| `get_answer` | `####` 뒤 값을 정답으로 추출, 콤마·`$` 제거 |
| `to_records` | 스키마 변환 |
| `main` | 셔플·분할·저장 |

시스템 프롬프트는
`"Please reason step by step, and put your final answer within \\boxed{}."` (25행).

출력 스키마(113~123행):

```json
{
  "data_source": "gsm8k",
  "prompt": [{"role":"system","content":"..."}, {"role":"user","content":"<질문>"}],
  "ability": "math",
  "reward_model": {"style": "rule", "ground_truth": "<정답>"},
  "answer": "<정답>",
  "extra_info": {"split": "train", "index": 0}
}
```

`reward_model`은 verl의 rule 기반 보상 매니저 규약이고, `answer`는 이 저장소 도구용
편의 필드다.

분할 규칙(143~146행):

```python
df_train = pd.DataFrame(train_rows).sample(frac=1.0, random_state=seed)
n_valid  = min(args.n_valid, max(1, len(df_train) // 10))
df_valid = df_train.iloc[:n_valid]
df_train = df_train.iloc[n_valid:]
df_test  = 공식 test split 전체
```

검증셋은 **train에서 잘라낸 hold-out**이며 test와 겹치지 않는다.
`n_valid`가 train의 10%로 상한이 걸리므로, train이 5,000행 미만이면 500보다 작아진다.
세 parquet가 모두 있으면 `--overwrite` 없이는 행 수만 출력하고 종료한다(134~137행).

---

## 8. `cropi/data_prep/prep_mmlu.py` (179줄)

GSM8K와 같은 스키마를 따르되 4지선다에 맞춘다.

시스템 프롬프트(25~27행):
`"Answer the following multiple choice question. Choose the single best option and put its letter (A, B, C, or D) within \\boxed{}."`

기본값: `--n_train 8000`, `--n_valid 500`, `--n_test 2000`, `--seed 0`.
`n_train`/`n_test`가 0 이하이면 전체를 쓴다.

| 함수 | 역할 |
|---|---|
| `find_split` | `load_from_disk` → `raw_dir`/`raw_dir/all`/`raw_dir/data`/`raw_dir/<name>`에서 parquet·jsonl·json 탐색 → 하위 디렉터리 통째 |
| `get_choices` | `choices` 리스트 또는 `A`/`B`/`C`/`D` 컬럼 |
| `get_gold_letter` | 정수·숫자 문자열이면 `"ABCD"[int(a)]`, 아니면 첫 글자 |
| `get_question` | `question`/`query`/`problem` |
| `to_records` | 본문에 `A. ...` ~ `D. ...`를 개행으로 붙인다. 선택지 2개 미만이거나 gold가 A~D가 아니면 행을 버린다 |
| `_sample` | `n > 0`이고 행이 더 많으면 무작위 추출 |

분할(156~170행)은 두 갈래다.

- `auxiliary_train`(또는 `train`)이 있으면: train = 그 split,
  valid = `validation`(없으면 test), test = `test`.
- 없으면: test split을 셔플해 앞에서 valid → test → 나머지 train 순으로 **서로 겹치지 않게**
  잘라 쓴다. 이 경우 `n_test`가 0 이하면 `len // 5`를 쓴다.

`ability`는 `"mcq"`, `ground_truth`는 정답 문자다.

---

## 9. `cropi/eval/eval_math.py` (140줄)

| 함수 | 역할 |
|---|---|
| `parse_args` | 인자 정의 |
| `_extract_pred` | 리포트 표시용 예측 문자열 추출 |
| `main` | vLLM 로드, greedy 생성, 채점, JSON 저장 |

기본값: `--max_tokens $RL_MAX_RESPONSE_LENGTH`(없으면 2048),
`--max_prompt_tokens 1024`, `--tp_size $RL_TP_SIZE`(없으면 1), `--gpu_mem 0.85`,
`--limit -1`, `--reward auto`.

디코딩은 `SamplingParams(n=1, temperature=0.0, max_tokens=...)` — greedy 1샘플(76행).
보상 함수는 `generate_rollouts.pick_reward`를 재사용하므로 학습·롤아웃과 동일하다(25행).

출력 JSON 구조(116~133행):

```json
{
  "tag": "...", "model": "...", "dataset": "...", "reward": "math_reward|choice_reward",
  "n": 1319, "correct": 900, "accuracy": 0.682,
  "created_at": "YYYY-MM-DD HH:MM:SS",
  "decode": {"temperature": 0.0, "max_tokens": 2048, "max_prompt_tokens": 1024},
  "length": {"mean_tokens": 231.4, "max_tokens": 2048, "truncated": 3},
  "examples": [{"idx":0,"gold":"...","pred":"...","correct":true,
                "resp_tokens":123,"truncated":false,"question":"...(200자)"}]
}
```

- `correct` 판정은 보상값 `>= 0.5`(109행).
- `truncated`는 vLLM의 `finish_reason == "length"`(102행).
- `_extract_pred`는 `choice_reward`일 때 `extract_choice`를 먼저 시도하고,
  아니면 마지막 `\boxed{([^}]*)}`를 쓴다. **표시 전용이며 정답 판정에는 관여하지 않는다.**
  중첩 중괄호를 처리하지 못하므로 표시된 값이 잘릴 수 있다(문서 주석에도 명시돼 있다).
- 출력 파일이 이미 있고 `--overwrite`가 없으면 내용을 출력하고 종료한다(59~61행).

---

## 10. `cropi/eval/make_report.py` (253줄)

두 arm(전체 데이터 / CROPI)의 요약 JSON을 읽어 한국어 Markdown 리포트를 만든다.
저장소에서 유일하게 한국어 산출물을 생성하는 모듈이다.

| 함수 | 역할 |
|---|---|
| `parse_args` | `--results-dir`, `--dataset` 필수. `--full-tag`(기본 `<ds>_full`), `--cropi-tag`(기본 `<ds>_cropi10`), `--steps`, `--rounds`, `--select-ratio`(기본 `"10"`), `--samples`(기본 4), `--out` |
| `load` | 없으면 `None` |
| `pct` | 소수 → `xx.xx%` |
| `clip` | 공백 정규화 후 110자 절단 |
| `align` | `idx` 기준 교집합에서 `both_ok`/`only_full`/`only_cropi`/`both_bad` 집계 |
| `cropi_desc` | 설정 설명 문자열 조립 |
| `render` | 리포트 본문 생성 |
| `dump_cases` | 사례 목록 출력 (중첩 함수) |
| `main` | 파일 로드, 렌더, 저장, 콘솔 요약 |

리포트 구성: 요약 → 실험 구성 → 정확도 표 → 응답 길이 → 두 방식이 갈린 문제 → 메모.

동작 규칙:

- 두 arm 중 하나만 있으면 그쪽만으로 리포트를 만들고 길이·오답 비교는 생략한다(118~123, 155~158행).
- 정확도 차이가 `0.0005` 미만이면 "사실상 같은 수준"으로 서술한다(108~109행).
- `only_cropi - only_full`을 순이득으로 보고 서술한다(189~195행).
- 마지막 "남겨두는 메모"에 greedy 1샘플이라 표본 분산이 반영되지 않았다는 점,
  표시된 답은 `\boxed{}`에서 뽑은 표시용이고 판정은 보상 함수가 한다는 점,
  두 arm이 같은 문항을 같은 순서로 풀었다는 점을 항상 명시한다(218~223행).

---

## 11. `cropi/utils/split_files.py` (46줄)

| 함수 | 역할 |
|---|---|
| `parse_args` | `--input`(Path), `--split_num`(int) |
| `split_jsonl` | N등분 후 `<input>.0` ... `<input>.{N-1}` 저장 |
| `main` | 진입점 |

`split_size = len(data) // split_num`이고 **마지막 shard가 나머지를 전부 가져간다**
(25~28행). 따라서 shard 크기가 균등하지 않을 수 있고, 마지막 shard가 최대
`split_num - 1`행만큼 더 크다. `split_num <= 0`이면 `ValueError`,
입력이 없으면 `FileNotFoundError`.

전체 파일을 메모리에 올린 뒤 쓰므로(19~20행) 대용량 롤아웃에서는 메모리를 소비한다.

---

## 12. `cropi/utils/model_merger.py` (194줄)

Apache-2.0 헤더가 붙은 verl(ByteDance) 유래 스크립트다.

| 함수 | 역할 |
|---|---|
| `merge_by_placement` | DTensor placement별 병합. replicate면 첫 텐서, shard면 해당 축으로 `cat`, partial이면 `NotImplementedError` |
| `main` | 체크포인트 병합과 HF 저장 |

동작:

1. `--local_dir`가 `huggingface`로 끝나면 assert 실패(42행).
2. `model_world_size_(\d+)_rank_0.pt` 정규식으로 world size를 알아낸다(48~53행).
3. rank 0을 로드해 첫 키의 값이 `DTensor`인지 확인한다. 아니면 **비샤딩 체크포인트**로 보고
   `<local_dir>/huggingface`의 config로 meta device 모델을 만들어 바로 저장하고 종료한다(60~82행).
4. DTensor면 `mesh_dim_names`가 `('fsdp',)`인지 assert 한다(91~93행).
   **FSDP + TP 조합은 `NotImplementedError`**(156~158행).
5. `ThreadPoolExecutor(max_workers=min(32, os.cpu_count()))`로 나머지 rank 파일을 병렬 로드(116~118행).
6. 키별로 `_local_tensor.bfloat16()`을 모아 placement에 따라 병합.
7. 아키텍처 문자열로 `AutoModelForTokenClassification` / `AutoModelForCausalLM` /
   `AutoModelForVision2Seq`를 고른다.
8. `torch.device('meta')`에서 config로 모델을 만들고 `to_empty(device='cpu')` 후
   `save_pretrained(hf_path, state_dict=state_dict)`.
9. `--hf_upload_path`가 있으면 `HfApi`로 업로드한다.

병합 시 `<local_dir>/huggingface` 디렉터리에 **이미 config가 있어야 한다**(62~63, 161~162행).
verl이 체크포인트를 저장할 때 함께 남기는 config를 재사용하는 구조다.

`run_cropi.sh:355-361`의 `export_actor_to_hf`가 이 스크립트를
`python <경로> --local_dir <ckpt>/global_step_<N>/actor`로 호출한다.

---

## 13. `cropi/scripts/run_cropi.sh` (556줄) — 오케스트레이터

### 모드

| 모드 | 동작 |
|---|---|
| `select-only` | `run_score_and_select(INITIAL_MODEL_NAME, 0)` — 기본값 |
| `rl-only` | `run_rl_round(0, BASE_MODEL_PATH, INITIAL_MODEL_NAME)` |
| `full` | 선택 → RL → (롤아웃 복사 + gradient 재계산) 반복 |
| `grad-only` | `compute_gradients_for_model(BASE_MODEL_PATH, INITIAL_MODEL_NAME)` |
| `baseline-full` | 선택 없이 `train_qwen.parquet` 전체로 GRPO |

인식되지 않는 첫 인자는 모드로 소비되지 않고 `select-only`로 폴백한다(54~57행).
`grad-only`와 `baseline-full`은 루트 README에 문서화돼 있지 않다.

### 위치 인자

```
$1 mode                (기본 select-only)
$2 data_root           (기본 <repo>/data)
$3 initial_model_name  (기본 Qwen2.5-1.5B-Instruct_curriculum)
```

### 환경 변수 기본값 (62~111행)

| 변수 | 기본값 | 용도 |
|---|---|---|
| `TRAIN_DATA_NAMES` | `gsm_math_dsr_test` | 학습 데이터셋(쉼표 구분) |
| `VALID_DATA_NAMES` | `gsm8k,math` | influence 목표 |
| `RL_VAL_DATA_NAMES` | `$VALID_DATA_NAMES` | verl 검증 파일 |
| `SELECT_RATIO` | `0.1` | 선택 비율 |
| `SCORE_METHOD` | `inf_valid_uniform` | 선택 기준 |
| `PROMPT_TYPE` | `qwen25-math-cot` | note 조립용 |
| `TEMPERATURE` | `0.5` | note 조립용 |
| `N_SAMPLES` / `N_SAMPLES_VAL` | `8` / `32` | 학습·검증 롤아웃 수 |
| `SEED` | `0` | |
| `NUM_PARALLEL` | `8` | shard 수 = GPU 수 |
| `NUM_RL_ROUNDS` | `2` | `full` 라운드 수 |
| `PROJECTION_METHOD` | `trak_norm` | |
| `PROJ_DIM` | `32768` | |
| `MODEL_ID` | `0` | |
| `SPARSE_DIM` | `15000000` | |
| `RL_PYTHON` | `python3` | verl 인터프리터 |
| `RL_WORKDIR` | `<repo>` | |
| `CKPT_ROOT` | `<repo>/checkpoints` | |
| `RL_PROJECT_NAME` | `cropi_rl` | |
| `RL_NUM_GPUS` | `8` | FSDP world size |
| `RL_TP_SIZE` | `2` | vLLM tensor parallel |
| `RL_GPU_MEMORY_UTILIZATION` | `0.6` | |
| `RL_N_SAMPLES` | `$N_SAMPLES` | rollout.n |
| `RL_TRAIN_BATCH_SIZE` | `128` | |
| `RL_PPO_MINI_BATCH_SIZE` | `128` | |
| `RL_PPO_MICRO_BATCH_SIZE_PER_GPU` | `16` | |
| `RL_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU` | `16` | |
| `RL_MAX_PROMPT_LENGTH` | `2048` | |
| `RL_MAX_RESPONSE_LENGTH` | `2048` | |
| `RL_TOTAL_TRAINING_STEPS` | `10` | 라운드당 스텝 |
| `RL_SAVE_FREQ` | `$RL_TOTAL_TRAINING_STEPS` | |
| `RL_TEST_FREQ` | `10` | |
| `RL_USE_WANDB` | `0` | |
| `RL_MAIN` | `verl.trainer.main_ppo` | |
| `CUSTOM_REWARD_PATH` / `_NAME` | `""` / `compute_score` | verl 커스텀 보상 |
| `DRY_RUN` | `0` | |
| `GRAD_PROCESS_BATCH_SIZE` | `1` | 333행에서 인라인 기본값 |

### 헬퍼 함수

| 함수 | 행 | 역할 |
|---|---:|---|
| `usage` | 15 | `-h`/`--help` 출력 |
| `log` / `die` | 119 / 123 | 로깅 |
| `run_cmd` | 128 | `DRY_RUN=1`이면 출력, 아니면 `eval` |
| `split_csv` | 136 | 쉼표 문자열을 줄 단위로 |
| `join_as_hydra_list` | 144 | Python 힙독으로 `['a','b']` 형태 조립 |
| `model_size_suffix` | 152 | `1.5b`/`7b`/`9b`/`model` |
| `score_note` | 167 | `max_valid_inf_<proj>_train_<t>_valid_<v>` |
| `select_note` | 171 | `<score_note>_valid_uniform_ratio<r>_<size>` |
| `selected_train_path` | 176 | 선택 parquet 경로 |
| `score_path_for_model` | 183 | 점수 JSON 경로 |
| `next_model_name` | 188 | `<base>_curriculum_<method>_step<N>_<i+1>` |
| `archive_selection_if_needed` | 196 | 안정 경로 산출물을 iter 경로로 복사 |
| `build_val_files_hydra` | 215 | 검증 parquet 목록(존재 확인 포함) |
| `build_train_files_hydra` | 251 | 선택 parquet 목록 |
| `run_score_and_select` | 262 | 점수 계산 + 선택 |
| `prepare_rollout_jsonls` | 280 | 롤아웃 JSONL 복사 |
| `compute_grad_for_split` | 308 | shard 분할 + GPU 병렬 get-grad |
| `compute_gradients_for_model` | 339 | train/valid 전체에 대해 위 함수 호출 |
| `export_actor_to_hf` | 355 | `model_merger.py` 호출 |
| `run_rl_round` | 363 | verl 학습 1라운드 |
| `full_pipeline` | 430 | 커리큘럼 루프 |
| `legacy_select_only` | 455 | select-only 경로 |
| `grad_only` | 461 | 라운드 0 gradient |
| `build_full_train_files_hydra` | 467 | 전체 parquet 목록 |
| `run_baseline_full` | 476 | 선택 없는 GRPO |

### `CROPI_RUN` 결정 (11~13행)

```bash
if [[ -z "${CROPI_RUN:-}" ]]; then
  if command -v uv >/dev/null 2>&1; then CROPI_RUN="uv run"; else CROPI_RUN=""; fi
fi
```

`uv`가 있으면 `uv run cropi-select ...`, 없으면 빈 문자열이라 활성화된 venv의 콘솔
스크립트를 직접 호출한다. `uv` 설치가 막힌 환경에서도 동작하게 하는 장치다.

### `compute_grad_for_split` (308~337행)

```bash
python cropi/utils/split_files.py --input <jsonl> --split_num $NUM_PARALLEL
for rank in 0..NUM_PARALLEL-1:
    gpu=$((rank % NUM_PARALLEL))       # 항등 -> rank == gpu
    CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $CROPI_RUN cropi-get-grad \
        --model_name_or_path <현재 정책> --base_model $BASE_MODEL_PATH \
        --rollout_data_path <shard> --projection_method $PROJECTION_METHOD \
        --proj_dim $PROJ_DIM --model_id $MODEL_ID --seed $SEED \
        --num_generations <N_SAMPLES 또는 N_SAMPLES_VAL> \
        --max_completion_length $RL_MAX_RESPONSE_LENGTH \
        --beta 0.001 --epsilon 0.2 --cancel_ppo_clip --offload_gradient \
        --process_batch_size ${GRAD_PROCESS_BATCH_SIZE:-1} --sparse_dim $SPARSE_DIM \
        > <shard>.grad.rank<rank>.log 2>&1 &
wait
```

주목할 점:

- `--proj_note`를 넘기지 않는다. Python이 인자로부터 재조립한다.
- `--reweight_group_adv`를 넘기지 않으므로 `_acg` 접미사는 생기지 않는다.
- `--beta 0.001`은 loss에서 쓰이지 않는다(2절 참고).
- 330~332행 주석이 `--offload_gradient`가 필수인 이유를 설명한다.
  9B 모델의 fp32 gradient가 약 36GB라 정책·참조 모델과 함께 80GB GPU에서 OOM이 난다.

### `run_rl_round` (363~428행)

verl `main_ppo`에 넘기는 고정 플래그(가변 값 제외):

```
algorithm.adv_estimator=grpo
data.filter_overlong_prompts=True
data.truncation='error'
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.model.use_remove_padding=True
+actor_rollout_ref.model.override_config._attn_implementation=eager
actor_rollout_ref.actor.use_kl_loss=True
actor_rollout_ref.actor.kl_loss_coef=0.001
actor_rollout_ref.actor.kl_loss_type=low_var_kl
actor_rollout_ref.actor.entropy_coeff=0.001
actor_rollout_ref.model.enable_gradient_checkpointing=True
actor_rollout_ref.actor.fsdp_config.param_offload=False
actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
++actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
actor_rollout_ref.rollout.name=vllm
actor_rollout_ref.ref.fsdp_config.param_offload=True
algorithm.kl_ctrl.kl_coef=0.001
trainer.critic_warmup=0
trainer.nnodes=1
```

`model_dtype`에 `++`를 쓰는 이유는 Hydra 설정에 없는 키를 강제로 추가하기 위해서다
(커밋 이력의 "fix verl Hydra model_dtype (+ -> ++)" 참고).
`_attn_implementation=eager`는 `+`로 추가한다.

학습이 끝나면 `export_actor_to_hf "<ckpt_dir>/global_step_<RL_TOTAL_TRAINING_STEPS>/actor"`를
호출한다(427행). 즉 마지막 스텝의 체크포인트가 반드시 저장돼 있어야 하며,
`RL_SAVE_FREQ`의 기본값이 `RL_TOTAL_TRAINING_STEPS`인 것은 이 때문이다.

`run_baseline_full`(476~534행)은 같은 플래그 집합을 쓰되 `train_files`가
`train_qwen.parquet` 전체이고 실험 이름이 `${BASELINE_EXP_NAME:-full}`이다.
따라서 두 arm은 데이터 외 모든 RL 하이퍼파라미터가 동일하다.

### `build_val_files_hydra` (215~249행)

`DRY_RUN=1`일 때는 존재 확인 없이 `test_qwen_split_valid.parquet` 경로만 출력하고,
실제 실행에서는 `test_qwen_split_valid.parquet` → `valid_qwen.parquet` 순으로 찾아
없으면 `SystemExit`으로 중단한다. `prep_*.py`는 `valid_qwen.parquet`을 만들므로
이 저장소의 데이터 준비 경로에서는 두 번째 후보가 쓰인다.

---

## 14. `cropi/scripts/get_popi_score.sh` (46줄)

위치 인자 11개를 받아 `cropi-compute-inf-score`에 전달한다.

```
$1 DATA_ROOT   $2 MODEL_NAME  $3 PROJ_NOTE  $4 TRAIN_DATA_NAMES  $5 VALID_DATA_NAMES
$6 PROMPT_TYPE $7 TEMPERATURE $8 N_SAMPLES  $9 N_SAMPLES_VAL     ${10} SEED  ${11} NUM_PARALLEL
```

`CROPI_RUN` 결정 로직은 `run_cropi.sh`와 동일하다. `--use_sign`,
`--ignore_valid_names`, `--max_valid_grads`, `--grad_feature_subroot`는 전달하지 않으므로
파이프라인에서는 항상 기본값(각각 off, 빈 문자열, 100, `model_name`)이 쓰인다.

---

## 15. `cropi/inference/infer_*.sh` (각 47줄)

외부 Qwen2.5-Math 평가 스크립트(`math_eval_save_logprob.py`)를 감싸는 래퍼다.
`MATH_EVAL_ENTRYPOINT`로 경로를 지정하지 않으면 오류로 종료한다.
`generate_rollouts.py`가 도입되면서 대체됐고, **현재 파이프라인 스크립트는 이 둘을
호출하지 않는다**(참조처는 `SETUP.md` 설명뿐).

- `infer_trainset.sh` — `SPLIT`(기본 `sample_200`)에 `_0` ~ `_{N_SPLIT-1}`(기본 10)을 붙여
  데이터셋별로 반복 실행한다.
- `infer_validset.sh` — `SPLIT`(기본 `valid`)로 `gsm8k,gaokao2023en,olympiadbench`,
  `math`, `aime24,amc23` 세 묶음을 순차 실행한다.

둘 다 `--use_vllm --save_log_probs --save_outputs --overwrite`,
`--top_p 1 --start 0 --end -1`을 넘긴다.

---

## 16. `cropi/scripts/run_qwen2.5_gsm_math_dsr_rl.sh` (177줄) — 미사용

상위 저장소 유래 RL 스크립트로 **어디에서도 참조되지 않는다**(`grep` 0건).
위치 인자 7개(`select_note`, `i_iter`, `iteration_steps`, `MODEL_PATH`,
`model_shorthand`, `score_method`, `CKPT_ROOT`)를 받는다.

특징과 문제점:

- 데이터 경로가 `./data/...`로 하드코딩돼 있고 6개 수학 벤치마크의
  `test_qwen_split_valid.parquet`를 가정한다.
- `VLLM_ATTENTION_BACKEND=XFORMERS`, `CUDA_LAUNCH_BLOCKING=1`, `NCCL_DEBUG=INFO`를 export 한다.
  `CUDA_LAUNCH_BLOCKING=1`은 디버그용이며 성능을 크게 떨어뜨린다.
- `MODEL_PATH` 문자열 매칭으로 모델 약칭을 정하고, 7B는 `max_response_len=4096`,
  R1 계열은 8192 + `use_dynamic_bsz=True`로 바꾼다.
- `trainer.n_gpus_per_node=8` 고정.
- `TARGET_STEP=$((iteration_steps*(i_iter+1)))` — 라운드가 누적 스텝을 이어받는 구조다.
  `run_cropi.sh`의 라운드별 독립 학습과 다르다.
- **130~136행이 깨져 있다.** 방금 `mkdir -p`로 만든 디렉터리에서
  `latest_checkpointed_iteration.txt`를 `cat` 하므로 첫 실행에서 파일이 없고,
  이어지는 `[[ ${LAST_STEP} -ge ${TARGET_STEP} ]]`가 빈 값으로 평가된다. 또한
  최상위 스코프의 `return 0`은 `bash script.sh`로 실행하면 함수 밖 `return` 오류가 난다
  (`source`해야 의도대로 동작한다). `set -e`가 없어 스크립트는 계속 진행한다.

---

## 17. `scripts/` — 환경 구성 레이어

### 17.1 `vm_compat.sh` (135줄) — 핀 매트릭스의 단일 출처

| 함수 | 역할 |
|---|---|
| `cropi_detect_vm_profile` | `nvidia-smi` 이름으로 `h100`/`a100`/`generic` 판정 (h100·h200·hopper·gh200 매칭) |
| `cropi_detect_driver_cuda` | `nvidia-smi` 출력에서 `CUDA Version:` 파싱 |
| `cropi_version_ge` | `sort -V` 기반 버전 비교 |
| `cropi_cuda_redist_default` | 프로파일·드라이버별 CUDA redist 버전 결정 |
| `cropi_apply_vm_compat` | 모든 핀 변수를 `${VAR:-...}`로 채움 |
| `cropi_print_vm_compat` | 현재 매트릭스 출력 |

내보내는 값:

```
TORCH_CUDA_ARCH_LIST   h100 -> 9.0,  a100 -> 8.0,  generic -> 8.0
CUDA_REDIST_VER        h100 -> 드라이버 CUDA >= 12.4면 12.4.0, 아니면 12.2.2
                       a100 -> 12.2.2 고정
CROPI_TORCH_SPEC       torch==2.4.0   @ https://download.pytorch.org/whl/cu124
TRAKER_SPEC            traker==0.3.2
VERL_TORCH_SPEC        torch==2.6.0   @ https://download.pytorch.org/whl/cu124
VLLM_PIP_SPEC          vllm==0.8.5
VERL_PIP_SPEC          verl==0.4.1
TENSORDICT_SPEC        tensordict==0.6.2
TORCH_SPEC/TORCH_INDEX/VLLM_SPEC   install_venv.sh 호환용 별칭
CROPI_COMPAT_MATRIX    classic-verl0.4-vllm0.8-cu124
```

직접 실행하면(`bash scripts/vm_compat.sh print|env`) 매트릭스를 출력하거나
`export -p` 결과를 필터링해 보여 준다.

### 17.2 `setup_env.sh` (196줄) — 기본 환경

`source` 전용이다. 주요 export:

| 변수 | 기본값 |
|---|---|
| `GROUP_VOLUME` | `/group-volume` |
| `CROPI_USER` | `$USER` |
| `CROPI_REPO` | 이 체크아웃 경로 |
| `CROPI_WORK` | `$GROUP_VOLUME/$CROPI_USER/cropi` |
| `CROPI_VENV` / `VERL_VENV` | `$CROPI_WORK/venvs/{cropi,verl}` |
| `UV_PROJECT_ENVIRONMENT` | `$CROPI_VENV` |
| `RL_PYTHON` | `$VERL_VENV/bin/python` |
| `CROPI_PY` | `3.11` |
| `DATA_ROOT` | `$CROPI_WORK/data` |
| `MODELS_DIR` | `$CROPI_WORK/models` |
| `BASE_MODEL_PATH` | `$MODELS_DIR/Qwen2.5-1.5B-Instruct` |
| `HFID_BASE_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `CKPT_ROOT` | `$CROPI_WORK/checkpoints` |
| `HF_HOME` / `HF_HUB_CACHE` / `HF_DATASETS_CACHE` / `UV_CACHE_DIR` | `$CROPI_WORK/cache/...` |
| `RL_NUM_GPUS` | 감지된 GPU 수(실패 시 2) |
| `RL_TP_SIZE` | 1 |
| `NUM_PARALLEL` | 2 |
| `RL_GPU_MEMORY_UTILIZATION` | 0.6 |
| `RL_PPO_MICRO_BATCH_SIZE_PER_GPU` | 4 |
| `RL_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU` | 4 |
| `RL_USE_WANDB` | 0 |
| `TOKENIZERS_PARALLELISM` | false |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` |

추가 동작:

- `$HOME/.local/bin`을 `PATH`에 넣는다(uv 설치 위치).
- 출력 디렉터리를 `mkdir -p`로 만들고, `$CROPI_WORK`에 쓰기 프로브를 던져
  `CROPI_WORK_WRITABLE`을 0/1로 설정한다(110~116행).
- `cropi_activate` 함수를 정의하고 bash면 `export -f` 한다.
- 존재하지 않는 경로를 **경고만** 하고 셸을 종료하지 않는다(138~179행).
- 이 스크립트는 `PROMPT_TYPE`, `TEMPERATURE`, `N_SAMPLES`, `N_SAMPLES_VAL`, `SEED`,
  `SELECT_RATIO`, `SCORE_METHOD`, `NUM_RL_ROUNDS`, `RL_TOTAL_TRAINING_STEPS`,
  `IT_DATASETS`, `RESULTS_DIR`을 **export 하지 않는다.** 이 값들은 하드웨어 프로파일
  스크립트가 채운다. `run_gsm8k.sh`/`run_mmlu.sh`가 `set -u` 아래에서 이 변수들을
  참조하므로, 프로파일 스크립트 없이 `setup_env.sh`만 source 하면 실행되지 않는다.

### 17.3 `setup_env_a100.sh` (156줄) / `setup_env_h100.sh` (137줄)

구조가 동일하다. 프로파일 고유 값을 export 한 뒤 마지막에 `setup_env.sh`를 source 한다.

공통 동작:

- 이전 프로파일과 다르면 관련 변수를 `unset` 해 교차 오염을 막는다(a100 18~23행, h100 14~19행).
- `vm_compat.sh`를 source 하고 `cropi_apply_vm_compat` 호출.
- `$IT_DATASETS/gsm8k`가 없으면 몇 개 후보 루트를 훑고, 그래도 없으면
  `find $GROUP_VOLUME -maxdepth 3 -iname gsm8k`로 탐색한다.
- `$BASE_MODEL_PATH`가 없으면 `MODEL_GLOB`(기본 `*qwen2.5*7b*`)로 자동 탐색한다.
- `CUDA_HOME`을 `/usr/local/cuda*` → `$CROPI_WORK/venvs/cuda12_home` → `which nvcc` 순으로 찾고,
  찾으면 `PATH`/`LD_LIBRARY_PATH`를 갱신한다. 없으면 경고만 한다.

프로파일 차이:

| 항목 | a100 | h100 |
|---|---|---|
| GPU 수 인자 | `2\|4\|8`, 기본 4 | `1\|2\|4\|8`, 인자 없으면 `nvidia-smi` 자동 감지(폴백 8) |
| `CROPI_WORK` 기본 | `$GROUP_VOLUME/<user>/cropi` 계열 | `$GROUP_VOLUME/$CROPI_USER/cropi-h100` (별도 작업 공간) |
| `RL_TP_SIZE` | 2 | 1 |
| `RL_GPU_MEMORY_UTILIZATION` | 0.6 | 0.72 |
| micro batch (ppo / log_prob) | 8 / 8 | 16 / 16 |
| `TORCH_CUDA_ARCH_LIST` | 8.0 | 9.0 |

공통 실험 기본값(양쪽 동일):

```
PROMPT_TYPE=qwen25-math-cot   TEMPERATURE=0.5   SEED=0
N_SAMPLES=8                   N_SAMPLES_VAL=8   (run_cropi.sh 기본 32와 다름)
SELECT_RATIO=0.1              SCORE_METHOD=inf_valid_uniform
NUM_RL_ROUNDS=3               PROJECTION_METHOD=trak_norm
PROJ_DIM=32768                SPARSE_DIM=15000000
RL_MAX_PROMPT_LENGTH=1024     RL_MAX_RESPONSE_LENGTH=2048
RL_TOTAL_TRAINING_STEPS=60    RL_TRAIN_BATCH_SIZE=128   RL_PPO_MINI_BATCH_SIZE=128
NUM_PARALLEL=RL_NUM_GPUS=GPU 수
```

`N_SAMPLES_VAL=8` 옆에 "paper 32; 8 for 9B memory"라는 주석이 달려 있다.
`RL_MAX_PROMPT_LENGTH`도 `run_cropi.sh` 기본값 2048이 아니라 1024다.

`setup_env_a100.sh`의 헤더 주석은 모델을 `Qwen3.5-9B`로 적었지만 실제 기본값은
`Qwen2.5-7B-Instruct`다(65행). 주석이 갱신되지 않았다.

### 17.4 `install.sh` (127줄) / `install_venv.sh` (116줄)

같은 두 환경을 만들되 패키지 관리자가 다르다.

| | `install.sh` | `install_venv.sh` |
|---|---|---|
| 관리자 | `uv` (없으면 curl 설치 → pip 폴백) | 시스템 `python3 -m venv` + pip |
| 용도 | 일반 클라우드 VM | `astral.sh` 접근이 막힌 환경 |
| 사전 검사 | `CROPI_WORK_WRITABLE == 1` 요구 | 없음 |
| 인터프리터 지정 | `CROPI_PY`(기본 3.11), `VERL_PY`(기본 3.11) | `PYTHON_BIN`(기본 `python3`) |

cropi 환경 설치 순서(둘 다 동일):

```
1) torch (CROPI_TORCH_SPEC=torch==2.4.0, index=cu124)
2) pip install -e <repo>
3) numpy pandas pyarrow tqdm "transformers<5" math-verify tabulate
   (install.sh는 huggingface_hub[cli]도 추가)
4) --no-deps traker==0.3.2
5) fast_jl --no-build-isolation --no-deps
   - SKIP_FAST_JL=1이면 건너뜀
   - nvcc가 없으면 경고만 하고 setup_cuda_venv.sh로 미룸
6) python -m compileall <repo>/cropi
```

verl 환경 설치 순서(둘 다 동일, **순서가 중요**):

```
torch==2.6.0 (cu124)  ->  vllm==0.8.5  ->  verl==0.4.1  ->  tensordict==0.6.2
```

`install_venv.sh`는 마지막에 torch의 CUDA major가 12인지 확인하고, 아니면
`--force-reinstall --no-deps`로 cu124 torch를 되돌린다(98~101행). 드라이버가
CUDA 12.2까지만 지원하는 노드에서 의존성 해석기가 cu13 torch를 끌어오는 문제를 막는 장치다.

### 17.5 `setup_cuda_venv.sh` (138줄)

시스템 CUDA toolkit이 없는 노드에서 `fast_jl`을 빌드하기 위해 CUDA_HOME을 조립한다.

1. cropi venv 활성화 후 torch의 CUDA 버전을 출력한다.
2. `CUDA_VER=${CUDA_REDIST_VER:-12.2.2}`로 NVIDIA redist 매니페스트
   `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_<ver>.json`를 받는다.
3. **`cuda_nvcc`와 `cuda_cudart` 두 컴포넌트만** 내려받아 푼다(50~56행).
   `cuda_cccl`을 제외하는 이유가 주석에 있다. libcu++의 `<cstdlib>`/`<cmath>`가
   시스템 C++ 헤더를 가려 컴파일이 깨진다.
4. 각 `*-archive/{bin,include,lib,nvvm}`을 하나의 `$CROPI_WORK/venvs/cuda12_home`으로 병합한다.
5. cropi venv의 pip `nvidia-*` 컴포넌트에서 include/lib을 추가 병합한다.
   단 cccl은 `nv/`, `cuda/`, `thrust/`, `cub/` **네임스페이스 하위 트리만** 가져온다
   (`cuda_fp16.h`가 `<nv/target>`을 필요로 하기 때문).
6. `lib64` 심볼릭 링크를 만들고 `CUDA_HOME`/`PATH`/`LD_LIBRARY_PATH`를 설정한다.
7. `nvcc --version`의 major가 12인지 확인한다.
8. `TORCH_CUDA_ARCH_LIST`(a100 8.0 / h100 9.0)로
   `pip install fast_jl --no-build-isolation --no-deps --force-reinstall --no-cache-dir`.
   `--no-deps`가 없으면 `--force-reinstall`이 torch까지 재설치해 버린다는 주석이 있다.
   실패 시 빌드 로그에서 오류 행만 추려 출력한다.
9. 검증: `CudaProjector(grad_dim=4096, proj_dim=512, ...)`로 `(4, 4096)` 입력을 투영해
   `(4, 512)`가 나오는지 확인한다. **`proj_dim`은 512의 배수여야 한다**는 주석이 달려 있다.

매 실행마다 `$DL`과 `$CH`를 `rm -rf` 하므로 idempotent하다(42행).

### 17.6 `repair_vm_libs.sh` (131줄)

```
bash scripts/repair_vm_libs.sh [a100|h100|generic] [cropi|verl|all]
```

첫 인자가 프로파일이면 소비하고 해당 `setup_env_*.sh`를 source 한다.

- `repair_cropi` — pip 업그레이드 → torch 강제 재설치 → `-e .` → 부가 패키지 →
  `--no-deps` traker 강제 재설치 → nvcc가 있으면 fast_jl 재빌드 → `compileall` →
  버전 리포트.
- `repair_verl` — torch → vllm → verl → tensordict를 순서대로 `--force-reinstall`,
  마지막에 `--no-deps`로 torch를 다시 고정한 뒤 CUDA major가 12가 아니면
  `SystemExit`으로 중단한다.

`python_version_report`는 `torch, vllm, verl, tensordict, transformers, traker, fast_jl`의
버전을 한 줄씩 출력한다.

### 17.7 `preflight.sh` (137줄)

읽기 전용 점검이다. `set -uo pipefail`(에러 시 중단하지 않음).

점검 항목:

1. `$IT_DATASETS/gsm8k`, `$IT_DATASETS/mmlu`, `$BASE_MODEL_PATH` 존재
2. `$CROPI_WORK` 쓰기 가능 여부
3. `nvidia-smi` GPU 목록과 **`NUM_PARALLEL == GPU 수`** 검사 (40~41행)
4. 호환 매트릭스 출력(프로파일, 드라이버 CUDA, redist, arch, torch/verl 스펙)
5. 원본 데이터셋 디렉터리 내용 나열
6. 모델 config 점검 — architectures, model_type, max_position_embeddings,
   safetensors shard 수, chat template에 `<think>`/`thinking`/`enable_thinking`/`reasoning`
   마커가 있는지(있으면 응답 길이를 늘리라고 안내), eos_token_id
7. cropi venv에서 `AutoConfig.from_pretrained` 성공 여부 + `traker`/`fast_jl` import
8. `$RL_PYTHON`에서 `verl`/`vllm`/`transformers`/`torch` 버전과 CUDA 가용성

`IT_DATASETS`, `BASE_MODEL_PATH`, `CROPI_WORK`가 없으면 즉시 실패한다(11~13행).
헤더 주석은 `Qwen3.5-9B`를 언급하지만 실제 대상은 `$BASE_MODEL_PATH`가 가리키는 모델이다.

### 17.8 `run_gsm8k.sh` (124줄) / `run_mmlu.sh` (116줄)

7개 phase로 구성된 end-to-end 실험 러너다. `PHASES` 환경 변수로 부분 실행할 수 있고,
모든 phase가 skip-if-done이다.

| phase | 동작 |
|---|---|
| `preflight` | `scripts/preflight.sh` (실패해도 계속) |
| `prep` | `prep_gsm8k.py` 또는 `prep_mmlu.py` |
| `baseline` | `run_cropi.sh baseline-full` — Arm A, `TOTAL_STEPS` 스텝 |
| `rollout` | `generate_rollouts.py` × 2 (train / valid) |
| `grad` | `run_cropi.sh grad-only` — 라운드 0 gradient |
| `cropi` | `run_cropi.sh full` — Arm B, 라운드당 `TOTAL_STEPS / NUM_RL_ROUNDS` 스텝 |
| `eval` | `eval_math.py` × 2 (두 체크포인트) |
| `compare` | `make_report.py` |

스텝 예산 계산(34~36행):

```bash
TOTAL_STEPS=${RL_TOTAL_TRAINING_STEPS:-60}
CROPI_PER_ROUND=$(( TOTAL_STEPS / NUM_RL_ROUNDS ))     # 60 / 3 = 20
[[ ${CROPI_PER_ROUND} -ge 1 ]] || CROPI_PER_ROUND=1
```

체크포인트 경로(47~49행):

```
BASELINE_CKPT = $CKPT_ROOT/$RL_PROJECT_NAME/full/global_step_$TOTAL_STEPS/actor/huggingface
CROPI_CKPT    = $CKPT_ROOT/$RL_PROJECT_NAME/iter$((NUM_RL_ROUNDS-1))/global_step_$CROPI_PER_ROUND/actor/huggingface
```

`RL_PROJECT_NAME`을 데이터셋 이름으로 덮어쓰므로 gsm8k와 mmlu 결과가 섞이지 않는다.

`run_mmlu.sh`의 차이점은 세 가지다.

1. `CUSTOM_REWARD_PATH=<repo>/cropi/rewards/choice.py`,
   `CUSTOM_REWARD_NAME=compute_score`를 export 해 verl RL에도 문자 일치 보상을 쓴다(28~29행).
2. 롤아웃과 평가에 `--reward choice`를 명시한다.
3. 전처리가 `prep_mmlu.py`다.

두 스크립트 모두 시작 시 `DATA_ROOT`, `BASE_MODEL_PATH`, `RL_PYTHON`이 없으면
`: "${VAR:?...}"`로 즉시 중단한다.

---

## 18. 의존 관계

### 모듈 간 import

```
cropi/eval/eval_math.py
    └── cropi.inference.generate_rollouts  (math_reward, pick_reward)
            └── cropi.rewards.choice        (choice_reward, --reward choice일 때 지연 import)

cropi/core/get_grad.py
    └── cropi.utils.rl_utils  (grpo_loss, sft_loss, generate_rollout_data,
                               reward_fn_mathverify, generate_completions, compute_log_probs)
    └── trak.projectors       (CudaProjector, ProjectionType)  -> fast_jl (CUDA 확장)

cropi/core/compute_inf_score.py    torch, pandas만 사용 (내부 import 없음)
cropi/core/select.py               numpy, pandas만 사용 (내부 import 없음)
cropi/eval/make_report.py          표준 라이브러리만 사용
cropi/utils/split_files.py         표준 라이브러리만 사용
cropi/utils/model_merger.py        torch.distributed._tensor, transformers
cropi/data_prep/*.py               pandas (+ HF 디렉터리일 때만 datasets 지연 import)
cropi/rewards/choice.py            re만 사용 (의존 없음)
```

`cropi/rewards/choice.py`가 외부 의존이 전혀 없다는 점이 중요하다. verl이
`custom_reward_function.path`로 이 파일을 직접 로드하므로, verl 환경에 이 저장소가
설치돼 있지 않아도 동작한다.

### 스크립트 호출 관계

```
scripts/run_gsm8k.sh  /  scripts/run_mmlu.sh
  ├── scripts/preflight.sh ── scripts/vm_compat.sh
  ├── python cropi/data_prep/prep_{gsm8k,mmlu}.py
  ├── $RL_PYTHON cropi/inference/generate_rollouts.py
  ├── cropi/scripts/run_cropi.sh {baseline-full, grad-only, full}
  │     ├── cropi/scripts/get_popi_score.sh ── cropi-compute-inf-score
  │     ├── cropi-select
  │     ├── python cropi/utils/split_files.py
  │     ├── cropi-get-grad          (NUM_PARALLEL개 병렬)
  │     ├── $RL_PYTHON -m verl.trainer.main_ppo
  │     └── python cropi/utils/model_merger.py
  ├── $RL_PYTHON cropi/eval/eval_math.py
  └── $RL_PYTHON cropi/eval/make_report.py

scripts/setup_env_{a100,h100}.sh ── scripts/vm_compat.sh
                                 └── scripts/setup_env.sh
scripts/install.sh      ── setup_env.sh + vm_compat.sh
scripts/install_venv.sh ── setup_env.sh + vm_compat.sh
scripts/setup_cuda_venv.sh ── vm_compat.sh
scripts/repair_vm_libs.sh  ── setup_env*.sh + vm_compat.sh
```

인터프리터 경계에 유의한다. `prep_*.py`, `split_files.py`, `model_merger.py`,
`join_as_hydra_list`의 힙독은 **`python`**(활성화된 cropi venv)으로,
`generate_rollouts.py`, `eval_math.py`, `make_report.py`, verl은 **`$RL_PYTHON`**으로,
`cropi-*` 콘솔 스크립트는 **`$CROPI_RUN`**으로 실행된다.

### 외부 패키지

| 패키지 | 사용처 | 환경 |
|---|---|---|
| `torch` | get_grad, compute_inf_score, model_merger, rl_utils | 양쪽 |
| `transformers` | get_grad, eval_math, generate_rollouts, model_merger | 양쪽 |
| `traker` + `fast_jl` | get_grad의 `CudaProjector` | cropi |
| `math_verify` | rl_utils, generate_rollouts | 양쪽 |
| `pandas` / `pyarrow` | 전 parquet 입출력 | 양쪽 |
| `numpy` | get_grad, select | cropi |
| `tqdm` | get_grad, compute_inf_score | cropi |
| `vllm` | generate_rollouts, eval_math | verl |
| `verl` | RL 학습 | verl |
| `datasets` | prep_*.py의 HF 디렉터리 경로 (지연 import) | cropi |
| `huggingface_hub` | model_merger의 `--hf_upload_path` (지연 import) | cropi |

---

## 19. 결함·주의 목록 (실측 요약)

| 구분 | 위치 | 내용 |
|---|---|---|
| 미구현 | `select.py:17, 82-119` | `--score_method diversity`가 choices에 있으나 분기가 없어 `ValueError` |
| 미구현 | `get_grad.py:526-529` | `--projection_method identity`가 배치 투영 단계에서 `NotImplementedError` |
| 논리 오류 | `select.py:90 vs 180` | `inf_acg_valid_uniform`이 note에는 `_valid_uniform`을 붙이지만 융합은 하지 않음 |
| 논리 오류 | `compute_inf_score.py:75, 142-143` | 캐시가 있으면 `--ignore_valid_names`가 무시됨 |
| 사양 불일치 | `rl_utils.py:301-303` | KL penalty 주석 처리. `--beta`와 `ref_log_probs` 미사용 |
| 중복 연산 | `rl_utils.py:188-189` | 오프라인 경로에서 `rollout_model is ref_model`이라 동일 forward 2회 |
| 형식 불일치 | `generate_rollouts.py:136` vs `rl_utils.py:103` | 롤아웃은 chat template 적용, gradient는 원문 토크나이즈 |
| 무효 인자 | `get_grad.py:35, 111` | `--micro_batch_size_for_grad_compute`가 함수 본문에서 미사용 |
| 무효 인자 | `get_grad.py:37` | `--offload_ref_model` 참조처 없음 |
| 무효 인자 | `get_grad.py:55, 57, 343-348` | `--learning_rate`, `--mu`, `num_iterations` 미사용 |
| 무효 인자 | `select.py:28` | `--num_parallel` 미사용 |
| 무효 인자 | `compute_inf_score.py:23-24` | `--valid_dpp`, `--n_valid_dpp_select`는 파일명에만 영향 |
| 미사용 함수 | `get_grad.py:101` | `get_vectorized_grads` 호출처 없음 |
| 미사용 파일 | `cropi/scripts/run_qwen2.5_gsm_math_dsr_rl.sh` | 참조 0건 + 최상위 `return 0` |
| 미사용 파일 | `cropi/inference/infer_*.sh` | 파이프라인에서 호출하지 않음 (외부 도구 래퍼) |
| 미사용 산출물 | `compute_inf_score.py:176-184` | 밀집 점수 JSON을 `select.py`가 읽지 않음 |
| 미사용 항목 | `pyproject.toml` | `cropi-split-jsonl`, `cropi-merge-checkpoint` 콘솔 스크립트를 셸이 쓰지 않음 |
| 미사용 import | `get_grad.py:3, 6, 11, 12` | `nn`, `random`, `math`, `Sequence` |
| 결합 위험 | `select.py:154-162` ↔ `run_cropi.sh:152-174` | 모델 크기 접미사·note 규약을 양쪽에서 각자 조립 |
| 결합 위험 | `run_cropi.sh:171-174` | `_valid_uniform`이 하드코딩되어 `SCORE_METHOD` 변경 시 경로 불일치 |
| 표기 민감성 | `select_ratio` | `0.10` 등으로 쓰면 Python(`0.1`)과 셸(`0.10`)의 파일명이 어긋남 |
| 하드코딩 | `compute_inf_score.py:108` | 검증 gradient 추출 시드가 `args.seed`가 아닌 0 |
| 정규식 한계 | `eval_math.py:53`, `generate_rollouts.py:77` | `\\boxed\{([^}]*)\}`가 중첩 중괄호 처리 불가 |
| 문서 스테일 | `README.md` | `data_prep`/`eval`/`rewards` 누락, 모드 5개 중 3개만 기재 |
| 문서 스테일 | `cropi/README.md` | `uv run` 전용이라고 적었으나 `CROPI_RUN` 폴백 존재 |
| 문서 스테일 | `setup_env_a100.sh`, `preflight.sh` 헤더 | `Qwen3.5-9B` 언급, 실제 기본값은 `Qwen2.5-7B-Instruct` |
| 일관성 | `cropi/inference/` | 유일하게 `__init__.py`가 없음 (namespace package로 동작) |
| 테스트 부재 | 저장소 전체 | 테스트 파일 0건, `.pytest_cache`의 수집 결과가 `[]` |

# 261204 — Dropbox `LWM-Spectro-Data` (v1) 재현 파이프라인

- Status: **DONE — L2 재현 검증 완료 (Post-report 참조)**. Pre-report 승인 2026-12-04, 구현 승인 2026-12-05.
- Branch: `repro/dropbox-v1` (base `67243db`, 2025-09-23)
- Target: **L3 (bit-exact) if possible, otherwise ≥ L2** (연구자 결정, 2026-12-04)

---

## 1. Context

### 1.1 왜 필요한가
HF model card (`wi-lab/lwm-spectro`) 는 Dropbox `LWM-Spectro-Data` 를 공식 dataset 으로 안내하지만,
그 데이터를 만든 생성 코드는 어디에도 공개돼 있지 않다. `github.com/namhyunk/lwm-spectro-data` HEAD (2025-12)
는 생성 이후 TX 경로가 바뀌어 Dropbox 데이터와 **같은 분포를 만들지 못한다** (§1.3).
목표: Dropbox 파일과 일치하는 데이터를 다시 만드는 파이프라인 + 앞으로는 bit-exact 재현 가능한 생성기.

### 1.2 Dropbox 데이터 사실 (2026-12-04 확인, rclone remote `db:`)

| 항목 | 값 |
|---|---|
| 위치 | `db:LWM-Spectro-Data/` — `city_{0..19}_*`, `deepmimo_cache/`, `092225/` (expert ckpt), `lwm-spectro-data-main/` (HEAD 코드 사본) |
| 경로 | `<city>/<std>/<mod>/<rate>/SNR<x>dB/<mob>/win384_ovlp288/6160samples/512FFT/<YYYY-MM-DD_HH-MM-SS>/spectrograms/spectrogram_6160samples_512FFT.pkl` |
| pkl | `{'spectrograms': float32 (1000,128,128) dB, 'configuration': dict, 'statistics': {mean,std,min,max}}` |
| configuration | `sample_rate=30.72e6, nperseg=384, noverlap=288, fft_size=512, signal_length=6160, freq_bins=time_bins=128` |
| city_0 | 462 files = 22 MCS × (7 SNR × 3 mob), 30.28 GB, 중복 없음 |
| city_0 생성 시각 | 단일 프로세스: WiFi 09-23 18:46:59 → LTE 21:50 → 5G 09-24 02:24 |
| min 값 | -120.0 = `10*log10(1e-12)` (dB floor) |
| deepmimo_cache | sha256 == git LFS oid @ `bee8f4a` (예: city_0 `5c32edac…`) → 채널 입력 동일 |

샘플 통계 (city_0, QPSK 1/2, SNR10, static; 재현 비교 기준값):

| std | mean (dB) | std (dB) | max (dB) |
|---|---|---|---|
| WiFi | -106.888 | 8.506 | -76.840 |
| LTE | -105.573 | 8.417 | -79.554 |
| 5G | -103.051 | 6.423 | -77.904 |

### 1.3 생성 코드 특정

```
e11173d 09-23 17:49  "Add scenario tracking"     ← 이전엔 모든 도시가 city_1_losangeles 채널 (버그)
9f6ef4e 18:30, 321e832 18:42                       (plot_spectrogram.py 만 변경)
  ── city_0 첫 파일 저장 18:46:59 ──
67243db 19:00        scenario None → raise         (출력 영향 없음)
65bd966 11-06        notebook 추가만 (core 동일)
04b4ee8 11-07 …      TX 변경 시작                   ← 이후 코드는 Dropbox 와 다른 분포
```

HEAD 와의 출력-영향 차이 (생성 이후 변경):

| 파일 | 생성 당시 (`67243db`) | HEAD (`17b635a`) |
|---|---|---|
| `signal_generator.py` | `default_scale = 0.5` | `1.0` |
| `signal_generator.py` | `sequence_length = max(payload*2, 500000)` | `max(…, 10000)` + coded-bit 재계산 |
| `transmitter.py` | `packed_to_unpacked_bb(1, LSB)`, head 없음 | `(bits_per_symbol, LSB)` + `blocks.head`, repeat source |

생성 당시 의존성 (`pyproject.toml @ 67243db`): `neoradium @ v0.2.0`, `deepmimo==4.0.0b10`, `sionna>=1.1.0`,
`tensorflow-cpu>=2.14`, GNU Radio (conda). 생성 머신: Windows WSL 워크스테이션 추정
(`paths.py` 의 `/mnt/d/Namhyun/lwm_data`, ckpt tensorboard host `EN4202688`).

---

## 2. 이전 시도 / 가설 상태

### 2.1 이전 시도
- 이 repo 에 progress log 없음 (첫 기록). 관련 근거 파일:
  - `/scratch/namhyunk/lwm_spectro_dropbox/` — Dropbox mirror (다운로드 진행 중)
  - `/scratch/namhyunk/deepsense_assets/models/weights/lwm-spectro/demo_data.pt` — per-sample z-scored, raw dB 비교 불가

### 2.2 가설

| ID | 가설 | 상태 | 근거 |
|---|---|---|---|
| H1 | Dropbox city_0 는 `e11173d…67243db` core 로 생성 | **검증중 (강한 증거)** | §1.3 timeline, configuration dict 일치 |
| H2 | 기존 Dropbox 파일과 L3 (bit-exact) 재현은 불가능 | **채택** | (a) `TdlChannel(seed=None)` → NeoRadium v0.2.0 전역 PCG64 (OS entropy), `tdl.py:786,863` SoS 위상; (b) `hash(str/tuple)` seed (`receiver_pipeline.py:453,474`, `signal_generator.py:332`), PYTHONHASHSEED 미고정 |
| H3 | 고정 env + `67243db` core + 동일 deepmimo_cache → Dropbox 와 통계적으로 구분 불가 (L2) | 검증중 | — |
| H4 | 20개 도시 모두 `e11173d` 이후 생성 (LA 채널 버그 없음) | **채택 (20/20, 전체 mirror)** | [[analyze/261204_city_timeline.py]] run 2: 9,240 파일, 도시당 462 완전; 프로세스 A(0–4) B(6–14) C(5,15–18) D(19, 10-08) |
| H5 | 원 실행은 09-19 이전 코드가 만든 `channel_coding_cache` 를 재사용 (짧은 coded bits → TX 주기적 tile) | **채택** (A1b PASS 3/3) | (a) 캐시 없으면 5G rate<0.75 결정적 crash; (b) city_0 MCS 경계 저장 간격 50–108 s ≈ MCS 내부 59 s (긴 coding 은 >10 min) — [[analyze/261204_coding_cache_h5.py]] |

---

## 3. Plan

### Step 0 — 환경 (승인 2026-12-04)
- 명세: [[env/repro_dropbox_v1.yml]] → `/scratch/namhyunk/envs/lwm-spectro-gen` (conda/pip cache 도 /scratch).

| 패키지 | 버전 | 근거 |
|---|---|---|
| python | 3.11 | 당시 README / install |
| neoradium | v0.2.0 (git tag) | `pyproject.toml @ 67243db` 고정 |
| deepmimo | 4.0.0b10 | 동일 (고정) |
| sionna / sionna-rt | 1.1.0 | `>=1.1.0`; repo 시작 (08-30) 시점 최신 (1.2.0 은 09-19 릴리스) |
| numpy | 1.26.4 | sionna 1.1.0 이 `numpy<2.0` 요구 |
| tensorflow-cpu | ≤ 2.20.0 | 2025-09 시점 최신 범위 (encoder 출력은 결정적 → 버전 영향 없음) |
| scipy / matplotlib | 1.16.1 / 3.10.6 | 2025-09-01 시점 최신 |
| gnuradio | 3.10.12.0 (conda-forge) | 2025-02 릴리스; 이후 빌드는 의존성 rebuild 뿐 |

- HF repo `requirements.txt` (torch/sklearn/… 하한만) 는 모델 측 의존성 — 생성기 의존성 (gnuradio, sionna,
  tensorflow, neoradium, commpy) 을 포함하지 않아 버전 고정 근거로 쓰지 않음. A4 (MoE 비교) env 에만 해당.
- 잔여 불확실성: 원 생성 머신 (`EN4202688`, WSL) 의 실제 설치 버전. 결과가 L2 를 통과하면 무시 가능.
- **`EN4202688` 접근 불가 (연구자 확인, 2026-12-04)** → 원본 `channel_coding_cache/` 와 재구축 캐시의 sha256 비교
  (TX 부분 L3 검증) 불가. 재구축 캐시의 정당성은 코드 경로 추론 (`b057a5a` 의 `2048 × bits_per_symbol` PRBS 입력,
  `sionna_channel_coding.py` 는 `1d25e42` 이후 불변) + A1b/A3/A4 통계 일치로만 뒷받침됨.
  5G rate ≥ 0.75 등 CommPy fallback 이 `np.random` parity 를 쓰는 경로가 있다면 그 비트는 원본과 다를 수 있음 (분포는 동일).

### Step 1 — Analyze (iterate)
| # | script (예정) | 질문 | 판단 기준 |
|---|---|---|---|
| A1 | `analyze/261204_smoke_regen_vs_dropbox.py` | 1 condition (city_0 WiFi QPSK 1/2 SNR10 static) 재생성 → Dropbox 와 비교 | configuration 동일, mean/std 가 §1.2 표와 ±0.5 dB 이내 |
| A2 | `analyze/261204_seed_band.py` | 같은 condition 을 seed K=5 로 생성 → 자연 변동 폭 | replicate 간 Δmean, Δstd, PSD profile |
| A3 | `analyze/261204_city0_sweep.py` | city_0 전체 462 condition 비교 | §4 L2 기준 |
| A4 | `analyze/261204_moe_downstream.py` | 공개 `moe_checkpoint.pth` 로 원본 vs 재생성 예측 | tech 정확도 차이 ≤ 1%p |
| A5 | `analyze/261204_city_timeline.py` | 20개 도시 생성 시각 vs 커밋 | H4 판정 |

### Step 2 — Implement (분석 결론 반영, 2026-12-04 갱신)
1. **v1 coding cache builder** (`tools/build_v1_coding_cache.py`): `b057a5a` 로직 (PRBS 앞 `2048 × bits_per_symbol`
   비트 → `SionnaChannelCoding`) 을 현 브랜치에 이식. 검증: A1b 캐시와 coded bits 동일 (sha256 / array equality).
   파이프라인은 v1 모드에서 캐시가 없으면 **자동 생성 후 사용** (더 이상 숨은 상태에 의존하지 않음).
2. **결정적 seed (L3-forward)**: `hash()` 3곳 → `md5` 기반 stable seed; TDL 에 `deterministic_seed` 전달;
   NumPy/NeoRadium 전역 RNG 고정. seed 는 pkl 옆 `manifest.json` 에 기록 (pkl schema 는 Dropbox 와 동일 유지).
   → 결정적 버전도 L2 유지되는지 소규모 재검증 필요 (RNG stream 이 바뀌므로).
3. **CLI**: `--cities` (기본 20개) `--standards` `--mcs` `--snr` `--mobility` `--out` `--deepmimo-cache` `--seed`
   `--timestamp` `--workers` (std×MCS 단위 병렬). 원 루프 순서/출력 경로/pkl schema 유지.
4. **`tools/compare_with_dropbox.py`**: A3 비교 로직을 도구화 (임의 subset L1/L2 판정).
5. **tests**: MCS 이름 매핑, v1 캐시 일치, 동일 seed → byte-identical (소규모), configuration dict == Dropbox 샘플.
6. **README**: Dropbox v1 재현 방법, env, H5 설명, 알려진 한계 (L3 불가, 5G coding 버그는 v1 충실성 위해 유지·문서화).
- 5G `apply_5g_coding` 버그는 v1 모드에서는 수정하지 않음 (캐시 경로로 우회되므로 출력 무관) — 별도 이슈로 기록.

### Step 2 실행 기록 (2026-12-05, 승인: 계획 / deterministic 기본 + `--legacy-random` / 타 도시 검증은 Step 3)

| 파일 | 변경 |
|---|---|
| `core/seeding.py` (신규) | `SeedPolicy` (deterministic: md5 기반 / legacy: 원 `hash()` + 비시드 TDL), 키 구조 원본 유지 (noise seed 는 SNR·mobility 공유, 채널 선택은 도시만) |
| `core/v1_coding_cache.py` (신규) | `b057a5a` coding 로직 이식, 캐시 생성/검증 (불일치 시 raise) |
| `core/receiver_pipeline.py` | `GenerationConfig` + `generate_unit` (도시×표준×MCS 단위, spawn 병렬) + CLI; **샘플별 계산 불변**; TDL seed 전달; shape / NaN gate; `manifest.json`; `DatasetGenerator` 생성 제거 (출력 무관) |
| `core/signal_generator.py` | coding 캐시 경로 설정 가능, coding seed ← policy, `default_prbs_path()` (repo 경로 fallback) |
| `core/paths.py`, `core/deepmimo_neoradium_integration.py` | deepmimo / coding 캐시 경로 env (`LS_DEEPMIMO_CACHE_DIR`, `LS_CODING_CACHE_DIR`), 기본값 원본과 동일 |
| `tools/compare_with_dropbox.py` (신규) | L1/L2 판정 도구 (A3 기준, σ pooled per city×std×SNR×mob) |
| `tests/test_repro_v1.py` (신규) | 15 tests |
| `analyze/261204_{smoke_regen_vs_dropbox,city0_sweep}.py` | 리팩터 후에도 재실행 가능하도록 원본 소스를 `git show 67243db:` 로 읽게 수정 (결과/결론 불변) |
| `README.md`, `env/*` | 재현 절차 절 추가, pytest 추가, lock 갱신 |

Integrity gates:
- Import: PASS (gen env).
- v1 캐시: legacy / deterministic 모두 **22/22 항목이 A1b (b057a5a 빌드) 캐시와 동일** → coding 은 seed 무관 결정적 → v1 TX 는 bit 고정.
- 결정성: CLI 동일 seed 2회 → pkl sha256 동일 (`d68aa4ef…`); TDL seed 를 넘겨도 enhanced 경로·파라미터 (numPaths, dopplerShift) 동일 → 채널 모델 불변.
- Test: `pytest tests/test_repro_v1.py` **15 passed** (615 s; 경고 14 = matplotlib/pyparsing deprecation).

### Step 3 검증

| # | 내용 | 결과 |
|---|---|---|
| V-a | 새 CLI (deterministic, seed 0/1/2, `--workers 7` × 3) 로 city_0 462 조건 → `tools/compare_with_dropbox.py` | **PASS** — L1 100%; \|Δmean\|≤0.5 dB 100% (max 0.153); freq corr 100%; \|z_mean\|<3 97.6%, \|z_std\|<3 98.9%; KS≤null p99 100%. 표준별 Δmean 평균 WiFi −0.0013 / LTE −0.0029 / 5G +0.0045 dB; deterministic 재생성 vs A3 (legacy 메커니즘) 재생성 평균차 +0.0001 dB → seed 방식 변경이 분포를 바꾸지 않음. (z 평균 −0.126 은 σ 가 매우 작은 SNR −5/0 dB 에서 0.001 dB 수준 차이가 증폭된 것.) 출력: `/scratch/namhyunk/lwm_spectro_repro/verify/compare_city0/` |
| V-b | city_8 (프로세스 B), city_17 (C), city_19 (D, 10-08 생성) × {QPSK 1/2, QAM64 3/4, 5G QAM256 3/4} × 21 조건, seed 0/1 (K=2) | **FAIL (사전 기준)** — L1 100%, \|Δmean\| max 0.146 / 0.138 / 0.117 dB, freq corr 100%, KS≤null 100/100/98% 는 통과; **\|z_mean\|<3 94.6 / 94.6 / 84.4%, \|z_std\|<3 93.2 / 91.8 / 91.2%** (z sd 2.19 / 1.81 / 3.00). K=2 × 그룹당 2–3 MCS → σ 자유도 2–3 → z ~ t(2..3) 의심 |
| V-b′ | [[analyze/261205_multicity_vb.py]]: σ 대안 (S1 3도시 pooled, S2 city_0 K=3 차용), \|Δ\| 분포 vs city_0, offset | **사전 기준 (S2) 으로 3도시 모두 "REAL MISMATCH?"** (S2 \|z\|<3 ≈ 88–90%). 그러나 S1 96–98% 통과, \|Δmean\| 중앙값/p95 = city_0 의 0.42–1.45×, 최대 offset ≤ 0.014 dB; city_17 은 Δ 가 city_0 보다 작은데 S2 실패 → S2 전제 (σ 도시 간 이전 가능) 위배 의심. → **INVESTIGATE FURTHER** |
| V-b2 | 같은 subset 에 seed 2/3/4 추가 → 도시별 K=5 (자체 σ, 8–12 dof) | **PASS 3/3** — city_8: \|z_mean\|<3 99.3%, \|z_std\|<3 96.6%, z sd 1.01, KS 100%, max\|Δ\| 0.139 dB; city_17: 99.3 / 100%, z sd 0.93, KS 100%, 0.084 dB; city_19: 100 / 98.6%, z sd 0.99, KS 99.3%, 0.083 dB → V-b 실패는 K=2 σ 추정 artifact. **생성 프로세스 A–D 전부 L2 재현 확인.** 판정 기준 (실행 전 고정): `tools/compare_with_dropbox.py` 기준 그대로 (L1 100%, \|Δmean\|≤0.5 dB 100%, freq corr 100%, \|z_mean\|,\|z_std\|<3 ≥ 95%, KS≤null p99 ≥ 95%) 를 도시별로 충족하면 PASS. 하나라도 FAIL 이면 해당 도시는 v1 재현 대상에서 "미확인" 으로 문서화하고 원인 조사 |

**부수 발견 — Dropbox `092225/` 안의 spectrogram (범위 밖, 기록만)**: 모델 폴더 `092225/` 에 city_0/1/2 × 462 = 1,386 개의
spectrogram 이 별도로 있음 (생성 2025-09-22 20:18 – 09-23 17:14). `e11173d` (09-23 17:49, 도시별 채널 수정) **이전** 생성 →
세 도시 모두 LA 채널일 가능성; nperseg 384 / 30.72 MHz 설정은 git 에 09-22 23:32 (`39a26e1`) 에야 커밋 → 당시 미커밋 작업트리
코드 (fftshift 추가 `08650f9` 09-23 00:26 이전일 수 있음). 같은 폴더 expert 모델 (09-23/24 학습) 의 학습 데이터로 추정.
전체 목록: [[docs/data/dropbox_listing_full_20261205.txt]] (10,730 파일, 649 GiB; release 9,240 + 092225 1,386 + 기타).

### Step 3 — Verify
- L1/L2 (§4), L3-forward: 같은 seed 로 2회 생성 → 모든 파일 sha256 동일.

### Iteration log (analyze 진행 중)

| # | 내용 | 결과 |
|---|---|---|
| Step 0 | env 생성 → Import gate | 1차 FAIL: `tensorflow-cpu` + sionna 가 끌어온 `tensorflow 2.22` 충돌 (`undefined symbol`) → `tensorflow==2.20.0` 단일화. 2차: `DEEPMIMO_AVAILABLE False` (deepmimo 4.0.0b10 의 미선언 `pandas`) → 이 상태면 `DeepMIMOChannelExtractor` 가 raise → `pandas==2.3.2` 추가. 최종 PASS. lock: [[env/repro_dropbox_v1.lock.txt]] |
| A5 | 도시별 생성 시각 (부분 listing) | 18/20 도시 post-fix. cities 0–4 단일 프로세스 순차 (~8 h/city), city_6/7 병렬 프로세스, city_19 는 10-08~09 생성 |
| A1 | 원 코드 무수정 재생성 (캐시 없음) | **UNEXPECTED**: 5G QPSK 1/2 3/3 replicate crash — `apply_5g_coding` filler 음수 (`seg_k+24 > 8192`, `valid_k=8192`). WiFi/LTE 는 ~3M bit coding 에 >10 min |
| A1b/H5 | 09-19 이전 코드 (`b057a5a`) 로 캐시 재구축 후 재생성 (K=3) | **PASS 3/3**. 캐시 22개 (4,096–22,293 coded bits, `(tf EagerTensor, float)` 로 pickle). WiFi Δmean +0.015 dB, LTE +0.015, 5G −0.017; freq corr ≥ 0.9992; KS(DB↔regen) 0.027–0.063 ≈ KS(regen↔regen) 0.020–0.049 → **H5 채택** |
| A3 | city_0 462 조건 × K=3 (worker = std×MCS, 원 루프 순서 유지) | **PASS** — L1 462/462; \|Δmean\|≤0.5 dB 100% (max 0.143); \|z_mean\|<3 99.4%, \|z_std\|<3 98.9%; freq corr≥0.99 100%; KS≤null 99.8%. 표준별 Δmean 평균 ≤ 0.006 dB (편향 없음). \|z\|≥3 은 SNR25 에 몰림 = SNR 별 분산 차이 (부호 혼재), robust z₂ 97.8%/98.9% — [[analyze/261204_city0_sweep.py]] |
| A4 | 공개 MoE ckpt (router top-1 + snr_mobility 14-class) 로 DB vs R0 vs R1 | **PASS** — router tech acc DB 99.957% / R0 99.963% / R1 99.971%; task acc DB 94.20% / R0 94.13% / R1 94.09%; TVD(DB,R0) ≤ null p99 99.6% — [[analyze/261204_moe_downstream.py]] |

### 분석 결론 (Step 1, 2026-12-04)

**Dropbox v1 = `67243db` core + 고정 env + Dropbox `deepmimo_cache` + 09-19 이전 코드 (`b057a5a`) 가 만든
`channel_coding_cache`.** 이 조합으로 재생성한 city_0 (462 조건) 은 Dropbox 와 통계적으로 구분 불가 (A3) 하고,
공개 MoE 모델도 구분하지 못함 (A4). → **기존 파일 기준 L2 달성 가능 확인.** L3 (기존 파일) 불가 (H2).

잔여 확인 사항 (Step 3 verify 에서):
- 다른 도시: 특히 city_19 (10-08 생성, 2주 후 — 미커밋 작업트리 변경 가능성), 병렬 프로세스 B (city_6/7…), city_8/9 (생성 시각 미확인).
- A2 (seed band) 는 A3 의 K=3 replicate 로 대체 (σ pooled per group).

부수 발견 (HF repo `wi-lab/lwm-spectro`, 별건):
- `mixture/train_embedding_router.py` 가 `mixture.train_top1_router` 를 import 하지만 파일은 `MoE/train_top1_router.py` 에만 있음 → README Quickstart `from mixture.train_embedding_router import MoEPredictor` 가 그대로는 실패할 수 있음.
- `moe_checkpoint.pth` 의 expert 경로가 학습 머신 절대경로 (`/home/namhyunk/lwm-spectro/models/{LTE,WiFi,5G}_models/lwm_epoch0_val0.0.pth`) → `experts/*.pth` 로 symlink 해야 로드됨 (`tmp_agent4/spectro_shadow2` 에서 우회).
- 분석 스크립트 주의: 캐시 pickle 을 먼저 unpickle 하면 pip TF 가 `/lib64/libstdc++` 를 로드 → 이후 `scipy.stats` import 실패 (GLIBCXX_3.4.29). scipy 를 먼저 import 해서 회피.

**함의 (H5 가 맞다면)**: Dropbox TX 는 PRBS 앞 `2048 × bits_per_symbol` 비트를 coding 한 짧은 시퀀스의
GNU Radio 출력을 ~12M 샘플로 `np.tile` 한 주기 신호에서 잘라낸 것. 충실한 재현에는 이 캐시 재구축이 필수이며,
캐시 키에 길이가 없는 것 자체가 잠재 버그 → Step 2 에서 명시적 "v1 coding mode" 로 고정.

---

## Post-report (2026-12-05)

### Execution vs plan
- Plan 대로 진행했으나 분석 중 **H5 (숨은 coding 캐시)** 를 발견해 Step 2 에 v1 coding cache builder 를 추가.
- A2 (seed band) 는 A3 replicate 로 대체. V-b 는 사전 기준 FAIL → 원인 분석 (V-b′) → 결정 실험 (V-b2, K=5) 으로 해소.
- Env: `tensorflow-cpu` 충돌, deepmimo 의 미선언 `pandas` 두 건 수정. HF repo 측 이슈 2건은 기록만 (범위 밖).

### Iteration history
[[analyze/261204_smoke_regen_vs_dropbox.py]] (A1) → [[analyze/261204_coding_cache_h5.py]] (A1b/H5) →
[[analyze/261204_city0_sweep.py]] (A3) → [[analyze/261204_moe_downstream.py]] (A4) → [[analyze/261204_city_timeline.py]] (A5) →
V-a (`tools/compare_with_dropbox.py`) → [[analyze/261205_multicity_vb.py]] (V-b′) → V-b2.

### Conclusion (WHY 충족 여부)
- **충족 (L2)**: 브랜치 `repro/dropbox-v1` 의 `python -m core.receiver_pipeline` 는 Dropbox v1 과 통계적으로 구분 불가한
  데이터를 생성 — city_0 전체 462 조건 (A3 원 코드, V-a 새 CLI) + 생성 프로세스 B/C/D 대표 도시 (V-b2) + 공개 MoE 모델 (A4).
- **충족 (L3-forward)**: deterministic 기본 모드, 동일 seed → byte-identical (pytest + sha256).
- **불가 (L3, 기존 파일)**: 원 실행의 salted `hash()` + 비시드 NeoRadium TDL (H2). 원 생성 머신 접근 불가로 원본 coding
  캐시와의 직접 대조도 불가 — 재구축 캐시는 코드 추론 + 통계 일치로 뒷받침.
- **범위 밖**: `092225/` 의 city_0–2 (LA 채널 버그 시기, 미커밋 코드) — 연구자 결정 대기.

### Pre-commit verification (@verifier, 2026-12-05)
- Import / shape·NaN (코드 gate + 출력) / pytest 15 passed (572.7 s) / L1: 9,240 예상 경로 = Dropbox 목록 (missing 0, extra 0) / L2 city_0 / L3-forward (1 조건 × 8 samples + pytest) → PASS.
- §4 L2 의 max 통계 z 는 도구에 없음 → verifier 가 V-a 에 대해 계산: \|z_max\|<3 96.75% (임시 스크립트; 도구에 z_max 추가 예정).
- A4 (MoE) 는 A3 (원 코드 + legacy seed) 재생성본으로 측정 — deterministic CLI 출력은 간접 근거 (V-a 평균차 +0.0001 dB).
- V-a / V-b / V-b2 출력의 manifest 는 `git_commit 67243db`, `core_dirty: true` 로 기록됨: core 파일 최종 수정 (12:54) 이 모든 실행보다 앞서므로 **이 커밋의 코드와 동일**.
- 후속 개선 (커밋 차단 아님): (a) 병렬 fail-fast 가 pending unit 을 다 돈 뒤 예외 전파 → `cancel_futures` 필요 (전체 release 생성 전 수정); (b) `snr_statistics.csv` 헤더 race; (c) A1/A3 재실행 시 셸의 `LS_*` env 상속 주의; (e) 비교 도구 z_max; (f) docstring/help 문구 nit.

### Lessons
- 캐시 키에 입력 길이가 없으면 "보이지 않는 상태" 가 데이터를 결정한다 → v1 모드는 캐시를 재구축·검증하고 불일치 시 raise.
- 저장 시각 간격 같은 운영 흔적이 코드 경로를 판정하는 강한 증거가 된다 (MCS 경계 50–108 s vs coding >19 min).
- z-기반 L2 판정은 replicate 수 (σ 자유도) 에 민감: K=2 는 부적합, K≥3 (그룹당 dof ≥ 6) 권장. 도시마다 σ 가 달라 σ 차용도 부적합.

---

## 4. Success criteria

| Level | 기준 |
|---|---|
| L1 형식 | Dropbox 모든 파일에 대해 상대 경로 (timestamp 제외), pkl keys, `configuration` dict, shape/dtype 동일 |
| L2 통계 | 각 condition 의 mean/std/max 가 seed replicate 분포 대비 \|z\| < 3 (≥ 95% conditions); 주파수 bin 평균 spectrum 상관 ≥ 0.99; MoE tech 정확도 차이 ≤ 1%p |
| L3-forward | 동일 seed 2회 생성 → spectrogram pkl (데이터) sha256 100% 동일 (`--timestamp` 고정 시 경로도 동일; `manifest.json` 은 `created` 필드만 다름) |
| L3 (기존 파일) | 불가 (H2) — 목표에서 제외 |

---

## 5. Storage / backup

| 대상 | 위치 | 보존 |
|---|---|---|
| Dropbox mirror | `/scratch/namhyunk/lwm_spectro_dropbox/` | 원본이 Dropbox → 별도 백업 불필요 |
| 생성 env | `/scratch/namhyunk/envs/lwm-spectro-gen` | lock 파일 git 커밋으로 재생성 가능 |
| 재생성 데이터 | `/scratch/...` | 완료 시 `db:LWM-Spectro-Data-repro/` 로 백업 |
| 코드 / log | `~/spectro` (git, local commit) | /home 은 purge 없음 |

(별건) /scratch 90일 purge 대비 백업: `~/scratch_backup/README.md`, Dropbox `db:phx-scratch-backup/namhyunk/`.

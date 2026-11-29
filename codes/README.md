# 🎮 Qwen3 기반 한국어 NPC 대사 생성

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Qwen3](https://img.shields.io/badge/Model-Qwen3--0.6B-blue)
![GPU](https://img.shields.io/badge/GPU-A100%2080GB-76B900?logo=nvidia&logoColor=white)
![LoRA](https://img.shields.io/badge/Fine--Tuning-LoRA-orange)

## 📖 프로젝트 소개 (Overview)

본 프로젝트는 **Qwen3-0.6B 기반의 한국어 게임 NPC 대사 생성 모델**을 구현하고 학습하는 프로젝트입니다.

NPC의 성격, 말투, 역할 및 관계에 따라 다양한 대사를 생성하면서도 원본 콘텐츠의 사실 정보를 유지하는 것을 목표로 합니다.

이를 위해 커스텀 LoRA, NPC 속성 임베딩(Attribute Embedding), 경량 FiLM 조건화 및 콘텐츠 가중 손실 함수를 결합하였습니다.

## ✨ 주요 특징 (Key Features)

- 🎭 **속성 기반 대사 생성**: NPC의 말투, 스타일, 유머, 역할, 관계 반영
- 🧠 **Qwen3 기반 언어 모델**: Qwen3-0.6B 사전 학습 가중치 활용
- ⚡ **효율적인 파인튜닝**: 커스텀 LoRA를 활용한 파라미터 효율적 학습
- 🎛️ **FiLM Conditioning**: Transformer 내부의 은닉 표현을 속성에 따라 조절
- 📝 **콘텐츠 정보 보존**: 희소 토큰에 가중치를 부여하는 교차 엔트로피 손실 함수 적용
- 📊 **자동 평가**: 생성 품질 및 속성 반영 성능 평가

## 🏗️ 1. 모델 및 학습 방법 (Method)

| 구성 요소 | 설명 |
|---|---|
| Base Model | Qwen3-0.6B |
| Custom LoRA | Attention의 Q, K, V, O 투영층에 적용 |
| Attribute Embedding | NPC 속성을 임베딩 벡터로 변환 |
| FiLM Conditioning | 상위 4개 Transformer 블록에 적용 |
| Content-weighted Loss | 한국어 목표 응답의 희소 토큰에 가중치 부여 |

기반 모델은 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)를 사용하며, PyTorch 기반 커스텀 모델에 사전 학습 가중치를 로딩합니다.

### 🎭 NPC 제어 속성

| 속성 | 설명 |
|---|---|
| Tone | 말투 |
| Style | 발화 스타일 |
| Humor | 유머 |
| Role | NPC의 역할 |
| Relation | 대화 상대와의 관계 |

FiLM 조건화는 상위 4개 Transformer 블록에 적용되며, 초기 가중치는 0으로 설정합니다.

## 📂 2. 디렉터리 구조 (Directory Structure)

```text
codes/
├── train.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── dataset/
    ├── train_v5_ko_game_npc_v3_fact_ko_out_tone_expressive.jsonl
    └── validation_train_korean_labels_fact_ko_COMPLETE.jsonl
```

| 파일 및 폴더 | 설명 |
|---|---|
| `train.ipynb` | 모델 구현, 학습 및 평가 코드 |
| `dataset/` | 학습 및 테스트 데이터셋 |
| `requirements.txt` | 프로젝트 실행에 필요한 라이브러리 |
| `.gitignore` | Git 추적 제외 설정 |
| `outputs/` | 학습 결과 및 모델 체크포인트 |

📌 `outputs/` 폴더는 코드 실행 시 자동으로 생성됩니다.

## 🚀 3. 설치 및 실행 방법 (Getting Started)

### 3.1 실행 환경

- Python
- PyTorch
- CUDA 지원 NVIDIA GPU
- Jupyter Notebook
- Hugging Face Transformers

본 프로젝트의 학습은 **RunPod NVIDIA A100-SXM4 (80 GB)** 환경에서 진행하였습니다.

### 3.2 라이브러리 설치

`codes/` 디렉터리에서 다음 명령어를 실행합니다.

```bash
pip install -r requirements.txt
```

CUDA 환경에 맞는 PyTorch 설치는 [PyTorch 공식 홈페이지](https://pytorch.org/get-started/locally/)를 참고해 주세요.

### 3.3 데이터셋 준비

학습 및 테스트 데이터셋을 `dataset/` 폴더에 배치합니다.

기본 경로는 현재 작업 디렉터리를 기준으로 설정되며, 별도의 절대경로 설정 없이 실행할 수 있습니다.

필요한 경우 다음 환경변수를 통해 경로를 변경할 수 있습니다.

- `PROJECT_DIR`
- `DATA_DIR`
- `OUTPUT_DIR`
- `TRAIN_PATH`
- `TEST_PATH`

### 3.4 학습 실행

```bash
jupyter notebook train.ipynb
```

설치 환경에 해당하는 Python 커널을 선택한 후 노트북의 셀을 순서대로 실행합니다.

필요한 라이브러리가 이미 설치되어 있다면 노트북 내부의 패키지 설치 셀은 건너뛰어도 됩니다.

💡 최초 실행 시 Hugging Face에서 사전 학습 모델을 다운로드하므로 인터넷 연결이 필요합니다.

## ⚙️ 4. 학습 하이퍼파라미터 (Hyperparameters)

| Hyperparameter | Configuration |
|---|---|
| Base Model | Qwen3-0.6B |
| Base Model Precision | FP16 |
| GPU | NVIDIA A100-SXM4 (80 GB) |
| Optimizer | AdamW |
| LoRA Learning Rate | 2 × 10⁻⁴ |
| Conditioning Learning Rate | 1 × 10⁻⁴ |
| Batch Size | 2 |
| Gradient Accumulation Steps | 16 |
| Effective Batch Size | 32 |
| Training Epochs | 5 |
| Maximum Sequence Length | 512 |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Warmup Ratio | 0.05 |
| Weight Decay | 0.01 |
| Gradient Clipping | 1.0 |
| Attribute Embedding Dimension | 64 |
| Conditioning Layers | 4 |
| FiLM Scale | 0.1 |
| Random Seed | 42 |

## 📚 5. 데이터셋 (Dataset)

### 📌 데이터셋 출처

본 프로젝트에서는 Hugging Face에 공개된 NPC Voice Dataset을 기반으로 한국어 NPC 대사 데이터셋을 구축하였습니다.

- **원본 데이터셋:** [walter-bd/npc-voice-dataset](https://huggingface.co/datasets/walter-bd/npc-voice-dataset/tree/887a47edb5f75109d0d94c7655bd95bc32dba4cb)
- **원본 언어:** 영어
- **학습 언어:** 한국어
- **활용 목적:** 콘텐츠 및 속성 조건부 NPC 대사 생성

### 🇰🇷 한국어 데이터셋 구축

원본 영어 데이터셋을 직접 한국어로 번역하여 한국어 게임 NPC 대사 생성에 활용하였습니다.

원본 콘텐츠의 사실 정보와 NPC의 말투(tone), 스타일(style), 유머(humor), 역할(role), 관계(relation) 등의 속성을 반영할 수 있도록 데이터셋을 구성하였습니다.

### 📂 데이터 파일 구성

| 파일명 | 용도 |
|---|---|
| `train_v5_ko_game_npc_v3_fact_ko_out_tone_expressive.jsonl` | 모델 학습 및 내부 검증 |
| `validation_train_korean_labels_fact_ko_COMPLETE.jsonl` | 최종 테스트 |

### 🔍 데이터 분할 및 전처리

- 그룹 단위의 학습 및 내부 검증 데이터 분할 (목표 비율 90:10)
- 외부 테스트 데이터와 중복되는 부모 ID(Parent ID) 제거
- 정규화된 사실 정보를 기준으로 중복 데이터 제거
- 데이터 누출(Data Leakage) 방지

외부 테스트 데이터는 최종 성능 평가에만 사용하며, 체크포인트 선정 및 조기 종료 과정에는 사용하지 않습니다.

> 📎 본 프로젝트에서 사용한 한국어 데이터셋은 기존 공개 영어 데이터셋을 직접 한국어로 번역하여 구축한 데이터셋입니다. 원본 데이터셋의 저작권 및 라이선스는 해당 데이터셋의 정책을 따릅니다.

## 📊 6. 평가 지표 (Evaluation Metrics)

모델의 대사 생성 품질과 NPC 속성 반영 성능을 평가하기 위해 다음 지표를 사용합니다.

| Metric | 설명 |
|---|---|
| Loss | 모델의 예측 손실 |
| Perplexity | 언어 모델의 예측 불확실성 |
| ROUGE-L | 생성 대사와 정답 대사의 표현 유사도 |
| BERTScore | 생성 대사와 정답 대사의 의미적 유사도 |
| Attribute Macro-F1 | 분류기 기반 NPC 속성 반영 성능 |

최종 생성 평가는 기본적으로 100개 샘플을 대상으로 진행합니다.

전체 테스트 데이터에 대해 생성 평가를 수행하려면 다음과 같이 설정합니다.

```python
FINAL_TEST_GENERATION_SAMPLES = None
```

결과 비교 시 실제 평가에 사용한 샘플 수를 함께 확인해 주세요.

## 💾 7. 학습 결과물 (Outputs)

학습 및 평가가 완료되면 `outputs/` 디렉터리에 다음과 같은 결과물이 저장됩니다.

- 모델 체크포인트 (`best_lora.pt`)
- 데이터 분할 검증 정보 (`data_split_audit.json`)
- 학습 및 검증 이력
- 최종 테스트 평가 지표
- NPC 대사 생성 및 예측 결과

학습 결과물과 모델 가중치는 `.gitignore`를 통해 Git 추적 대상에서 제외됩니다.

## ⚠️ 8. 참고 사항 (Notes)

- 기존 학습 환경의 정확한 라이브러리 버전은 `requirements.txt`에 고정되어 있지 않습니다.
- GPU 사양 및 실행 환경에 따라 학습 시간이 달라질 수 있습니다.
- 커스텀 모델은 KV Cache를 사용하지 않으므로 대사 생성 평가에 시간이 소요될 수 있습니다.
- Attribute Macro-F1은 직접적인 사람 평가가 아닌 분류기 기반 대리 평가 지표입니다.

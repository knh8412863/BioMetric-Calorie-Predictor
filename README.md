# 🫀 BioMetric Calorie Predictor 🫀

생체 데이터를 기반으로 운동 중 칼로리 소모량을 예측하는 회귀 모델 프로젝트입니다.  
데이콘 **[초격차] AI 헬스케어 머신러닝 트랙: 칼로리 소모량 예측 AI 해커톤** 미니 프로젝트로 진행했습니다.

## ℹ️ 프로젝트 개요

- **기간**: 2026.02.19 ~ 2026.02.24 (6일)
- **주제**: 생체 데이터로부터 칼로리 소모량을 예측하는 AI 알고리즘 개발
- **평가 지표**: RMSE
- **데이터**: 운동 시간, 체온, 심박수, 키, 체중, 체중 상태, 성별, 나이
- **최종 모델**: CatBoostRegressor 기반 5-Fold CV + 12 seed ensemble
- **Public score**: 0.47367


## ✨ 모델링 결과

최종 모델은 타겟(`Calories_Burned`)을 `log1p` 변환한 뒤 CatBoostRegressor로 학습했습니다. 
5-Fold CV를 12개 seed로 반복해 OOF/test 예측을 평균 앙상블했습니다.

| 구분 | RMSE LOG | RMSE REAL |
|---|---:|---:|
| Mean ensemble | 0.019170 | 0.604261 |
| Median ensemble | 0.019244 | 0.608915 |
| Rounded mean | - | 0.641353 |

- **선택 방식**: Mean ensemble (`mean_raw`)
- **Fold RMSE**: 0.867795, 0.508568, 0.515090, 0.556972, 0.488274
- **제출 예측 범위**: 1.1064 ~ 300.2587


---

## 🔗 진행 흐름

1. **EDA**: 데이터 구조, 결측치, 이상치, 타겟 분포, 변수 간 상관관계 확인
2. **전처리**: 키/체중/체온 단위 변환, BMI, 심박 구간, 운동 부하 기반 파생변수 생성
3. **모델링**: CatBoostRegressor, 5-Fold CV, log1p 타겟 변환, 12 seed ensemble
4. **평가 및 리뷰**: OOF RMSE, 잔차 분포, fold별 안정성, feature importance 확인
5. **제출 파일 생성**: `submission/submission.csv` 저장



## 🗂️ 프로젝트 구조

```text
BioMetric-Calorie-Predictor/
├── data/
│   ├── train.csv                         # 학습 데이터
│   ├── test.csv                          # 평가용 입력 데이터
│   ├── sample_submission.csv             # 제출 형식 샘플
│   └── processed/
│       ├── oof_seed12_log.npy            # OOF 예측 배열, 실행 후 생성
│       ├── test_seed12_log.npy           # test 예측 배열, 실행 후 생성
│       └── catboost_last_model.cbm       # feature importance 확인용 마지막 학습 모델, 실행 후 생성
├── notebooks/
│   ├── 01_EDA.ipynb                      # 데이터 탐색 및 시각화
│   ├── 02_preprocessing.ipynb            # 파생변수 생성 및 입력 데이터 구성
│   ├── 03_modeling.ipynb                 # CatBoost CV 학습 및 제출 파일 생성
│   └── 04_review.ipynb                   # OOF 평가, 잔차 분석, 특성 중요도 확인
├── src/
│   ├── __init__.py                       # src 패키지 초기화 파일
│   ├── features.py                       # 파생변수 생성 및 입력 데이터 구성 함수
│   ├── train.py                          # CatBoost CV 학습 및 OOF/test 예측 저장
│   ├── predict.py                        # 저장된 예측으로 submission.csv 생성
│   └── visualization.py                  # 공통 한글 폰트 설정, 평가/시각화 함수
├── submission/
│   └── submission.csv                    # 최종 제출 파일, 실행 후 생성
├── requirements.txt                      # 실행 의존성
├── .gitignore                            # Git 제외 파일 규칙
└── README.md                             # 프로젝트 설명 문서
```

> `submission/`에는 최종 제출 CSV만 저장하고, 재사용 가능한 학습 산출물은 `data/processed/`에 저장


## ❗️ src 코드 흐름

```text
1. features.py  -> 전처리 및 파생변수 생성
2. train.py     -> 모델 학습, OOF/test 예측 저장, submission.csv 생성
3. predict.py   -> 저장된 test 예측으로 submission.csv 재생성
```

- 전체 재현: `python -m src.train`
- 제출 파일만 재생성: `python -m src.predict`
- `04_review.ipynb`의 feature importance는 `data/processed/catboost_last_model.cbm`을 불러와 사용함

---

## ⚙️ 실행 방법

1. 의존성 설치

```bash
pip install -r requirements.txt
```

2. 노트북 실행

```text
1. notebooks/01_EDA.ipynb
2. notebooks/02_preprocessing.ipynb
3. notebooks/03_modeling.ipynb
4. notebooks/04_review.ipynb
```

`03_modeling.ipynb` 실행 후 아래 산출물이 생성됨.

```text
submission/submission.csv
data/processed/oof_seed12_log.npy
data/processed/test_seed12_log.npy
data/processed/catboost_last_model.cbm
```

노트북 대신 스크립트로 전체 학습과 제출 파일 생성을 실행할 수 있습니다.

```bash
python -m src.train
```

이미 `data/processed/test_seed12_log.npy`가 있다면 제출 파일만 다시 생성할 수 있습니다.

```bash
python -m src.predict
```

---

## 한글 폰트

시각화용 한글 폰트 설정은 `src.visualization.setup_korean_font()`로 통일했습니다.

- macOS: `AppleGothic` 우선 사용
- Windows: `Malgun Gothic` 우선 사용
- Colab: 설치된 한글 폰트를 먼저 확인하고, 없을 때만 `fonts-nanum` 설치 시도
- 공통: `axes.unicode_minus=False`로 마이너스 기호 깨짐 방지

---
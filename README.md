# Wine Quality Prediction 🍷

## 1. 프로젝트 소개
와인의 화학적 특성 데이터를 활용하여 와인의 품질 점수를 예측하는 머신러닝 프로젝트입니다.

사용자가 와인의 화학적 성분 정보를 입력하면 학습된 예측 모델이 품질 점수를 예측하고, 두 와인의 예상 품질을 비교합니다.

## 2. 사용 데이터
- 데이터셋: Wine Quality - Red Wine
- 출처: UCI Machine Learning Repository
- 데이터 개수: 1,599개
- 입력 변수: 11개
- 예측 대상: 와인 품질 점수(Quality)

## 3. 주요 기능

### Feature 1. 와인 품질 예측
11가지 화학적 특성 데이터를 입력하면 머신러닝 모델이 예상 품질 점수를 출력합니다.

### Feature 2. 품질 등급 분류
예측된 품질 점수를 바탕으로 와인의 품질을 등급별로 구분합니다.

### Feature 3. 와인 품질 비교
두 와인의 화학적 특성을 각각 입력하고 예측 결과를 비교하여 어느 와인의 예상 품질이 더 높은지 확인합니다.

## 4. 사용 기술
- Python
- Pandas
- Scikit-learn
- Joblib
- VS Code
- GitHub

## 5. 머신러닝 모델
여러 회귀 모델을 비교한 후 Extra Trees Regressor를 최종 모델로 선정했습니다.

GridSearchCV를 활용하여 하이퍼파라미터를 최적화했습니다.

### 최종 모델 성능
- Model: Extra Trees Regressor
- R² Score: 0.5620
- MAE: 0.3848
- RMSE: 0.5350

※ 본 프로젝트는 회귀 문제이므로 정확도(Accuracy) 대신 R², MAE, RMSE를 사용하여 모델 성능을 평가했습니다.

## 6. 데이터 분석 결과
와인 품질과 상대적으로 높은 양의 상관관계를 보인 변수는 Alcohol이며, 음의 상관관계를 보인 변수는 Volatile Acidity입니다.

최종 모델의 특성 중요도 분석에서도 Alcohol이 가장 높은 중요도를 보였습니다.

## 7. 실행 방법

프로젝트 폴더에서 필요한 라이브러리를 설치합니다.

```bash
pip install pandas scikit-learn joblib
```

모델 학습이 필요한 경우 다음 명령어를 실행합니다.

```bash
python train.py
```

예측 프로그램을 실행합니다.

```bash
python app.py
```

## 8. 프로젝트 파일 구조

```text
데과인/
├── data/
│   └── winequality-red.csv
├── analysis.py
├── train.py
├── app.py
├── model.joblib
└── README.md
```

## 9. 프로젝트 목적
실제 데이터를 활용하여 데이터 분석부터 머신러닝 모델 학습, 성능 평가, 예측 서비스 구현까지의 과정을 경험하는 것을 목표로 합니다.
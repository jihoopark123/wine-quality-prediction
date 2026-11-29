import pandas as pd
import matplotlib.pyplot as plt

# 데이터 불러오기
data = pd.read_csv("data/winequality-red.csv", sep=";")

# 데이터 기본 정보 확인
print("===== 데이터 기본 정보 =====")
print(data.info())

print("\n===== 데이터 통계 =====")
print(data.describe())

# 품질 점수별 데이터 개수
print("\n===== 품질 점수별 개수 =====")
print(data["quality"].value_counts().sort_index())

# 각 변수와 품질 점수 사이의 상관관계
correlation = data.corr()["quality"].sort_values(ascending=False)

print("\n===== 품질 점수와 변수의 상관관계 =====")
print(correlation)

# 상관관계 시각화
plt.figure(figsize=(10, 6))
correlation.drop("quality").sort_values().plot(kind="barh")

plt.title("Correlation with Wine Quality")
plt.xlabel("Correlation")
plt.tight_layout()
plt.show()
from joblib import load

# 저장된 최종 모델 불러오기
model = load("model.joblib")

# 변수 중요도 확인
importance = pd.Series(
    model.feature_importances_,
    index=data.drop("quality", axis=1).columns
).sort_values(ascending=True)

print("\n===== 변수 중요도 =====")
print(importance.sort_values(ascending=False))

# 변수 중요도 시각화
plt.figure(figsize=(10, 6))
importance.plot(kind="barh")

plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
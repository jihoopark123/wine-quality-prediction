import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 데이터 불러오기
data = pd.read_csv("data/winequality-red.csv", sep=";")

X = data.drop("quality", axis=1)
y = data["quality"]

# 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Extra Trees 모델 설정
model = ExtraTreesRegressor(random_state=42)

# 하이퍼파라미터 후보
params = {
    "n_estimators": [300, 500, 700],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# 교차 검증을 통한 최적 설정 탐색
grid_search = GridSearchCV(
    model,
    params,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# 최적 모델
best_model = grid_search.best_estimator_

# 테스트 데이터 평가
predictions = best_model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5

print("===== Extra Trees 최적화 결과 =====")
print("최적 파라미터:", grid_search.best_params_)
print("R2 점수:", r2)
print("평균 절대 오차:", mae)
print("평균 제곱근 오차:", rmse)

# 모델 저장
joblib.dump(best_model, "model.joblib")

print("\n최종 모델 저장 완료!")
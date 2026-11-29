
import joblib
import pandas as pd

# 학습된 모델 불러오기
model = joblib.load("model.joblib")

# 와인 특성 입력받기
features = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

def predict_wine():
    print("\n와인의 화학적 특성을 입력하세요.")

    values = []

    for feature in features:
        value = float(input(feature + ": "))
        values.append(value)

    wine = pd.DataFrame([values], columns=features)

    prediction = model.predict(wine)[0]

    print("\n예측 와인 품질 점수:", round(prediction, 2))

    if prediction >= 7:
        print("품질 등급: 우수")
    elif prediction >= 5:
        print("품질 등급: 보통")
    else:
        print("품질 등급: 낮음")

    return prediction


# 프로그램 시작
print("================================")
print("       와인 품질 예측 프로그램")
print("================================")

while True:
    print("\n1. 와인 품질 예측")
    print("2. 와인 두 종류 비교")
    print("3. 프로그램 종료")

    choice = input("원하는 기능을 선택하세요: ")

    if choice == "1":
        predict_wine()

    elif choice == "2":
        print("\n첫 번째 와인 정보를 입력하세요.")
        first = predict_wine()

        print("\n두 번째 와인 정보를 입력하세요.")
        second = predict_wine()

        print("\n===== 와인 비교 결과 =====")
        print("첫 번째 와인:", round(first, 2))
        print("두 번째 와인:", round(second, 2))

        if first > second:
            print("첫 번째 와인의 예측 품질이 더 높습니다.")
        elif second > first:
            print("두 번째 와인의 예측 품질이 더 높습니다.")
        else:
            print("두 와인의 예측 품질이 같습니다.")

    elif choice == "3":
        print("프로그램을 종료합니다.")
        break

    else:
        print("잘못된 선택입니다. 다시 입력하세요.")

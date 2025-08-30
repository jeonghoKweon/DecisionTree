# Decision Tree 기반 주가 예측 프로그램

## 📋 프로젝트 개요

Decision Tree 알고리즘을 사용하여 과거 주가 데이터(OHLCV)를 바탕으로 특정 종목의 t+n일 주가 방향을 예측하는 프로그램입니다. 웹 기반 UI를 통해 사용자 친화적인 인터페이스를 제공합니다.

## 🎯 주요 기능

- **CSV 파일 업로드**: 윈도우 탐색기를 통한 간편한 데이터 업로드
- **자동 특징 생성**: OHLCV 데이터 기반 기술적 지표 및 특징 자동 생성
- **모델 학습 및 예측**: Decision Tree 알고리즘을 사용한 주가 방향 예측
- **성능 평가**: RMSE, 정확도, 방향성 예측 정확도 등 다양한 지표 제공
- **시각화**: 인터랙티브 차트를 통한 예측 결과 및 성과 분석
- **하이퍼파라미터 튜닝**: Grid Search를 통한 모델 최적화

## 🏗️ 프로젝트 구조

```
DecisionTree/
│
├── data/                     # 입력 CSV 파일 저장
│   └── sample_stock.csv      # 샘플 데이터
│
├── notebooks/                # 실험용 Jupyter Notebook (선택사항)
│   └── model_prototyping.ipynb
│
├── src/                      # 소스 코드
│   ├── __init__.py
│   ├── data_loader.py        # CSV 불러오기 & 전처리
│   ├── feature_engineering.py# 입력 특징 생성
│   ├── model.py              # Decision Tree 모델 정의 및 학습
│   ├── evaluation.py         # RMSE, Accuracy 계산
│   ├── visualization.py      # 그래프 시각화 함수
│   └── app.py                # Streamlit 웹앱 실행 진입점
│
├── requirements.txt          # 필요한 파이썬 라이브러리
├── README.md                 # 프로젝트 설명서 (현재 파일)
└── Decision Tree 기반 주가 예측 프로그램.md  # Product Requirement Document
```

## 🚀 설치 및 실행

### 1. 필수 요구사항

- Python 3.8 이상
- Windows 환경 (로컬 PC)

### 2. 라이브러리 설치

```bash
pip install -r requirements.txt
```

### 3. 프로그램 실행

```bash
streamlit run src/app.py
```

실행 후 웹 브라우저에서 `http://localhost:8501`로 접속하여 프로그램을 사용할 수 있습니다.

## 📊 데이터 형식

업로드하는 CSV 파일은 다음 컬럼들을 포함해야 합니다:

| 컬럼명 | 설명 | 예시 |
|--------|------|------|
| Date | 날짜 | 2023-01-02 |
| Open | 시가 | 100.0 |
| High | 고가 | 105.0 |
| Low | 저가 | 99.0 |
| Close | 종가 | 103.5 |
| Volume | 거래량 | 1000000 |

## 🔧 사용 방법

### 1단계: 데이터 업로드
- 웹 인터페이스에서 "CSV 파일 업로드" 버튼을 클릭
- OHLCV 형식의 주가 데이터 CSV 파일 선택
- 데이터 검증 및 전처리 자동 수행

### 2단계: 특징 생성
- 예측할 일수(n) 설정 (예: 1일, 5일, 10일 후 예측)
- 모델 타입 선택:
  - **회귀(Regression)**: 가격 변화량 예측
  - **분류(Classification)**: 상승/하락 방향 예측
- "특징 생성" 버튼 클릭

### 3단계: 모델 학습
- 테스트 데이터 비율 설정 (기본값: 20%)
- 하이퍼파라미터 튜닝 사용 여부 선택
- "모델 학습" 버튼 클릭

### 4단계: 결과 확인
- **예측 결과**: 주가 차트 및 예측 vs 실제 비교
- **모델 분석**: 잔차 분석 또는 방향성 정확도
- **특징 중요도**: 모델이 중요하게 판단하는 특징들
- **성과 지표**: RMSE, 정확도, 방향성 예측 정확도 등

## 📈 생성되는 특징

프로그램은 다음과 같은 특징들을 자동으로 생성합니다:

### 기본 가격 특징
- 가격 변화율 (price_change)
- 일간 변동폭 (daily_range)
- 상하단 그림자 길이 (upper_shadow, lower_shadow)
- 몸통 크기 (body_size)

### 기술적 지표
- 단순이동평균 (SMA 5, 10, 20일)
- 볼린저 밴드 (Bollinger Bands)
- 상대강도지수 (RSI)
- 거래량 지표

### Lag 특징
- 과거 1, 2, 3, 5일 데이터 특징

## 📊 성능 지표

### 회귀 모델
- **RMSE** (Root Mean Squared Error): 예측 오차
- **MAE** (Mean Absolute Error): 평균 절대 오차
- **R²** (결정계수): 설명력
- **방향성 정확도**: 상승/하락 방향 예측 정확도

### 분류 모델
- **정확도** (Accuracy): 전체 예측 정확도
- **정밀도** (Precision): 양성 예측의 정확도
- **재현율** (Recall): 실제 양성의 검출율
- **F1 점수**: 정밀도와 재현율의 조화평균

## ⚠️ 주의사항

1. **투자 조언 아님**: 이 프로그램은 교육 목적으로 제작되었으며, 실제 투자 결정에 사용해서는 안됩니다.

2. **과적합 위험**: Decision Tree는 과적합이 발생하기 쉬우므로 결과를 신중하게 해석해야 합니다.

3. **데이터 품질**: 예측 성능은 입력 데이터의 품질에 크게 의존합니다.

4. **시장 변동성**: 주식 시장은 예측하기 어려운 많은 외부 요인의 영향을 받습니다.

## 🔮 향후 확장 계획

- 다양한 머신러닝 모델 추가 (Random Forest, XGBoost, LSTM)
- 자동 데이터 다운로드 기능 (Yahoo Finance API 연동)
- 여러 종목 동시 비교 분석
- 포트폴리오 백테스팅 기능
- 클라우드 배포

## 🛠️ 기술 스택

- **Frontend**: Streamlit
- **Backend**: Python
- **Machine Learning**: scikit-learn
- **Data Processing**: pandas, numpy
- **Visualization**: plotly, matplotlib, seaborn

## 📝 라이선스

이 프로젝트는 교육 목적으로 제작되었으며, MIT 라이선스를 따릅니다.

## 🙋‍♂️ 문의사항

프로그램 사용 중 문제가 발생하거나 개선 사항이 있으시면 GitHub Issues를 통해 문의해주세요.

---

**⚡ Quick Start:**

```bash
# 1. 라이브러리 설치
pip install -r requirements.txt

# 2. 프로그램 실행
streamlit run src/app.py

# 3. 브라우저에서 http://localhost:8501 접속
```

**💡 Tip:** 샘플 데이터 (`data/sample_stock.csv`)를 사용하여 프로그램을 먼저 테스트해보세요!
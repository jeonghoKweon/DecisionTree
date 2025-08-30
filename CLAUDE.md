# Decision Tree 주가 예측 프로그램 - Claude Code 가이드

## 프로젝트 개요

Decision Tree 알고리즘을 사용한 주가 예측 Streamlit 웹 애플리케이션입니다. OHLCV 데이터를 기반으로 기술적 지표를 생성하고, t+n일 후 주가 방향을 예측합니다.

## 핵심 아키텍처

```
src/
├── data_loader.py        # CSV 로딩 및 데이터 검증
├── feature_engineering.py # 기술적 지표 및 타겟 변수 생성
├── model.py             # Decision Tree 모델 학습 및 예측
├── evaluation.py        # 성능 평가 메트릭
├── visualization.py     # Plotly 차트 생성
└── app.py              # Streamlit 메인 애플리케이션
```

## 주요 구현 사항

### 1. 데이터 처리 (`data_loader.py`)
- CSV 파일 업로드 및 OHLCV 컬럼 검증
- 결측치 처리: `fillna().bfill()` 사용 (deprecated method 대체)
- 데이터 타입 변환 및 Date 인덱싱

### 2. 특징 엔지니어링 (`feature_engineering.py`)
**핵심 수정사항**: 타겟 변수 생성 로직 개선
```python
# 중요: NaN 처리를 통한 정확한 방향성 계산
df[f'direction_{target_days}'] = np.where(
    df[future_return_col].notna(),
    (df[future_return_col] > 0).astype(int),
    np.nan
)
```

**생성 특징들**:
- 기본 가격 특징: price_change, daily_range, shadows, body_size
- 기술적 지표: SMA(5,10,20), Bollinger Bands, RSI
- Lag 특징: 1,2,3,5일 과거 데이터

### 3. 모델 및 예측 (`model.py`)
**핵심 수정사항**: 미래 예측 로직 개선
```python
# 현재 날짜를 원본 데이터의 마지막 날짜로 설정
if original_data is not None:
    current_date = original_data['Date'].max()
    current_price = original_data['Close'].iloc[-1]

# 날짜 표시 형식: "YYYY-MM-DD + n days"
'business_days_text': f"{current_date.strftime('%Y-%m-%d')} + {target_days} days"
```

### 4. Streamlit 애플리케이션 (`app.py`)
**핵심 세션 상태 관리**:
- `data_loaded`: CSV 업로드 완료
- `features_created`: 특징 생성 완료
- `model_trained`: 모델 학습 완료
- `results_viewed`: 결과 확인 완료 (진행 단계 추적용)

**사이드바 진행 단계 추적**:
```python
steps = [
    ("📁 데이터 업로드", st.session_state.data_loaded),
    ("🔧 특징 생성", st.session_state.features_created),
    ("🤖 모델 학습", st.session_state.model_trained),
    ("📊 결과 확인", st.session_state.results_viewed)
]
```

## 주요 해결된 이슈들

### 1. 타겟 변수 계산 오류
- **문제**: NaN 값이 0으로 변환되어 클래스 불균형 발생
- **해결**: `np.where()` 사용하여 NaN 값 적절히 처리

### 2. 미래 예측 날짜 로직 오류
- **문제**: 과거 날짜를 현재로, 실제 마지막 날짜를 예측으로 표시
- **해결**: 원본 데이터 마지막 날짜를 현재로, n일 후를 예측으로 설정

### 3. 진행 단계 추적 문제
- **문제**: "결과 확인" 단계가 자동으로 체크되지 않음
- **해결**: `results_viewed` 상태 추가 및 결과 섹션 접근 시 자동 업데이트

## 공통 명령어

### 개발 실행
```bash
# 메인 애플리케이션 실행
streamlit run src/app.py

# 테스트 파일들
python test_date_format.py      # 날짜 형식 테스트
python test_sidebar.py          # 사이드바 테스트
```

### 데이터 요구사항
필수 컬럼: `Date`, `Open`, `High`, `Low`, `Close`, `Volume`
- Date: YYYY-MM-DD 형식
- 가격 데이터: 숫자형
- Volume: 정수형

### 모델 파라미터
- **Regression**: 가격 변화량 예측
- **Classification**: 상승/하락 방향 예측 (0: 하락, 1: 상승)
- **Target Days**: 1-20일 (권장: 5-10일)

## 성능 메트릭

### 회귀 모델
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error) 
- R² (결정계수)
- 방향성 정확도

### 분류 모델
- 정확도 (Accuracy)
- 정밀도 (Precision)
- 재현율 (Recall)
- F1 점수

## 주의사항

1. **과적합 방지**: Decision Tree는 과적합이 쉬우므로 하이퍼파라미터 튜닝 필수
2. **데이터 품질**: 결측치와 이상치가 성능에 큰 영향을 미침
3. **클래스 불균형**: 분류 모델에서 상승/하락 비율 확인 필요
4. **미래 예측 한계**: 실제 투자 결정에 사용 금지

## 확장 가능성

- Random Forest, XGBoost 등 다른 알고리즘 추가
- 실시간 데이터 연동 (Yahoo Finance API)
- 다중 종목 비교 분석
- 백테스팅 기능
- 클라우드 배포

## 디버깅 팁

1. **모델 성능 저하**: 특징 중요도 확인 후 불필요한 특징 제거
2. **예측 오류**: 타겟 변수 생성 로직과 NaN 처리 확인
3. **세션 상태 문제**: `st.rerun()` 후 상태 초기화 여부 확인
4. **날짜 오류**: 원본 데이터와 특징 데이터의 날짜 범위 비교
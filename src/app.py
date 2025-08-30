import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from io import StringIO
import traceback

# 프로젝트 루트 디렉토리를 Python 경로에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineering
from src.model import StockPredictionModel
from src.evaluation import ModelEvaluator
from src.visualization import StockVisualization

# 페이지 설정
st.set_page_config(
    page_title="주가 예측 프로그램",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #333;
    margin-top: 1rem;
    margin-bottom: 1rem;
}
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 10px;
    margin: 0.5rem 0;
}
.success-box {
    background-color: #d4edda;
    border: 1px solid #c3e6cb;
    color: #155724;
    padding: 1rem;
    border-radius: 5px;
    margin: 1rem 0;
}
.error-box {
    background-color: #f8d7da;
    border: 1px solid #f5c6cb;
    color: #721c24;
    padding: 1rem;
    border-radius: 5px;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """세션 상태 초기화"""
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'features_created' not in st.session_state:
        st.session_state.features_created = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'results_viewed' not in st.session_state:
        st.session_state.results_viewed = False
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'features_data' not in st.session_state:
        st.session_state.features_data = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'results' not in st.session_state:
        st.session_state.results = None

def load_data_section():
    """데이터 로드 섹션"""
    st.markdown('<p class="sub-header">📁 데이터 업로드</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "CSV 파일을 업로드하세요 (Date, Open, High, Low, Close, Volume 컬럼 필요)",
        type=['csv']
    )
    
    if uploaded_file is not None:
        try:
            # 파일 내용을 문자열로 읽기
            stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
            data = pd.read_csv(stringio)
            
            # 데이터 로더를 사용한 검증 및 전처리
            data_loader = DataLoader()
            data_loader.data = data.copy()
            
            # Date 컬럼을 datetime으로 변환
            if 'Date' in data.columns:
                data_loader.data['Date'] = pd.to_datetime(data_loader.data['Date'])
                data_loader.data = data_loader.data.sort_values('Date').reset_index(drop=True)
            
            # 데이터 유효성 검사
            if data_loader.validate_data():
                clean_data = data_loader.clean_data()
                
                st.session_state.data = clean_data
                st.session_state.data_loaded = True
                
                # 성공 메시지
                st.markdown(
                    f'<div class="success-box">✅ 데이터 로드 성공!<br>'
                    f'• 총 {len(clean_data)}개 행, {len(clean_data.columns)}개 컬럼<br>'
                    f'• 기간: {clean_data["Date"].min().strftime("%Y-%m-%d")} ~ {clean_data["Date"].max().strftime("%Y-%m-%d")}</div>',
                    unsafe_allow_html=True
                )
                
                # 데이터 미리보기
                st.subheader("📊 데이터 미리보기")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**첫 5행:**")
                    st.dataframe(clean_data.head())
                
                with col2:
                    st.write("**데이터 정보:**")
                    info_data = {
                        "컬럼": clean_data.columns.tolist(),
                        "데이터 타입": [str(dtype) for dtype in clean_data.dtypes],
                        "결측값": clean_data.isnull().sum().tolist()
                    }
                    st.dataframe(pd.DataFrame(info_data))
                
                # 기본 통계
                st.write("**기본 통계:**")
                st.dataframe(clean_data.describe())
                
        except Exception as e:
            st.markdown(
                f'<div class="error-box">❌ 데이터 로드 실패: {str(e)}</div>',
                unsafe_allow_html=True
            )
            st.error(f"상세 오류: {traceback.format_exc()}")

def feature_engineering_section():
    """특징 공학 섹션"""
    if not st.session_state.data_loaded:
        st.warning("먼저 데이터를 업로드해주세요.")
        return
    
    st.markdown('<p class="sub-header">🔧 특징 공학</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        target_days = st.number_input(
            "예측할 일수 (n)",
            min_value=1,
            max_value=30,
            value=1,
            help="t+n일 후 주가 방향을 예측합니다"
        )
    
    with col2:
        model_type = st.selectbox(
            "모델 타입",
            ["regression", "classification"],
            help="회귀: 가격 변화량 예측, 분류: 상승/하락 방향 예측"
        )
    
    if st.button("특징 생성", key="create_features"):
        try:
            with st.spinner('특징 생성 중...'):
                feature_eng = FeatureEngineering()
                features_data = feature_eng.create_all_features(
                    st.session_state.data, target_days=target_days
                )
                
                st.session_state.features_data = features_data
                st.session_state.target_days = target_days
                st.session_state.model_type = model_type
                st.session_state.features_created = True
                
                # 성공 메시지
                st.markdown(
                    f'<div class="success-box">✅ 특징 생성 완료!<br>'
                    f'• 총 특징 수: {len(feature_eng.get_feature_columns())}개<br>'
                    f'• 사용 가능한 데이터: {len(features_data)}개 행</div>',
                    unsafe_allow_html=True
                )
                
                # 특징 목록 표시
                feature_cols = feature_eng.get_feature_columns()
                st.write("**생성된 특징 목록:**")
                st.write(", ".join(feature_cols))
                
        except Exception as e:
            st.markdown(
                f'<div class="error-box">❌ 특징 생성 실패: {str(e)}</div>',
                unsafe_allow_html=True
            )

def model_training_section():
    """모델 학습 섹션"""
    if not st.session_state.features_created:
        st.warning("먼저 특징을 생성해주세요.")
        return
    
    st.markdown('<p class="sub-header">🤖 모델 학습</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider(
            "테스트 데이터 비율",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05
        )
    
    with col2:
        use_hyperparameter_tuning = st.checkbox(
            "하이퍼파라미터 튜닝 사용",
            help="최적 파라미터를 찾기 위한 Grid Search (시간이 오래 걸립니다)"
        )
    
    if st.button("모델 학습", key="train_model"):
        try:
            with st.spinner('모델 학습 중...'):
                # 모델 초기화
                model = StockPredictionModel(model_type=st.session_state.model_type)
                
                # 타겟 컬럼 결정
                if st.session_state.model_type == 'regression':
                    target_col = f'future_return_{st.session_state.target_days}'
                else:
                    target_col = f'direction_{st.session_state.target_days}'
                
                # 데이터 준비
                X, y = model.prepare_data(
                    st.session_state.features_data,
                    target_column=target_col
                )
                
                # 하이퍼파라미터 튜닝
                if use_hyperparameter_tuning:
                    with st.spinner('하이퍼파라미터 튜닝 중...'):
                        tuning_results = model.hyperparameter_tuning(X, y)
                        st.write("**튜닝 결과:**", tuning_results['best_params'])
                
                # 모델 학습
                training_results = model.train(X, y, test_size=test_size)
                
                # 교차 검증
                cv_results = model.cross_validate(X, y, cv=5)
                
                st.session_state.model = model
                # 미래 예측 수행
                try:
                    feature_cols = [col for col in st.session_state.features_data.columns 
                                  if col in model.feature_columns]
                    future_prediction = model.predict_future(
                        st.session_state.features_data,
                        feature_cols,
                        st.session_state.target_days,
                        original_data=st.session_state.data  # 원본 데이터 전달
                    )
                except Exception as e:
                    print(f"미래 예측 실패: {e}")
                    future_prediction = None
                
                st.session_state.results = {
                    'training': training_results,
                    'cv': cv_results,
                    'X': X,
                    'y': y,
                    'future_prediction': future_prediction
                }
                st.session_state.model_trained = True
                
                # 성과 표시
                st.markdown('<div class="success-box">✅ 모델 학습 완료!</div>', unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                
                if st.session_state.model_type == 'regression':
                    with col1:
                        st.metric("학습 RMSE", f"{training_results['train_rmse']:.4f}")
                    with col2:
                        st.metric("테스트 RMSE", f"{training_results['test_rmse']:.4f}")
                    with col3:
                        st.metric("학습 R²", f"{training_results['train_score']:.4f}")
                    with col4:
                        st.metric("테스트 R²", f"{training_results['test_score']:.4f}")
                else:
                    with col1:
                        st.metric("학습 정확도", f"{training_results['train_accuracy']:.4f}")
                    with col2:
                        st.metric("테스트 정확도", f"{training_results['test_accuracy']:.4f}")
                    with col3:
                        st.metric("CV 평균", f"{cv_results['mean_score']:.4f}")
                    with col4:
                        st.metric("CV 표준편차", f"{cv_results['std_score']:.4f}")
                
        except Exception as e:
            st.markdown(
                f'<div class="error-box">❌ 모델 학습 실패: {str(e)}</div>',
                unsafe_allow_html=True
            )

def results_visualization_section():
    """결과 시각화 섹션"""
    if not st.session_state.model_trained:
        st.warning("먼저 모델을 학습해주세요.")
        return
    
    # 결과 확인 상태 업데이트
    st.session_state.results_viewed = True
    
    st.markdown('<p class="sub-header">📊 결과 시각화</p>', unsafe_allow_html=True)
    
    try:
        model = st.session_state.model
        visualizer = StockVisualization()
        
        # 예측 수행
        X = st.session_state.results['X']
        y = st.session_state.results['y']
        y_pred = model.predict(X)
        
        # 탭으로 구분
        tab1, tab2, tab3, tab4 = st.tabs(["📈 예측 결과", "🔍 모델 분석", "📋 특징 중요도", "📊 성과 지표"])
        
        with tab1:
            # 미래 예측 결과 표시 (최상단)
            if st.session_state.results.get('future_prediction'):
                future_pred = st.session_state.results['future_prediction']
                
                st.markdown('<p class="sub-header">🔮 미래 예측 결과</p>', unsafe_allow_html=True)
                
                # 예측 결과 메트릭
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "현재 날짜", 
                        future_pred['current_date']
                    )
                
                with col2:
                    st.metric(
                        "현재 가격", 
                        f"${future_pred['current_price']:.2f}"
                    )
                
                with col3:
                    st.metric(
                        f"예측 날짜", 
                        future_pred['business_days_text']
                    )
                
                with col4:
                    if future_pred['prediction_type'] == 'classification':
                        direction_emoji = "📈" if future_pred['direction'] == 1 else "📉"
                        st.metric(
                            "예측 방향", 
                            f"{direction_emoji} {future_pred['direction_text']}",
                            f"확률: {future_pred['probability']:.1%}" if future_pred['probability'] else ""
                        )
                    else:
                        st.metric(
                            f"{future_pred['target_days']}일 후 예상 가격", 
                            f"${future_pred['future_price']:.2f}",
                            f"{future_pred['direction_text']}"
                        )
                
                # 상세 정보
                with st.expander("📅 상세 예측 정보"):
                    st.write(f"**예측 방식:** {future_pred['prediction_type']} 모델")
                    st.write(f"**예측 기간:** {future_pred['business_days_text']}")
                    st.write(f"**최종 예측 날짜:** {future_pred['target_date']}")
                    st.write(f"**중간 거래일:** {', '.join(future_pred['future_dates'])}")
                    
                    if future_pred['prediction_type'] == 'classification':
                        confidence_text = "높음" if future_pred['probability'] > 0.7 else "보통" if future_pred['probability'] > 0.5 else "낮음"
                        st.write(f"**신뢰도:** {confidence_text} ({future_pred['probability']:.1%})")
                    
                st.markdown("---")
            
            # 주가 차트
            stock_chart = visualizer.plot_stock_price(st.session_state.data, "주가 차트")
            st.plotly_chart(stock_chart, use_container_width=True)
            
            # 과거 데이터 검증 결과 차트
            if len(y) > 0:
                dates = st.session_state.features_data['Date'].iloc[:len(y)]
                prediction_chart = visualizer.plot_prediction_results(
                    dates, y, y_pred, "과거 데이터 검증 결과"
                )
                st.plotly_chart(prediction_chart, use_container_width=True)
                
                # 검증 결과 설명
                st.info(
                    "💡 위 차트는 **과거 데이터로 모델 성능을 검증**한 결과입니다. "
                    "실제 미래 예측 결과는 상단의 '🔮 미래 예측 결과'를 참고하세요."
                )
        
        with tab2:
            if st.session_state.model_type == 'regression':
                # 잔차 분석
                residual_chart = visualizer.plot_residuals(y, y_pred, "잔차 분석")
                st.plotly_chart(residual_chart, use_container_width=True)
            else:
                # 방향성 정확도
                dates = st.session_state.features_data['Date'].iloc[:len(y)]
                direction_chart = visualizer.plot_price_direction_accuracy(
                    dates, y, y_pred, title="방향성 예측 정확도"
                )
                st.plotly_chart(direction_chart, use_container_width=True)
        
        with tab3:
            # 특징 중요도
            feature_importance = model.get_feature_importance()
            importance_chart = visualizer.plot_feature_importance(
                feature_importance, top_n=20, title="상위 20개 특징 중요도"
            )
            st.plotly_chart(importance_chart, use_container_width=True)
            
            # 특징 중요도 표
            st.write("**특징 중요도 순위:**")
            st.dataframe(feature_importance.head(20))
        
        with tab4:
            # 성과 지표 요약
            evaluator = ModelEvaluator()
            
            if st.session_state.model_type == 'regression':
                metrics = evaluator.evaluate_regression(y, y_pred, "Decision Tree")
            else:
                metrics = evaluator.evaluate_classification(y, y_pred, model_name="Decision Tree")
            
            # 지표 표시
            cols = st.columns(len([k for k, v in metrics.items() if isinstance(v, (int, float))]))
            for i, (key, value) in enumerate([item for item in metrics.items() if isinstance(item[1], (int, float))]):
                with cols[i % len(cols)]:
                    st.metric(key, f"{value:.4f}")
    
    except Exception as e:
        st.markdown(
            f'<div class="error-box">❌ 시각화 생성 실패: {str(e)}</div>',
            unsafe_allow_html=True
        )

def main():
    """메인 함수"""
    initialize_session_state()
    
    # 헤더
    st.markdown('<h1 class="main-header">📈 Decision Tree 기반 주가 예측 프로그램</h1>', 
                unsafe_allow_html=True)
    
    # 사이드바
    st.sidebar.markdown("### 📋 진행 단계")
    
    steps = [
        ("📁 데이터 업로드", st.session_state.data_loaded),
        ("🔧 특징 생성", st.session_state.features_created),
        ("🤖 모델 학습", st.session_state.model_trained),
        ("📊 결과 확인", st.session_state.results_viewed)
    ]
    
    for step, completed in steps:
        if completed:
            st.sidebar.markdown(f"✅ {step}")
        else:
            st.sidebar.markdown(f"⏳ {step}")
    
    # 리셋 버튼
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔄 작업 관리")
    
    # 전체 리셋
    if st.sidebar.button("🔄 모든 단계 리셋", key="reset_all", help="모든 진행 상태를 초기화합니다", type="primary"):
        # 모든 세션 상태 초기화
        keys_to_reset = [
            'data_loaded', 'features_created', 'model_trained', 'results_viewed',
            'data', 'features_data', 'model', 'results', 'target_days', 'model_type'
        ]
        
        for key in keys_to_reset:
            if key in st.session_state:
                del st.session_state[key]
        
        st.sidebar.success("✅ 모든 단계가 리셋되었습니다!")
        st.rerun()
    
    # 개별 단계 리셋 (확장 가능한 섹션)
    with st.sidebar.expander("🎯 개별 단계 리셋"):
        
        # 모델부터 리셋 (결과도 함께 리셋됨)
        if st.button("모델 학습부터 리셋", key="reset_from_model", help="모델 학습 단계부터 다시 시작"):
            keys_to_reset = ['model_trained', 'results_viewed', 'model', 'results']
            for key in keys_to_reset:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("✅ 모델 학습부터 리셋되었습니다!")
            st.rerun()
        
        # 특징 생성부터 리셋
        if st.button("특징 생성부터 리셋", key="reset_from_features", help="특징 생성 단계부터 다시 시작"):
            keys_to_reset = ['features_created', 'model_trained', 'results_viewed', 
                           'features_data', 'model', 'results', 'target_days', 'model_type']
            for key in keys_to_reset:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("✅ 특징 생성부터 리셋되었습니다!")
            st.rerun()
    
    # 정보 패널
    st.sidebar.markdown("### ℹ️ 프로그램 정보")
    st.sidebar.info(
        "이 프로그램은 Decision Tree 알고리즘을 사용하여 "
        "OHLCV 데이터를 바탕으로 주가 방향을 예측합니다.\n\n"
        "**지원 기능:**\n"
        "• CSV 파일 업로드\n"
        "• 자동 특징 생성\n"
        "• 모델 학습 및 평가\n"
        "• 결과 시각화\n"
        "• 하이퍼파라미터 튜닝"
    )
    
    # 메인 섹션들
    load_data_section()
    
    if st.session_state.data_loaded:
        feature_engineering_section()
    
    if st.session_state.features_created:
        model_training_section()
    
    if st.session_state.model_trained:
        results_visualization_section()
    
    # 푸터
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "💡 Decision Tree 기반 주가 예측 프로그램 | "
        "교육 목적으로 제작됨 | "
        "투자 조언이 아닙니다"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
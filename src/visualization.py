import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class StockVisualization:
    """주가 예측 결과 시각화 클래스"""
    
    def __init__(self):
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff7f0e',
            'info': '#17a2b8'
        }
    
    def plot_stock_price(self, data: pd.DataFrame, title: str = "Stock Price") -> go.Figure:
        """
        주가 차트 시각화
        
        Args:
            data: OHLCV 데이터
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        fig = go.Figure()
        
        # 캔들스틱 차트
        fig.add_trace(go.Candlestick(
            x=data['Date'],
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price'
        ))
        
        # 거래량 서브플롯
        fig2 = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=('Price', 'Volume'),
            row_width=[0.7, 0.3]
        )
        
        # 가격 차트
        fig2.add_trace(go.Candlestick(
            x=data['Date'],
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price'
        ), row=1, col=1)
        
        # 거래량 차트
        fig2.add_trace(go.Bar(
            x=data['Date'],
            y=data['Volume'],
            name='Volume',
            marker_color='lightblue'
        ), row=2, col=1)
        
        fig2.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Price",
            xaxis2_title="Date",
            yaxis2_title="Volume",
            height=600
        )
        
        return fig2
    
    def plot_prediction_results(self, dates: pd.Series, actual: np.ndarray, 
                              predicted: np.ndarray, title: str = "Prediction Results") -> go.Figure:
        """
        예측 결과 시각화
        
        Args:
            dates: 날짜 시리즈
            actual: 실제 값
            predicted: 예측 값
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        fig = go.Figure()
        
        # 실제 값
        fig.add_trace(go.Scatter(
            x=dates,
            y=actual,
            mode='lines',
            name='Actual',
            line=dict(color=self.colors['primary'], width=2)
        ))
        
        # 예측 값
        fig.add_trace(go.Scatter(
            x=dates,
            y=predicted,
            mode='lines',
            name='Predicted',
            line=dict(color=self.colors['secondary'], width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Value",
            hovermode='x unified',
            height=500
        )
        
        return fig
    
    def plot_residuals(self, actual: np.ndarray, predicted: np.ndarray, 
                      title: str = "Residual Analysis") -> go.Figure:
        """
        잔차 분석 시각화
        
        Args:
            actual: 실제 값
            predicted: 예측 값
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        residuals = actual - predicted
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Residuals vs Predicted', 'Residuals Distribution', 
                           'Actual vs Predicted', 'Q-Q Plot'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 잔차 vs 예측값
        fig.add_trace(go.Scatter(
            x=predicted,
            y=residuals,
            mode='markers',
            name='Residuals',
            marker=dict(color=self.colors['primary'], size=4)
        ), row=1, col=1)
        
        # 잔차 분포 히스토그램
        fig.add_trace(go.Histogram(
            x=residuals,
            name='Distribution',
            marker_color=self.colors['secondary'],
            opacity=0.7
        ), row=1, col=2)
        
        # 실제 vs 예측값
        fig.add_trace(go.Scatter(
            x=actual,
            y=predicted,
            mode='markers',
            name='Actual vs Predicted',
            marker=dict(color=self.colors['success'], size=4)
        ), row=2, col=1)
        
        # 완벽한 예측선
        min_val = min(min(actual), min(predicted))
        max_val = max(max(actual), max(predicted))
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ), row=2, col=1)
        
        # Q-Q Plot (정규성 검정)
        sorted_residuals = np.sort(residuals)
        theoretical_quantiles = np.sort(np.random.normal(0, 1, len(residuals)))
        fig.add_trace(go.Scatter(
            x=theoretical_quantiles,
            y=sorted_residuals,
            mode='markers',
            name='Q-Q Plot',
            marker=dict(color=self.colors['warning'], size=4)
        ), row=2, col=2)
        
        fig.update_layout(
            title=title,
            height=700,
            showlegend=False
        )
        
        return fig
    
    def plot_feature_importance(self, feature_importance: pd.DataFrame, 
                               top_n: int = 20, title: str = "Feature Importance") -> go.Figure:
        """
        특징 중요도 시각화
        
        Args:
            feature_importance: 특징 중요도 DataFrame
            top_n: 상위 n개 특징만 표시
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        top_features = feature_importance.head(top_n)
        
        fig = go.Figure(go.Bar(
            x=top_features['importance'],
            y=top_features['feature'],
            orientation='h',
            marker_color=self.colors['primary']
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Importance",
            yaxis_title="Features",
            height=max(400, top_n * 25),
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, 
                             class_names: List[str] = ['Down', 'Up'],
                             title: str = "Confusion Matrix") -> go.Figure:
        """
        혼동행렬 시각화
        
        Args:
            confusion_matrix: 혼동행렬 배열
            class_names: 클래스 이름
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        # 정규화된 혼동행렬
        cm_normalized = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        
        fig = go.Figure(data=go.Heatmap(
            z=cm_normalized,
            x=class_names,
            y=class_names,
            colorscale='Blues',
            text=confusion_matrix,
            texttemplate="%{text}",
            textfont={"size": 16},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Predicted",
            yaxis_title="Actual",
            width=400,
            height=400
        )
        
        return fig
    
    def plot_trading_performance(self, dates: pd.Series, cumulative_returns: np.ndarray,
                                benchmark_returns: np.ndarray = None,
                                title: str = "Trading Performance") -> go.Figure:
        """
        거래 성과 시각화
        
        Args:
            dates: 날짜 시리즈
            cumulative_returns: 누적 수익률
            benchmark_returns: 벤치마크 누적 수익률
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        fig = go.Figure()
        
        # 전략 성과
        fig.add_trace(go.Scatter(
            x=dates,
            y=cumulative_returns,
            mode='lines',
            name='Strategy',
            line=dict(color=self.colors['primary'], width=2)
        ))
        
        # 벤치마크 성과 (있는 경우)
        if benchmark_returns is not None:
            fig.add_trace(go.Scatter(
                x=dates,
                y=benchmark_returns,
                mode='lines',
                name='Benchmark',
                line=dict(color=self.colors['secondary'], width=2)
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Cumulative Returns",
            hovermode='x unified',
            height=500
        )
        
        return fig
    
    def plot_price_direction_accuracy(self, dates: pd.Series, actual_direction: np.ndarray,
                                    predicted_direction: np.ndarray,
                                    window: int = 30, title: str = "Direction Prediction Accuracy") -> go.Figure:
        """
        방향성 예측 정확도 시각화
        
        Args:
            dates: 날짜 시리즈
            actual_direction: 실제 방향성
            predicted_direction: 예측 방향성
            window: 이동평균 윈도우
            title: 차트 제목
            
        Returns:
            Plotly Figure 객체
        """
        # 이동평균 정확도 계산
        correct_predictions = (actual_direction == predicted_direction).astype(int)
        rolling_accuracy = pd.Series(correct_predictions).rolling(window=window, min_periods=1).mean()
        
        fig = go.Figure()
        
        # 이동평균 정확도
        fig.add_trace(go.Scatter(
            x=dates,
            y=rolling_accuracy,
            mode='lines',
            name=f'{window}-Day Rolling Accuracy',
            line=dict(color=self.colors['primary'], width=2)
        ))
        
        # 50% 기준선
        fig.add_hline(y=0.5, line_dash="dash", line_color="red", 
                      annotation_text="Random Guess (50%)")
        
        # 전체 정확도 선
        overall_accuracy = np.mean(correct_predictions)
        fig.add_hline(y=overall_accuracy, line_dash="dot", line_color="green",
                      annotation_text=f"Overall Accuracy ({overall_accuracy:.1%})")
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Accuracy",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            hovermode='x unified',
            height=500
        )
        
        return fig
    
    def create_dashboard_plots(self, data: pd.DataFrame, actual: np.ndarray, 
                             predicted: np.ndarray, feature_importance: pd.DataFrame = None,
                             model_type: str = 'regression') -> Dict[str, go.Figure]:
        """
        대시보드용 차트 세트 생성
        
        Args:
            data: 원본 데이터
            actual: 실제 값
            predicted: 예측 값
            feature_importance: 특징 중요도
            model_type: 모델 타입
            
        Returns:
            차트 딕셔너리
        """
        plots = {}
        
        # 주가 차트
        plots['stock_price'] = self.plot_stock_price(data, "Stock Price Chart")
        
        # 예측 결과
        if 'Date' in data.columns:
            dates = data['Date'].iloc[:len(actual)]
            plots['prediction'] = self.plot_prediction_results(dates, actual, predicted, "Prediction vs Actual")
            
            # 방향성 정확도 (분류 모델인 경우)
            if model_type == 'classification':
                plots['direction_accuracy'] = self.plot_price_direction_accuracy(
                    dates, actual, predicted, title="Direction Prediction Accuracy"
                )
        
        # 잔차 분석 (회귀 모델인 경우)
        if model_type == 'regression':
            plots['residuals'] = self.plot_residuals(actual, predicted, "Residual Analysis")
        
        # 특징 중요도
        if feature_importance is not None and not feature_importance.empty:
            plots['feature_importance'] = self.plot_feature_importance(
                feature_importance, title="Top 20 Feature Importance"
            )
        
        return plots
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.metrics import r2_score
from typing import Dict, Any, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    """모델 성능 평가 클래스"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_regression(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          model_name: str = "Model") -> Dict[str, float]:
        """
        회귀 모델 평가
        
        Args:
            y_true: 실제 값
            y_pred: 예측 값
            model_name: 모델 이름
            
        Returns:
            평가 지표 딕셔너리
        """
        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R²': r2_score(y_true, y_pred),
            'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
        
        # 방향성 정확도 계산
        actual_direction = (np.diff(y_true) > 0).astype(int)
        pred_direction = (np.diff(y_pred) > 0).astype(int)
        
        if len(actual_direction) > 0:
            direction_accuracy = accuracy_score(actual_direction, pred_direction)
            metrics['Direction_Accuracy'] = direction_accuracy
        
        self.results[f"{model_name}_regression"] = metrics
        
        print(f"\n=== {model_name} 회귀 성능 ===")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"R²: {metrics['R²']:.4f}")
        print(f"MAPE: {metrics['MAPE']:.2f}%")
        if 'Direction_Accuracy' in metrics:
            print(f"방향성 정확도: {metrics['Direction_Accuracy']:.4f}")
        
        return metrics
    
    def evaluate_classification(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              y_pred_proba: np.ndarray = None,
                              model_name: str = "Model") -> Dict[str, Any]:
        """
        분류 모델 평가
        
        Args:
            y_true: 실제 클래스
            y_pred: 예측 클래스
            y_pred_proba: 예측 확률
            model_name: 모델 이름
            
        Returns:
            평가 지표 딕셔너리
        """
        metrics = {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, average='weighted'),
            'Recall': recall_score(y_true, y_pred, average='weighted'),
            'F1_Score': f1_score(y_true, y_pred, average='weighted'),
            'Classification_Report': classification_report(y_true, y_pred),
            'Confusion_Matrix': confusion_matrix(y_true, y_pred)
        }
        
        self.results[f"{model_name}_classification"] = metrics
        
        print(f"\n=== {model_name} 분류 성능 ===")
        print(f"정확도: {metrics['Accuracy']:.4f}")
        print(f"정밀도: {metrics['Precision']:.4f}")
        print(f"재현율: {metrics['Recall']:.4f}")
        print(f"F1 점수: {metrics['F1_Score']:.4f}")
        print("\n분류 보고서:")
        print(metrics['Classification_Report'])
        
        return metrics
    
    def calculate_trading_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                prices: np.ndarray, initial_capital: float = 10000) -> Dict[str, float]:
        """
        거래 성과 지표 계산
        
        Args:
            y_true: 실제 방향성 (0: 하락, 1: 상승)
            y_pred: 예측 방향성
            prices: 가격 데이터
            initial_capital: 초기 자본금
            
        Returns:
            거래 성과 지표 딕셔너리
        """
        # 수익률 계산
        returns = np.diff(prices) / prices[:-1]
        
        # 예측 기반 거래 수익률
        predicted_returns = []
        capital = initial_capital
        
        for i in range(len(y_pred)):
            if y_pred[i] == 1:  # 상승 예측시 매수
                predicted_returns.append(returns[i])
                capital *= (1 + returns[i])
            else:  # 하락 예측시 현금 보유
                predicted_returns.append(0)
        
        predicted_returns = np.array(predicted_returns)
        
        # 지표 계산
        metrics = {
            'Total_Return': (capital - initial_capital) / initial_capital,
            'Annualized_Return': ((capital / initial_capital) ** (252 / len(returns)) - 1),
            'Volatility': np.std(predicted_returns) * np.sqrt(252),
            'Max_Drawdown': self._calculate_max_drawdown(predicted_returns),
            'Winning_Rate': np.sum(predicted_returns > 0) / len(predicted_returns),
            'Avg_Win': np.mean(predicted_returns[predicted_returns > 0]) if np.sum(predicted_returns > 0) > 0 else 0,
            'Avg_Loss': np.mean(predicted_returns[predicted_returns < 0]) if np.sum(predicted_returns < 0) > 0 else 0
        }
        
        # 샤프 비율
        if metrics['Volatility'] > 0:
            metrics['Sharpe_Ratio'] = metrics['Annualized_Return'] / metrics['Volatility']
        else:
            metrics['Sharpe_Ratio'] = 0
        
        # 벤치마크 대비 성과 (단순 매수 보유)
        buy_hold_return = (prices[-1] - prices[0]) / prices[0]
        metrics['Excess_Return'] = metrics['Total_Return'] - buy_hold_return
        
        print(f"\n=== 거래 성과 분석 ===")
        print(f"총 수익률: {metrics['Total_Return']:.2%}")
        print(f"연환산 수익률: {metrics['Annualized_Return']:.2%}")
        print(f"변동성: {metrics['Volatility']:.2%}")
        print(f"최대 낙폭: {metrics['Max_Drawdown']:.2%}")
        print(f"샤프 비율: {metrics['Sharpe_Ratio']:.4f}")
        print(f"승률: {metrics['Winning_Rate']:.2%}")
        print(f"벤치마크 대비 초과수익: {metrics['Excess_Return']:.2%}")
        
        return metrics
    
    def _calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """
        최대 낙폭 계산
        
        Args:
            returns: 수익률 시계열
            
        Returns:
            최대 낙폭
        """
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return abs(drawdown.min())
    
    def compare_models(self, results_dict: Dict[str, Dict]) -> pd.DataFrame:
        """
        여러 모델 성과 비교
        
        Args:
            results_dict: 모델별 결과 딕셔너리
            
        Returns:
            비교 결과 DataFrame
        """
        comparison_data = []
        
        for model_name, metrics in results_dict.items():
            row = {'Model': model_name}
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    row[metric_name] = value
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        if not comparison_df.empty:
            print("\n=== 모델 성과 비교 ===")
            print(comparison_df.round(4))
        
        return comparison_df
    
    def create_evaluation_report(self, model_name: str, y_true: np.ndarray, 
                               y_pred: np.ndarray, prices: np.ndarray = None,
                               model_type: str = 'regression') -> Dict[str, Any]:
        """
        종합 평가 보고서 생성
        
        Args:
            model_name: 모델 이름
            y_true: 실제 값
            y_pred: 예측 값
            prices: 가격 데이터 (거래 분석용)
            model_type: 모델 타입 ('regression' 또는 'classification')
            
        Returns:
            종합 평가 결과
        """
        report = {'model_name': model_name, 'model_type': model_type}
        
        if model_type == 'regression':
            regression_metrics = self.evaluate_regression(y_true, y_pred, model_name)
            report['regression_metrics'] = regression_metrics
            
            # 방향성 분류 평가
            direction_true = (y_true > 0).astype(int)
            direction_pred = (y_pred > 0).astype(int)
            classification_metrics = self.evaluate_classification(
                direction_true, direction_pred, model_name=f"{model_name}_Direction"
            )
            report['direction_classification'] = classification_metrics
            
        else:  # classification
            classification_metrics = self.evaluate_classification(y_true, y_pred, model_name=model_name)
            report['classification_metrics'] = classification_metrics
        
        # 거래 분석 (가격 데이터가 있는 경우)
        if prices is not None:
            if model_type == 'classification':
                trading_metrics = self.calculate_trading_metrics(y_true, y_pred, prices)
            else:
                direction_pred = (y_pred > 0).astype(int)
                direction_true = (y_true > 0).astype(int)
                trading_metrics = self.calculate_trading_metrics(direction_true, direction_pred, prices)
            
            report['trading_metrics'] = trading_metrics
        
        return report
    
    def get_summary_statistics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        예측 결과 요약 통계
        
        Args:
            y_true: 실제 값
            y_pred: 예측 값
            
        Returns:
            요약 통계 딕셔너리
        """
        residuals = y_true - y_pred
        
        stats = {
            'Mean_True': np.mean(y_true),
            'Mean_Pred': np.mean(y_pred),
            'Std_True': np.std(y_true),
            'Std_Pred': np.std(y_pred),
            'Mean_Residual': np.mean(residuals),
            'Std_Residual': np.std(residuals),
            'Min_Residual': np.min(residuals),
            'Max_Residual': np.max(residuals)
        }
        
        return stats
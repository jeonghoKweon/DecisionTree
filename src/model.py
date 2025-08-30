import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
from typing import Tuple, Dict, Any, Optional, List
import joblib
import warnings
warnings.filterwarnings('ignore')

class StockPredictionModel:
    """Decision Tree 기반 주가 예측 모델"""
    
    def __init__(self, model_type: str = 'regression'):
        """
        Args:
            model_type: 'regression' 또는 'classification'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_column = None
        self.is_trained = False
        
        # 기본 하이퍼파라미터 (과적합 방지를 위해 더 엄격하게 설정)
        if model_type == 'regression':
            self.model = DecisionTreeRegressor(
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                random_state=42
            )
        else:
            self.model = DecisionTreeClassifier(
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                random_state=42,
                class_weight='balanced'
            )
    
    def prepare_data(self, data: pd.DataFrame, target_column: str, feature_columns: list = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        모델 학습을 위한 데이터 준비
        
        Args:
            data: 특징이 포함된 데이터
            target_column: 타겟 컬럼명
            feature_columns: 사용할 특징 컬럼 리스트
            
        Returns:
            X, y 배열
        """
        if feature_columns is None:
            # 기본적으로 숫자형 컬럼 중 타겟과 원본 OHLCV 제외
            exclude_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', target_column]
            feature_columns = [col for col in data.select_dtypes(include=[np.number]).columns 
                             if col not in exclude_cols and not any(keyword in col for keyword in ['future', 'direction'])]
        
        self.feature_columns = feature_columns
        self.target_column = target_column
        
        # 특징과 타겟 분리
        X = data[feature_columns].values
        y = data[target_column].values
        
        # 결측값 확인 및 처리
        if np.isnan(X).any() or np.isnan(y).any():
            print("경고: 결측값이 발견되었습니다. 해당 행을 제거합니다.")
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
            X = X[mask]
            y = y[mask]
        
        print(f"학습 데이터 준비 완료: {X.shape[0]}개 샘플, {X.shape[1]}개 특징")
        return X, y
    
    def train(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2, use_scaling: bool = True) -> Dict[str, Any]:
        """
        모델 학습
        
        Args:
            X: 특징 배열
            y: 타겟 배열
            test_size: 테스트 데이터 비율
            use_scaling: 특징 스케일링 사용 여부
            
        Returns:
            학습 결과 딕셔너리
        """
        # 분류 모델의 경우 클래스 분포 확인
        if self.model_type == 'classification':
            unique_classes = np.unique(y)
            if len(unique_classes) == 1:
                print(f"경고: 단일 클래스 문제입니다. 클래스: {unique_classes[0]}")
                print("모델 학습이 의미가 없으므로 더미 결과를 반환합니다.")
                return {
                    'X_train_shape': (len(X), X.shape[1]),
                    'X_test_shape': (0, X.shape[1]),
                    'train_accuracy': 1.0,
                    'test_accuracy': 1.0,
                    'warning': 'single_class_problem'
                }
        
        # 데이터 분할
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, 
                stratify=y if self.model_type == 'classification' and len(np.unique(y)) > 1 else None
            )
        except ValueError as e:
            print(f"데이터 분할 오류: {e}")
            # stratify 없이 재시도
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
        
        # 특징 스케일링
        if use_scaling:
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
        
        # 모델 학습
        print("모델 학습 중...")
        self.model.fit(X_train, y_train)
        
        # 예측
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        # 성능 평가
        results = {
            'X_train_shape': X_train.shape,
            'X_test_shape': X_test.shape,
        }
        
        if self.model_type == 'regression':
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            
            results.update({
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_score': self.model.score(X_train, y_train),
                'test_score': self.model.score(X_test, y_test)
            })
            
            print(f"학습 RMSE: {train_rmse:.4f}")
            print(f"테스트 RMSE: {test_rmse:.4f}")
            print(f"학습 R²: {results['train_score']:.4f}")
            print(f"테스트 R²: {results['test_score']:.4f}")
            
        else:  # classification
            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_test_pred)
            
            results.update({
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'classification_report': classification_report(y_test, y_test_pred)
            })
            
            print(f"학습 정확도: {train_acc:.4f}")
            print(f"테스트 정확도: {test_acc:.4f}")
        
        self.is_trained = True
        return results
    
    def hyperparameter_tuning(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, Any]:
        """
        하이퍼파라미터 튜닝
        
        Args:
            X: 특징 배열
            y: 타겟 배열
            cv: Cross-validation folds
            
        Returns:
            최적 파라미터 딕셔너리
        """
        print("하이퍼파라미터 튜닝 중...")
        
        # 파라미터 그리드
        param_grid = {
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [10, 20, 50],
            'min_samples_leaf': [5, 10, 20],
            'max_features': ['sqrt', 'log2', None]
        }
        
        # Grid Search
        grid_search = GridSearchCV(
            self.model, param_grid, cv=cv, 
            scoring='neg_mean_squared_error' if self.model_type == 'regression' else 'accuracy',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X, y)
        
        # 최적 모델로 업데이트
        self.model = grid_search.best_estimator_
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
        print(f"최적 파라미터: {results['best_params']}")
        print(f"최적 CV 점수: {results['best_score']:.4f}")
        
        return results
    
    def predict(self, X: np.ndarray, return_proba: bool = False) -> np.ndarray:
        """
        예측 수행
        
        Args:
            X: 특징 배열
            return_proba: 확률 반환 여부 (classification만 해당)
            
        Returns:
            예측 결과
        """
        if not self.is_trained:
            raise ValueError("모델이 학습되지 않았습니다.")
        
        # 스케일링 적용
        if hasattr(self.scaler, 'mean_'):
            X = self.scaler.transform(X)
        
        if self.model_type == 'classification' and return_proba:
            return self.model.predict_proba(X)
        else:
            return self.model.predict(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        특징 중요도 반환
        
        Returns:
            특징 중요도 DataFrame
        """
        if not self.is_trained:
            raise ValueError("모델이 학습되지 않았습니다.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filepath: str):
        """
        모델 저장
        
        Args:
            filepath: 저장할 파일 경로
        """
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        print(f"모델이 저장되었습니다: {filepath}")
    
    def load_model(self, filepath: str):
        """
        모델 로드
        
        Args:
            filepath: 로드할 파일 경로
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.target_column = model_data['target_column']
        self.model_type = model_data['model_type']
        self.is_trained = model_data['is_trained']
        
        print(f"모델이 로드되었습니다: {filepath}")
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, Any]:
        """
        교차 검증 수행
        
        Args:
            X: 특징 배열
            y: 타겟 배열
            cv: fold 수
            
        Returns:
            교차 검증 결과
        """
        scoring = 'neg_mean_squared_error' if self.model_type == 'regression' else 'accuracy'
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring=scoring)
        
        if self.model_type == 'regression':
            cv_scores = np.sqrt(-cv_scores)  # RMSE로 변환
            
        results = {
            'cv_scores': cv_scores,
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std()
        }
        
        print(f"교차 검증 결과 ({cv}-fold):")
        print(f"평균 점수: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        
        return results
    
    def predict_future(self, data: pd.DataFrame, feature_columns: List[str], 
                      target_days: int, original_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        실제 미래 주가 예측
        
        Args:
            data: 특징 데이터 (NaN 제거된 데이터)
            feature_columns: 사용할 특징 컬럼
            target_days: 예측할 일수
            original_data: 원본 데이터 (현재 날짜 확인용)
            
        Returns:
            미래 예측 결과 딕셔너리
        """
        if not self.is_trained:
            raise ValueError("모델이 학습되지 않았습니다.")
        
        # 현재 날짜와 가격 결정
        if original_data is not None:
            # 원본 데이터에서 실제 마지막 날짜와 가격 사용
            current_date = original_data['Date'].max()
            current_price = original_data['Close'].iloc[-1]
        else:
            # 특징 데이터에서 가져오기 (fallback)
            current_date = data['Date'].max()
            current_price = data['Close'].iloc[-1]
        
        # 미래 날짜 생성 (현재 날짜부터 n영업일 후)
        future_dates = []
        prediction_date = current_date
        business_days_added = 0
        
        while business_days_added < target_days:
            prediction_date += pd.Timedelta(days=1)
            # 주말 제외 (월요일=0, 일요일=6)
            if prediction_date.weekday() < 5:  # 월~금만
                future_dates.append(prediction_date)
                business_days_added += 1
        
        target_date = future_dates[-1]
        
        # 특징 데이터의 마지막 행에서 특징 추출
        last_features = data[feature_columns].iloc[-1:].values
        
        # 스케일링 적용
        if hasattr(self.scaler, 'mean_'):
            last_features = self.scaler.transform(last_features)
        
        # 예측 수행
        if self.model_type == 'regression':
            prediction = self.model.predict(last_features)[0]
            probability = None
            # 현재가 기준으로 미래 가격 계산
            future_price = current_price * (1 + prediction)
            direction = 1 if prediction > 0 else 0
        else:
            prediction = self.model.predict(last_features)[0]
            probabilities = self.model.predict_proba(last_features)[0]
            probability = probabilities[int(prediction)]
            direction = int(prediction)
            future_price = None
        
        result = {
            'current_date': current_date.strftime('%Y-%m-%d'),
            'current_price': current_price,
            'target_date': target_date.strftime('%Y-%m-%d'),
            'target_days': target_days,
            'prediction_type': self.model_type,
            'direction': direction,
            'direction_text': '상승' if direction == 1 else '하락',
            'probability': probability,
            'future_price': future_price,
            'future_dates': [d.strftime('%Y-%m-%d') for d in future_dates],
            'business_days_text': f"{current_date.strftime('%Y-%m-%d')} + {target_days} days"
        }
        
        return result
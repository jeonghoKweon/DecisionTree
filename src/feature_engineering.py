import pandas as pd
import numpy as np
from typing import List, Optional

class FeatureEngineering:
    """OHLCV 데이터 기반 특징 생성 클래스"""
    
    def __init__(self):
        self.features_data = None
    
    def create_basic_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        기본적인 가격 관련 특징 생성
        
        Args:
            data: OHLCV 데이터
            
        Returns:
            특징이 추가된 DataFrame
        """
        df = data.copy()
        
        # 가격 변화율
        df['price_change'] = df['Close'].pct_change()
        df['price_change_abs'] = df['price_change'].abs()
        
        # 일간 변동폭
        df['daily_range'] = (df['High'] - df['Low']) / df['Close']
        df['upper_shadow'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / df['Close']
        df['lower_shadow'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / df['Close']
        
        # 몸통 크기
        df['body_size'] = abs(df['Close'] - df['Open']) / df['Close']
        
        # 거래량 관련
        df['volume_change'] = df['Volume'].pct_change()
        df['price_volume'] = df['Close'] * df['Volume']
        
        return df
    
    def create_technical_indicators(self, data: pd.DataFrame, windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        기술적 지표 생성
        
        Args:
            data: OHLCV 데이터
            windows: 이동평균 기간 리스트
            
        Returns:
            기술적 지표가 추가된 DataFrame
        """
        df = data.copy()
        
        for window in windows:
            # 이동평균
            df[f'sma_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'volume_sma_{window}'] = df['Volume'].rolling(window=window).mean()
            
            # 이동평균 대비 가격 위치
            df[f'price_vs_sma_{window}'] = (df['Close'] - df[f'sma_{window}']) / df[f'sma_{window}']
            
            # 볼린저 밴드
            rolling_std = df['Close'].rolling(window=window).std()
            df[f'bb_upper_{window}'] = df[f'sma_{window}'] + (rolling_std * 2)
            df[f'bb_lower_{window}'] = df[f'sma_{window}'] - (rolling_std * 2)
            df[f'bb_position_{window}'] = (df['Close'] - df[f'bb_lower_{window}']) / (df[f'bb_upper_{window}'] - df[f'bb_lower_{window}'])
            
            # RSI (Relative Strength Index)
            if window >= 14:
                delta = df['Close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
                rs = gain / loss
                df[f'rsi_{window}'] = 100 - (100 / (1 + rs))
        
        return df
    
    def create_lag_features(self, data: pd.DataFrame, lag_periods: List[int] = [1, 2, 3, 5]) -> pd.DataFrame:
        """
        과거 데이터 특징 생성 (lag features)
        
        Args:
            data: 데이터
            lag_periods: lag 기간 리스트
            
        Returns:
            lag 특징이 추가된 DataFrame
        """
        df = data.copy()
        
        base_columns = ['Close', 'Volume', 'price_change', 'daily_range']
        
        for lag in lag_periods:
            for col in base_columns:
                if col in df.columns:
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def create_target_variable(self, data: pd.DataFrame, target_days: int = 1) -> pd.DataFrame:
        """
        타겟 변수 생성 (t+n일 후 주가 방향)
        
        Args:
            data: 데이터
            target_days: 예측할 일수
            
        Returns:
            타겟 변수가 추가된 DataFrame
        """
        df = data.copy()
        
        # t+n일 후 종가
        df[f'close_future_{target_days}'] = df['Close'].shift(-target_days)
        
        # 가격 변화율 (NaN 처리 포함)
        df[f'future_return_{target_days}'] = (df[f'close_future_{target_days}'] - df['Close']) / df['Close']
        
        # 방향성 (상승: 1, 하락: 0) - NaN은 그대로 유지
        future_return_col = f'future_return_{target_days}'
        df[f'direction_{target_days}'] = np.where(
            df[future_return_col].notna(),
            (df[future_return_col] > 0).astype(int),
            np.nan
        )
        
        return df
    
    def create_all_features(self, data: pd.DataFrame, target_days: int = 1) -> pd.DataFrame:
        """
        모든 특징을 생성하는 통합 함수
        
        Args:
            data: OHLCV 데이터
            target_days: 예측할 일수
            
        Returns:
            모든 특징이 포함된 DataFrame
        """
        print("기본 특징 생성 중...")
        df = self.create_basic_features(data)
        
        print("기술적 지표 생성 중...")
        df = self.create_technical_indicators(df)
        
        print("Lag 특징 생성 중...")
        df = self.create_lag_features(df)
        
        print("타겟 변수 생성 중...")
        df = self.create_target_variable(df, target_days)
        
        # 결측값이 있는 행 제거
        initial_rows = len(df)
        df = df.dropna()
        final_rows = len(df)
        
        print(f"특징 생성 완료: {initial_rows}행 → {final_rows}행 (결측값 제거)")
        print(f"총 특징 수: {len(df.columns)}개")
        
        self.features_data = df
        return df
    
    def get_feature_columns(self, exclude_target: bool = True) -> List[str]:
        """
        특징 컬럼 리스트 반환
        
        Args:
            exclude_target: 타겟 변수 제외 여부
            
        Returns:
            특징 컬럼 리스트
        """
        if self.features_data is None:
            return []
        
        # 제외할 컬럼들
        exclude_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        
        if exclude_target:
            # 타겟 관련 컬럼도 제외
            exclude_cols.extend([col for col in self.features_data.columns 
                                if any(keyword in col for keyword in ['future', 'direction', 'close_future'])])
        
        feature_cols = [col for col in self.features_data.columns if col not in exclude_cols]
        return feature_cols
    
    def get_feature_importance_data(self) -> pd.DataFrame:
        """
        특징 중요도 분석용 데이터 반환
        
        Returns:
            특징 중요도 분석용 DataFrame
        """
        if self.features_data is None:
            return pd.DataFrame()
        
        feature_cols = self.get_feature_columns(exclude_target=True)
        return self.features_data[feature_cols].describe()
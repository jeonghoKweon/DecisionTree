import pandas as pd
import numpy as np
from typing import Optional, Tuple

class DataLoader:
    """CSV 파일 불러오기 및 전처리를 담당하는 클래스"""
    
    def __init__(self):
        self.data = None
        self.original_data = None
    
    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        CSV 파일을 로드하고 기본적인 검증을 수행
        
        Args:
            file_path: CSV 파일 경로
            
        Returns:
            pandas DataFrame
        """
        try:
            self.original_data = pd.read_csv(file_path)
            self.data = self.original_data.copy()
            
            # 필수 컬럼 확인
            required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in self.data.columns]
            
            if missing_columns:
                raise ValueError(f"필수 컬럼이 누락되었습니다: {missing_columns}")
            
            # Date 컬럼을 datetime으로 변환
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            
            # 날짜 순으로 정렬
            self.data = self.data.sort_values('Date').reset_index(drop=True)
            
            print(f"데이터 로드 완료: {len(self.data)}개 행, {len(self.data.columns)}개 컬럼")
            return self.data
            
        except Exception as e:
            print(f"데이터 로드 중 오류 발생: {str(e)}")
            raise
    
    def validate_data(self) -> bool:
        """
        데이터 유효성 검사
        
        Returns:
            bool: 데이터가 유효한 경우 True
        """
        if self.data is None:
            return False
        
        # 결측값 확인
        if self.data.isnull().sum().sum() > 0:
            print("경고: 결측값이 발견되었습니다.")
            print(self.data.isnull().sum())
        
        # 음수 가격 확인
        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            if (self.data[col] <= 0).any():
                print(f"경고: {col} 컬럼에 음수 또는 0인 값이 있습니다.")
        
        # High >= Low 확인
        if (self.data['High'] < self.data['Low']).any():
            print("경고: High 가격이 Low 가격보다 낮은 데이터가 있습니다.")
        
        return True
    
    def clean_data(self) -> pd.DataFrame:
        """
        데이터 정리 및 전처리
        
        Returns:
            정리된 pandas DataFrame
        """
        if self.data is None:
            raise ValueError("데이터가 로드되지 않았습니다.")
        
        # 결측값 처리 (forward fill)
        self.data = self.data.ffill().bfill()
        
        # 이상치 제거 (가격이 0 이하인 경우)
        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            self.data = self.data[self.data[col] > 0]
        
        # High < Low인 경우 수정
        mask = self.data['High'] < self.data['Low']
        if mask.any():
            self.data.loc[mask, ['High', 'Low']] = self.data.loc[mask, ['Low', 'High']].values
        
        print(f"데이터 정리 완료: {len(self.data)}개 행")
        return self.data
    
    def get_data_info(self) -> dict:
        """
        데이터 정보 반환
        
        Returns:
            데이터 정보 딕셔너리
        """
        if self.data is None:
            return {}
        
        return {
            'total_rows': len(self.data),
            'date_range': {
                'start': self.data['Date'].min(),
                'end': self.data['Date'].max()
            },
            'columns': list(self.data.columns),
            'missing_values': self.data.isnull().sum().to_dict(),
            'data_types': self.data.dtypes.to_dict()
        }
"""数据获取与清洗模块"""
import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict
from datetime import datetime

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from quant.tushare.client import TushareClient
from config import DEFAULT_START_DATE, DEFAULT_END_DATE


class DataFetcher:
    """A股数据获取器"""
    
    def __init__(self, token: str = None):
        self.client = TushareClient(token)
    
    def get_daily_data(self, ts_code: str,
                       start_date: str = DEFAULT_START_DATE,
                       end_date: str = DEFAULT_END_DATE,
                       adjust: str = "qfq") -> pd.DataFrame:
        """获取日线数据（带复权）
        
        Args:
            ts_code: 股票代码，如 '000001.SZ'
            start_date: 开始日期
            end_date: 结束日期
            adjust: 复权类型 'qfq'/'hfq'/'None'
        """
        # 基础行情
        df = self.client.get_daily(ts_code, start_date, end_date)
        if df is None or len(df) == 0:
            return pd.DataFrame()
        
        # 获取复权因子
        adj_df = self.client.get_adj_factor(ts_code, start_date, end_date)
        
        if adj_df is not None and len(adj_df) > 0:
            df = df.merge(adj_df, on="trade_date", how="left")
            df["adj_factor"] = df["adj_factor"].ffill()
            
            # 复权价格
            if adjust == "qfq":
                for col in ["open", "high", "low", "close"]:
                    df[col] = df[col] * df["adj_factor"]
            elif adjust == "hfq":
                # 后复权
                df["close"] = df["close"] * df["adj_factor"]
                df["open"] = df["open"] * df["adj_factor"]
                df["high"] = df["high"] * df["adj_factor"]
                df["low"] = df["low"] * df["adj_factor"]
        
        # 标准化列名
        df = df.rename(columns={
            "trade_date": "date",
            "vol": "volume"
        })
        
        # 转换日期格式
        df["date"] = pd.to_datetime(df["date"])
        
        # 确保必要的列存在
        required_cols = ["date", "open", "high", "low", "close", "volume"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan
        
        return df[required_cols].reset_index(drop=True)
    
    def get_minute_data(self, ts_code: str,
                        start_date: str,
                        end_date: str,
                        freq: str = "60") -> pd.DataFrame:
        """获取分钟线数据
        
        Args:
            ts_code: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            freq: 频率 '60'/'30'/'15'/'5'/'1'
        """
        df = self.client.get_minute(ts_code, start_date, end_date, freq)
        if df is None or len(df) == 0:
            return pd.DataFrame()
        
        # 标准化
        df = df.rename(columns={
            "trade_time": "date",
            "vol": "volume"
        })
        
        df["date"] = pd.to_datetime(df["date"])
        
        required_cols = ["date", "open", "high", "low", "close", "volume"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan
        
        return df[required_cols].reset_index(drop=True)
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗数据
        
        1. 删除空值行
        2. 去除异常值
        3. 按日期排序
        """
        if df.empty:
            return df
        
        original_len = len(df)
        
        # 删除必要列的空值
        required = ["date", "open", "high", "low", "close", "volume"]
        df = df.dropna(subset=required)
        
        # 过滤异常值：收盘价为负或0
        df = df[df["close"] > 0]
        
        # 过滤涨跌停异常（开盘=收盘但不为平盘）
        df = df[~((df["open"] == df["close"]) & (df["high"] == df["low"]) & (df["open"] > 0))]
        
        # 排序
        df = df.sort_values("date").reset_index(drop=True)
        
        print(f"[DataCleaner] 清洗: {original_len} -> {len(df)} 条 ({len(df)/original_len*100:.1f}%)")
        
        return df
    
    def get_multiple_stocks(self, ts_codes: list,
                            start_date: str = DEFAULT_START_DATE,
                            end_date: str = DEFAULT_END_DATE,
                            adjust: str = "qfq") -> Dict[str, pd.DataFrame]:
        """批量获取多只股票数据
        
        Returns:
            Dict[ts_code, DataFrame]
        """
        result = {}
        for code in ts_codes:
            try:
                df = self.get_daily_data(code, start_date, end_date, adjust)
                if not df.empty:
                    result[code] = df
                    print(f"[DataFetcher] {code}: {len(df)} 条")
                else:
                    print(f"[DataFetcher] {code}: 无数据")
            except Exception as e:
                print(f"[DataFetcher] {code}: 错误 - {e}")
        
        return result
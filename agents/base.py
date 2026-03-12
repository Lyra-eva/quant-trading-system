"""
数据获取模块
对接 Tushare
"""
import tushare as ts
from typing import List, Optional
import pandas as pd
from datetime import datetime, timedelta

from quant.config import TUSHARE_TOKEN
from quant.data.local_db import LocalDB


class TushareData:
    """Tushare 数据获取器"""
    
    def __init__(self, token: Optional[str] = None):
        self.token = token or TUSHARE_TOKEN
        if self.token:
            ts.set_token(self.token)
            self.pro = ts.pro_api()
        self.db = LocalDB()
    
    def get_daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取日线数据
        ts_code: 股票代码，如 "000001.SZ"
        """
        # 尝试从本地获取
        min_date, max_date = self.db.get_daily_date_range(ts_code)
        
        if min_date and max_date:
            # 有数据，只取增量
            if start_date >= min_date and end_date <= max_date:
                return self.db.get_daily_data(ts_code, start_date, end_date)
        
        # 从网络获取
        try:
            df = ts.pro_bar(
                ts_code=ts_code,
                start_date=start_date.replace("-", ""),
                end_date=end_date.replace("-", ""),
                asset="E",
                adj="qfq"
            )
            
            if df is not None and not df.empty:
                # 整理列名
                df = df.rename(columns={
                    "ts_code": "ts_code",
                    "trade_date": "trade_date",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "vol": "vol",
                    "amount": "amount",
                })
                df = df.sort_values("trade_date")
                
                # 保存到本地
                self.db.save_daily_data(df, ts_code)
                
                return self.db.get_daily_data(ts_code, start_date, end_date)
                
        except Exception as e:
            print(f"获取数据失败: {e}")
        
        return pd.DataFrame()
    
    def get_realtime_quote(self, ts_codes: List[str]) -> pd.DataFrame:
        """获取实时行情"""
        try:
            return ts.realtime_quote(tscode=",".join(ts_codes))
        except Exception as e:
            print(f"获取实时行情失败: {e}")
            return pd.DataFrame()
    
    def get_stock_basic(self) -> pd.DataFrame:
        """获取股票基本信息"""
        try:
            return self.pro.stock_basic(exchange='', list_status='L', fields='ts_code,symbol,name,area,industry,list_date')
        except:
            return ts.get_stock_basic()
    
    def get_index_daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取指数日线"""
        try:
            return ts.pro_bar(
                ts_code=ts_code,
                start_date=start_date.replace("-", ""),
                end_date=end_date.replace("-", ""),
                asset="I",
            )
        except Exception as e:
            print(f"获取指数数据失败: {e}")
            return pd.DataFrame()


# 全局实例
data_provider = TushareData()
"""Tushare 客户端封装"""
import tushare as ts
from typing import Optional, List, Dict, Any
import pandas as pd
from datetime import datetime

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import TUSHARE_TOKEN


class TushareClient:
    """Tushare API 客户端"""
    
    def __init__(self, token: str = None):
        self.token = token or TUSHARE_TOKEN
        self._pro = None
    
    @property
    def pro(self):
        """懒加载 pro 接口"""
        if self._pro is None:
            ts.set_token(self.token)
            self._pro = ts.pro_api()
        return self._pro
    
    def get_stock_basic(self, exchange: str = "SSE", 
                        list_status: str = "L") -> pd.DataFrame:
        """获取股票基本信息"""
        return self.pro.stock_basic(
            exchange=exchange,
            list_status=list_status,
            fields="ts_code,symbol,name,area,industry,list_date"
        )
    
    def get_daily(self, ts_code: str, start_date: str, 
                  end_date: str) -> pd.DataFrame:
        """获取日线数据"""
        df = self.pro.daily(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date
        )
        if df is not None and len(df) > 0:
            df = df.sort_values("trade_date").reset_index(drop=True)
        return df
    
    def get_minute(self, ts_code: str, start_date: str,
                   end_date: str, freq: str = "60") -> pd.DataFrame:
        """获取分钟线数据
        
        Args:
            ts_code: 股票代码，如 '000001.SZ'
            start_date: 开始日期，如 '20240101'
            end_date: 结束日期，如 '20240102'
            freq: 频率，'60'/'30'/'15'/'5'/'1'
        """
        # 分钟线接口
        df = self.pro.minute(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date,
            freq=freq
        )
        if df is not None and len(df) > 0:
            df = df.sort_values("trade_time").reset_index(drop=True)
        return df
    
    def get_adj_factor(self, ts_code: str, start_date: str,
                       end_date: str) -> pd.DataFrame:
        """获取复权因子"""
        return self.pro.adj_factor(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date
        )
    
    def get_trade_cal(self, start_date: str, end_date: str,
                      exchange: str = "SSE") -> pd.DataFrame:
        """获取交易日历"""
        return self.pro.trade_cal(
            start_date=start_date,
            end_date=end_date,
            exchange=exchange
        )
    
    def get_daily_basic(self, trade_date: str) -> pd.DataFrame:
        """获取每日基本面数据（包含换手率、市值等）"""
        return self.pro.daily_basic(
            trade_date=trade_date,
            fields="ts_code,turnover_rate,turnover_rate_f,volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_share,float_share,free_share,total_mv,circ_mv"
        )
    
    def get_moneyflow(self, ts_code: str, start_date: str,
                      end_date: str) -> pd.DataFrame:
        """获取资金流向数据"""
        try:
            return self.pro.moneyflow(
                ts_code=ts_code,
                start_date=start_date,
                end_date=end_date,
                fields="ts_code,trade_date,net_main_inflow,main_inflow,small_inflow,net_huge_inflow,net_large_inflow,net_medium_inflow,net_small_inflow,turnover"
            )
        except Exception as e:
            # 如果接口不可用，返回空DataFrame
            return pd.DataFrame()
    
    def get_concept_list(self) -> pd.DataFrame:
        """获取概念板块列表"""
        try:
            return self.pro.concept()
        except Exception as e:
            print(f"[TushareClient] 获取概念列表失败: {e}")
            return pd.DataFrame()
    
    def get_concept_stocks(self, concept: str) -> pd.DataFrame:
        """获取概念板块成分股"""
        try:
            # 先获取概念代码
            df_concept = self.pro.concept(concept_name=concept)
            if df_concept is None or df_concept.empty:
                return pd.DataFrame()
            
            concept_code = df_concept.iloc[0].get("code", "")
            if not concept_code:
                return pd.DataFrame()
            
            # 获取成分股
            return self.pro.concept_detail(concept_code=concept_code)
        except Exception as e:
            print(f"[TushareClient] 获取概念成分股失败: {e}")
            return pd.DataFrame()
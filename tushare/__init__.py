"""quant.tushare - A股数据获取模块

Usage:
    from quant.tushare import DataFetcher, VectorBTAdapter
    
    # 获取数据
    fetcher = DataFetcher()
    df = fetcher.get_daily_data("000001.SZ", "20240101", "20240301")
    
    # 转换为 VectorBT 格式
    adapter = VectorBTAdapter()
    vbt_df = adapter.to_vectorbt(df)
    
    # 回测
    result = adapter.run_ma_crossover_backtest(df, fast_10, slow_30)
"""
from .client import TushareClient
from .fetcher import DataFetcher
from .vectorbt_adapter import VectorBTAdapter

__all__ = ["TushareClient", "DataFetcher", "VectorBTAdapter"]
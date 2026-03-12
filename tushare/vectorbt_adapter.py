"""VectorBT 格式适配器"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

# 尝试导入 vectorbt
try:
    import vectorbt as vbt
    VBT_AVAILABLE = True
except ImportError:
    VBT_AVAILABLE = False
    print("[VectorBTAdapter] warning: vectorbt not installed")


class VectorBTAdapter:
    """VectorBT 格式适配器
    
    VectorBT 需要的格式:
    - date 作为 index (DatetimeIndex)
    - columns: open, high, low, close, volume
    """
    
    def __init__(self):
        self.available = VBT_AVAILABLE
    
    @staticmethod
    def to_vectorbt(df: pd.DataFrame) -> pd.DataFrame:
        """转换为 VectorBT 格式
        
        Args:
            df: 原始 DataFrame，需包含 date/open/high/low/close/volume
        
        Returns:
            符合 VectorBT 格式的 DataFrame
        """
        if df.empty:
            return pd.DataFrame()
        
        # 复制避免修改原数据
        result = df.copy()
        
        # 确保列名正确
        rename_map = {
            "trade_date": "date",
            "vol": "volume"
        }
        result = result.rename(columns=rename_map)
        
        # 设置日期索引
        if "date" in result.columns:
            result["date"] = pd.to_datetime(result["date"])
            result = result.set_index("date")
        
        # 确保列顺序
        ohlcv_cols = ["open", "high", "low", "close", "volume"]
        available_cols = [c for c in ohlcv_cols if c in result.columns]
        result = result[available_cols]
        
        # 转换为正确类型
        for col in available_cols:
            result[col] = pd.to_numeric(result[col], errors="coerce")
        
        return result
    
    @staticmethod
    def from_vectorbt(df: pd.DataFrame) -> pd.DataFrame:
        """从 VectorBT 格式转换回普通格式
        
        Args:
            df: VectorBT 格式 DataFrame
        
        Returns:
            普通 DataFrame，date 作为列
        """
        if df.empty:
            return pd.DataFrame()
        
        result = df.copy()
        result = result.reset_index()
        
        # 重命名 index 为 date
        if "date" not in result.columns:
            # 尝试找日期列
            date_cols = [c for c in result.columns if "date" in c.lower() or "time" in c.lower()]
            if date_cols:
                result = result.rename(columns={date_cols[0]: "date"})
        
        return result
    
    def create_portfolio_from_signals(self, close: pd.Series,
                                       entries: pd.Series,
                                       exits: pd.Series,
                                       init_cash: float = 100000.0,
                                       fees: float = 0.001) -> Optional[object]:
        """基于信号创建 VectorBT 投资组合
        
        Args:
            close: 收盘价序列
            entries: 入场信号 (bool Series)
            exits: 出场信号 (bool Series)
            init_cash: 初始资金
            fees: 手续费率
        
        Returns:
            VectorBT Portfolio 对象
        """
        if not self.available:
            print("[VectorBTAdapter] vectorbt not available")
            return None
        
        try:
            portfolio = vbt.Portfolio.from_signals(
                close=close,
                entries=entries,
                exits=exits,
                init_cash=init_cash,
                fees=fees
            )
            return portfolio
        except Exception as e:
            print(f"[VectorBTAdapter] 创建组合失败: {e}")
            return None
    
    def create_signals_ma_cross(self, close: pd.Series,
                                 fast_ma: int = 10,
                                 slow_ma: int = 30) -> tuple:
        """生成均线交叉信号
        
        Args:
            close: 收盘价
            fast_ma: 快速均线周期
            slow_ma: 慢速均线周期
        
        Returns:
            (entries, exits) 信号对
        """
        if not self.available:
            return None, None
        
        fast = vbt.indicators.SimpleMovingAverage.run(close, window=fast_ma)
        slow = vbt.indicators.SimpleMovingAverage.run(close, window=slow_ma)
        
        entries = fast.ma_crossed_above(slow)
        exits = fast.ma_crossed_below(slow)
        
        return entries, exits
    
    def run_ma_crossover_backtest(self, df: pd.DataFrame,
                                   fast_ma: int = 10,
                                   slow_ma: int = 30,
                                   init_cash: float = 100000.0,
                                   fees: float = 0.001) -> Optional[dict]:
        """运行均线交叉回测
        
        Args:
            df: 包含 OHLCV 的 DataFrame
            fast_ma: 快速均线周期
            slow_ma: 慢速均线周期
            init_cash: 初始资金
            fees: 手续费率
        
        Returns:
            回测结果字典
        """
        if not self.available:
            print("[VectorBTAdapter] vectorbt not available")
            return None
        
        # 转换为 VectorBT 格式
        vbt_df = self.to_vectorbt(df)
        close = vbt_df["close"]
        
        # 生成信号
        entries, exits = self.create_signals_ma_cross(close, fast_ma, slow_ma)
        
        # 创建组合
        portfolio = self.create_portfolio_from_signals(
            close, entries, exits, init_cash, fees
        )
        
        if portfolio is None:
            return None
        
        # 获取统计信息
        stats = portfolio.stats()
        
        return {
            "total_return": stats.get("total_return", 0),
            "sharpe_ratio": stats.get("sharpe_ratio", 0),
            "max_drawdown": stats.get("max_drawdown", 0),
            "win_rate": stats.get("win_rate", 0),
            "num_trades": stats.get("num_trades", 0),
            "portfolio": portfolio
        }
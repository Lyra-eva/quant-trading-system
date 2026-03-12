"""
策略模块
"""
from quant.strategy.stock_pool_config import (
    FUND_FLOW_CONFIG,
    MOMENTUM_CONFIG,
    CONCEPT_CONFIG,
    COMMON_CONFIG,
)

from quant.strategy.stock_pool_backtest import (
    QuickBacktest,
    MockBacktest,
)

__all__ = [
    # 配置
    "FUND_FLOW_CONFIG",
    "MOMENTUM_CONFIG",
    "CONCEPT_CONFIG",
    "COMMON_CONFIG",
    # 回测
    "QuickBacktest",
    "MockBacktest",
]
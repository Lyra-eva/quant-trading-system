"""
quant.execution - 交易执行模块

包含:
- simulator: 交易模拟器
- order_manager: 订单管理器
- slippage: 滑点计算
"""
from .simulator import (
    Order,
    Trade,
    Position,
    Account,
    TradingSimulator,
    create_simulator
)

from .order_manager import (
    OrderType,
    OrderSide,
    OrderStatus,
    TradingSession,
    PriceLimitStatus,
    OrderRequest,
    BatchOrderRequest,
    OrderRecord,
    LimitUpConfig,
    LimitDownConfig,
    PositionInfo,
    OrderManager
)

from .slippage import (
    SlippageConfig,
    MarketCondition,
    DynamicSlippage,
    AdaptiveSlippage,
    create_slippage_calculator,
    quick_slippage
)

__all__ = [
    # simulator
    'Order',
    'Trade', 
    'Position',
    'Account',
    'TradingSimulator',
    'create_simulator',
    
    # order_manager
    'OrderType',
    'OrderSide',
    'OrderStatus',
    'TradingSession',
    'PriceLimitStatus',
    'OrderRequest',
    'BatchOrderRequest',
    'OrderRecord',
    'LimitUpConfig',
    'LimitDownConfig',
    'PositionInfo',
    'OrderManager',
    
    # slippage
    'SlippageConfig',
    'MarketCondition',
    'DynamicSlippage',
    'AdaptiveSlippage',
    'create_slippage_calculator',
    'quick_slippage'
]
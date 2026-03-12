"""
滑点计算模块 - 根据行情波动动态调整滑点

A股特点:
- 波动大时滑点大(急涨急跌)
- 波动小时滑点小
- 市价单滑点 > 限价单
- 涨跌停附近滑点大
- 流动性差股票滑点大
"""
import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass
from enum import Enum


class MarketCondition(Enum):
    """市场状态"""
    NORMAL = "normal"           # 正常
    VOLATILE = "volatile"       # 波动大
    EXTREME = "extreme"         # 极端波动
    LIMIT_UP = "limit_up"       # 涨停附近
    LIMIT_DOWN = "limit_down"   # 跌停附近


@dataclass
class SlippageConfig:
    """滑点配置"""
    # 基础滑点 (千分比)
    base_slippage: float = 0.001
    
    # 市价单加成
    market_order_multiplier: float = 1.5
    
    # 波动率加成
    volatility_multiplier: float = 2.0
    
    # 涨跌停加成
    limit_multiplier: float = 2.0
    
    # 流动性加成 (成交额门槛)
    liquidity_threshold: float = 1e8  # 1亿
    illiquid_multiplier: float = 1.5
    
    # 涨跌幅阈值
    price_limit_ratio: float = 0.1


class DynamicSlippage:
    """动态滑点计算器"""
    
    def __init__(self, config: Optional[SlippageConfig] = None):
        self.config = config or SlippageConfig()
        self._price_cache: Dict[str, list] = {}  # 用于计算波动率
    
    def calculate(
        self,
        price: float,
        order_type: str,
        action: str,
        volatility: Optional[float] = None,
        volume: Optional[int] = None,
        turnover: Optional[float] = None,
        high_price: Optional[float] = None,
        low_price: Optional[float] = None,
        prev_close: Optional[float] = None,
        limit_up_price: Optional[float] = None,
        limit_down_price: Optional[float] = None,
    ) -> float:
        """
        计算滑点 (返回比例, 如0.001表示千分之一)
        
        Args:
            price: 当前价格
            order_type: 'market' 或 'limit'
            action: 'buy' 或 'sell'
            volatility: 波动率 (可选, 如0.02表示2%)
            volume: 委托数量
            turnover: 成交额(元)
            high_price: 最高价
            low_price: 最低价
            prev_close: 昨收价
            limit_up_price: 涨停价
            limit_down_price: 跌停价
            
        Returns:
            滑点比例 (如0.001)
        """
        # 基础滑点
        slippage = self.config.base_slippage
        
        # 1. 市价单加成
        if order_type == 'market':
            slippage *= self.config.market_order_multiplier
        
        # 2. 计算波动率加成
        if volatility is not None:
            # 使用实际波动率
            vol_factor = 1 + volatility * self.config.volatility_multiplier
            slippage *= vol_factor
        elif high_price is not None and low_price is not None and price > 0:
            # 从日内Range计算波动率
            daily_range = (high_price - low_price) / price
            vol_factor = 1 + daily_range * self.config.volatility_multiplier
            slippage *= vol_factor
        elif prev_close is not None and price > 0:
            # 从跳空计算波动率
            gap = abs(price - prev_close) / prev_close
            vol_factor = 1 + gap * self.config.volatility_multiplier
            slippage *= vol_factor
        
        # 3. 涨跌停附近加成
        if limit_up_price is not None and prev_close is not None:
            distance_to_limit = (limit_up_price - price) / price
            if distance_to_limit < 0.02:  # 距离涨停2%以内
                slippage *= self.config.limit_multiplier
        
        if limit_down_price is not None and prev_close is not None:
            distance_to_limit = (price - limit_down_price) / price
            if distance_to_limit < 0.02:  # 距离跌停2%以内
                slippage *= self.config.limit_multiplier
        
        # 4. 流动性加成 (成交额小、滑量委托大)
        if turnover is not None and turnover < self.config.liquidity_threshold:
            slippage *= self.config.illiquid_multiplier
        
        if volume is not None and volume > 100000:  # 大单10万股+
            slippage *= 1.2
        
        # 5. 方向加成 (卖出时受印花税影响, 实际成本更高)
        if action == 'sell':
            slippage *= 1.1
        
        return min(slippage, 0.03)  # 最多3%
    
    def calculate_price(
        self,
        price: float,
        order_type: str,
        action: str,
        **kwargs
    ) -> float:
        """
        计算滑点后的实际价格
        
        Args:
            price: 基准价格
            order_type: 'market' 或 'limit'
            action: 'buy' 或 'sell'
            **kwargs: 同calculate的参数
            
        Returns:
            滑点后的实际成交价格
        """
        slippage_ratio = self.calculate(price, order_type, action, **kwargs)
        
        if action == 'buy':
            # 买入: 价格上涨
            return price * (1 + slippage_ratio)
        else:
            # 卖出: 价格下降
            return price * (1 - slippage_ratio)
    
    def get_market_condition(
        self,
        price: float,
        high_price: Optional[float] = None,
        low_price: Optional[float] = None,
        prev_close: Optional[float] = None,
        avg_vol: Optional[float] = None,
    ) -> MarketCondition:
        """
        判断市场状态
        
        Args:
            price: 当前价格
            high_price: 最高价
            low_price: 最低价
            prev_close: 昨收价
            avg_vol: 平均成交量
            
        Returns:
            MarketCondition枚举
        """
        if prev_close and high_price and low_price:
            # 计算涨跌幅
            change_pct = (price - prev_close) / prev_close
            
            # 距离涨跌停
            limit_up = prev_close * (1 + self.config.price_limit_ratio)
            limit_down = prev_close * (1 - self.config.price_limit_ratio)
            
            if price >= limit_up * 0.998:  # 非常接近涨停
                return MarketCondition.LIMIT_UP
            elif price <= limit_down * 1.002:  # 非常接近跌停
                return MarketCondition.LIMIT_DOWN
            
            # 日内波动
            daily_range = (high_price - low_price) / price
            if daily_range > 0.05:  # 日内波动超过5%
                return MarketCondition.EXTREME
            elif daily_range > 0.03:  # 日内波动超过3%
                return MarketCondition.VOLATILE
        
        return MarketCondition.NORMAL
    
    def add_price_data(self, code: str, price: float):
        """添加价格数据(用于计算波动率)"""
        if code not in self._price_cache:
            self._price_cache[code] = []
        
        self._price_cache[code].append(price)
        
        # 只保留最近N个数据
        if len(self._price_cache[code]) > 100:
            self._price_cache[code] = self._price_cache[code][-100:]
    
    def calculate_historical_volatility(self, code: str) -> Optional[float]:
        """计算历史波动率"""
        if code not in self._price_cache or len(self._price_cache[code]) < 2:
            return None
        
        prices = np.array(self._price_cache[code])
        returns = np.diff(prices) / prices[:-1]
        
        # 年化波动率 (假设252个交易日)
        if len(returns) > 0:
            return np.std(returns) * np.sqrt(252)
        return None
    
    def get_intraday_volatility(
        self,
        price: float,
        high_price: float,
        low_price: float
    ) -> float:
        """
        计算日内波动率
        
        基于日内高低点计算
        """
        if price <= 0:
            return 0
        return (high_price - low_price) / price


class AdaptiveSlippage(DynamicSlippage):
    """
    自适应滑点 - 根据历史数据自动调整参数
    
    适用于实盘, 可以根据实际成交情况修正滑点估计
    """
    
    def __init__(self, config: Optional[SlippageConfig] = None):
        super().__init__(config)
        
        # 成交记录用于修正
        self._fill_records: list = []  # [(expected_price, actual_price, action), ...]
        
        # 滑点估计修正因子
        self._correction_factor: float = 1.0
    
    def record_fill(
        self,
        expected_price: float,
        actual_price: float,
        action: str
    ):
        """记录成交用于修正"""
        if expected_price <= 0:
            return
        
        if action == 'buy':
            observed_slippage = (actual_price - expected_price) / expected_price
        else:
            observed_slippage = (expected_price - actual_price) / expected_price
        
        self._fill_records.append(observed_slippage)
        
        # 保持最近100条记录
        if len(self._fill_records) > 100:
            self._fill_records = self._fill_records[-100:]
        
        # 更新修正因子 (使用移动平均)
        if len(self._fill_records) >= 10:
            recent_slippage = np.mean(self._fill_records[-10:])
            expected = self.config.base_slippage
            if expected > 0:
                self._correction_factor = recent_slippage / expected
    
    def calculate(self, *args, **kwargs) -> float:
        """计算滑点(带修正)"""
        base_slippage = super().calculate(*args, **kwargs)
        
        # 应用修正因子
        corrected = base_slippage * self._correction_factor
        
        return min(corrected, 0.03)
    
    def get_statistics(self) -> dict:
        """获取滑点统计"""
        if not self._fill_records:
            return {
                'correction_factor': self._correction_factor,
                'sample_count': 0,
                'mean_observed_slippage': None,
                'std_observed_slippage': None
            }
        
        return {
            'correction_factor': self._correction_factor,
            'sample_count': len(self._fill_records),
            'mean_observed_slippage': np.mean(self._fill_records),
            'std_observed_slippage': np.std(self._fill_records)
        }


# ============== 便捷函数 ==============

def create_slippage_calculator(
    mode: str = 'dynamic',
    **kwargs
) -> DynamicSlippage:
    """
    创建滑点计算器
    
    Args:
        mode: 'dynamic' 或 'adaptive'
        **kwargs: 配置参数
        
    Returns:
        滑点计算器实例
    """
    config = SlippageConfig(**kwargs)
    
    if mode == 'dynamic':
        return DynamicSlippage(config)
    elif mode == 'adaptive':
        return AdaptiveSlippage(config)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def quick_slippage(
    price: float,
    order_type: str,
    action: str,
    volatility: float = None,
) -> float:
    """
    快速滑点计算 (静态方法)
    
    适用于简单场景
    """
    calculator = DynamicSlippage()
    return calculator.calculate(price, order_type, action, volatility=volatility)


# ============== 测试 ==============

if __name__ == '__main__':
    print("=== 滑点计算测试 ===")
    
    calculator = DynamicSlippage()
    
    # 场景1: 正常市价买入
    slippage = calculator.calculate(
        price=10.0,
        order_type='market',
        action='buy',
        volatility=0.02
    )
    print(f"正常市价买入滑点: {slippage:.4f} ({slippage*100:.2f}‰)")
    
    # 场景2: 限价卖出
    slippage = calculator.calculate(
        price=10.0,
        order_type='limit',
        action='sell',
        volatility=0.02
    )
    print(f"限价卖出滑点: {slippage:.4f} ({slippage*100:.2f}‰)")
    
    # 场景3: 涨停附近市价买入
    slippage = calculator.calculate(
        price=10.8,
        order_type='market',
        action='buy',
        prev_close=10.0,
        limit_up_price=11.0
    )
    print(f"涨停附近买入滑点: {slippage:.4f} ({slippage*100:.2f}‰)")
    
    # 场景4: 高波动
    slippage = calculator.calculate(
        price=10.0,
        order_type='market',
        action='buy',
        high_price=10.8,
        low_price=9.2
    )
    print(f"高波动买入滑点: {slippage:.4f} ({slippage*100:.2f}‰)")
    
    # 场景5: 流动性差
    slippage = calculator.calculate(
        price=10.0,
        order_type='market',
        action='buy',
        turnover=5e7  # 5000万成交额
    )
    print(f"流动性差滑点: {slippage:.4f} ({slippage*100:.2f}‰)")
    
    # 场景6: 价格计算
    final_price = calculator.calculate_price(
        price=10.0,
        order_type='market',
        action='buy'
    )
    print(f"\n基准价10.0元, 市价买入后实际价格: {final_price:.4f}")
    
    final_price = calculator.calculate_price(
        price=10.0,
        order_type='market',
        action='sell'
    )
    print(f"基准价10.0元, 市价卖出后实际价格: {final_price:.4f}")
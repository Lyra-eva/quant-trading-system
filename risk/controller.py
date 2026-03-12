"""
风控模块 - 止损止盈、仓位管理、单日最大亏损限制
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import warnings


@dataclass
class RiskRule:
    """风控规则基类"""
    name: str
    enabled: bool = True
    
    def check(self, context: 'RiskContext') -> Tuple[bool, str]:
        """检查规则是否触发"""
        raise NotImplementedError


@dataclass
class RiskContext:
    """风控上下文"""
    date: str
    current_time: str
    
    # 账户状态
    cash: float
    total_value: float
    position_value: float
    
    # 当日盈亏
    daily_pnl: float
    daily_pnl_ratio: float
    
    # 持仓信息
    positions: Dict[str, 'PositionInfo']
    
    # 待执行订单
    pending_orders: List['OrderInfo']
    
    # 昨日收盘持仓(用于计算真实当日盈亏)
    yesterday_positions: Dict[str, float] = field(default_factory=dict)


@dataclass
class PositionInfo:
    """持仓信息"""
    code: str
    volume: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_ratio: float
    buy_date: str  # 用于T+1判断


@dataclass
class OrderInfo:
    """订单信息"""
    code: str
    action: str  # 'buy' or 'sell'
    volume: int
    price: float
    order_type: str = 'market'  # 'market' or 'limit'


@dataclass
class RiskResult:
    """风控检查结果"""
    allowed: bool
    message: str
    modified_orders: List[OrderInfo] = field(default_factory=list)
    forced_orders: List[OrderInfo] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass 
class RiskConfig:
    """风控配置"""
    # 仓位管理
    max_total_position: float = 0.8      # 总仓位不超过80%
    max_single_position: float = 0.2     # 单票仓位不超过20%
    max_positions_count: int = 10        # 最多持仓股票数
    
    # 止损规则
    stop_loss_enabled: bool = True
    stop_loss_ratio: float = -0.05       # -5%止损
    
    # 止盈规则
    take_profit_enabled: bool = True
    take_profit_ratio: float = 0.10      # +10%部分止盈
    take_profit_ratio_2: float = 0.15    # +15%部分止盈(更激进)
    take_profit_ratio_3: float = 0.20    # +20%清仓
    
    # 单日最大亏损
    max_daily_loss: float = -0.05        # 单日亏损超过5%强平
    max_daily_loss_abs: float = 5000     # 单日亏损超过5000元强平
    
    # 风险标志
    is_st: bool = False                  # 是否ST股票
    is_new_stock: bool = False           # 是否新股
    
    # 涨跌幅检查
    price_limit_ratio: float = 0.1       # 10%涨跌幅


class StopLossRule(RiskRule):
    """止损规则 - -5%止损"""
    
    def __init__(self, stop_loss_ratio: float = -0.05):
        super().__init__(name="止损规则")
        self.stop_loss_ratio = stop_loss_ratio
    
    def check(self, context: RiskContext) -> Tuple[bool, str]:
        if not self.enabled:
            return True, "规则未启用"
        
        forced_orders = []
        warnings = []
        
        for code, pos in context.positions.items():
            if pos.unrealized_pnl_ratio <= self.stop_loss_ratio:
                # 触发止损
                forced_orders.append(OrderInfo(
                    code=code,
                    action='sell',
                    volume=pos.volume,
                    price=pos.current_price,
                    order_type='market'
                ))
                warnings.append(f"触发止损: {code} 亏损{pos.unrealized_pnl_ratio*100:.1f}%")
        
        if forced_orders:
            return False, f"触发止损规则，强制卖出{len(forced_orders)}只股票"
        
        return True, "未触发止损"


class TakeProfitRule(RiskRule):
    """止盈规则 - +10%部分止盈"""
    
    def __init__(
        self, 
        take_profit_ratio: float = 0.10,
        take_profit_ratio_2: float = 0.15,
        take_profit_ratio_3: float = 0.20,
        sell_ratio: float = 0.5  # 每次止盈卖出比例
    ):
        super().__init__(name="止盈规则")
        self.take_profit_ratio = take_profit_ratio
        self.take_profit_ratio_2 = take_profit_ratio_2
        self.take_profit_ratio_3 = take_profit_ratio_3
        self.sell_ratio = sell_ratio
    
    def check(self, context: RiskContext) -> Tuple[bool, str]:
        if not self.enabled:
            return True, "规则未启用"
        
        forced_orders = []
        warnings = []
        
        for code, pos in context.positions.items():
            pnl_ratio = pos.unrealized_pnl_ratio
            
            if pnl_ratio >= self.take_profit_ratio_3:
                # +20% 清仓
                forced_orders.append(OrderInfo(
                    code=code,
                    action='sell',
                    volume=pos.volume,
                    price=pos.current_price,
                    order_type='market'
                ))
                warnings.append(f"止盈清仓: {code} 盈利{pnl_ratio*100:.1f}%，全部卖出")
                
            elif pnl_ratio >= self.take_profit_ratio_2:
                # +15% 卖出70%
                sell_vol = int(pos.volume * 0.7 / 100) * 100
                if sell_vol > 0:
                    forced_orders.append(OrderInfo(
                        code=code,
                        action='sell',
                        volume=sell_vol,
                        price=pos.current_price,
                        order_type='market'
                    ))
                    warnings.append(f"止盈: {code} 盈利{pnl_ratio*100:.1f}%，卖出70%")
                    
            elif pnl_ratio >= self.take_profit_ratio:
                # +10% 卖出50%
                sell_vol = int(pos.volume * self.sell_ratio / 100) * 100
                if sell_vol > 0:
                    forced_orders.append(OrderInfo(
                        code=code,
                        action='sell',
                        volume=sell_vol,
                        price=pos.current_price,
                        order_type='market'
                    ))
                    warnings.append(f"止盈: {code} 盈利{pnl_ratio*100:.1f}%，卖出50%")
        
        if forced_orders:
            return False, f"触发止盈规则，卖出{len(forced_orders)}只股票"
        
        return True, "未触发止盈"


class PositionLimitRule(RiskRule):
    """仓位管理规则"""
    
    def __init__(
        self,
        max_total_position: float = 0.8,
        max_single_position: float = 0.2,
        max_positions_count: int = 10
    ):
        super().__init__(name="仓位管理规则")
        self.max_total_position = max_total_position
        self.max_single_position = max_single_position
        self.max_positions_count = max_positions_count
    
    def check(self, context: RiskContext) -> Tuple[bool, str]:
        if not self.enabled:
            return True, "规则未启用"
        
        warnings = []
        
        # 检查总仓位
        total_ratio = context.position_value / context.total_value if context.total_value > 0 else 0
        if total_ratio > self.max_total_position:
            return False, f"总仓位超限: {total_ratio*100:.1f}% > {self.max_total_position*100:.1f}%"
        
        # 检查持仓数量
        if len(context.positions) > self.max_positions_count:
            warnings.append(f"持仓股票数超限: {len(context.positions)} > {self.max_positions_count}")
        
        # 检查单票仓位
        for code, pos in context.positions.items():
            single_ratio = pos.market_value / context.total_value if context.total_value > 0 else 0
            if single_ratio > self.max_single_position:
                return False, f"单票仓位超限: {code} {single_ratio*100:.1f}% > {self.max_single_position*100:.1f}%"
        
        return True, f"仓位正常: 总仓位{total_ratio*100:.1f}%，持仓{len(context.positions)}只"


class DailyLossLimitRule(RiskRule):
    """单日最大亏损限制"""
    
    def __init__(
        self, 
        max_daily_loss: float = -0.05,
        max_daily_loss_abs: float = 5000
    ):
        super().__init__(name="单日亏损限制")
        self.max_daily_loss = max_daily_loss
        self.max_daily_loss_abs = max_daily_loss_abs
    
    def check(self, context: RiskContext) -> Tuple[bool, str]:
        if not self.enabled:
            return True, "规则未启用"
        
        # 检查比例
        if context.daily_pnl_ratio <= self.max_daily_loss:
            # 触发强平: 卖出所有持仓
            forced_orders = []
            for code, pos in context.positions.items():
                forced_orders.append(OrderInfo(
                    code=code,
                    action='sell',
                    volume=pos.volume,
                    price=pos.current_price,
                    order_type='market'
                ))
            return False, f"触发单日亏损限制: {context.daily_pnl_ratio*100:.1f}%，强平所有持仓"
        
        # 检查绝对值
        if context.daily_pnl <= -self.max_daily_loss_abs:
            forced_orders = []
            for code, pos in context.positions.items():
                forced_orders.append(OrderInfo(
                    code=code,
                    action='sell',
                    volume=pos.volume,
                    price=pos.current_price,
                    order_type='market'
                ))
            return False, f"触发单日亏损限制: {context.daily_pnl:.0f}元，强平所有持仓"
        
        return True, f"当日盈亏正常: {context.daily_pnl:.2f} ({context.daily_pnl_ratio*100:.2f}%)"


class PriceLimitRule(RiskRule):
    """涨跌停检查规则"""
    
    def __init__(self, price_limit_ratio: float = 0.1):
        super().__init__(name="涨跌停规则")
        self.price_limit_ratio = price_limit_ratio
    
    def check(self, context: RiskContext) -> Tuple[bool, str]:
        if not self.enabled:
            return True, "规则未启用"
        
        for order in context.pending_orders:
            if order.action == 'buy':
                # 检查是否涨停
                if order.code in context.positions:
                    pos = context.positions[order.code]
                    limit_up = pos.avg_cost * (1 + self.price_limit_ratio)
                    if order.price >= limit_up:
                        return False, f"涨停无法买入: {order.code} 价格{order.price:.2f}超过涨停价{limit_up:.2f}"
                        
            elif order.action == 'sell':
                # 检查是否跌停
                if order.code in context.positions:
                    pos = context.positions[order.code]
                    limit_down = pos.avg_cost * (1 - self.price_limit_ratio)
                    if order.price <= limit_down:
                        return False, f"跌停无法卖出: {order.code} 价格{order.price:.2f}低于跌停价{limit_down:.2f}"
        
        return True, "涨跌停检查通过"


class OrderValidationRule(RiskRule):
    """订单校验规则"""
    
    def __init__(
        self,
        min_order_volume: int = 100,
        volume_multiple: int = 100  # A股必须是100整数倍
    ):
        super().__init__(name="订单校验规则")
        self.min_order_volume = min_order_volume
        self.volume_multiple = volume_multiple
    
    def check(self, context: RiskContext) -> Tuple[bool, str]:
        if not self.enabled:
            return True, "规则未启用"
        
        modified_orders = []
        
        for order in context.pending_orders:
            # 检查数量是否为100整数倍
            if order.volume % self.volume_multiple != 0:
                # 自动调整
                adjusted_vol = int(order.volume / self.volume_multiple) * self.volume_multiple
                if adjusted_vol >= self.min_order_volume:
                    order.volume = adjusted_vol
                    modified_orders.append(order)
                else:
                    return False, f"订单数量不足: {order.code} 调整后{adjusted_vol} < {self.min_order_volume}"
            
            # 检查最小订单量
            if order.volume < self.min_order_volume:
                return False, f"订单数量过小: {order.code} {order.volume} < {self.min_order_volume}"
        
        if modified_orders:
            return True, f"已自动调整{len(modified_orders)}个订单"
        
        return True, "订单校验通过"


class RiskController:
    """风控控制器"""
    
    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self.rules: List[RiskRule] = []
        
        # 初始化默认规则
        self._init_default_rules()
        
        # 统计
        self.stats = {
            'total_checks': 0,
            'blocked_count': 0,
            'modified_count': 0,
            'warnings_count': 0,
            'rule_triggered': {}
        }
    
    def _init_default_rules(self):
        """初始化默认规则"""
        # 止损规则
        self.add_rule(StopLossRule(
            stop_loss_ratio=self.config.stop_loss_ratio
        ))
        
        # 止盈规则
        self.add_rule(TakeProfitRule(
            take_profit_ratio=self.config.take_profit_ratio,
            take_profit_ratio_2=self.config.take_profit_ratio_2,
            take_profit_ratio_3=self.config.take_profit_ratio_3
        ))
        
        # 仓位管理
        self.add_rule(PositionLimitRule(
            max_total_position=self.config.max_total_position,
            max_single_position=self.config.max_single_position,
            max_positions_count=self.config.max_positions_count
        ))
        
        # 单日亏损限制
        self.add_rule(DailyLossLimitRule(
            max_daily_loss=self.config.max_daily_loss,
            max_daily_loss_abs=self.config.max_daily_loss_abs
        ))
        
        # 涨跌停检查
        self.add_rule(PriceLimitRule(
            price_limit_ratio=self.config.price_limit_ratio
        ))
        
        # 订单校验
        self.add_rule(OrderValidationRule())
    
    def add_rule(self, rule: RiskRule):
        """添加风控规则"""
        self.rules.append(rule)
    
    def remove_rule(self, name: str):
        """移除风控规则"""
        self.rules = [r for r in self.rules if r.name != name]
    
    def enable_rule(self, name: str):
        """启用规则"""
        for rule in self.rules:
            if rule.name == name:
                rule.enabled = True
    
    def disable_rule(self, name: str):
        """禁用规则"""
        for rule in self.rules:
            if rule.name == name:
                rule.enabled = False
    
    def check(self, context: RiskContext) -> RiskResult:
        """
        执行风控检查
        
        Args:
            context: 风控上下文
            
        Returns:
            RiskResult: 检查结果
        """
        self.stats['total_checks'] += 1
        
        # 先合并待执行订单和强制订单
        all_orders = list(context.pending_orders)
        forced_orders = []
        warnings = []
        
        # 按顺序执行规则
        for rule in self.rules:
            if not rule.enabled:
                continue
            
            try:
                allowed, message = rule.check(context)
                
                # 记录统计
                if rule.name not in self.stats['rule_triggered']:
                    self.stats['rule_triggered'][rule.name] = 0
                
                if not allowed:
                    self.stats['blocked_count'] += 1
                    self.stats['rule_triggered'][rule.name] += 1
                    
                    # 获取强制订单
                    if hasattr(rule, 'get_forced_orders'):
                        forced_orders.extend(rule.get_forced_orders(context))
                    
                    warnings.append(message)
                    
                    # 对于强平规则，立即返回
                    if '强平' in message or '止损' in message:
                        return RiskResult(
                            allowed=False,
                            message=message,
                            forced_orders=forced_orders,
                            warnings=warnings
                        )
                
                elif message and '警告' not in message.lower() and '正常' not in message.lower():
                    if message not in warnings:
                        warnings.append(message)
                        
            except Exception as e:
                warnings.append(f"规则{rule.name}执行异常: {str(e)}")
        
        if warnings:
            self.stats['warnings_count'] += len(warnings)
        
        return RiskResult(
            allowed=True,
            message="; ".join(warnings) if warnings else "风控检查通过",
            forced_orders=forced_orders,
            warnings=warnings
        )
    
    def pre_trade_check(
        self,
        orders: List[OrderInfo],
        positions: Dict[str, PositionInfo],
        cash: float,
        total_value: float,
        date: str,
        current_time: str = "09:30:00"
    ) -> RiskResult:
        """
        交易前风控检查
        
        Args:
            orders: 待执行订单列表
            positions: 当前持仓
            cash: 可用资金
            total_value: 总资产
            date: 交易日期
            current_time: 当前时间
            
        Returns:
            风控结果
        """
        position_value = sum(p.market_value for p in positions.values())
        
        # 计算当日盈亏(简化: 使用持仓盈亏)
        daily_pnl = sum(p.unrealized_pnl for p in positions.values())
        daily_pnl_ratio = daily_pnl / total_value if total_value > 0 else 0
        
        context = RiskContext(
            date=date,
            current_time=current_time,
            cash=cash,
            total_value=total_value,
            position_value=position_value,
            daily_pnl=daily_pnl,
            daily_pnl_ratio=daily_pnl_ratio,
            positions=positions,
            pending_orders=orders
        )
        
        return self.check(context)
    
    def get_stats(self) -> Dict:
        """获取风控统计"""
        return self.stats.copy()
    
    def reset_stats(self):
        """重置统计"""
        self.stats = {
            'total_checks': 0,
            'blocked_count': 0,
            'modified_count': 0,
            'warnings_count': 0,
            'rule_triggered': {}
        }
    
    def get_position_risk_level(self, pos: PositionInfo) -> str:
        """
        获取持仓风险等级
        
        Returns:
            'safe', 'warning', 'danger'
        """
        if pos.unrealized_pnl_ratio >= self.config.take_profit_ratio:
            return 'safe'
        elif pos.unrealized_pnl_ratio >= self.config.stop_loss_ratio:
            return 'warning'
        else:
            return 'danger'
    
    def suggest_position_adjustment(
        self, 
        positions: Dict[str, PositionInfo],
        target_total_ratio: float
    ) -> Dict[str, int]:
        """
        建议仓位调整
        
        Args:
            positions: 当前持仓
            target_total_ratio: 目标总仓位比例
            
        Returns:
            调整建议: {code: 调整股数} 正数为加仓，负数为减仓
        """
        # 这里实现一个简单的仓位调整建议
        # 按风险程度排序，低风险高盈亏的保留
        
        position_risks = []
        for code, pos in positions.items():
            risk_level = self.get_position_risk_level(pos)
            position_risks.append((code, pos, risk_level))
        
        # 按风险排序，低风险的排前面
        position_risks.sort(key=lambda x: x[2])
        
        # 计算需要减仓的股票
        total_value = sum(p.market_value for _, p, _ in position_risks)
        current_ratio = total_value / total_value if total_value > 0 else 0
        
        adjustments = {}
        
        if current_ratio > target_total_ratio:
            # 需要减仓
            reduce_ratio = (current_ratio - target_total_ratio) / current_ratio
            
            for code, pos, _ in position_risks:
                if reduce_ratio <= 0:
                    break
                reduce_vol = int(pos.volume * reduce_ratio / 100) * 100
                if reduce_vol >= 100:
                    adjustments[code] = -reduce_vol
                reduce_ratio *= 0.8  # 逐步减仓
        
        return adjustments


def create_aggressive_risk_controller() -> RiskController:
    """创建激进型风控(超短游资风格)"""
    config = RiskConfig(
        # 仓位管理 - 激进
        max_total_position=0.8,
        max_single_position=0.2,
        max_positions_count=5,  # 最多5只
        
        # 止损 - 5%
        stop_loss_enabled=True,
        stop_loss_ratio=-0.05,
        
        # 止盈 - 激进
        take_profit_enabled=True,
        take_profit_ratio=0.10,   # 10%卖50%
        take_profit_ratio_2=0.15, # 15%卖70%
        take_profit_ratio_3=0.20, # 20%清仓
        
        # 单日亏损
        max_daily_loss=-0.05,
        max_daily_loss_abs=5000,
        
        price_limit_ratio=0.1
    )
    return RiskController(config)


def create_conservative_risk_controller() -> RiskController:
    """创建保守型风控"""
    config = RiskConfig(
        # 仓位管理 - 保守
        max_total_position=0.6,
        max_single_position=0.15,
        max_positions_count=8,
        
        # 止损 - 3%
        stop_loss_enabled=True,
        stop_loss_ratio=-0.03,
        
        # 止盈 - 保守
        take_profit_enabled=True,
        take_profit_ratio=0.08,
        take_profit_ratio_2=0.12,
        take_profit_ratio_3=0.15,
        
        # 单日亏损
        max_daily_loss=-0.03,
        max_daily_loss_abs=3000,
        
        price_limit_ratio=0.1
    )
    return RiskController(config)


if __name__ == '__main__':
    # 测试风控模块
    controller = create_aggressive_risk_controller()
    
    # 模拟持仓
    positions = {
        '000001': PositionInfo(
            code='000001',
            volume=1000,
            avg_cost=10.0,
            current_price=10.8,
            market_value=10800,
            unrealized_pnl=800,
            unrealized_pnl_ratio=0.08,
            buy_date='2024-01-01'
        ),
        '600000': PositionInfo(
            code='600000',
            volume=2000,
            avg_cost=5.0,
            current_price=4.7,
            market_value=9400,
            unrealized_pnl=-600,
            unrealized_pnl_ratio=-0.06,
            buy_date='2024-01-02'
        )
    }
    
    # 待执行订单
    orders = [
        OrderInfo(code='000001', action='buy', volume=1000, price=10.8)
    ]
    
    # 风控检查
    result = controller.pre_trade_check(
        orders=orders,
        positions=positions,
        cash=80000,
        total_value=100000,
        date='2024-01-15'
    )
    
    print(f"风控检查结果: {result.allowed}")
    print(f"消息: {result.message}")
    print(f"强制订单: {result.forced_orders}")
    print(f"警告: {result.warnings}")
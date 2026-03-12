"""
订单管理器 - 高级交易执行模块

功能:
1. 市价单和限价单优化
2. 涨停板打板 (排队、撤单、重试)
3. 跌停板止损
4. 分批建仓/平仓
5. 订单状态跟踪和自动化

交易规则:
- 买入: 9:25-9:30集合竞价 + 9:30-14:57盘中
- 卖出: 次日9:30-14:57 (T+1)
- 涨跌停: 10%涨跌幅
"""
import time
import logging
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time
from enum import Enum
from collections import defaultdict

from .slippage import DynamicSlippage, SlippageConfig


logger = logging.getLogger(__name__)


# ============== 枚举定义 ==============

class OrderType(Enum):
    """订单类型"""
    MARKET = "market"       # 市价单
    LIMIT = "limit"         # 限价单
    STOP = "stop"           # 止损单
    STOP_LIMIT = "stop_limit"  # 止损限价单


class OrderSide(Enum):
    """订单方向"""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """订单状态"""
    PENDING = "pending"       # 待提交
    SUBMITTED = "submitted"   # 已提交
    PARTIAL = "partial"       # 部分成交
    FILLED = "filled"         # 全部成交
    CANCELLED = "cancelled"   # 已撤单
    REJECTED = "rejected"     # 已拒绝
    EXPIRED = "expired"       # 已过期


class TradingSession(Enum):
    """交易时段"""
    CALL_AUCTION = "call_auction"    # 9:25-9:30 集合竞价
    CONTINUOUS = "continuous"         # 9:30-14:57 连续竞价
    CLOSING = "closing"               # 14:57-15:00 盘后定价
    CLOSED = "closed"                 # 收盘


class PriceLimitStatus(Enum):
    """涨跌停状态"""
    NORMAL = "normal"           # 正常
    LIMIT_UP = "limit_up"       # 涨停
    LIMIT_DOWN = "limit_down"   # 跌停
    LIMIT_UP_FROZEN = "limit_up_frozen"   # 涨停封板
    LIMIT_DOWN_BROKEN = "limit_down_broken"  # 跌停破板


# ============== 数据类定义 ==============

@dataclass
class OrderRequest:
    """订单请求"""
    code: str
    side: str           # 'buy' or 'sell'
    volume: int         # 委托数量
    price: float = 0.0  # 限价, 0表示市价
    order_type: str = 'limit'
    
    # 高级参数
    iceberg_visible: int = 0    # 冰山单可见数量
    time_force: str = 'day'     # 'day', 'ioc', 'fok'
    outer_order_id: str = ''    # 外部订单号
    
    # 回调
    on_filled: Callable = None
    on_partial: Callable = None
    on_cancelled: Callable = None
    on_rejected: Callable = None


@dataclass
class BatchOrderRequest:
    """分批订单请求"""
    code: str
    side: str
    total_volume: int      # 总数量
    batch_size: int        # 每批数量
    price: float = 0.0     # 价格(限价0表示市价)
    order_type: str = 'limit'
    
    # 分批策略
    interval: float = 1.0  # 间隔(秒)
    price_offset: float = 0.0  # 价格偏移(元),正数推进,负数拉回
    
    # 追单设置
    chase: bool = False    # 是否追单
    chase_threshold: float = 0.01  # 追单阈值(1%)
    
    # 回调
    on_batch_filled: Callable = None
    on_all_filled: Callable = None
    on_partial_filled: Callable = None


@dataclass
class OrderRecord:
    """订单记录"""
    order_id: str
    code: str
    side: str
    volume: int           # 委托数量
    filled_volume: int = 0    # 成交数量
    price: float = 0.0    # 委托价格
    filled_price: float = 0.0  # 成交均价
    
    order_type: str = 'limit'
    status: str = 'pending'
    submit_time: str = ''
    filled_time: str = ''
    
    # 附加信息
    parent_id: str = ''   # 父订单ID(分批订单)
    batch_index: int = 0  # 分批序号
    attempts: int = 0     # 尝试次数
    message: str = ''
    
    # 统计
    slippage: float = 0.0
    
    # 回调
    on_filled: Optional[Callable] = None
    on_partial: Optional[Callable] = None
    on_cancelled: Optional[Callable] = None
    on_rejected: Optional[Callable] = None


@dataclass
class LimitUpConfig:
    """涨停板打板配置"""
    enabled: bool = True
    
    # 排队策略
    max_queue_wait: float = 300.0  # 最大排队等待时间(秒)
    min_queue_position: int = 100  # 最小队列位置
    
    # 撤单策略
    auto_cancel: bool = True
    cancel_threshold: float = 60.0  # 排队超过此秒数则撤单
    cancel_on_open: bool = True  # 开板后是否撤单
    
    # 重试策略
    retry: bool = True
    max_retry: int = 3
    retry_interval: float = 5.0  # 重试间隔(秒)
    
    # 价格调整
    price_increment: float = 0.01  # 价格递进(元)


@dataclass
class LimitDownConfig:
    """跌停板止损配置"""
    enabled: bool = True
    
    # 止损策略
    stop_loss_ratio: float = -0.09  # 止损线(-9%)
    trailing_stop: bool = True      # 是否启用追踪止损
    trailing_ratio: float = 0.02    # 追踪止损回调比例
    
    # 跌停处理
    try_at_limit: bool = False      # 是否尝试在跌停价卖出
    max_retry: int = 3
    retry_interval: float = 3.0
    
    # 跟风跌停
    auto_sell_on_limit: bool = True  # 破板后是否立即卖出


@dataclass
class PositionInfo:
    """持仓信息"""
    code: str
    volume: int
    frozen: int       # 冻结(当天买入)
    available: int    # 可卖数量
    avg_cost: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_ratio: float


# ============== 核心订单管理器 ==============

class OrderManager:
    """
    订单管理器
    
    负责订单的创建、提交、状态跟踪和自动化处理
    """
    
    # 交易时段定义
    TRADING_HOURS = {
        'morning_start': dt_time(9, 25),
        'morning_end': dt_time(11, 30),
        'afternoon_start': dt_time(13, 0),
        'afternoon_end': dt_time(14, 57),
        'closing_start': dt_time(14, 57),
        'closing_end': dt_time(15, 0)
    }
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.0003,
        stamp_duty: float = 0.001,
        price_limit_ratio: float = 0.1,
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_duty = stamp_duty
        self.price_limit_ratio = price_limit_ratio
        
        # 账户状态
        self.cash = initial_capital
        self.positions: Dict[str, PositionInfo] = {}
        
        # 订单管理
        self.orders: Dict[str, OrderRecord] = {}
        self.pending_orders: List[str] = []  # 待成交订单ID
        self._order_counter = 0
        
        # 滑点计算器
        self.slippage_calculator = DynamicSlippage(
            SlippageConfig(base_slippage=0.001)
        )
        
        # 涨停/跌停配置
        self.limit_up_config = LimitUpConfig()
        self.limit_down_config = LimitDownConfig()
        
        # 市场状态缓存
        self._market_data: Dict[str, dict] = {}  # {code: {price, high, low, volume, ...}}
        self._limit_up_stocks: set = set()
        self._limit_down_stocks: set = set()
        
        # 回调函数
        self.on_order_submitted: Optional[Callable] = None
        self.on_order_filled: Optional[Callable] = None
        self.on_order_cancelled: Optional[Callable] = None
        self.on_order_rejected: Optional[Callable] = None
        self.on_trade: Optional[Callable] = None
    
    # ============== 基础方法 ==============
    
    def _generate_order_id(self) -> str:
        self._order_counter += 1
        return f"ORD{datetime.now().strftime('%Y%m%d')}{self._order_counter:06d}"
    
    def get_trading_session(self, time_str: str = None) -> TradingSession:
        """获取当前交易时段"""
        if time_str:
            t = datetime.strptime(time_str, '%H:%M:%S').time()
        else:
            t = datetime.now().time()
        
        call_start = self.TRADING_HOURS['morning_start']
        call_end = dt_time(9, 30)
        cont_start = dt_time(9, 30)
        cont_end = self.TRADING_HOURS['afternoon_end']
        close_start = self.TRADING_HOURS['closing_start']
        close_end = self.TRADING_HOURS['closing_end']
        
        if call_start <= t < call_end:
            return TradingSession.CALL_AUCTION
        elif cont_start <= t < cont_end:
            return TradingSession.CONTINUOUS
        elif close_start <= t < close_end:
            return TradingSession.CLOSING
        else:
            return TradingSession.CLOSED
    
    def is_trading_time(self, time_str: str = None) -> bool:
        """是否在交易时间"""
        session = self.get_trading_session(time_str)
        return session in [TradingSession.CALL_AUCTION, TradingSession.CONTINUOUS]
    
    def can_submit_order(self, action: str, time_str: str = None) -> Tuple[bool, str]:
        """检查是否可以下单"""
        session = self.get_trading_session(time_str)
        
        if session == TradingSession.CLOSED:
            return False, "非交易时间"
        
        if action == 'buy':
            # 买入时间: 9:25-9:30 集合竞价 + 9:30-14:57 盘中
            if session == TradingSession.CLOSING:
                return False, "收盘集合竞价无法买入"
            return True, "可以买入"
        
        elif action == 'sell':
            # 卖出时间: 次日9:30-14:57 (T+1)
            # 简化处理: 买入当天不可卖
            return True, "可以卖出"
        
        return False, "未知操作"
    
    # ============== 订单创建 ==============
    
    def create_order(
        self,
        code: str,
        side: str,
        volume: int,
        price: float = 0.0,
        order_type: str = 'limit',
        **kwargs
    ) -> OrderRecord:
        """创建订单"""
        # 数量调整为100整数倍
        volume = int(volume / 100) * 100
        if volume < 100:
            raise ValueError(f"委托数量不足100股: {volume}")
        
        order = OrderRecord(
            order_id=self._generate_order_id(),
            code=code,
            side=side,
            volume=volume,
            price=price,
            order_type=order_type,
            status='pending',
            submit_time=datetime.now().strftime('%H:%M:%S'),
            **kwargs
        )
        
        self.orders[order.order_id] = order
        self.pending_orders.append(order.order_id)
        
        return order
    
    def submit_order(self, order: OrderRecord) -> Tuple[bool, str]:
        """提交订单"""
        # 检查交易时间
        can_submit, msg = self.can_submit_order(order.side)
        if not can_submit:
            order.status = 'rejected'
            order.message = msg
            return False, msg
        
        # 检查持仓(卖出时)
        if order.side == 'sell':
            if order.code not in self.positions:
                order.status = 'rejected'
                order.message = '无持仓'
                return False, '无持仓'
            
            pos = self.positions[order.code]
            if order.volume > pos.available:
                order.status = 'rejected'
                order.message = f'可卖{pos.available}股, 申请{order.volume}'
                return False, '可卖数量不足'
        
        # 检查资金(买入时)
        if order.side == 'buy':
            need_cash = self._estimate_cost(order.code, order.price, order.volume, order.side)
            if need_cash > self.cash:
                order.status = 'rejected'
                order.message = f'资金不足, 需要{need_cash:.2f}, 可用{self.cash:.2f}'
                return False, '资金不足'
        
        order.status = 'submitted'
        
        if self.on_order_submitted:
            self.on_order_submitted(order)
        
        return True, '已提交'
    
    def _estimate_cost(
        self,
        code: str,
        price: float,
        volume: int,
        action: str
    ) -> float:
        """估算成本"""
        # 获取市场数据计算滑点
        market_price = price
        if self._market_data.get(code):
            market_price = self._market_data[code].get('price', price)
        
        slippage = self.slippage_calculator.calculate(
            price=market_price,
            order_type='market' if price == 0 else 'limit',
            action=action
        )
        
        if action == 'buy':
            actual_price = market_price * (1 + slippage)
        else:
            actual_price = market_price * (1 - slippage)
        
        amount = actual_price * volume
        commission = max(amount * self.commission_rate, 5)
        
        if action == 'buy':
            return amount + commission
        else:
            stamp_duty = amount * self.stamp_duty
            return amount + commission + stamp_duty
    
    # ============== 订单成交 ==============
    
    def fill_order(
        self,
        order_id: str,
        filled_volume: int,
        filled_price: float,
    ) -> Tuple[bool, str]:
        """
        订单成交
        
        Args:
            order_id: 订单ID
            filled_volume: 成交数量
            filled_price: 成交价格
            
        Returns:
            (success, message)
        """
        if order_id not in self.orders:
            return False, "订单不存在"
        
        order = self.orders[order_id]
        
        if order.status in ['filled', 'cancelled', 'rejected']:
            return False, f"订单状态异常: {order.status}"
        
        # 计算滑点
        if order.side == 'buy':
            expected_price = order.price if order.price > 0 else filled_price
            slippage = max(0, filled_price - expected_price) / expected_price
        else:
            expected_price = order.price if order.price > 0 else filled_price
            slippage = max(0, expected_price - filled_price) / expected_price
        
        order.slippage = slippage
        
        # 更新订单
        order.filled_volume += filled_volume
        order.filled_price = (
            (order.filled_price * (order.filled_volume - filled_volume) + 
             filled_price * filled_volume) / order.filled_volume
        )
        
        # 费用计算
        amount = filled_price * filled_volume
        commission = max(amount * self.commission_rate, 5)
        
        # 更新账户
        if order.side == 'buy':
            cost = amount + commission
            self.cash -= cost
            
            # 更新持仓
            if order.code in self.positions:
                pos = self.positions[order.code]
                old_vol = pos.volume
                pos.volume += filled_volume
                pos.available += filled_volume
                pos.avg_cost = (pos.avg_cost * old_vol + filled_price * filled_volume) / pos.volume
            else:
                self.positions[order.code] = PositionInfo(
                    code=order.code,
                    volume=filled_volume,
                    frozen=filled_volume,
                    available=0,
                    avg_cost=filled_price,
                    market_value=filled_price * filled_volume,
                    unrealized_pnl=0,
                    unrealized_pnl_ratio=0
                )
        else:
            stamp_duty = amount * self.stamp_duty
            proceeds = amount - commission - stamp_duty
            self.cash += proceeds
            
            # 更新持仓
            if order.code in self.positions:
                pos = self.positions[order.code]
                pos.volume -= filled_volume
                pos.available -= filled_volume
                
                if pos.volume == 0:
                    del self.positions[order.code]
        
        # 更新状态
        if order.filled_volume >= order.volume:
            order.status = 'filled'
            order.filled_time = datetime.now().strftime('%H:%M:%S')
            if order_id in self.pending_orders:
                self.pending_orders.remove(order_id)
            
            if order.on_filled:
                order.on_filled(order)
        else:
            order.status = 'partial'
            if order.on_partial:
                order.on_partial(order)
        
        if self.on_order_filled:
            self.on_order_filled(order)
        
        if self.on_trade:
            self.on_trade(order, filled_price, filled_volume)
        
        return True, '成交'
    
    def cancel_order(self, order_id: str) -> Tuple[bool, str]:
        """撤单"""
        if order_id not in self.orders:
            return False, "订单不存在"
        
        order = self.orders[order_id]
        
        if order.status not in ['pending', 'submitted', 'partial']:
            return False, f"订单状态无法撤单: {order.status}"
        
        order.status = 'cancelled'
        order.message = '用户撤单'
        order.filled_time = datetime.now().strftime('%H:%M:%S')
        
        if order_id in self.pending_orders:
            self.pending_orders.remove(order_id)
        
        if order.on_cancelled:
            order.on_cancelled(order)
        
        if self.on_order_cancelled:
            self.on_order_cancelled(order)
        
        return True, '已撤单'
    
    # ============== 涨跌停处理 ==============
    
    def check_price_limit(self, code: str, price: float) -> Tuple[str, float, float]:
        """
        检查涨跌停状态
        
        Returns:
            (status, limit_up, limit_down)
        """
        prev_close = self._market_data.get(code, {}).get('prev_close', price)
        
        limit_up = round(prev_close * (1 + self.price_limit_ratio) * 100) / 100
        limit_down = round(prev_close * (1 - self.price_limit_ratio) * 100) / 100
        
        if price >= limit_up:
            return 'limit_up', limit_up, limit_down
        elif price <= limit_down:
            return 'limit_down', limit_up, limit_down
        else:
            return 'normal', limit_up, limit_down
    
    def is_limit_up(self, code: str) -> bool:
        """是否涨停"""
        status, _, _ = self.check_price_limit(
            code,
            self._market_data.get(code, {}).get('price', 0)
        )
        return status == 'limit_up'
    
    def is_limit_down(self, code: str) -> bool:
        """是否跌停"""
        status, _, _ = self.check_price_limit(
            code,
            self._market_data.get(code, {}).get('price', 0)
        )
        return status == 'limit_down'
    
    # ============== 涨停板打板 ==============
    
    def submit_limit_up_order(
        self,
        code: str,
        volume: int,
        price: float = None,
        config: LimitUpConfig = None
    ) -> Tuple[str, str]:
        """
        提交涨停板打板订单
        
        Args:
            code: 股票代码
            volume: 数量
            price: 价格(默认涨停价)
            config: 配置
            
        Returns:
            (order_id, message)
        """
        config = config or self.limit_up_config
        
        if not config.enabled:
            return '', '打板功能未启用'
        
        # 获取涨停价
        if price is None:
            prev_close = self._market_data.get(code, {}).get('prev_close', 0)
            price = round(prev_close * (1 + self.price_limit_ratio) * 100) / 100
        
        # 创建订单
        order = self.create_order(
            code=code,
            side='buy',
            volume=volume,
            price=price,
            order_type='limit',
            attempts=1
        )
        
        success, msg = self.submit_order(order)
        
        if not success:
            return '', msg
        
        return order.order_id, '打板订单已提交'
    
    def process_limit_up_queue(
        self,
        order_id: str,
        queue_position: int = None,
        wait_time: float = None
    ) -> Tuple[bool, str]:
        """
        处理涨停板排队
        
        Args:
            order_id: 订单ID
            queue_position: 队列位置
            wait_time: 已等待时间(秒)
            
        Returns:
            (should_cancel, reason)
        """
        config = self.limit_up_config
        
        if not config.auto_cancel:
            return False, '未启用自动撤单'
        
        order = self.orders.get(order_id)
        if not order or order.status != 'submitted':
            return False, '订单状态异常'
        
        # 检查排队位置
        if queue_position is not None and queue_position > config.min_queue_position:
            return True, f'队列位置靠后: {queue_position}'
        
        # 检查等待时间
        if wait_time is not None and wait_time > config.cancel_threshold:
            return True, f'排队时间过长: {wait_time:.1f}秒'
        
        return False, '继续等待'
    
    def retry_limit_up_order(
        self,
        code: str,
        volume: int,
        max_retry: int = None
    ) -> Tuple[bool, str]:
        """
        重试涨停板打板
        
        Args:
            code: 股票代码
            volume: 数量
            max_retry: 最大重试次数
            
        Returns:
            (success, message)
        """
        config = self.limit_up_config
        
        if not config.retry:
            return False, '重试未启用'
        
        max_retry = max_retry or config.max_retry
        
        # 创建新订单尝试
        order = self.create_order(
            code=code,
            side='buy',
            volume=volume,
            price=0.0,  # 市价
            order_type='market'
        )
        
        success, msg = self.submit_order(order)
        
        return success, msg
    
    # ============== 跌停板止损 ==============
    
    def check_stop_loss(
        self,
        code: str,
        current_price: float = None
    ) -> Tuple[bool, str]:
        """
        检查是否触发止损
        
        Args:
            code: 股票代码
            current_price: 当前价格
            
        Returns:
            (should_stop, reason)
        """
        config = self.limit_down_config
        
        if not config.enabled:
            return False, '止损未启用'
        
        if code not in self.positions:
            return False, '无持仓'
        
        pos = self.positions[code]
        
        if current_price is None:
            current_price = self._market_data.get(code, {}).get('price', pos.avg_cost)
        
        # 计算跌幅
        loss_ratio = (current_price - pos.avg_cost) / pos.avg_cost
        
        # 固定止损
        if config.stop_loss_ratio and loss_ratio <= config.stop_loss_ratio:
            return True, f'触发固定止损: {loss_ratio*100:.2f}%'
        
        # 追踪止损
        if config.trailing_stop:
            # 简化: 记录最高价
            high_price = self._market_data.get(code, {}).get('high', current_price)
            if high_price > pos.avg_cost:
                trail_ratio = (high_price - current_price) / high_price
                if trail_ratio >= config.trailing_ratio:
                    return True, f'触发追踪止损: {trail_ratio*100:.2f}%'
        
        return False, '未触发止损'
    
    def submit_stop_loss_order(
        self,
        code: str,
        volume: int = None,
        price: float = None
    ) -> Tuple[str, str]:
        """
        提交止损单
        
        Args:
            code: 股票代码
            volume: 数量(默认全部)
            price: 价格(默认市价)
            
        Returns:
            (order_id, message)
        """
        if code not in self.positions:
            return '', '无持仓'
        
        pos = self.positions[code]
        volume = volume or pos.available
        
        if volume <= 0:
            return '', '无可卖数量'
        
        # 获取价格
        if price is None:
            current_price = self._market_data.get(code, {}).get('price', pos.avg_cost)
            price = current_price
        
        # 检查是否跌停
        if self.is_limit_down(code):
            config = self.limit_down_config
            if not config.try_at_limit:
                return '', '跌停无法卖出'
        
        # 创建订单
        order = self.create_order(
            code=code,
            side='sell',
            volume=volume,
            price=price,
            order_type='market' if price == 0 else 'limit'
        )
        
        success, msg = self.submit_order(order)
        
        if success:
            return order.order_id, '止损单已提交'
        else:
            return '', msg
    
    # ============== 分批建仓/平仓 ==============
    
    def submit_batch_order(
        self,
        request: BatchOrderRequest,
    ) -> List[str]:
        """
        提交分批订单
        
        Args:
            request: 分批订单请求
            
        Returns:
            订单ID列表
        """
        order_ids = []
        
        # 计算批次数
        total_volume = request.total_volume
        batch_size = request.batch_size
        
        if batch_size <= 0:
            batch_size = total_volume
        if batch_size < 100:
            batch_size = 100
        
        num_batches = (total_volume + batch_size - 1) // batch_size
        
        for i in range(num_batches):
            # 计算本批数量
            batch_vol = min(batch_size, total_volume - i * batch_size)
            
            # 计算价格
            price = request.price
            if request.price_offset != 0 and i > 0:
                price = request.price + request.price_offset * i
            
            # 创建订单
            order = self.create_order(
                code=request.code,
                side=request.side,
                volume=batch_vol,
                price=price,
                order_type=request.order_type,
                parent_id=f"BATCH_{id(request)}",
                batch_index=i
            )
            
            success, msg = self.submit_order(order)
            
            if success:
                order_ids.append(order.order_id)
            
            # 回调
            if success and request.on_batch_filled:
                request.on_batch_filled(order)
        
        # 全部提交完成回调
        if request.on_all_filled and order_ids:
            # 这里仅记录,实际成交会在fill_order中触发
            pass
        
        return order_ids
    
    def chase_order(
        self,
        order_id: str,
        current_price: float,
        threshold: float = 0.01
    ) -> Tuple[bool, str]:
        """
        追单处理
        
        当限价单未成交且价格向不利方向变动时,调整价格
        
        Args:
            order_id: 订单ID
            current_price: 当前价格
            threshold: 追单阈值
            
        Returns:
            (chased, message)
        """
        order = self.orders.get(order_id)
        
        if not order or order.status != 'submitted':
            return False, '订单状态异常'
        
        if order.order_type != 'limit':
            return False, '非限价单'
        
        # 计算价格偏差
        if order.side == 'buy':
            # 价格上涨,超出委托价
            if current_price > order.price * (1 + threshold):
                # 追单: 提高买入价
                new_price = round(current_price * 1.001 / 0.01) * 0.01
                order.price = new_price
                return True, f'追单至{new_price:.2f}'
        else:
            # 价格下跌,低于委托价
            if current_price < order.price * (1 - threshold):
                # 追单: 降低卖出价
                new_price = round(current_price * 0.999 / 0.01) * 0.01
                order.price = new_price
                return True, f'追单至{new_price:.2f}'
        
        return False, '无需追单'
    
    # ============== 市场数据更新 ==============
    
    def update_market_data(self, code: str, data: dict):
        """更新市场数据"""
        if code not in self._market_data:
            self._market_data[code] = {}
        
        self._market_data[code].update(data)
        
        # 更新涨跌停集合
        if 'price' in data:
            status, limit_up, limit_down = self.check_price_limit(code, data['price'])
            
            if status == 'limit_up':
                self._limit_up_stocks.add(code)
            else:
                self._limit_up_stocks.discard(code)
            
            if status == 'limit_down':
                self._limit_down_stocks.add(code)
            else:
                self._limit_down_stocks.discard(code)
    
    # ============== 订单查询 ==============
    
    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        """获取订单"""
        return self.orders.get(order_id)
    
    def get_pending_orders(self, code: str = None) -> List[OrderRecord]:
        """获取待成交订单"""
        result = []
        for order_id in self.pending_orders:
            order = self.orders.get(order_id)
            if order and (code is None or order.code == code):
                result.append(order)
        return result
    
    def get_positions(self) -> Dict[str, PositionInfo]:
        """获取持仓"""
        return self.positions.copy()
    
    def get_account_info(self) -> dict:
        """获取账户信息"""
        total_value = self.cash
        position_value = 0
        
        for pos in self.positions.values():
            pos.market_value = pos.volume * pos.avg_cost  # 简化
            position_value += pos.market_value
        
        total_value += position_value
        
        return {
            'cash': self.cash,
            'position_value': position_value,
            'total_value': total_value,
            'positions_count': len(self.positions),
            'pending_orders': len(self.pending_orders)
        }
    
    # ============== 快捷方法 ==============
    
    def quick_buy(
        self,
        code: str,
        volume: int,
        price: float = 0.0,
        order_type: str = 'limit'
    ) -> Tuple[str, str]:
        """快速买入"""
        order = self.create_order(
            code=code,
            side='buy',
            volume=volume,
            price=price,
            order_type=order_type
        )
        
        success, msg = self.submit_order(order)
        
        if success:
            return order.order_id, '买入已提交'
        else:
            return '', msg
    
    def quick_sell(
        self,
        code: str,
        volume: int,
        price: float = 0.0,
        order_type: str = 'limit'
    ) -> Tuple[str, str]:
        """快速卖出"""
        order = self.create_order(
            code=code,
            side='sell',
            volume=volume,
            price=price,
            order_type=order_type
        )
        
        success, msg = self.submit_order(order)
        
        if success:
            return order.order_id, '卖出已提交'
        else:
            return '', msg


# ============== 测试 ==============

if __name__ == '__main__':
    print("=== 订单管理器测试 ===")
    
    manager = OrderManager(initial_capital=100000)
    
    # 模拟市场数据
    manager.update_market_data('000001', {
        'price': 10.0,
        'prev_close': 9.5,
        'high': 10.2,
        'low': 9.8,
        'volume': 1e8
    })
    
    # 测试买入
    print("\n--- 买入测试 ---")
    order_id, msg = manager.quick_buy('000001', 1000, 10.0, 'limit')
    print(f"订单ID: {order_id}, 消息: {msg}")
    
    # 模拟成交
    if order_id:
        success, msg = manager.fill_order(order_id, 1000, 10.01)
        print(f"成交结果: {success}, {msg}")
    
    # 检查持仓
    positions = manager.get_positions()
    print(f"持仓: {positions}")
    
    # 测试止损检查
    print("\n--- 止损检查 ---")
    manager.update_market_data('000001', {'price': 9.0})  # 跌10%
    should_stop, reason = manager.check_stop_loss('000001')
    print(f"是否止损: {should_stop}, 原因: {reason}")
    
    # 测试涨跌停
    print("\n--- 涨跌停检查 ---")
    manager.update_market_data('600000', {'price': 11.0, 'prev_close': 10.0})
    status, limit_up, limit_down = manager.check_price_limit('600000', 11.0)
    print(f"600000: 状态={status}, 涨停={limit_up}, 跌停={limit_down}")
    
    # 测试交易时段
    print("\n--- 交易时段 ---")
    session = manager.get_trading_session('09:28:00')
    print(f"09:28 集合竞价: {session}")
    
    session = manager.get_trading_session('09:35:00')
    print(f"09:35 连续竞价: {session}")
    
    session = manager.get_trading_session('14:58:00')
    print(f"14:58 收盘集合: {session}")
    
    # 账户信息
    print("\n--- 账户信息 ---")
    info = manager.get_account_info()
    print(f"现金: {info['cash']:.2f}")
    print(f"持仓市值: {info['position_value']:.2f}")
    print(f"总资产: {info['total_value']:.2f}")
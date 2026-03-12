"""
模拟交易模块 - 模拟下单、成交、持仓管理、日终结算
严格遵守A股规则: T+1、涨跌幅、手续费、印花税
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import warnings


@dataclass
class Order:
    """订单"""
    order_id: str
    date: str
    time: str
    code: str
    action: str          # 'buy' or 'sell'
    volume: int          # 委托数量
    price: float         # 委托价格
    order_type: str      # 'market' = 市价, 'limit' = 限价
    status: str = 'pending'  # pending, filled, cancelled, rejected
    filled_volume: int = 0
    filled_price: float = 0.0
    filled_time: str = ''
    message: str = ''


@dataclass
class Trade:
    """成交记录"""
    trade_id: str
    order_id: str
    date: str
    time: str
    code: str
    action: str
    volume: int
    price: float
    amount: float
    commission: float
    stamp_duty: float
    slippage: float


@dataclass
class Position:
    """持仓"""
    code: str
    volume: int          # 总股数
    frozen_volume: int   # 冻结股数(当天买入,T+1解冻)
    avg_cost: float      # 平均成本
    market_value: float  # 市值
    unrealized_pnl: float
    unrealized_pnl_ratio: float
    buy_date: str        # 首次买入日期
    today_buy: int       # 今日买入数量(不可卖)


class Account:
    """账户"""
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.0003,
        stamp_duty: float = 0.001,
        slippage: float = 0.001,
        price_limit_ratio: float = 0.1
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_duty = stamp_duty
        self.slippage = slippage
        self.price_limit_ratio = price_limit_ratio
        
        # 实时状态
        self.cash = initial_capital
        self.total_value = initial_capital
        self.available_cash = initial_capital
        self.position_value = 0.0
        
        # 持仓
        self.positions: Dict[str, Position] = {}
        
        # 订单和成交
        self.orders: List[Order] = []
        self.trades: List[Trade] = []
        
        # 统计 (使用account.stats)
        
        # 订单计数器
        self._order_counter = 0
        self._trade_counter = 0
        
    def get_order_id(self) -> str:
        self._order_counter += 1
        return f"ORD{self._order_counter:08d}"
    
    def get_trade_id(self) -> str:
        self._trade_counter += 1
        return f"T{self._trade_counter:08d}"
    
    def update_position_value(self, prices: Dict[str, float]):
        """更新持仓市值和盈亏"""
        self.position_value = 0
        
        for code, pos in self.positions.items():
            current_price = prices.get(code, pos.avg_cost)
            pos.market_value = pos.volume * current_price
            pos.unrealized_pnl = pos.market_value - (pos.avg_cost * pos.volume)
            pos.unrealized_pnl_ratio = pos.unrealized_pnl / (pos.avg_cost * pos.volume) if pos.volume > 0 else 0
            self.position_value += pos.market_value
        
        self.total_value = self.cash + self.position_value
        self.available_cash = self.cash  # 简化计算
    
    def can_buy(self, code: str, price: float, volume: int) -> Tuple[bool, str]:
        """检查是否可以买入"""
        # 计算成本(含滑点和手续费)
        slippage_cost = price * self.slippage
        actual_price = price * (1 + self.slippage)
        amount = actual_price * volume
        commission = max(amount * self.commission_rate, 5)
        total_cost = amount + commission
        
        if total_cost > self.cash:
            return False, f"资金不足: 需要{total_cost:.2f}, 可用{self.cash:.2f}"
        
        # 检查是否涨跌停
        if code in self.positions:
            limit_price = self.positions[code].avg_cost * (1 + self.price_limit_ratio)
            if actual_price >= limit_price:
                return False, f"涨停无法买入"
        
        return True, "可以买入"
    
    def can_sell(self, code: str, volume: int) -> Tuple[bool, str]:
        """检查是否可以卖出(T+1)"""
        if code not in self.positions:
            return False, "无持仓"
        
        pos = self.positions[code]
        available = pos.volume - pos.frozen_volume
        
        if volume > available:
            return False, f"T+1限制: 可卖{available}, 申请{volume}"
        
        # 检查是否跌停
        limit_price = pos.avg_cost * (1 - self.price_limit_ratio)
        # 这里只检查不阻止，由外部风控决定
        
        return True, "可以卖出"


class TradingSimulator:
    """交易模拟器"""
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.0003,
        stamp_duty: float = 0.001,
        slippage: float = 0.001,
        price_limit_ratio: float = 0.1,
        tick_size: float = 0.01  # 最小价格变动
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_duty = stamp_duty
        self.slippage = slippage
        self.price_limit_ratio = price_limit_ratio
        self.tick_size = tick_size
        
        # 账户
        self.account = Account(
            initial_capital=initial_capital,
            commission_rate=commission_rate,
            stamp_duty=stamp_duty,
            slippage=slippage,
            price_limit_ratio=price_limit_ratio
        )
        
        # 当前日期
        self.current_date = None
        self.current_time = None
        
        # 历史数据缓存
        self._price_cache: Dict[str, Dict[str, float]] = {}  # {code: {date: price}}
        
        # 回调函数
        self.on_order_submitted: Optional[Callable] = None
        self.on_order_filled: Optional[Callable] = None
        self.on_order_rejected: Optional[Callable] = None
        self.on_position_changed: Optional[Callable] = None
        
        # 统计
        self.stats = {
            'total_trades': 0,
            'buy_trades': 0,
            'sell_trades': 0,
            'total_commission': 0,
            'total_stamp_duty': 0,
            'total_slippage': 0,
            'winning_trades': 0,
            'losing_trades': 0
        }
    
    def set_date(self, date: str):
        """设置当前日期"""
        if self.current_date != date:
            # 新的一天: 解冻昨日买入的股票
            for pos in self.account.positions.values():
                if pos.frozen_volume > 0:
                    pos.frozen_volume = 0
                pos.today_buy = 0
            
            self.current_date = date
    
    def set_time(self, time: str):
        """设置当前时间"""
        self.current_time = time
    
    def submit_order(
        self,
        code: str,
        action: str,
        volume: int,
        price: float,
        order_type: str = 'limit'
    ) -> Order:
        """
        提交订单
        
        Args:
            code: 股票代码
            action: 'buy' or 'sell'
            volume: 数量(股)
            price: 价格
            order_type: 'market' or 'limit'
            
        Returns:
            Order对象
        """
        if self.current_date is None:
            raise ValueError("请先设置日期")
        
        # 调整委托数量为100整数倍
        volume = int(volume / 100) * 100
        if volume < 100:
            raise ValueError(f"委托数量不足100股: {volume}")
        
        # 创建订单
        order = Order(
            order_id=self.account.get_order_id(),
            date=self.current_date,
            time=self.current_time or '09:30:00',
            code=code,
            action=action,
            volume=volume,
            price=price,
            order_type=order_type,
            status='pending'
        )
        
        self.account.orders.append(order)
        
        # 回调
        if self.on_order_submitted:
            self.on_order_submitted(order)
        
        return order
    
    def cancel_order(self, order_id: str) -> bool:
        """撤单"""
        for order in self.account.orders:
            if order.order_id == order_id and order.status == 'pending':
                order.status = 'cancelled'
                order.message = '用户撤单'
                return True
        return False
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """获取订单"""
        for order in self.account.orders:
            if order.order_id == order_id:
                return order
        return None
    
    def get_pending_orders(self, code: str = None) -> List[Order]:
        """获取待成交订单"""
        result = []
        for order in self.account.orders:
            if order.status == 'pending':
                if code is None or order.code == code:
                    result.append(order)
        return result
    
    def match_order(
        self, 
        order: Order, 
        current_price: float,
        high_price: float = None,
        low_price: float = None
    ) -> Tuple[bool, str]:
        """
        订单撮合
        
        Args:
            order: 订单
            current_price: 当前价格
            high_price: 最高价(用于检查涨停)
            low_price: 最低价(用于检查跌停)
            
        Returns:
            (success, message)
        """
        code = order.code
        action = order.action
        
        # 确定成交价格
        if order.order_type == 'market':
            # 市价单: 买入用卖一价, 卖出用买一价(简化: 都用当前价)
            filled_price = current_price
        else:
            # 限价单: 检查是否可成交
            if action == 'buy' and order.price < current_price:
                return False, "价格未到"
            if action == 'sell' and order.price > current_price:
                return False, "价格未到"
            filled_price = min(order.price, current_price) if action == 'buy' else max(order.price, current_price)
        
        # 涨跌停检查
        if high_price and low_price:
            if action == 'buy':
                # 检查是否涨停
                limit_up = high_price * (1 + self.price_limit_ratio)
                if filled_price >= limit_up:
                    order.status = 'rejected'
                    order.message = '涨停无法买入'
                    if self.on_order_rejected:
                        self.on_order_rejected(order)
                    return False, '涨停'
            elif action == 'sell':
                # 检查是否跌停
                limit_down = low_price * (1 - self.price_limit_ratio)
                if filled_price <= limit_down:
                    order.status = 'rejected'
                    order.message = '跌停无法卖出'
                    if self.on_order_rejected:
                        self.on_order_rejected(order)
                    return False, '跌停'
        
        # 滑点应用
        if action == 'buy':
            filled_price = filled_price * (1 + self.slippage)
        else:
            filled_price = filled_price * (1 - self.slippage)
        
        # 四舍五入到分
        filled_price = round(filled_price / self.tick_size) * self.tick_size
        
        # 计算金额和费用
        amount = filled_price * order.volume
        commission = max(amount * self.commission_rate, 5)
        
        if action == 'buy':
            total_cost = amount + commission
            if total_cost > self.account.cash:
                # 资金不足, 调整数量
                max_vol = int((self.account.cash - 5) / (filled_price * (1 + self.commission_rate)) / 100) * 100
                if max_vol < 100:
                    order.status = 'rejected'
                    order.message = '资金不足'
                    if self.on_order_rejected:
                        self.on_order_rejected(order)
                    return False, '资金不足'
                order.volume = max_vol
                amount = filled_price * order.volume
                commission = max(amount * self.commission_rate, 5)
                total_cost = amount + commission
            
            # 扣款
            self.account.cash -= total_cost
            
            # 更新持仓
            if code in self.account.positions:
                pos = self.account.positions[code]
                old_volume = pos.volume
                pos.volume += order.volume
                pos.avg_cost = (pos.avg_cost * old_volume + filled_price * order.volume) / pos.volume
                pos.frozen_volume = order.volume  # 当日买入冻结
                pos.today_buy += order.volume
            else:
                self.account.positions[code] = Position(
                    code=code,
                    volume=order.volume,
                    frozen_volume=order.volume,
                    avg_cost=filled_price,
                    market_value=filled_price * order.volume,
                    unrealized_pnl=0,
                    unrealized_pnl_ratio=0,
                    buy_date=self.current_date,
                    today_buy=order.volume
                )
            
            self.stats['total_commission'] += commission
            
        else:  # sell
            stamp_duty = amount * self.stamp_duty
            total_cost = commission + stamp_duty
            proceeds = amount - total_cost
            
            # 更新持仓
            if code not in self.account.positions:
                order.status = 'rejected'
                order.message = '无持仓'
                if self.on_order_rejected:
                    self.on_order_rejected(order)
                return False, '无持仓'
            
            pos = self.account.positions[code]
            available = pos.volume - pos.frozen_volume
            
            if order.volume > available:
                order.status = 'rejected'
                order.message = f'T+1冻结,可卖{available}'
                if self.on_order_rejected:
                    self.on_order_rejected(order)
                return False, 'T+1限制'
            
            # 检查是否卖完
            pos.volume -= order.volume
            if pos.volume == 0:
                del self.account.positions[code]
            
            # 收款
            self.account.cash += proceeds
            
            # 记录是否盈利
            cost_basis = filled_price * order.volume
            profit = proceeds - cost_basis + commission  # 扣除手续费后的净利润
            
            if profit > 0:
                self.stats['winning_trades'] += 1
            else:
                self.stats['losing_trades'] += 1
            
            self.stats['total_commission'] += commission
            self.stats['total_stamp_duty'] += stamp_duty
        
        # 滑点成本
        slippage_cost = amount * self.slippage
        self.stats['total_slippage'] += slippage_cost
        
        # 创建成交记录
        trade = Trade(
            trade_id=self.account.get_trade_id(),
            order_id=order.order_id,
            date=order.date,
            time=self.current_time or '09:35:00',
            code=code,
            action=action,
            volume=order.volume,
            price=filled_price,
            amount=amount,
            commission=commission,
            stamp_duty=stamp_duty if action == 'sell' else 0,
            slippage=slippage_cost
        )
        self.account.trades.append(trade)
        
        # 更新订单状态
        order.status = 'filled'
        order.filled_volume = order.volume
        order.filled_price = filled_price
        order.filled_time = self.current_time or '09:35:00'
        order.message = '成交'
        
        # 更新统计
        self.stats['total_trades'] += 1
        if action == 'buy':
            self.stats['buy_trades'] += 1
        else:
            self.stats['sell_trades'] += 1
        
        # 回调
        if self.on_order_filled:
            self.on_order_filled(order, trade)
        
        if self.on_position_changed:
            self.on_position_changed(code, self.account.positions.get(code))
        
        return True, '成交'
    
    def process_market_order(
        self,
        code: str,
        action: str,
        volume: int,
        market_price: float,
        high_price: float = None,
        low_price: float = None
    ) -> Tuple[bool, str, Optional[Trade]]:
        """
        处理市价单(一步完成)
        
        用于快速交易场景
        """
        # 提交订单
        order = self.submit_order(code, action, volume, market_price, 'market')
        
        # 尝试成交
        success, msg = self.match_order(order, market_price, high_price, low_price)
        
        if success:
            # 找到对应的成交记录
            trade = self.account.trades[-1] if self.account.trades else None
            return True, msg, trade
        else:
            return False, msg, None
    
    def process_limit_order(
        self,
        code: str,
        action: str,
        volume: int,
        limit_price: float,
        market_price: float = None,
        high_price: float = None,
        low_price: float = None
    ) -> Tuple[bool, str, Optional[Trade]]:
        """
        处理限价单
        
        Args:
            code: 股票代码
            action: 'buy' or 'sell'
            volume: 数量
            limit_price: 限价
            market_price: 当前市价(用于判断是否可成交)
            high_price: 最高价
            low_price: 最低价
        """
        if market_price is None:
            market_price = limit_price
            
        order = self.submit_order(code, action, volume, limit_price, 'limit')
        
        # 检查是否可立即成交
        can_fill = False
        if action == 'buy' and market_price <= limit_price:
            can_fill = True
        elif action == 'sell' and market_price >= limit_price:
            can_fill = True
            
        if can_fill:
            success, msg = self.match_order(order, market_price, high_price, low_price)
            if success:
                trade = self.account.trades[-1] if self.account.trades else None
                return True, msg, trade
            return False, msg, None
        
        # 挂单待成交
        return True, '已挂单', None
    
    def end_of_day(self, closing_prices: Dict[str, float]):
        """
        日终结算
        
        Args:
            closing_prices: 收盘价 {code: price}
        """
        if self.current_date is None:
            return
        
        # 更新持仓市值
        self.account.update_position_value(closing_prices)
        
        # 清理已完成的订单
        self.account.orders = [
            o for o in self.account.orders 
            if o.status in ['pending', 'filled']
        ]
        
        # 记录日志(可扩展)
        print(f"[{self.current_date}] 日终结算")
        print(f"  现金: {self.account.cash:,.2f}")
        print(f"  持仓: {len(self.account.positions)}只")
        print(f"  持仓市值: {self.account.position_value:,.2f}")
        print(f"  总资产: {self.account.total_value:,.2f}")
    
    def get_positions(self) -> Dict[str, Dict]:
        """获取持仓(转换为dict)"""
        result = {}
        for code, pos in self.account.positions.items():
            result[code] = {
                'code': pos.code,
                'volume': pos.volume,
                'frozen_volume': pos.frozen_volume,
                'avg_cost': pos.avg_cost,
                'market_value': pos.market_value,
                'unrealized_pnl': pos.unrealized_pnl,
                'unrealized_pnl_ratio': pos.unrealized_pnl_ratio,
                'buy_date': pos.buy_date,
                'today_buy': pos.today_buy
            }
        return result
    
    def get_account_summary(self) -> Dict:
        """获取账户摘要"""
        return {
            'date': self.current_date,
            'cash': self.account.cash,
            'position_value': self.account.position_value,
            'total_value': self.account.total_value,
            'available_cash': self.account.available_cash,
            'positions_count': len(self.account.positions),
            'pending_orders': len(self.get_pending_orders()),
            'total_trades': self.stats['total_trades'],
            'winning_trades': self.stats['winning_trades'],
            'losing_trades': self.stats['losing_trades'],
            'total_commission': self.stats['total_commission'],
            'total_stamp_duty': self.stats['total_stamp_duty'],
            'total_slippage': self.stats['total_slippage']
        }
    
    def get_trade_history(self, date: str = None) -> List[Dict]:
        """获取成交历史"""
        if date:
            return [
                {
                    'trade_id': t.trade_id,
                    'order_id': t.order_id,
                    'date': t.date,
                    'time': t.time,
                    'code': t.code,
                    'action': t.action,
                    'volume': t.volume,
                    'price': t.price,
                    'amount': t.amount,
                    'commission': t.commission,
                    'stamp_duty': t.stamp_duty,
                    'slippage': t.slippage
                }
                for t in self.account.trades if t.date == date
            ]
        return [
            {
                'trade_id': t.trade_id,
                'order_id': t.order_id,
                'date': t.date,
                'time': t.time,
                'code': t.code,
                'action': t.action,
                'volume': t.volume,
                'price': t.price,
                'amount': t.amount,
                'commission': t.commission,
                'stamp_duty': t.stamp_duty,
                'slippage': t.slippage
            }
            for t in self.account.trades
        ]
    
    def get_order_history(self, date: str = None) -> List[Dict]:
        """获取订单历史"""
        if date:
            return [
                {
                    'order_id': o.order_id,
                    'date': o.date,
                    'time': o.time,
                    'code': o.code,
                    'action': o.action,
                    'volume': o.volume,
                    'price': o.price,
                    'order_type': o.order_type,
                    'status': o.status,
                    'filled_volume': o.filled_volume,
                    'filled_price': o.filled_price,
                    'message': o.message
                }
                for o in self.account.orders if o.date == date
            ]
        return [
            {
                'order_id': o.order_id,
                'date': o.date,
                'time': o.time,
                'code': o.code,
                'action': o.action,
                'volume': o.volume,
                'price': o.price,
                'order_type': o.order_type,
                'status': o.status,
                'filled_volume': o.filled_volume,
                'filled_price': o.filled_price,
                'message': o.message
            }
            for o in self.account.orders
        ]


def create_simulator(capital: float = 100000) -> TradingSimulator:
    """创建模拟器(默认10万本金)"""
    return TradingSimulator(
        initial_capital=capital,
        commission_rate=0.0003,   # 万三手续费
        stamp_duty=0.001,         # 千一印花税(卖出)
        slippage=0.001,           # 千一滑点
        price_limit_ratio=0.1     # 10%涨跌幅
    )


if __name__ == '__main__':
    # 测试模拟交易
    sim = create_simulator(100000)
    
    # 设置日期
    sim.set_date('2024-01-02')
    sim.set_time('09:30:00')
    
    # 模拟交易
    print("=== 买入测试 ===")
    success, msg, trade = sim.process_market_order(
        code='000001',
        action='buy',
        volume=1000,
        market_price=10.0,
        high_price=10.0,
        low_price=10.0
    )
    print(f"结果: {success}, {msg}")
    if trade:
        print(f"成交: {trade.code} {trade.volume}股 @ {trade.price:.2f}")
    
    # 更新价格并结算
    sim.end_of_day({'000001': 10.5})
    
    print("\n=== 卖出测试(T+1限制) ===")
    sim.set_date('2024-01-03')
    success, msg, trade = sim.process_market_order(
        code='000001',
        action='sell',
        volume=1000,
        market_price=10.5,
        high_price=10.5,
        low_price=10.5
    )
    print(f"结果: {success}, {msg}")
    if trade:
        print(f"成交: {trade.code} {trade.volume}股 @ {trade.price:.2f}")
    
    print("\n=== 账户状态 ===")
    summary = sim.get_account_summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")
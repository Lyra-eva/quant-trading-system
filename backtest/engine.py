"""
回测引擎 - 基于 VectorBT 风格的自建引擎
支持 T+1 制度、手续费、印花税、滑点模拟
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
import warnings
warnings.filterwarnings('ignore')


@dataclass
class TradeRecord:
    """交易记录"""
    date: str
    code: str
    action: str  # 'buy' or 'sell'
    price: float
    volume: int
    amount: float
    commission: float  # 手续费
    stamp_duty: float  # 印花税
    slippage: float    # 滑点


@dataclass
class Position:
    """持仓"""
    code: str
    volume: int          # 持有股数
    cost: float          # 持仓成本
    avg_cost: float      # 平均成本
    buy_date: str        # 买入日期 (T+1解冻用)
    frozen_volume: int   # 冻结股数(当天买入不可卖)


@dataclass
class DailySnapshot:
    """每日快照"""
    date: str
    cash: float
    position_value: float
    total_value: float
    positions: Dict[str, Position]
    trades: List[TradeRecord]


class BacktestEngine:
    """回测引擎"""
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.0003,   # 手续费万三
        stamp_duty: float = 0.001,         # 印花税千一(卖出收取)
        slippage: float = 0.001,           # 滑点千一
        max_position: float = 0.8,         # 最大持仓80%
        max_single_position: float = 0.2,  # 单票最大20%
        price_limit_ratio: float = 0.1,    # 涨跌幅10%
        mlflow_tracking: bool = False,
        experiment_name: str = None,
        run_name: str = None,
    ):
        """
        初始化回测引擎
        
        Args:
            initial_capital: 初始资金
            commission_rate: 手续费率 (默认万三)
            stamp_duty: 印花税率 (默认千一，卖出收取)
            slippage: 滑点率 (默认千一)
            max_position: 最大持仓比例
            max_single_position: 单票最大持仓比例
            price_limit_ratio: 涨跌幅限制
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_duty = stamp_duty
        self.slippage = slippage
        self.max_position = max_position
        self.max_single_position = max_single_position
        self.price_limit_ratio = price_limit_ratio
        
        # MLflow 跟踪配置
        self.mlflow_tracking = mlflow_tracking
        self.experiment_name = experiment_name
        self.run_name = run_name or f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 状态变量
        self.current_date = None
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trade_history: List[TradeRecord] = []
        self.daily_snapshots: List[DailySnapshot] = []
        
        # 持仓市值缓存
        self._position_value_cache: Dict[str, float] = {}
        
    def reset(self):
        """重置回测状态"""
        self.current_date = None
        self.cash = self.initial_capital
        self.positions = {}
        self.trade_history = []
        self.daily_snapshots = []
        self._position_value_cache = {}
        
    def get_total_value(self, prices: Dict[str, float]) -> float:
        """计算总资产"""
        position_value = sum(
            pos.volume * prices.get(pos.code, pos.cost)
            for pos in self.positions.values()
            if pos.volume > 0
        )
        return self.cash + position_value
    
    def get_position_value(self, code: str, price: float) -> float:
        """获取单个持仓市值"""
        if code not in self.positions:
            return 0.0
        return self.positions[code].volume * price
    
    def can_buy(
        self, 
        code: str, 
        price: float, 
        volume: int,
        cash: float
    ) -> Tuple[bool, str]:
        """
        检查是否可以买入
        
        Returns:
            (can_buy, reason)
        """
        amount = price * volume * (1 + self.slippage)  # 含滑点成本
        
        # 检查资金是否足够
        commission = amount * self.commission_rate
        total_cost = amount + commission
        if total_cost > cash:
            return False, f"资金不足: 需要{total_cost:.2f}, 剩余{cash:.2f}"
        
        # 检查单票仓位是否超限
        current_value = self.get_position_value(code, price)
        new_value = current_value + amount
        total_value = self.cash + sum(
            p.volume * prices.get(p.code, p.cost) 
            for p in self.positions.values()
        )
        
        if total_value > 0:
            single_ratio = new_value / (total_value + amount)
            if single_ratio > self.max_single_position:
                return False, f"单票仓位超限: {single_ratio*100:.1f}% > {self.max_single_position*100:.1f}%"
        
        # 检查总仓位是否超限
        total_position_ratio = (total_value + amount - self.cash) / (total_value + amount)
        if total_position_ratio > self.max_position:
            return False, f"总仓位超限: {total_position_ratio*100:.1f}% > {self.max_position*100:.1f}%"
        
        return True, "可以买入"
    
    def can_sell(
        self, 
        code: str, 
        volume: int,
        current_date: str
    ) -> Tuple[bool, str]:
        """
        检查是否可以卖出 (T+1检查)
        
        Returns:
            (can_sell, reason)
        """
        if code not in self.positions:
            return False, "无持仓"
        
        pos = self.positions[code]
        
        # 计算可卖出数量(排除冻结)
        available_volume = pos.volume - pos.frozen_volume
        
        # ST股票、科创板、创业板等有特殊规则
        # 这里简化为：非ST当日可卖
        if volume > available_volume:
            return False, f"T+1冻结: 可卖{available_volume}, 申请{volume}"
        
        return True, "可以卖出"
    
    def buy(
        self,
        date: str,
        code: str,
        price: float,
        volume: int,
        slippage_override: float = None
    ) -> Tuple[bool, str, float]:
        """
        买入股票
        
        Args:
            date: 交易日期
            code: 股票代码
            price: 价格
            volume: 股数(应为100整数倍)
            slippage_override: 滑点覆盖
            
        Returns:
            (success, message, actual_cost)
        """
        slippage_rate = slippage_override if slippage_override is not None else self.slippage
        
        # 应用滑点 (买入时滑点使得成本更高)
        actual_price = price * (1 + slippage_rate)
        
        # 检查涨跌停
        if code in self.positions and self.positions[code].cost > 0:
            limit_up = self.positions[code].cost * (1 + self.price_limit_ratio)
            if actual_price >= limit_up:
                return False, f"涨停无法买入: {actual_price:.2f} >= {limit_up:.2f}", 0
        
        # 检查资金
        amount = actual_price * volume
        commission = max(amount * self.commission_rate, 5)  # 最低5元
        total_cost = amount + commission
        
        if total_cost > self.cash:
            # 调整实际可买数量
            available_cash = self.cash - 5 / self.commission_rate if self.commission_rate > 0 else self.cash
            max_vol = int(available_cash / (actual_price * (1 + self.commission_rate)) / 100) * 100
            if max_vol < 100:
                return False, f"资金不足", 0
            volume = max_vol
            amount = actual_price * volume
            commission = max(amount * self.commission_rate, 5)
            total_cost = amount + commission
        
        # 更新资金
        self.cash -= total_cost
        
        # 更新持仓
        if code in self.positions:
            pos = self.positions[code]
            new_volume = pos.volume + volume
            new_cost = pos.cost * pos.volume + actual_price * volume
            pos.volume = new_volume
            pos.cost = new_cost
            pos.avg_cost = new_cost / new_volume
            pos.frozen_volume = volume  # 当日买入部分冻结
        else:
            self.positions[code] = Position(
                code=code,
                volume=volume,
                cost=actual_price * volume,
                avg_cost=actual_price,
                buy_date=date,
                frozen_volume=volume
            )
        
        # 记录交易
        trade = TradeRecord(
            date=date,
            code=code,
            action='buy',
            price=actual_price,
            volume=volume,
            amount=amount,
            commission=commission,
            stamp_duty=0,
            slippage=amount * slippage_rate
        )
        self.trade_history.append(trade)
        
        return True, f"买入{code} {volume}股 @ {actual_price:.2f}", total_cost
    
    def sell(
        self,
        date: str,
        code: str,
        price: float,
        volume: int,
        slippage_override: float = None
    ) -> Tuple[bool, str, float]:
        """
        卖出股票
        
        Args:
            date: 交易日期
            code: 股票代码
            price: 价格
            volume: 股数
            slippage_override: 滑点覆盖
            
        Returns:
            (success, message, actual_proceeds)
        """
        if code not in self.positions:
            return False, "无持仓", 0
        
        pos = self.positions[code]
        
        # 检查T+1
        available_volume = pos.volume - pos.frozen_volume
        if volume > available_volume:
            volume = available_volume
            if volume <= 0:
                return False, "T+1冻结无法卖出", 0
        
        slippage_rate = slippage_override if slippage_override is not None else self.slippage
        
        # 应用滑点 (卖出时滑点使得收入更低)
        actual_price = price * (1 - slippage_rate)
        
        # 检查跌停
        limit_down = pos.avg_cost * (1 - self.price_limit_ratio)
        if actual_price <= limit_down:
            return False, f"跌停无法卖出: {actual_price:.2f} <= {limit_down:.2f}", 0
        
        # 计算手续费和印花税
        amount = actual_price * volume
        commission = max(amount * self.commission_rate, 5)
        stamp_duty = amount * self.stamp_duty
        total_cost = commission + stamp_duty
        proceeds = amount - total_cost
        
        # 更新资金
        self.cash += proceeds
        
        # 更新持仓
        pos.volume -= volume
        if pos.volume == 0:
            del self.positions[code]
        else:
            pos.cost = pos.avg_cost * pos.volume
        
        # 记录交易
        trade = TradeRecord(
            date=date,
            code=code,
            action='sell',
            price=actual_price,
            volume=volume,
            amount=amount,
            commission=commission,
            stamp_duty=stamp_duty,
            slippage=amount * slippage_rate
        )
        self.trade_history.append(trade)
        
        return True, f"卖出{code} {volume}股 @ {actual_price:.2f}", proceeds
    
    def on_date_start(self, date: str):
        """日期开始处理 (解冻持仓)"""
        self.current_date = date
        
        # 解冻昨日买入的股票
        for pos in self.positions.values():
            if pos.frozen_volume > 0:
                pos.frozen_volume = 0
    
    def on_date_end(self, date: str, prices: Dict[str, float]):
        """日期结束处理"""
        # 计算持仓市值
        position_value = 0
        for code, pos in self.positions.items():
            price = prices.get(code, pos.avg_cost)
            position_value += pos.volume * price
        
        # 记录快照
        snapshot = DailySnapshot(
            date=date,
            cash=self.cash,
            position_value=position_value,
            total_value=self.cash + position_value,
            positions={k: v for k, v in self.positions.items()},
            trades=[t for t in self.trade_history if t.date == date]
        )
        self.daily_snapshots.append(snapshot)
        
        # 更新持仓成本(用于涨跌停计算)
        for code, pos in self.positions.items():
            if pos.volume > 0:
                pos.cost = prices.get(code, pos.cost / pos.volume)
    
    def get_returns(self) -> pd.DataFrame:
        """获取每日收益率序列"""
        if not self.daily_snapshots:
            return pd.DataFrame()
        
        df = pd.DataFrame([
            {
                'date': s.date,
                'total_value': s.total_value,
                'cash': s.cash,
                'position_value': s.position_value
            }
            for s in self.daily_snapshots
        ])
        
        if len(df) > 1:
            df['return'] = df['total_value'].pct_change()
            df['cum_return'] = (1 + df['return']).cumprod() - 1
        
        return df
    
    def run(
        self,
        data: pd.DataFrame,
        strategy: Callable,
        price_col: str = 'close'
    ) -> Dict:
        """
        运行回测
        
        Args:
            data: 包含 date, code, open, high, low, close, volume 列的DataFrame
            strategy: 策略函数, 签名: (date, engine, data) -> List[dict]
                     返回买入/卖出信号列表: [{'code': '000001', 'action': 'buy', 'volume': 1000}]
            price_col: 价格列名
            
        Returns:
            回测结果字典
        """
        self.reset()
        
        # 确保数据按日期排序
        data = data.sort_values(['date', 'code']).reset_index(drop=True)
        dates = data['date'].unique()
        
        for date in dates:
            self.on_date_start(date)
            
            # 获取当日数据
            day_data = data[data['date'] == date]
            
            # 构建当日价格字典
            prices = dict(zip(day_data['code'], day_data[price_col]))
            
            # 获取当前持仓
            current_positions = {
                code: pos.volume 
                for code, pos in self.positions.items() 
                if pos.volume > 0
            }
            
            # 调用策略
            try:
                signals = strategy(date, self, day_data, prices, current_positions)
            except Exception as e:
                warnings.warn(f"策略执行失败 {date}: {e}")
                signals = []
            
            # 执行信号
            for sig in signals:
                code = sig.get('code')
                action = sig.get('action', '').lower()
                volume = sig.get('volume', 0)
                price = sig.get('price', prices.get(code))
                
                if price is None or price <= 0:
                    continue
                    
                if action == 'buy':
                    self.buy(date, code, price, volume)
                elif action == 'sell':
                    self.sell(date, code, price, volume)
            
            # 日终结算
            self.on_date_end(date, prices)
        
        # 获取结果
        results = self.get_results()
        
        # MLflow 记录回测结果
        if self.mlflow_tracking:
            self._log_backtest_to_mlflow(results)
        
        return results
    
    def _log_backtest_to_mlflow(self, results: Dict):
        """记录回测结果到 MLflow"""
        try:
            from quant.mlflow_tracking import (
                log_metrics, log_params, log_dict, 
                start_run, end_run, get_tracker
            )
            
            # 确保有活跃的 run
            tracker = get_tracker()
            if not tracker.current_run_id and self.experiment_name:
                init_mlflow(self.experiment_name)
                start_run(run_name=self.run_name)
            
            # 记录关键指标
            metrics = {
                "total_return": results.get("total_return", 0),
                "annual_return": results.get("annual_return", 0),
                "sharpe_ratio": results.get("sharpe_ratio", 0),
                "max_drawdown": results.get("max_drawdown", 0),
                "win_rate": results.get("win_rate", 0),
                "trade_count": results.get("trade_count", 0),
                "final_value": results.get("final_value", 0),
            }
            log_metrics(metrics)
            
            # 记录回测参数
            params = {
                "initial_capital": self.initial_capital,
                "commission_rate": self.commission_rate,
                "stamp_duty": self.stamp_duty,
                "slippage": self.slippage,
                "max_position": self.max_position,
                "max_single_position": self.max_single_position,
                "price_limit_ratio": self.price_limit_ratio,
            }
            log_params(params)
            
            # 记录完整结果为 artifact
            log_dict(results, "backtest_results.json")
            
        except ImportError:
            pass
        except Exception as e:
            print(f"MLflow logging error: {e}")
    
    def get_results(self) -> Dict:
        """获取回测结果"""
        returns_df = self.get_returns()
        
        if returns_df.empty:
            return {
                'total_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'win_rate': 0,
                'trade_count': 0,
                'final_value': self.initial_capital
            }
        
        # 计算指标
        total_return = (self.daily_snapshots[-1].total_value / self.initial_capital - 1) if self.daily_snapshots else 0
        
        # 年化收益 (假设250交易日)
        n_days = len(self.daily_snapshots)
        if n_days > 0 and returns_df['return'].std() > 0:
            annual_return = (1 + total_return) ** (250 / n_days) - 1
            sharpe_ratio = annual_return / (returns_df['return'].std() * np.sqrt(250))
        else:
            sharpe_ratio = 0
        
        # 最大回撤
        cumulative = (1 + returns_df['return'].fillna(0)).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # 胜率
        sells = [t for t in self.trade_history if t.action == 'sell']
        if sells:
            # 需要追踪每笔卖出的盈亏
            buy_costs = {}
            profits = []
            for t in self.trade_history:
                if t.action == 'buy':
                    if t.code not in buy_costs:
                        buy_costs[t.code] = []
                    buy_costs[t.code].append({'price': t.price, 'volume': t.volume})
                elif t.action == 'sell' and t.code in buy_costs:
                    # 简化: 假设FIFO
                    remaining = t.volume
                    cost = 0
                    while remaining > 0 and buy_costs[t.code]:
                        b = buy_costs[t.code][0]
                        sold = min(remaining, b['volume'])
                        cost += b['price'] * sold
                        remaining -= sold
                        b['volume'] -= sold
                        if b['volume'] == 0:
                            buy_costs[t.code].pop(0)
                    profit = t.amount - cost
                    profits.append(profit > 0)
            win_rate = sum(profits) / len(profits) if profits else 0
        else:
            win_rate = 0
        
        return {
            'total_return': total_return,
            'annual_return': total_return * 250 / max(n_days, 1),
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'trade_count': len(self.trade_history),
            'final_value': self.daily_snapshots[-1].total_value if self.daily_snapshots else self.initial_capital,
            'initial_capital': self.initial_capital,
            'returns_df': returns_df,
            'trade_history': self.trade_history
        }
    
    def generate_quantstats_report(self) -> Dict:
        """
        生成 quantstats 格式的指标
        
        Returns:
            包含 quantstats 兼容指标的字典
        """
        returns_df = self.get_returns()
        
        if returns_df.empty or 'return' not in returns_df.columns:
            return {}
        
        returns = returns_df['return'].dropna()
        
        # 基本统计
        stats = {
            'Start Period': returns_df['date'].iloc[0] if len(returns) > 0 else '',
            'End Period': returns_df['date'].iloc[-1] if len(returns) > 0 else '',
            'Risk-Free Rate': 0.0,
            'Volatility (ann.)': returns.std() * np.sqrt(250) if len(returns) > 0 else 0,
            'Skewness': returns.skew() if len(returns) > 0 else 0,
            'Kurtosis': returns.kurtosis() if len(returns) > 0 else 0,
            'Max Drawdown': returns_df['return'].min(),
            'Avg Drawdown': returns[returns < 0].mean() if len(returns[returns < 0]) > 0 else 0,
            'Win Day %': (returns > 0).sum() / len(returns) if len(returns) > 0 else 0,
            'Price': returns_df['total_value'].iloc[-1] if len(returns_df) > 0 else self.initial_capital,
        }
        
        # 收益指标
        total_ret = (self.daily_snapshots[-1].total_value / self.initial_capital - 1) if self.daily_snapshots else 0
        n_days = len(self.daily_snapshots)
        
        stats['Return (ann.)'] = (1 + total_ret) ** (250 / max(n_days, 1)) - 1 if n_days > 0 else 0
        stats['Cumulative Return'] = total_ret
        
        # 夏普比率
        if len(returns) > 1 and returns.std() > 0:
            stats['Sharpe Ratio'] = stats['Return (ann.)'] / (returns.std() * np.sqrt(250))
        else:
            stats['Sharpe Ratio'] = 0
        
        # 索提诺比率
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 1 and downside_returns.std() > 0:
            stats['Sortino Ratio'] = stats['Return (ann.)'] / (downside_returns.std() * np.sqrt(250))
        else:
            stats['Sortino Ratio'] = 0
        
        # 卡玛比率
        if stats['Max Drawdown'] != 0:
            stats['Calmar Ratio'] = stats['Return (ann.)'] / abs(stats['Max Drawdown'])
        else:
            stats['Calmar Ratio'] = 0
        
        return stats


def create_sample_strategy():
    """
    创建示例策略函数
    
    示例: 简单的双均线策略
    """
    import pandas as pd
    
    def strategy(date, engine, day_data, prices, current_positions):
        signals = []
        
        # 这里应该实现具体的选股和信号逻辑
        # 返回格式: [{'code': '000001', 'action': 'buy', 'volume': 1000}]
        
        return signals
    
    return strategy


# ========== 兼容 VectorBT 风格的接口 ==========

class VectorBTCompatibleBacktest:
    """VectorBT 兼容接口"""
    
    def __init__(self, entries: np.ndarray, exits: np.ndarray, prices: pd.DataFrame, **kwargs):
        """
        初始化
        
        Args:
            entries: 买入信号 (布尔数组或DataFrame)
            exits: 卖出信号 (布尔数组或DataFrame)
            prices: 价格数据
        """
        self.entries = entries
        self.exits = exits
        self.prices = prices
        self.engine = BacktestEngine(**kwargs)
    
    def run(self) -> 'Portfolio':
        """运行回测并返回Portfolio对象"""
        # 转换信号格式
        # 这里简化处理，实际使用时需要正确映射
        
        results = self.engine.get_results()
        return Portfolio(results)


class Portfolio:
    """投资组合结果类 (VectorBT兼容)"""
    
    def __init__(self, results: Dict):
        self.results = results
    
    @property
    def total_return(self) -> float:
        return self.results.get('total_return', 0)
    
    @property
    def sharpe_ratio(self) -> float:
        return self.results.get('sharpe_ratio', 0)
    
    @property
    def max_drawdown(self) -> float:
        return self.results.get('max_drawdown', 0)
    
    def stats(self) -> Dict:
        return self.results


if __name__ == '__main__':
    # 简单测试
    engine = BacktestEngine(
        initial_capital=100000,
        commission_rate=0.0003,
        stamp_duty=0.001,
        slippage=0.001
    )
    
    print("回测引擎初始化完成")
    print(f"初始资金: {engine.initial_capital:,.2f}")
    print(f"手续费率: {engine.commission_rate*100:.2f}%")
    print(f"印花税率: {engine.stamp_duty*100:.2f}%")
    print(f"滑点: {engine.slippage*100:.2f}%")
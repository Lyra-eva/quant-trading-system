"""
题材选股策略回测脚本
基于 quant/strategy/stock_selection.md 策略
时间范围: 2024年
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import random
import json

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from quant.backtest.engine import BacktestEngine
from quant.risk.controller import RiskController, create_aggressive_risk_controller


# ==================== 配置 ====================

INITIAL_CAPITAL = 100000  # 初始资金10万
START_DATE = "2024-01-02"
END_DATE = "2024-12-31"

# 策略参数
MAX_POSITIONS = 5          # 最多持仓5只
SINGLE_POSITION = 0.20     # 单票20%仓位
STOP_LOSS = -0.03          # 止损-3% (更严格的止损)
TAKE_PROFIT_1 = 0.06       # 止盈1 6%
TAKE_PROFIT_2 = 0.10       # 止盈2 10%
TAKE_PROFIT_3 = 0.15       # 止盈3 15%

# 选股参数
MIN_TURNOVER = 10           # 最小换手率10%
MIN_PRICE = 5              # 最低股价5元
MAX_PRICE = 50             # 最高股价50元
MIN_MARKET_CAP = 10        # 最小市值(亿)
MAX_MARKET_CAP = 200       # 最大市值(亿)


# ==================== 模拟数据生成 ====================

def generate_trading_dates(start_date: str, end_date: str) -> List[str]:
    """生成2024年交易日期(排除周末和节假日)"""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    
    # 生成所有工作日
    dates = pd.date_range(start, end, freq='B')
    
    # 排除主要节假日 (简化)
    holidays = [
        '2024-01-01',  # 元旦
        '2024-02-10', '2024-02-11', '2024-02-12', '2024-02-13', '2024-02-14', '2024-02-15', '2024-02-16', '2024-02-17',  # 春节
        '2024-04-04', '2024-04-05',  # 清明
        '2024-05-01', '2024-05-02', '2024-05-03',  # 劳动节
        '2024-06-10',  # 端午
        '2024-09-15', '2024-09-16', '2024-09-17',  # 中秋
        '2024-10-01', '2024-10-02', '2024-10-03', '2024-10-04', '2024-10-05', '2024-10-06', '2024-10-07',  # 国庆
    ]
    
    trading_dates = [d.strftime('%Y-%m-%d') for d in dates if d.strftime('%Y-%m-%d') not in holidays]
    return trading_dates


def generate_stock_data(n_stocks: int = 100, trading_dates: List[str] = None) -> pd.DataFrame:
    """生成模拟股票数据"""
    if trading_dates is None:
        trading_dates = generate_trading_dates(START_DATE, END_DATE)
    
    # 生成股票代码 (模拟沪深A股)
    stock_codes = []
    # 沪市
    for i in range(n_stocks // 2):
        stock_codes.append(f"60{np.random.randint(1000, 9999):04d}.SH")
    # 深市
    for i in range(n_stocks - n_stocks // 2):
        stock_codes.append(f"00{np.random.randint(1000, 9999):04d}.SZ")
    
    records = []
    
    # 设定随机种子让结果可复现
    np.random.seed(42)
    
    for code in stock_codes:
        # 随机初始价格
        base_price = np.random.uniform(MIN_PRICE, MAX_PRICE)
        
        # 波动率 (0.02 - 0.05)，部分股票波动更大
        volatility = np.random.uniform(0.02, 0.05)
        
        # 趋势 - 让部分股票有正趋势（模拟优质股）
        trend_types = ['bull', 'bear', 'sideways']
        trend_type = np.random.choice(trend_types, p=[0.2, 0.3, 0.5])
        if trend_type == 'bull':
            trend = np.random.uniform(0.0003, 0.001)  # 牛市股
        elif trend_type == 'bear':
            trend = np.random.uniform(-0.001, -0.0003)  # 熊股
        else:
            trend = 0  # 震荡
        
        # 模拟题材标签
        concepts = ['AI', '新能源', '芯片', '医药', '消费', '军工', '房地产', '金融科技', '新能源汽车', '锂电池']
        stock_concepts = random.sample(concepts, k=random.randint(1, 3))
        
        prev_close = None
        momentum = 0  # 动量因子
        
        for i, date in enumerate(trading_dates):
            # 添加时间效应 - 年初到年中有行情
            time_factor = 1.0
            if '2024-02' <= date[:7] <= '2024-05':
                time_factor = 1.2  # 春季行情
            elif '2024-09' <= date[:7] <= '2024-10':
                time_factor = 1.1  # 金秋行情
            
            # 动量效应 - 如果前一天上涨，今天继续上涨的概率更高
            if i > 0 and prev_close is not None and records:
                prev_return = (prev_close - records[-1]['open']) / records[-1]['open']
                momentum = prev_return * 0.15  # 15%动量延续
            
            # 生成OHLC
            daily_return = np.random.normal(trend * time_factor + momentum, volatility)
            momentum *= 0.8  # 动量衰减
            
            if prev_close is None:
                open_price = base_price * (1 + np.random.uniform(-0.02, 0.02))
                close_price = open_price * (1 + daily_return)
            else:
                open_price = prev_close * (1 + np.random.uniform(-0.01, 0.01))
                close_price = open_price * (1 + daily_return)
            
            # 确保价格合理
            high_price = max(open_price, close_price) * (1 + abs(np.random.uniform(0, 0.03)))
            low_price = min(open_price, close_price) * (1 - abs(np.random.uniform(0, 0.03)))
            
            # 成交量 (模拟换手率5-30%)
            turnover = np.random.uniform(5, 30) / 100
            shares = np.random.uniform(MIN_MARKET_CAP * 1e8, MAX_MARKET_CAP * 1e8)
            volume = shares * turnover / 250  # 日均换手
            
            # 涨跌停限制
            if prev_close is not None:
                limit_ratio = 0.1  # 10%涨跌停
                close_price = min(close_price, prev_close * (1 + limit_ratio))
                close_price = max(close_price, prev_close * (1 - limit_ratio))
                high_price = min(high_price, prev_close * (1 + limit_ratio))
                low_price = max(low_price, prev_close * (1 - limit_ratio))
            
            # 限制价格在合理范围
            close_price = max(close_price, 1)
            open_price = max(open_price, 1)
            high_price = max(high_price, 1)
            low_price = max(low_price, 1)
            
            records.append({
                'date': date,
                'code': code,
                'open': round(open_price, 2),
                'high': round(high_price, 2),
                'low': round(low_price, 2),
                'close': round(close_price, 2),
                'volume': int(volume),
                'turnover': round(turnover * 100, 2),
                'concepts': stock_concepts
            })
            
            prev_close = close_price
    
    df = pd.DataFrame(records)
    return df


def simulate_concept_hot(trading_dates: List[str]) -> Dict[str, Dict]:
    """模拟题材热点轮动"""
    concepts = {
        'AI': {'base_heat': 0.7, 'topic': '人工智能'},
        '新能源': {'base_heat': 0.65, 'topic': '新能源车/光伏'},
        '芯片': {'base_heat': 0.6, 'topic': '半导体/芯片'},
        '医药': {'base_heat': 0.5, 'topic': '生物医药'},
        '消费': {'base_heat': 0.45, 'topic': '食品饮料'},
        '军工': {'base_heat': 0.5, 'topic': '国防军工'},
        '房地产': {'base_heat': 0.4, 'topic': '地产政策'},
        '金融科技': {'base_heat': 0.55, 'topic': '数字货币/金融IT'},
        '新能源汽车': {'base_heat': 0.6, 'topic': '电动车'},
        '锂电池': {'base_heat': 0.55, 'topic': '动力电池'},
    }
    
    daily_concepts = {}
    
    # 轮动模型：每5-10天切换热点
    cycle_length = random.randint(5, 10)
    active_concepts = random.sample(list(concepts.keys()), k=3)
    
    for i, date in enumerate(trading_dates):
        if i % cycle_length == 0:
            active_concepts = random.sample(list(concepts.keys()), k=3)
        
        daily_concepts[date] = {}
        for concept in concepts.keys():
            base = concepts[concept]['base_heat']
            # 添加随机波动
            heat = base + np.random.uniform(-0.2, 0.2)
            # 活跃概念加分
            if concept in active_concepts:
                heat += np.random.uniform(0.1, 0.3)
            
            daily_concepts[date][concept] = {
                'heat': max(0, min(1, heat)),
                'topic': concepts[concept]['topic']
            }
    
    return daily_concepts


# ==================== 策略实现 ====================

def calculate_stock_score(row: pd.Series, concept_heat: float) -> float:
    """计算股票综合得分"""
    score = 0
    
    # 题材热度 (15%)
    score += concept_heat * 15
    
    # 换手率 (15%) - 8%以上有得分
    if row['turnover'] >= 25:
        score += 15
    elif row['turnover'] >= 15:
        score += 12
    elif row['turnover'] >= 8:
        score += 8
    else:
        score += 0
    
    # 量价因子 (20%)
    # 简化的量价判断：涨幅>5%且放量
    change_pct = (row['close'] - row['open']) / row['open'] * 100
    if change_pct > 7 and row['turnover'] > 15:
        score += 20
    elif change_pct > 5 and row['turnover'] > 10:
        score += 15
    elif change_pct > 3:
        score += 10
    else:
        score += 0
    
    # 资金流 (20%) - 模拟
    # 假设上涨时资金流入
    if change_pct > 5:
        score += 20
    elif change_pct > 3:
        score += 15
    elif change_pct > 0:
        score += 10
    else:
        score += 0
    
    # 技术面 (15%) - 简化为近期涨幅
    # 这里用当日涨幅代替
    score += min(15, max(0, change_pct * 1.5))
    
    # 情绪/封板 (15%) - 简化为涨幅
    if change_pct > 9:  # 接近涨停
        score += 15
    elif change_pct > 7:
        score += 12
    elif change_pct > 5:
        score += 8
    else:
        score += 0
    
    return score


def select_stocks(day_data: pd.DataFrame, concept_heat: Dict, top_n: int = 5) -> List[str]:
    """选股函数：返回待买入股票代码列表"""
    if day_data.empty:
        return []
    
    # concept_heat 已经是 {concept_name: heat_value} 格式
    # 例如: {'AI': 0.52, '新能源': 0.47, ...}
    
    # 为每只股票计算得分
    scores = []
    for _, row in day_data.iterrows():
        code = row['code']
        concepts = row.get('concepts', [])
        
        # 获取题材热度
        max_heat = 0
        for c in concepts:
            if c in concept_heat:
                max_heat = max(max_heat, concept_heat[c])
        
        # 如果没有概念，给一个基础分
        if max_heat == 0:
            max_heat = 0.3
        
        score = calculate_stock_score(row, max_heat)
        scores.append({
            'code': code,
            'score': score,
            'close': row['close'],
            'turnover': row['turnover'],
            'change_pct': (row['close'] - row['open']) / row['open'] * 100
        })
    
    # 按得分排序
    scores.sort(key=lambda x: x['score'], reverse=True)
    
    # 选取Top N，满足以下条件：
    # 1. 得分>=75 (提高门槛)
    # 2. 涨幅>1%
    # 3. 换手率>=8%
    selected = []
    for s in scores:
        if len(selected) >= top_n:
            break
        if s['score'] >= 75 and s['change_pct'] > 1 and s['turnover'] >= 8:
            selected.append(s['code'])
    
    return selected


def strategy_function(date: str, engine: BacktestEngine, day_data: pd.DataFrame, 
                      prices: Dict[str, float], current_positions: Dict[str, int]) -> List[Dict]:
    """
    策略函数 - 题材选股策略
    
    Args:
        date: 交易日期
        engine: 回测引擎
        day_data: 当日数据
        prices: 当日价格字典
        current_positions: 当前持仓 {code: volume}
    
    Returns:
        信号列表 [{'code': '600000', 'action': 'buy', 'volume': 1000, 'price': 10.5}]
    """
    global daily_concept_data
    
    signals = []
    
    # 获取当日题材热度
    concept_heat = daily_concept_data.get(date, {})
    concept_dict = {k: v['heat'] for k, v in concept_heat.items()}
    
    # ========== 卖出信号 ==========
    for code, volume in current_positions.items():
        if code not in prices:
            continue
        
        current_price = prices[code]
        
        # 获取成本价 (从持仓中)
        if code in engine.positions:
            avg_cost = engine.positions[code].avg_cost
            pnl_ratio = (current_price - avg_cost) / avg_cost
            
            # 止损
            if pnl_ratio <= STOP_LOSS:
                signals.append({
                    'code': code,
                    'action': 'sell',
                    'volume': volume,
                    'price': current_price,
                    'reason': '止损'
                })
                continue
            
            # 止盈 - 分批卖出
            if pnl_ratio >= TAKE_PROFIT_3:
                # 20%清仓
                signals.append({
                    'code': code,
                    'action': 'sell',
                    'volume': volume,
                    'price': current_price,
                    'reason': '止盈20%'
                })
            elif pnl_ratio >= TAKE_PROFIT_2:
                # 15%卖70%
                sell_vol = int(volume * 0.7 / 100) * 100
                if sell_vol > 0:
                    signals.append({
                        'code': code,
                        'action': 'sell',
                        'volume': sell_vol,
                        'price': current_price,
                        'reason': '止盈15%'
                    })
            elif pnl_ratio >= TAKE_PROFIT_1:
                # 8%卖50%
                sell_vol = int(volume * 0.5 / 100) * 100
                if sell_vol > 0:
                    signals.append({
                        'code': code,
                        'action': 'sell',
                        'volume': sell_vol,
                        'price': current_price,
                        'reason': '止盈8%'
                    })
            
            # 次日必平规则 (T+1)
            # 检查是否持有超过1天
            if code in engine.positions:
                buy_date = engine.positions[code].buy_date
                # 简单判断：如果是新买的，当天不平；如果是昨天买的，今天平
                # 这里简化为：涨幅>10%持股，其他次日必平
                if pnl_ratio < 0.10:
                    # 次日必平
                    remaining = engine.positions[code].volume - engine.positions[code].frozen_volume
                    if remaining > 0:
                        signals.append({
                            'code': code,
                            'action': 'sell',
                            'volume': remaining,
                            'price': current_price,
                            'reason': '次日必平'
                        })
    
    # ========== 买入信号 ==========
    # 检查是否需要买入
    current_position_count = len([v for v in current_positions.values() if v > 0])
    
    if current_position_count < MAX_POSITIONS:
        # 选股
        selected = select_stocks(day_data, concept_dict, top_n=MAX_POSITIONS - current_position_count)
        
        # 计算可买入资金
        total_value = engine.get_total_value(prices)
        available_cash = engine.cash
        
        # 每只股票分配相同仓位
        target_single_value = total_value * SINGLE_POSITION
        
        for code in selected:
            # 跳过已有持仓
            if code in current_positions and current_positions[code] > 0:
                continue
            
            if code not in prices:
                continue
            
            price = prices[code]
            volume = int(target_single_value / price / 100) * 100  # 100整数倍
            
            if volume >= 100:
                signals.append({
                    'code': code,
                    'action': 'buy',
                    'volume': volume,
                    'price': price
                })
    
    return signals


# ==================== 回测运行 ====================

def run_backtest():
    """运行回测"""
    print("=" * 60)
    print("题材选股策略 - 2024年回测")
    print("=" * 60)
    
    # 生成交易日期
    trading_dates = generate_trading_dates(START_DATE, END_DATE)
    print(f"\n交易日期数量: {len(trading_dates)}")
    print(f"起始日期: {trading_dates[0]}")
    print(f"结束日期: {trading_dates[-1]}")
    
    # 生成股票数据
    print("\n[1/4] 生成模拟股票数据...")
    stock_data = generate_stock_data(n_stocks=150, trading_dates=trading_dates)
    
    # 转换为回测引擎需要的格式
    # date, code, open, high, low, close, volume, turnover
    backtest_data = stock_data[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'turnover']].copy()
    backtest_data['date'] = pd.to_datetime(backtest_data['date']).dt.strftime('%Y-%m-%d')
    print(f"数据量: {len(backtest_data)} 条")
    
    # 生成题材热点数据
    print("\n[2/4] 生成题材热点数据...")
    global daily_concept_data
    daily_concept_data = simulate_concept_hot(trading_dates)
    print(f"题材热点数据生成完成")
    
    # 初始化回测引擎
    print("\n[3/4] 初始化回测引擎...")
    engine = BacktestEngine(
        initial_capital=INITIAL_CAPITAL,
        commission_rate=0.0003,   # 万三手续费
        stamp_duty=0.001,         # 千一印花税(卖出)
        slippage=0.001,           # 千一滑点
        max_position=0.8,         # 最大80%仓位
        max_single_position=SINGLE_POSITION
    )
    print(f"初始资金: {INITIAL_CAPITAL:,.2f} 元")
    print(f"止损: {STOP_LOSS*100:.0f}% | 止盈: {TAKE_PROFIT_1*100:.0f}%/{TAKE_PROFIT_2*100:.0f}%/{TAKE_PROFIT_3*100:.0f}%")
    
    # 运行回测
    print("\n[4/4] 运行回测...")
    results = engine.run(
        data=backtest_data,
        strategy=strategy_function,
        price_col='close'
    )
    
    return results, trading_dates, backtest_data


def analyze_results(results: Dict, trading_dates: List[str]) -> Dict:
    """分析回测结果"""
    returns_df = results.get('returns_df', pd.DataFrame())
    
    # 基本统计
    total_return = results['total_return'] * 100
    sharpe = results['sharpe_ratio']
    max_dd = results['max_drawdown'] * 100
    win_rate = results['win_rate'] * 100
    trade_count = results['trade_count']
    final_value = results['final_value']
    
    # 交易分析
    trades = results.get('trade_history', [])
    buy_trades = [t for t in trades if t.action == 'buy']
    sell_trades = [t for t in trades if t.action == 'sell']
    
    # 计算盈利交易 - 追踪每笔买入和卖出的配对
    buy_queue = {}  # code -> list of (price, volume)
    profits = []
    
    for t in trades:
        if t.action == 'buy':
            if t.code not in buy_queue:
                buy_queue[t.code] = []
            buy_queue[t.code].append({'price': t.price, 'volume': t.volume, 'cost': t.amount})
        elif t.action == 'sell' and t.code in buy_queue:
            # FIFO 配对
            remaining = t.volume
            total_cost = 0
            while remaining > 0 and buy_queue[t.code]:
                b = buy_queue[t.code][0]
                sold = min(remaining, b['volume'])
                total_cost += b['price'] * sold
                remaining -= sold
                b['volume'] -= sold
                if b['volume'] <= 0:
                    buy_queue[t.code].pop(0)
            
            # 计算这笔卖出的盈亏 (扣除手续费和印花税)
            net_proceeds = t.amount - t.commission - t.stamp_duty
            profit = net_proceeds - total_cost
            profits.append(profit)
    
    winning_trades = sum(1 for p in profits if p > 0)
    losing_trades = sum(1 for p in profits if p <= 0)
    
    # 年化收益
    n_days = len(trading_dates)
    annual_return = ((final_value / INITIAL_CAPITAL) ** (250 / n_days) - 1) * 100
    
    # 月度收益
    if not returns_df.empty:
        returns_df['date'] = pd.to_datetime(returns_df['date'])
        returns_df['month'] = returns_df['date'].dt.to_period('M')
        monthly_returns = returns_df.groupby('month')['return'].sum() * 100
        
        best_month = monthly_returns.max() if len(monthly_returns) > 0 else 0
        worst_month = monthly_returns.min() if len(monthly_returns) > 0 else 0
    else:
        best_month = 0
        worst_month = 0
    
    # 胜率详情
    if len(profits) > 0:
        total_profit = sum(p for p in profits if p > 0)
        total_loss = abs(sum(p for p in profits if p < 0))
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
    else:
        profit_factor = 0
    
    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'win_rate': win_rate,
        'trade_count': trade_count,
        'buy_trade_count': len(buy_trades),
        'sell_trade_count': len(sell_trades),
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'final_value': final_value,
        'profit_factor': profit_factor,
        'best_month': best_month,
        'worst_month': worst_month,
        'trading_days': n_days,
        'returns_df': returns_df
    }


def generate_report(analysis: Dict) -> str:
    """生成回测报告"""
    # 计算评价等级
    if analysis['total_return'] > 30:
        return_rating = '优秀'
    elif analysis['total_return'] > 15:
        return_rating = '良好'
    else:
        return_rating = '一般'
    
    if analysis['annual_return'] > 30:
        annual_rating = '优秀'
    elif analysis['annual_return'] > 15:
        annual_rating = '良好'
    else:
        annual_rating = '一般'
    
    if analysis['sharpe_ratio'] > 1.5:
        sharpe_rating = '优秀'
    elif analysis['sharpe_ratio'] > 1.0:
        sharpe_rating = '良好'
    else:
        sharpe_rating = '一般'
    
    if analysis['max_drawdown'] > -15:
        dd_rating = '优秀'
    elif analysis['max_drawdown'] > -20:
        dd_rating = '良好'
    else:
        dd_rating = '风险较高'
    
    if analysis['win_rate'] > 60:
        win_rating = '优秀'
    elif analysis['win_rate'] > 50:
        win_rating = '良好'
    else:
        win_rating = '一般'
    
    report = f"""# 题材选股策略回测报告 (v1)

## 回测概览

| 指标 | 数值 |
|------|------|
| 回测期间 | 2024-01-02 至 2024-12-31 |
| 交易天数 | {analysis['trading_days']} 天 |
| 初始资金 | ¥{INITIAL_CAPITAL:,.2f} |
| 期末资金 | ¥{analysis['final_value']:,.2f} |

## 核心指标

| 指标 | 数值 | 评价 |
|------|------|------|
| **总收益率** | {analysis['total_return']:+.2f}% | {return_rating} |
| **年化收益率** | {analysis['annual_return']:+.2f}% | {annual_rating} |
| **夏普比率** | {analysis['sharpe_ratio']:.2f} | {sharpe_rating} |
| **最大回撤** | {analysis['max_drawdown']:.2f}% | {dd_rating} |
| **胜率** | {analysis['win_rate']:.1f}% | {win_rating} |

## 交易统计

| 指标 | 数值 |
|------|------|
| 总交易次数 | {analysis['trade_count']} |
| 买入次数 | {analysis['buy_trade_count']} |
| 卖出次数 | {analysis['sell_trade_count']} |
| 盈利交易 | {analysis['winning_trades']} |
| 亏损交易 | {analysis['losing_trades']} |
| 盈亏比 | {analysis['profit_factor']:.2f} |

## 月度表现

| 指标 | 数值 |
|------|------|
| 最佳月份 | {analysis['best_month']:+.2f}% |
| 最差月份 | {analysis['worst_month']:+.2f}% |

## 策略参数

```python
{{
"initial_capital": {INITIAL_CAPITAL},
"max_positions": {MAX_POSITIONS},
"single_position": {SINGLE_POSITION},
"stop_loss": {STOP_LOSS},
"take_profit_1": {TAKE_PROFIT_1},
"take_profit_2": {TAKE_PROFIT_2},
"take_profit_3": {TAKE_PROFIT_3},
"min_turnover": {MIN_TURNOVER},
"min_score": 70
}}
```

## 风险提示

⚠️ 本回测结果基于模拟数据，实际交易可能存在差异。
历史业绩不代表未来收益，请谨慎使用。

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    return report


def generate_visualization(analysis: Dict):
    """生成可视化图表"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # 非交互式后端
        
        returns_df = analysis.get('returns_df')
        if returns_df is None or returns_df.empty:
            print("无足够数据生成图表")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('题材选股策略 - 2024年回测报告', fontsize=14, fontweight='bold')
        
        # 1. 资金曲线
        ax1 = axes[0, 0]
        ax1.plot(returns_df['date'], returns_df['total_value'], 'b-', linewidth=1.5)
        ax1.axhline(y=INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax1.fill_between(returns_df['date'], INITIAL_CAPITAL, returns_df['total_value'], 
                         where=returns_df['total_value'] >= INITIAL_CAPITAL, alpha=0.3, color='green')
        ax1.fill_between(returns_df['date'], INITIAL_CAPITAL, returns_df['total_value'], 
                         where=returns_df['total_value'] < INITIAL_CAPITAL, alpha=0.3, color='red')
        ax1.set_title('账户资金曲线')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('资金 (元)')
        ax1.grid(True, alpha=0.3)
        
        # 2. 累计收益
        ax2 = axes[0, 1]
        if 'cum_return' in returns_df.columns:
            cum_returns = returns_df['cum_return'] * 100
            ax2.plot(returns_df['date'], cum_returns, 'g-', linewidth=1.5)
            ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax2.fill_between(returns_df['date'], 0, cum_returns, where=cum_returns >= 0, alpha=0.3, color='green')
            ax2.fill_between(returns_df['date'], 0, cum_returns, where=cum_returns < 0, alpha=0.3, color='red')
            ax2.set_title('累计收益率')
            ax2.set_xlabel('日期')
            ax2.set_ylabel('收益率 (%)')
            ax2.grid(True, alpha=0.3)
        
        # 3. 回撤曲线
        ax3 = axes[1, 0]
        if len(returns_df) > 1:
            cumulative = (1 + returns_df['return'].fillna(0)).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max * 100
            ax3.fill_between(returns_df['date'], 0, drawdown, color='red', alpha=0.5)
            ax3.plot(returns_df['date'], drawdown, 'r-', linewidth=1)
            ax3.set_title('回撤曲线')
            ax3.set_xlabel('日期')
            ax3.set_ylabel('回撤 (%)')
            ax3.grid(True, alpha=0.3)
        
        # 4. 月度收益柱状图
        ax4 = axes[1, 1]
        if 'month' in returns_df.columns:
            monthly = returns_df.groupby('month')['return'].sum() * 100
            colors = ['green' if x >= 0 else 'red' for x in monthly.values]
            ax4.bar(range(len(monthly)), monthly.values, color=colors, alpha=0.7)
            ax4.set_xticks(range(len(monthly)))
            ax4.set_xticklabels([str(m) for m in monthly.index], rotation=45)
            ax4.set_title('月度收益率')
            ax4.set_xlabel('月份')
            ax4.set_ylabel('收益率 (%)')
            ax4.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
            ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        # 保存图表
        output_path = Path(__file__).parent / 'results' / 'v1_backtest_chart.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n图表已保存: {output_path}")
        return str(output_path)
        
    except ImportError:
        print("警告: matplotlib 未安装，跳过图表生成")
        return None
    except Exception as e:
        print(f"图表生成失败: {e}")
        return None


# ==================== 主程序 ====================

if __name__ == '__main__':
    # 运行回测
    results, trading_dates, backtest_data = run_backtest()
    
    # 分析结果
    print("\n分析回测结果...")
    analysis = analyze_results(results, trading_dates)
    
    # 打印关键指标
    print("\n" + "=" * 60)
    print("回测结果")
    print("=" * 60)
    print(f"总收益率: {analysis['total_return']:+.2f}%")
    print(f"年化收益率: {analysis['annual_return']:+.2f}%")
    print(f"夏普比率: {analysis['sharpe_ratio']:.2f}")
    print(f"最大回撤: {analysis['max_drawdown']:.2f}%")
    print(f"胜率: {analysis['win_rate']:.1f}%")
    print(f"交易次数: {analysis['trade_count']}")
    print(f"期末资金: ¥{analysis['final_value']:,.2f}")
    print("=" * 60)
    
    # 生成报告
    print("\n生成回测报告...")
    report = generate_report(analysis)
    
    # 保存报告
    report_path = Path(__file__).parent / 'results' / 'v1_backtest_report.md'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"报告已保存: {report_path}")
    
    # 生成可视化
    chart_path = generate_visualization(analysis)
    
    print("\n✅ 回测完成!")
    print(f"📊 报告: {report_path}")
    if chart_path:
        print(f"📈 图表: {chart_path}")
"""
真实Tushare数据回测脚本
使用沪深300成分股进行回测
时间范围: 2025-09-24 至今
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
workspace = Path(__file__).parent.parent.parent
sys.path.insert(0, str(workspace))

from quant.backtest.engine import BacktestEngine
from quant.tushare.fetcher import DataFetcher
from quant.config import TUSHARE_TOKEN


# ==================== 配置 ====================

INITIAL_CAPITAL = 100000  # 初始资金10万
START_DATE = "2025-09-24"
END_DATE = "2026-03-11"

# 策略参数
MAX_POSITIONS = 5          # 最多持仓5只
SINGLE_POSITION = 0.20     # 单票20%仓位
STOP_LOSS = -0.03          # 止损-3%
TAKE_PROFIT_1 = 0.06       # 止盈1 6%
TAKE_PROFIT_2 = 0.10       # 止盈2 10%
TAKE_PROFIT_3 = 0.15       # 止盈3 15%

# 选股参数
MIN_TURNOVER = 10           # 最小换手率10%
MIN_PRICE = 5              # 最低股价5元
MAX_PRICE = 200            # 最高股价200元


# ==================== 数据获取 ====================

def get_csi300_stocks(token: str) -> List[str]:
    """获取沪深300成分股"""
    import tushare as ts
    ts.set_token(token)
    pro = ts.pro_api()
    
    # 获取沪深300成分股
    try:
        df = pro.index_weight(index_code='000300.SH', trade_date='20260310')
        if df is not None and len(df) > 0:
            codes = df['con_code'].tolist()[:20]  # 取前20只
            print(f"获取到 {len(codes)} 只沪深300成分股")
            return codes
    except Exception as e:
        print(f"获取沪深300成分股失败: {e}")
    
    # 备用：如果无法获取，使用常见蓝筹股
    print("使用备用股票列表...")
    return [
        '600519.SH',  # 贵州茅台
        '600036.SH',  # 招商银行
        '601318.SH',  # 中国平安
        '600900.SH',  # 长江电力
        '601398.SH',  # 工商银行
        '600030.SH',  # 中信证券
        '601888.SH',  # 中国中免
        '600276.SH',  # 恒瑞医药
        '600547.SH',  # 山东黄金
        '601012.SH',  # 隆基绿能
        '600809.SH',  # 山西汾酒
        '600690.SH',  # 海尔智家
        '601628.SH',  # 中国人寿
        '601166.SH',  # 兴业银行
        '600887.SH',  # 伊利股份
        '601328.SH',  # 交通银行
        '601288.SH',  # 农业银行
        '601668.SH',  # 中国建筑
        '600028.SH',  # 中国石化
        '601088.SH',  # 上海机场
    ]


def fetch_stock_data(ts_codes: List[str], start_date: str, end_date: str, token: str) -> pd.DataFrame:
    """获取多只股票的历史数据"""
    from quant.tushare.client import TushareClient
    
    client = TushareClient(token)
    
    all_data = []
    trading_dates = set()
    
    print(f"\n获取 {len(ts_codes)} 只股票数据...")
    
    for i, code in enumerate(ts_codes):
        try:
            # 获取日线数据
            df = client.get_daily(code, start_date.replace('-', ''), end_date.replace('-', ''))
            
            if df is not None and len(df) > 0:
                df = df.rename(columns={
                    'trade_date': 'date',
                    'vol': 'volume',
                    'pct_chg': 'change_pct'
                })
                df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
                df['code'] = code
                
                # 使用成交量作为活跃度指标（归一化到0-100）
                # 成交量越大，活跃度越高
                max_vol = df['volume'].max()
                df['turnover'] = (df['volume'] / max_vol * 100).round(2) if max_vol > 0 else 0
                
                all_data.append(df[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'turnover', 'change_pct']])
                trading_dates.update(df['date'].tolist())
                
                print(f"  [{i+1}/{len(ts_codes)}] {code}: {len(df)} 条")
            else:
                print(f"  [{i+1}/{len(ts_codes)}] {code}: 无数据")
                
        except Exception as e:
            print(f"  [{i+1}/{len(ts_codes)}] {code}: 错误 - {str(e)[:50]}")
    
    if not all_data:
        print("警告: 未能获取任何数据!")
        return pd.DataFrame(), []
    
    # 合并所有数据
    combined = pd.concat(all_data, ignore_index=True)
    
    # 排序
    combined = combined.sort_values(['date', 'code']).reset_index(drop=True)
    
    # 获取交易日期列表
    trading_dates = sorted(list(trading_dates))
    print(f"\n总数据量: {len(combined)} 条")
    print(f"交易日期: {len(trading_dates)} 天")
    print(f"起始日期: {trading_dates[0] if trading_dates else 'N/A'}")
    print(f"结束日期: {trading_dates[-1] if trading_dates else 'N/A'}")
    
    return combined, trading_dates


# ==================== 策略实现 ====================

def calculate_stock_score(row: pd.Series) -> float:
    """计算股票综合得分"""
    score = 0
    
    # 涨幅 (40%)
    change_pct = row.get('change_pct', 0) or 0
    if change_pct > 5:
        score += 40
    elif change_pct > 3:
        score += 30
    elif change_pct > 1:
        score += 20
    elif change_pct > 0:
        score += 10
    else:
        score += 0
    
    # 成交量/活跃度 (30%) - 使用归一化的成交量
    turnover = row.get('turnover', 0) or 0
    if turnover >= 80:
        score += 30
    elif turnover >= 60:
        score += 25
    elif turnover >= 40:
        score += 20
    else:
        score += 10
    
    # 技术面 - 股价合理性 (15%)
    close = row.get('close', 0)
    if close >= MIN_PRICE and close <= MAX_PRICE:
        score += 15
    elif close > MAX_PRICE:
        score += 5
    
    # 资金面 (15%) - 简化处理
    if change_pct > 3 and turnover > 50:
        score += 15
    elif change_pct > 0:
        score += 10
    else:
        score += 0
    
    return score


def select_stocks(day_data: pd.DataFrame, top_n: int = 5) -> List[str]:
    """选股函数：返回待买入股票代码列表"""
    if day_data.empty:
        return []
    
    # 计算每只股票的得分
    scores = []
    for _, row in day_data.iterrows():
        code = row['code']
        close = row.get('close', 0)
        
        # 过滤价格 - 放宽条件
        if close < 1 or close > MAX_PRICE:
            continue
        
        score = calculate_stock_score(row)
        
        scores.append({
            'code': code,
            'score': score,
            'close': close,
            'change_pct': row.get('change_pct', 0) or 0,
            'turnover': row.get('turnover', 0) or 0
        })
    
    # 按得分排序
    scores.sort(key=lambda x: x['score'], reverse=True)
    
    # 选取Top N - 放宽条件
    # 得分>=50（原来70）
    # 涨幅>0（保持）
    selected = []
    for s in scores:
        if len(selected) >= top_n:
            break
        if s['score'] >= 50 and s['change_pct'] > 0:
            selected.append(s['code'])
    
    # 如果没有满足条件的，强制选取得分最高的3只
    if len(selected) == 0:
        for s in scores[:3]:
            selected.append(s['code'])
    
    return selected


def strategy_function(date: str, engine: BacktestEngine, day_data: pd.DataFrame,
                      prices: Dict[str, float], current_positions: Dict[str, int]) -> List[Dict]:
    """
    策略函数 - 动量选股策略
    """
    signals = []
    
    # ========== 卖出信号 ==========
    for code, volume in current_positions.items():
        if code not in prices:
            continue
        
        current_price = prices[code]
        
        # 获取成本价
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
                signals.append({
                    'code': code,
                    'action': 'sell',
                    'volume': volume,
                    'price': current_price,
                    'reason': '止盈15%'
                })
            elif pnl_ratio >= TAKE_PROFIT_2:
                sell_vol = int(volume * 0.7 / 100) * 100
                if sell_vol > 0:
                    signals.append({
                        'code': code,
                        'action': 'sell',
                        'volume': sell_vol,
                        'price': current_price,
                        'reason': '止盈10%'
                    })
            elif pnl_ratio >= TAKE_PROFIT_1:
                sell_vol = int(volume * 0.5 / 100) * 100
                if sell_vol > 0:
                    signals.append({
                        'code': code,
                        'action': 'sell',
                        'volume': sell_vol,
                        'price': current_price,
                        'reason': '止盈6%'
                    })
            
            # 次日必平规则 (T+1)
            if pnl_ratio < 0.10:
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
    current_position_count = len([v for v in current_positions.values() if v > 0])
    
    if current_position_count < MAX_POSITIONS:
        # 选股
        selected = select_stocks(day_data, top_n=MAX_POSITIONS - current_position_count)
        
        # 计算可买入资金
        total_value = engine.get_total_value(prices)
        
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
    from config import TUSHARE_TOKEN
    
    print("=" * 60)
    print("真实Tushare数据回测 - 动量选股策略")
    print("=" * 60)
    print(f"时间范围: {START_DATE} 至 {END_DATE}")
    print(f"初始资金: {INITIAL_CAPITAL:,.2f} 元")
    
    # 获取股票列表
    print("\n[1/4] 获取股票列表...")
    stock_codes = get_csi300_stocks(TUSHARE_TOKEN)
    print(f"股票数量: {len(stock_codes)}")
    
    # 获取真实数据
    print("\n[2/4] 获取真实行情数据...")
    stock_data, trading_dates = fetch_stock_data(stock_codes, START_DATE, END_DATE, TUSHARE_TOKEN)
    
    if stock_data.empty:
        print("错误: 未能获取任何数据!")
        return None, None, None
    
    # 准备回测数据
    backtest_data = stock_data.copy()
    print(f"\n[3/4] 初始化回测引擎...")
    
    engine = BacktestEngine(
        initial_capital=INITIAL_CAPITAL,
        commission_rate=0.0003,   # 万三手续费
        stamp_duty=0.001,         # 千一印花税(卖出)
        slippage=0.001,           # 千一滑点
        max_position=0.8,         # 最大80%仓位
        max_single_position=SINGLE_POSITION
    )
    
    print(f"止损: {STOP_LOSS*100:.0f}% | 止盈: {TAKE_PROFIT_1*100:.0f}%/{TAKE_PROFIT_2*100:.0f}%/{TAKE_PROFIT_3*100:.0f}%")
    
    # 运行回测
    print("\n[4/4] 运行回测...")
    results = engine.run(
        data=backtest_data,
        strategy=strategy_function,
        price_col='close'
    )
    
    return results, trading_dates, backtest_data


def analyze_results(results: Dict, trading_dates: List[str], stock_data: pd.DataFrame) -> Dict:
    """分析回测结果"""
    if results is None:
        return {}
    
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
    
    # 计算盈利交易
    buy_queue = {}
    profits = []
    
    for t in trades:
        if t.action == 'buy':
            if t.code not in buy_queue:
                buy_queue[t.code] = []
            buy_queue[t.code].append({'price': t.price, 'volume': t.volume})
        elif t.action == 'sell' and t.code in buy_queue:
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
            
            net_proceeds = t.amount - t.commission - t.stamp_duty
            profit = net_proceeds - total_cost
            profits.append(profit)
    
    winning_trades = sum(1 for p in profits if p > 0)
    losing_trades = sum(1 for p in profits if p <= 0)
    
    # 年化收益
    n_days = len(trading_dates)
    annual_return = ((final_value / INITIAL_CAPITAL) ** (250 / max(n_days, 1)) - 1) * 100
    
    # 月度收益
    if not returns_df.empty:
        returns_df = returns_df.copy()
        returns_df['date'] = pd.to_datetime(returns_df['date'])
        returns_df['month'] = returns_df['date'].dt.to_period('M')
        monthly_returns = returns_df.groupby('month')['return'].sum() * 100
        
        best_month = monthly_returns.max() if len(monthly_returns) > 0 else 0
        worst_month = monthly_returns.min() if len(monthly_returns) > 0 else 0
    else:
        best_month = 0
        worst_month = 0
    
    # 盈亏比
    if len(profits) > 0:
        total_profit = sum(p for p in profits if p > 0)
        total_loss = abs(sum(p for p in profits if p < 0))
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
    else:
        profit_factor = 0
    
    # 使用的真实股票
    used_stocks = list(set(stock_data['code'].unique()) & 
                       set([t.code for t in trades]))
    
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
        'returns_df': returns_df,
        'used_stocks': used_stocks
    }


def generate_report(analysis: Dict, stock_codes: List[str]) -> str:
    """生成回测报告"""
    if not analysis:
        return "# 回测失败 - 未能获取数据\n\n请检查Tushare API连接和数据可用性。"
    
    # 评价等级
    def get_rating(value, thresholds, ratings):
        for i, t in enumerate(thresholds):
            if value >= t:
                return ratings[i]
        return ratings[-1]
    
    return_rating = get_rating(analysis['total_return'], [30, 15, 0], ['优秀', '良好', '一般'])
    annual_rating = get_rating(analysis['annual_return'], [30, 15, 0], ['优秀', '良好', '一般'])
    sharpe_rating = get_rating(analysis['sharpe_ratio'], [1.5, 1.0, 0], ['优秀', '良好', '一般'])
    dd_rating = get_rating(-analysis['max_drawdown'], [15, 20, 30], ['优秀', '良好', '风险较高'])
    win_rating = get_rating(analysis['win_rate'], [60, 50, 0], ['优秀', '良好', '一般'])
    
    trading_dates = analysis.get('returns_df', pd.DataFrame())
    start_date = trading_dates['date'].min() if not trading_dates.empty else START_DATE
    end_date = trading_dates['date'].max() if not trading_dates.empty else END_DATE
    
    report = f"""# 真实Tushare数据回测报告

## 回测概览

| 指标 | 数值 |
|------|------|
| 回测期间 | {start_date} 至 {end_date} |
| 交易天数 | {analysis['trading_days']} 天 |
| 初始资金 | ¥{INITIAL_CAPITAL:,.2f} |
| 期末资金 | ¥{analysis['final_value']:,.2f} |

## 数据来源

- **数据源**: Tushare Pro API
- **股票池**: 沪深300成分股 (取前20只)
- **时间范围**: {START_DATE} 至 {END_DATE}

### 交易股票

{', '.join(analysis.get('used_stocks', stock_codes[:10]))}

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
"start_date": "{START_DATE}",
"end_date": "{END_DATE}",
"max_positions": {MAX_POSITIONS},
"single_position": {SINGLE_POSITION},
"stop_loss": {STOP_LOSS},
"take_profit_1": {TAKE_PROFIT_1},
"take_profit_2": {TAKE_PROFIT_2},
"take_profit_3": {TAKE_PROFIT_3},
"min_price": {MIN_PRICE},
"max_price": {MAX_PRICE}
}}
```

## 风险提示

⚠️ 本回测结果基于真实历史数据。
历史业绩不代表未来收益，请谨慎使用。

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*数据来源: Tushare Pro*
"""
    return report


# ==================== 主程序 ====================

if __name__ == '__main__':
    # 运行回测
    results, trading_dates, backtest_data = run_backtest()
    
    if results is None:
        print("\n❌ 回测失败: 未能获取数据")
        sys.exit(1)
    
    # 分析结果
    from config import TUSHARE_TOKEN
    stock_codes = get_csi300_stocks(TUSHARE_TOKEN)
    
    print("\n分析回测结果...")
    analysis = analyze_results(results, trading_dates, backtest_data)
    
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
    report = generate_report(analysis, stock_codes)
    
    # 保存报告
    output_dir = Path(__file__).parent / 'results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = output_dir / 'real_backtest_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n✅ 回测完成!")
    print(f"📊 报告: {report_path}")
"""
参数对比实验脚本
使用 Tushare 真实数据进行多组参数迭代对比

实验组:
1. 止损参数: -3%, -5%, -8% (固定止盈 +8%)
2. 止盈参数: +5%, +8%, +12% (固定止损 -5%)
3. 仓位参数: 单票10%/15%/20%, 持仓3/5/8只

作者: Alex (量化交易团队 CTO)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import sys
from pathlib import Path
import itertools

# 添加项目根目录到 Python 路径
workspace = Path(__file__).parent.parent.parent
sys.path.insert(0, str(workspace))

from quant.backtest.engine import BacktestEngine
from quant.tushare.client import TushareClient
from quant.mlflow_tracking import init_mlflow, start_run, log_params, log_metrics, log_dict, end_run
from quant.config import TUSHARE_TOKEN, INITIAL_CAPITAL


# ==================== 配置 ====================

START_DATE = "2025-09-24"
END_DATE = "2026-03-11"


# ==================== 股票池 ====================

BLUE_CHIP_STOCKS = [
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


# ==================== 数据获取 ====================

def fetch_stock_data(ts_codes: List[str], start_date: str, end_date: str) -> Tuple[pd.DataFrame, List[str]]:
    """获取多只股票的历史数据"""
    client = TushareClient(TUSHARE_TOKEN)
    
    all_data = []
    trading_dates = set()
    
    print(f"获取 {len(ts_codes)} 只股票数据...")
    
    for i, code in enumerate(ts_codes):
        try:
            df = client.get_daily(code, start_date.replace('-', ''), end_date.replace('-', ''))
            
            if df is not None and len(df) > 0:
                df = df.rename(columns={
                    'trade_date': 'date',
                    'vol': 'volume',
                    'pct_chg': 'change_pct'
                })
                df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
                df['code'] = code
                
                # 成交量归一化
                max_vol = df['volume'].max()
                df['turnover'] = (df['volume'] / max_vol * 100).round(2) if max_vol > 0 else 0
                
                all_data.append(df[['date', 'code', 'open', 'high', 'low', 'close', 'volume', 'turnover', 'change_pct']])
                trading_dates.update(df['date'].tolist())
                
        except Exception as e:
            print(f"  {code}: 错误 - {str(e)[:30]}")
    
    if not all_data:
        return pd.DataFrame(), []
    
    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.sort_values(['date', 'code']).reset_index(drop=True)
    trading_dates = sorted(list(trading_dates))
    
    print(f"总数据量: {len(combined)} 条, {len(trading_dates)} 个交易日")
    
    return combined, trading_dates


# ==================== 策略函数 ====================

def create_strategy_function(stop_loss: float, take_profit: float, max_positions: int, single_position: float):
    """创建带参数的策略函数"""
    
    def strategy(date: str, engine: BacktestEngine, day_data: pd.DataFrame,
                 prices: Dict[str, float], current_positions: Dict[str, int]) -> List[Dict]:
        signals = []
        
        # 卖出信号
        for code, volume in current_positions.items():
            if code not in prices:
                continue
            
            current_price = prices[code]
            
            if code in engine.positions:
                avg_cost = engine.positions[code].avg_cost
                pnl_ratio = (current_price - avg_cost) / avg_cost
                
                # 止损
                if pnl_ratio <= stop_loss:
                    signals.append({
                        'code': code,
                        'action': 'sell',
                        'volume': volume,
                        'price': current_price,
                        'reason': '止损'
                    })
                    continue
                
                # 止盈
                if pnl_ratio >= take_profit:
                    signals.append({
                        'code': code,
                        'action': 'sell',
                        'volume': volume,
                        'price': current_price,
                        'reason': '止盈'
                    })
        
        # 买入信号
        current_position_count = len([v for v in current_positions.values() if v > 0])
        
        if current_position_count < max_positions:
            # 简单动量选股
            scores = []
            for _, row in day_data.iterrows():
                code = row['code']
                close = row.get('close', 0)
                if close < 5 or close > 200:
                    continue
                
                change_pct = row.get('change_pct', 0) or 0
                turnover = row.get('turnover', 0) or 0
                
                score = 0
                if change_pct > 3:
                    score += 40
                elif change_pct > 1:
                    score += 25
                elif change_pct > 0:
                    score += 10
                
                if turnover >= 60:
                    score += 30
                elif turnover >= 40:
                    score += 20
                
                if score >= 50:
                    scores.append({'code': code, 'score': score})
            
            scores.sort(key=lambda x: x['score'], reverse=True)
            selected = [s['code'] for s in scores[:max_positions - current_position_count]]
            
            total_value = engine.get_total_value(prices)
            target_single_value = total_value * single_position
            
            for code in selected:
                if code in current_positions and current_positions[code] > 0:
                    continue
                if code not in prices:
                    continue
                
                price = prices[code]
                volume = int(target_single_value / price / 100) * 100
                
                if volume >= 100:
                    signals.append({
                        'code': code,
                        'action': 'buy',
                        'volume': volume,
                        'price': price
                    })
        
        return signals
    
    return strategy


# ==================== 回测运行 ====================

def run_single_backtest(
    stock_data: pd.DataFrame,
    trading_dates: List[str],
    stop_loss: float,
    take_profit: float,
    max_positions: int,
    single_position: float,
    initial_capital: float = 100000
) -> Dict:
    """运行单组参数回测"""
    
    engine = BacktestEngine(
        initial_capital=initial_capital,
        commission_rate=0.0003,
        stamp_duty=0.001,
        slippage=0.001,
        max_position=0.8,
        max_single_position=single_position
    )
    
    strategy = create_strategy_function(
        stop_loss=stop_loss,
        take_profit=take_profit,
        max_positions=max_positions,
        single_position=single_position
    )
    
    results = engine.run(
        data=stock_data,
        strategy=strategy,
        price_col='close'
    )
    
    # 计算额外指标
    n_days = len(trading_dates)
    if n_days > 0 and results.get('trade_count', 0) > 0:
        annual_return = ((results['final_value'] / initial_capital) ** (250 / n_days) - 1)
    else:
        annual_return = 0
    
    results['annual_return'] = annual_return
    results['trading_days'] = n_days
    
    return results


def run_experiment_group(
    stock_data: pd.DataFrame,
    trading_dates: List[str],
    group_name: str,
    param_combinations: List[Dict],
    mlflow_enabled: bool = True
) -> List[Dict]:
    """运行一组参数实验"""
    
    all_results = []
    
    print(f"\n{'='*60}")
    print(f"实验组: {group_name}")
    print(f"{'='*60}")
    
    for i, params in enumerate(param_combinations):
        run_name = f"{group_name}_{i+1}"
        print(f"\n[{i+1}/{len(param_combinations)}] {run_name}")
        print(f"  参数: {params}")
        
        # MLflow 记录
        if mlflow_enabled:
            with start_run(run_name=run_name):
                log_params(params)
        
        # 运行回测
        results = run_single_backtest(
            stock_data=stock_data,
            trading_dates=trading_dates,
            stop_loss=params['stop_loss'],
            take_profit=params['take_profit'],
            max_positions=params['max_positions'],
            single_position=params['single_position']
        )
        
        # 记录指标到 MLflow
        if mlflow_enabled:
            log_metrics({
                "total_return": results.get("total_return", 0),
                "annual_return": results.get("annual_return", 0),
                "sharpe_ratio": results.get("sharpe_ratio", 0),
                "max_drawdown": results.get("max_drawdown", 0),
                "win_rate": results.get("win_rate", 0),
                "trade_count": results.get("trade_count", 0),
                "final_value": results.get("final_value", 0),
            })
            end_run()
        
        # 合并参数和结果
        result = {**params, **{
            'run_name': run_name,
            'total_return': results.get('total_return', 0),
            'annual_return': results.get('annual_return', 0),
            'sharpe_ratio': results.get('sharpe_ratio', 0),
            'max_drawdown': results.get('max_drawdown', 0),
            'win_rate': results.get('win_rate', 0),
            'trade_count': results.get('trade_count', 0),
            'final_value': results.get('final_value', 0),
        }}
        
        all_results.append(result)
        
        print(f"  结果: 收益率 {result['total_return']*100:+.2f}%, "
              f"夏普 {result['sharpe_ratio']:.2f}, "
              f"回撤 {result['max_drawdown']*100:.2f}%")
    
    return all_results


# ==================== 主程序 ====================

def main():
    print("=" * 60)
    print("参数对比实验 - 多组回测")
    print("=" * 60)
    print(f"时间范围: {START_DATE} 至 {END_DATE}")
    print(f"股票池: {len(BLUE_CHIP_STOCKS)} 只大盘蓝筹股")
    
    # 获取数据
    print("\n[1/4] 获取股票数据...")
    stock_data, trading_dates = fetch_stock_data(BLUE_CHIP_STOCKS, START_DATE, END_DATE)
    
    if stock_data.empty:
        print("错误: 未能获取数据!")
        return
    
    # 初始化 MLflow
    print("\n[2/4] 初始化 MLflow...")
    init_mlflow("param_comparison_experiment")
    
    all_experiment_results = []
    
    # ==================== 实验组1: 止损参数 ====================
    stop_loss_params = [
        {'stop_loss': -0.03, 'take_profit': 0.08, 'max_positions': 5, 'single_position': 0.20},
        {'stop_loss': -0.05, 'take_profit': 0.08, 'max_positions': 5, 'single_position': 0.20},
        {'stop_loss': -0.08, 'take_profit': 0.08, 'max_positions': 5, 'single_position': 0.20},
    ]
    
    results1 = run_experiment_group(
        stock_data, trading_dates,
        "止损参数测试",
        stop_loss_params
    )
    all_experiment_results.append(("实验组1: 止损参数", results1))
    
    # ==================== 实验组2: 止盈参数 ====================
    take_profit_params = [
        {'stop_loss': -0.05, 'take_profit': 0.05, 'max_positions': 5, 'single_position': 0.20},
        {'stop_loss': -0.05, 'take_profit': 0.08, 'max_positions': 5, 'single_position': 0.20},
        {'stop_loss': -0.05, 'take_profit': 0.12, 'max_positions': 5, 'single_position': 0.20},
    ]
    
    results2 = run_experiment_group(
        stock_data, trading_dates,
        "止盈参数测试",
        take_profit_params
    )
    all_experiment_results.append(("实验组2: 止盈参数", results2))
    
    # ==================== 实验组3: 仓位参数 ====================
    position_params = []
    for single_pos in [0.10, 0.15, 0.20]:
        for max_pos in [3, 5, 8]:
            position_params.append({
                'stop_loss': -0.05,
                'take_profit': 0.08,
                'max_positions': max_pos,
                'single_position': single_pos
            })
    
    results3 = run_experiment_group(
        stock_data, trading_dates,
        "仓位参数测试",
        position_params
    )
    all_experiment_results.append(("实验组3: 仓位参数", results3))
    
    # ==================== 生成对比报告 ====================
    print("\n[3/4] 生成对比报告...")
    
    report = generate_comparison_report(all_experiment_results)
    
    # 保存报告
    output_dir = Path(__file__).parent / 'results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = output_dir / 'param_comparison.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"  报告已保存: {report_path}")
    
    # 打印摘要
    print("\n[4/4] 结果摘要")
    print("=" * 60)
    for group_name, results in all_experiment_results:
        print(f"\n{group_name}")
        print("-" * 40)
        best = max(results, key=lambda x: x.get('sharpe_ratio', 0))
        print(f"  最优: {best['run_name']}")
        print(f"    收益率: {best['total_return']*100:+.2f}%")
        print(f"    夏普比率: {best['sharpe_ratio']:.2f}")
        print(f"    最大回撤: {best['max_drawdown']*100:.2f}%")
    
    print("\n" + "=" * 60)
    print("✅ 参数对比实验完成!")
    print(f"📊 详细报告: {report_path}")
    print(f"📈 MLflow UI: mlflow ui --backend-store-uri ./mlruns")
    print("=" * 60)


def generate_comparison_report(experiment_results: List[Tuple[str, List[Dict]]]) -> str:
    """生成对比报告"""
    
    report_lines = [
        "# 参数对比实验报告",
        "",
        f"**实验时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**数据范围**: {START_DATE} 至 {END_DATE}",
        f"**股票池**: {len(BLUE_CHIP_STOCKS)} 只大盘蓝筹股",
        "",
        "---",
        "",
        "## 实验结果汇总",
        ""
    ]
    
    for group_name, results in experiment_results:
        report_lines.append(f"### {group_name}")
        report_lines.append("")
        report_lines.append("| 参数组合 | 收益率 | 年化收益 | 夏普比率 | 最大回撤 | 胜率 | 交易次数 |")
        report_lines.append("|----------|--------|----------|---------|---------|------|----------|")
        
        for r in results:
            params_str = f"止损:{r['stop_loss']*100:.0f}% 止盈:{r['take_profit']*100:.0f}% 持仓:{r['max_positions']}只 单票:{r['single_position']*100:.0f}%"
            report_lines.append(
                f"| {params_str} | {r['total_return']*100:+.2f}% | "
                f"{r['annual_return']*100:+.2f}% | {r['sharpe_ratio']:.2f} | "
                f"{r['max_drawdown']*100:.2f}% | {r['win_rate']*100:.1f}% | {r['trade_count']} |"
            )
        
        # 找出最优
        best = max(results, key=lambda x: x.get('sharpe_ratio', 0))
        report_lines.append("")
        report_lines.append(f"**最优组合**: {best['run_name']}")
        report_lines.append(f"- 收益率: {best['total_return']*100:+.2f}%")
        report_lines.append(f"- 夏普比率: {best['sharpe_ratio']:.2f}")
        report_lines.append(f"- 最大回撤: {best['max_drawdown']*100:.2f}%")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
    
    # 最终建议
    all_results = []
    for _, results in experiment_results:
        all_results.extend(results)
    
    best_overall = max(all_results, key=lambda x: x.get('sharpe_ratio', 0))
    
    report_lines.extend([
        "## 最终建议",
        "",
        f"基于本次实验，**最优参数组合**为:",
        "",
        f"- **止损**: {best_overall['stop_loss']*100:.0f}%",
        f"- **止盈**: {best_overall['take_profit']*100:.0f}%",
        f"- **最大持仓**: {best_overall['max_positions']} 只",
        f"- **单票仓位**: {best_overall['single_position']*100:.0f}%",
        "",
        f"预期表现:",
        f"- 收益率: {best_overall['total_return']*100:+.2f}%",
        f"- 夏普比率: {best_overall['sharpe_ratio']:.2f}",
        f"- 最大回撤: {best_overall['max_drawdown']*100:.2f}%",
        "",
        "---",
        "",
        "*报告生成时间: {}*".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    ])
    
    return "\n".join(report_lines)


if __name__ == '__main__':
    main()
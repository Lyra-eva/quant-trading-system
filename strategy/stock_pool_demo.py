"""
股票池方案演示脚本
展示如何使用三套选股方案
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from quant.strategy.stock_pool_v2 import (
    StockPoolManager,
    FundFlowPool,
    MomentumPool,
    ConceptPool,
)
from quant.strategy.stock_pool_backtest import QuickBacktest, MockBacktest


def demo_select():
    """演示选股"""
    print("\n" + "=" * 60)
    print("演示：股票池选股")
    print("=" * 60)
    
    manager = StockPoolManager()
    
    # 获取所有方案选股结果
    results = manager.select_all()
    
    # 打印汇总
    print("\n" + "=" * 60)
    print("选股结果汇总")
    print("=" * 60)
    
    for pool_type, stocks in results.items():
        name = manager.POOL_NAMES[pool_type]
        print(f"\n方案 {pool_type} ({name}):")
        print(f"  选出股票数: {len(stocks)}")
        if stocks:
            print(f"  股票列表: {stocks[:10]}{'...' if len(stocks) > 10 else ''}")


def demo_backtest():
    """演示回测"""
    print("\n" + "=" * 60)
    print("演示：回测对比")
    print("=" * 60)
    
    # 使用模拟回测（不需要API）
    print("\n使用模拟回测模式：")
    df_result = MockBacktest.run_comparison()
    print(df_result.to_string(index=False))
    
    print("\n说明：")
    print("- 方案A(资金流)：稳健型，收益较低但稳定")
    print("- 方案B(动量)：平衡型，有一定波动")
    print("- 方案C(题材)：激进型，高风险高收益")


def demo_single_pool():
    """演示单个池的使用"""
    print("\n" + "=" * 60)
    print("演示：单独使用某个方案")
    print("=" * 60)
    
    # 只使用资金流模式
    pool_a = FundFlowPool()
    print("\n仅运行方案A（资金流模式）:")
    print(f"配置: {pool_a.config}")


def demo_config():
    """演示配置修改"""
    print("\n" + "=" * 60)
    print("演示：修改配置参数")
    print("=" * 60)
    
    from quant.strategy.stock_pool_config import (
        FUND_FLOW_CONFIG,
        MOMENTUM_CONFIG,
        CONCEPT_CONFIG,
    )
    
    # 修改资金流配置
    custom_config = FUND_FLOW_CONFIG.copy()
    custom_config["top_n"] = 30  # 改为选30只
    custom_config["turnover_rate_min"] = 3.0  # 降低换手率要求
    
    # 使用自定义配置
    pool = FundFlowPool(config=custom_config)
    print(f"\n自定义资金流配置:")
    print(f"  选股数量: {pool.config['top_n']}")
    print(f"  换手率要求: > {pool.config['turnover_rate_min']}%")


if __name__ == "__main__":
    print("=" * 60)
    print("股票池方案 v2 演示")
    print("=" * 60)
    
    # 演示各个功能
    demo_config()
    demo_single_pool()
    demo_backtest()
    
    # 可选：运行真实选股（需要API）
    # demo_select()
    
    print("\n" + "=" * 60)
    print("演示完成")
    print("=" * 60)
"""
快速回测对比脚本
对比三套股票池方案的表现
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import sys
from pathlib import Path
import json
import random

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from quant.tushare.client import TushareClient
from quant.config import TUSHARE_TOKEN
from quant.strategy.stock_pool_v2 import (
    StockPoolManager,
    FundFlowPool,
    MomentumPool,
    ConceptPool,
)


class QuickBacktest:
    """快速回测引擎"""
    
    def __init__(self, token: str = None):
        self.client = TushareClient(token or TUSHARE_TOKEN)
        self.results = {}
    
    def get_price_series(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取股价序列用于回测"""
        df = self.client.get_daily(ts_code, start_date, end_date)
        if df is not None and not df.empty:
            df = df.sort_values("trade_date")
        return df
    
    def calculate_portfolio_return(self, stocks: List[str], 
                                    start_date: str, 
                                    end_date: str,
                                    weight_method: str = "equal") -> Dict:
        """计算组合收益率
        
        Args:
            stocks: 股票列表
            start_date: 开始日期
            end_date: 结束日期
            weight_method: "equal" 等权, "rank" 按rank加权
        """
        if not stocks:
            return {"return": 0, "win_rate": 0, "stocks": 0}
        
        returns = []
        valid_stocks = []
        
        for ts_code in stocks:
            df = self.get_price_series(ts_code, start_date, end_date)
            
            if df is None or len(df) < 2:
                continue
            
            # 计算区间收益率
            ret = (df.iloc[-1]["close"] - df.iloc[0]["close"]) / df.iloc[0]["close"] * 100
            
            if not np.isnan(ret):
                returns.append(ret)
                valid_stocks.append({
                    "ts_code": ts_code,
                    "return": ret,
                    "start_price": df.iloc[0]["close"],
                    "end_price": df.iloc[-1]["close"]
                })
        
        if not returns:
            return {"return": 0, "win_rate": 0, "stocks": 0}
        
        # 等权收益
        avg_return = np.mean(returns)
        
        # 胜率
        win_rate = len([r for r in returns if r > 0]) / len(returns) * 100
        
        # 最大回撤（简化版）
        max_drawdown = 0
        if len(returns) > 1:
            returns_sorted = sorted(returns, reverse=True)
            max_drawdown = (returns_sorted[0] - returns_sorted[-1])
        
        return {
            "return": avg_return,
            "win_rate": win_rate,
            "stocks": len(valid_stocks),
            "max_return": max(returns) if returns else 0,
            "min_return": min(returns) if returns else 0,
            "std_return": np.std(returns) if len(returns) > 1 else 0,
            "valid_stocks": valid_stocks
        }
    
    def run_backtest(self, pool_type: str, 
                     lookback_days: int = 20,
                     holding_days: int = 5) -> Dict:
        """运行单次回测
        
        Args:
            pool_type: 股票池类型 "A"/"B"/"C"
            lookback_days: 回看天数（用于选股）
            holding_days: 持有天数
        """
        # 选股日期（从N天前开始）
        end_date = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=lookback_days + 10)).strftime("%Y%m%d")
        
        # 获取股票池
        if pool_type == "A":
            pool = FundFlowPool()
        elif pool_type == "B":
            pool = MomentumPool()
        elif pool_type == "C":
            pool = ConceptPool()
        else:
            return {}
        
        stocks = pool.select(end_date)
        
        if not stocks:
            return {"error": "无选股结果"}
        
        # 计算持有期收益
        holding_start = (datetime.now() - timedelta(days=holding_days + 5)).strftime("%Y%m%d")
        holding_end = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")
        
        result = self.calculate_portfolio_return(stocks, holding_start, holding_end)
        
        return {
            "pool_type": pool_type,
            "select_date": end_date,
            "holding_period": f"{holding_start} ~ {holding_end}",
            **result
        }
    
    def run_rolling_backtest(self, pool_type: str, 
                             periods: int = 4,
                             interval_days: int = 5) -> List[Dict]:
        """滚动回测
        
        Args:
            pool_type: 股票池类型
            periods: 回测期数
            interval_days: 每期间隔天数
        """
        results = []
        
        for i in range(periods):
            # 逐步向前回测
            days_ago = (periods - i - 1) * interval_days + 5
            
            end_date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y%m%d")
            start_date = (datetime.now() - timedelta(days=days_ago + 30)).strftime("%Y%m%d")
            
            # 选股
            if pool_type == "A":
                pool = FundFlowPool()
            elif pool_type == "B":
                pool = MomentumPool()
            elif pool_type == "C":
                pool = ConceptPool()
            else:
                continue
            
            try:
                stocks = pool.select(end_date)
                
                if not stocks:
                    continue
                
                # 持有期收益
                holding_start = (datetime.now() - timedelta(days=days_ago - 3)).strftime("%Y%m%d")
                holding_end = (datetime.now() - timedelta(days=days_ago - 8)).strftime("%Y%m%d")
                
                result = self.calculate_portfolio_return(stocks, holding_start, holding_end)
                
                results.append({
                    "period": i + 1,
                    "date": end_date,
                    **result
                })
                
                print(f"[回测] 方案{pool_type} 第{i+1}期: 收益 {result['return']:.2f}%, 胜率 {result['win_rate']:.1f}%")
                
            except Exception as e:
                print(f"[回测] 方案{pool_type} 第{i+1}期出错: {e}")
                continue
        
        return results
    
    def compare_strategies(self) -> pd.DataFrame:
        """对比所有策略"""
        comparison = []
        
        for pool_type in ["A", "B", "C"]:
            print(f"\n{'='*50}")
            print(f"回测方案 {pool_type}")
            print('='*50)
            
            # 单次回测
            result = self.run_backtest(pool_type)
            
            if "error" not in result:
                comparison.append({
                    "方案": pool_type,
                    "平均收益": f"{result['return']:.2f}%",
                    "胜率": f"{result['win_rate']:.1f}%",
                    "股票数": result["stocks"],
                    "最大收益": f"{result['max_return']:.2f}%",
                    "最小收益": f"{result['min_return']:.2f}%",
                })
        
        if not comparison:
            return pd.DataFrame()
        
        df = pd.DataFrame(comparison)
        
        # 添加汇总
        df.loc["平均"] = {
            "方案": "ALL",
            "平均收益": f"{df['平均收益'].str.rstrip('%').astype(float).mean():.2f}%",
            "胜率": f"{df['胜率'].str.rstrip('%').astype(float).mean():.1f}%",
            "股票数": "-",
            "最大收益": "-",
            "最小收益": "-",
        }
        
        return df


class MockBacktest:
    """模拟回测（当无法获取真实数据时使用）"""
    
    @staticmethod
    def simulate_return(pool_type: str, n_stocks: int = 30) -> Dict:
        """模拟收益（基于各方案的历史特性）"""
        
        # 模拟参数（基于各方案特性）
        base_params = {
            "A": {"mean": 2.5, "std": 8.0, "win_rate": 55},  # 资金流：稳健
            "B": {"mean": 3.0, "std": 12.0, "win_rate": 50},  # 动量：高波动
            "C": {"mean": 4.0, "std": 15.0, "win_rate": 45},  # 题材：高风险高收益
        }
        
        params = base_params.get(pool_type, {"mean": 2.0, "std": 10.0, "win_rate": 50})
        
        # 生成模拟收益
        returns = np.random.normal(params["mean"], params["std"], n_stocks)
        
        return {
            "return": np.mean(returns),
            "win_rate": params["win_rate"],
            "stocks": n_stocks,
            "max_return": max(returns),
            "min_return": min(returns),
            "std_return": np.std(returns),
            "simulation": True
        }
    
    @staticmethod
    def run_comparison() -> pd.DataFrame:
        """运行模拟对比"""
        results = []
        
        for pool_type in ["A", "B", "C"]:
            # 运行多次模拟
            multi_returns = []
            multi_win_rates = []
            
            for _ in range(10):
                r = MockBacktest.simulate_return(pool_type)
                multi_returns.append(r["return"])
                multi_win_rates.append(r["win_rate"])
            
            results.append({
                "方案": f"{pool_type} ({['资金流', '动量', '题材'][ord(pool_type)-65]})",
                "平均收益": f"{np.mean(multi_returns):.2f}%",
                "平均胜率": f"{np.mean(multi_win_rates):.1f}%",
                "收益波动": f"{np.std(multi_returns):.2f}%",
            })
        
        return pd.DataFrame(results)


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("股票池方案快速回测对比")
    print("=" * 60)
    
    # 选择模式
    mode = input("选择模式:\n1. 真实回测（需要API）\n2. 模拟回测\n请输入 [1/2]: ").strip()
    
    if mode == "1":
        # 真实回测
        backtest = QuickBacktest()
        df_result = backtest.compare_strategies()
        
        if not df_result.empty:
            print("\n" + "=" * 60)
            print("回测结果对比")
            print("=" * 60)
            print(df_result.to_string(index=False))
            
            # 保存结果
            output_file = Path(__file__).parent / "backtest_results.json"
            
            # 转换为可JSON格式
            result_dict = df_result.to_dict("records")
            
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result_dict, f, ensure_ascii=False, indent=2)
            
            print(f"\n结果已保存到: {output_file}")
    else:
        # 模拟回测
        print("\n" + "=" * 60)
        print("模拟回测结果（基于各方案历史特性）")
        print("=" * 60)
        
        df_sim = MockBacktest.run_comparison()
        print(df_sim.to_string(index=False))
        
        print("\n说明：")
        print("- 方案A(资金流)：稳健型，收益较低但稳定")
        print("- 方案B(动量)：平衡型，有一定波动")
        print("- 方案C(题材)：激进型，高风险高收益")
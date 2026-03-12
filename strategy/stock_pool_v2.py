"""
股票池方案v2 - 三套方案对比实验
方案A：资金流模式
方案B：动量模式
方案C：题材模式
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from quant.tushare.client import TushareClient
from quant.config import TUSHARE_TOKEN
from quant.strategy.stock_pool_config import (
    FUND_FLOW_CONFIG,
    MOMENTUM_CONFIG,
    CONCEPT_CONFIG,
    COMMON_CONFIG,
)


class StockPoolBase:
    """股票池基类"""
    
    def __init__(self, token: str = None):
        self.client = TushareClient(token or TUSHARE_TOKEN)
        self.config = COMMON_CONFIG
    
    def get_stock_list(self, date: str = None) -> pd.DataFrame:
        """获取A股列表"""
        df = self.client.get_stock_basic()
        return df
    
    def get_daily_basic(self, trade_date: str) -> pd.DataFrame:
        """获取每日基本面数据（包含换手率、市值等）"""
        return self.client.get_daily_basic(trade_date)
    
    def get_money_flow(self, ts_code: str, days: int = 5) -> Dict:
        """获取资金流向数据"""
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=days+10)).strftime("%Y%m%d")
        
        df = self.client.get_moneyflow(ts_code, start_date, end_date)
        return df
    
    def get_concept_stocks(self, concept: str) -> pd.DataFrame:
        """获取题材成分股"""
        return self.client.get_concept_stocks(concept)
    
    def get_concept_list(self) -> pd.DataFrame:
        """获取题材列表"""
        return self.client.get_concept_list()
    
    def select(self, date: str = None) -> List[str]:
        """选股接口，子类实现"""
        raise NotImplementedError
    
    def get_stock_pool_name(self) -> str:
        """股票池名称"""
        return self.__class__.__name__


# ==================== 方案A：资金流模式 ====================
class FundFlowPool(StockPoolBase):
    """
    方案A：资金流模式
    - 选取条件：近5日主力净流入前50
    - 附加：换手率 > 5%
    - 附加：流通市值 50亿-500亿
    """
    
    def __init__(self, token: str = None, config: dict = None):
        super().__init__(token)
        self.config = config or FUND_FLOW_CONFIG
    
    def get_main_money_flow(self, days: int = 5) -> pd.DataFrame:
        """获取全市场主力资金流向"""
        all_stocks = self.get_stock_list()
        if all_stocks.empty:
            print("[FundFlowPool] 获取股票列表失败")
            return pd.DataFrame()
        
        results = []
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=days+10)).strftime("%Y%m%d")
        
        print(f"[FundFlowPool] 开始获取资金流向数据 ({days}天)...")
        
        for idx, row in all_stocks.iterrows():
            ts_code = row.get("ts_code", "")
            if not ts_code:
                continue
            
            try:
                # 获取资金流向
                df = self.client.get_moneyflow(ts_code, start_date, end_date)
                if df is not None and len(df) > 0:
                    # 计算近N日主力净流入
                    df = df.sort_values("trade_date").tail(days)
                    if len(df) > 0:
                        main_inflow = df["net_main_inflow"].sum() if "net_main_inflow" in df.columns else 0
                        turnover = df["turnover"].mean() if "turnover" in df.columns else 0
                        
                        results.append({
                            "ts_code": ts_code,
                            "name": row.get("name", ""),
                            "main_inflow": main_inflow,
                            "turnover": turnover,
                            "trade_date": df["trade_date"].max()
                        })
            except Exception as e:
                continue
        
        if not results:
            return pd.DataFrame()
        
        df_result = pd.DataFrame(results)
        print(f"[FundFlowPool] 获取到 {len(df_result)} 只股票的资金流向")
        
        return df_result
    
    def select(self, date: str = None) -> List[str]:
        """执行选股"""
        cfg = self.config
        
        # 1. 获取资金流向数据
        df_flow = self.get_main_money_flow(cfg["days"])
        if df_flow.empty:
            print("[FundFlowPool] 无资金流向数据")
            return []
        
        # 2. 按主力净流入排序，取前N
        df_flow = df_flow.sort_values("main_inflow", ascending=False)
        df_flow = df_flow.head(cfg["top_n"] * 2)  # 多取一些，后面过滤
        
        # 3. 获取基本面数据（换手率、市值）
        trade_date = date or datetime.now().strftime("%Y%m%d")
        df_basic = self.get_daily_basic(trade_date)
        
        if not df_basic.empty:
            # 合并数据
            df_merged = df_flow.merge(
                df_basic[["ts_code", "turnover_rate", "circ_mv"]],
                on="ts_code",
                how="left"
            )
            
            # 4. 过滤条件
            # 换手率 > 5%
            df_merged = df_merged[df_merged["turnover_rate"] > cfg["turnover_rate_min"]]
            
            # 流通市值 50亿-500亿
            df_merged = df_merged[
                (df_merged["circ_mv"] >= cfg["market_cap_min"]) &
                (df_merged["circ_mv"] <= cfg["market_cap_max"])
            ]
            
            # 5. 取最终结果
            result = df_merged.head(cfg["top_n"])
            
            print(f"[FundFlowPool] 选股结果: {len(result)} 只")
            print(result[["ts_code", "name", "main_inflow", "turnover_rate"]].to_string())
            
            return result["ts_code"].tolist()
        
        return df_flow.head(cfg["top_n"])["ts_code"].tolist()


# ==================== 方案B：动量模式 ====================
class MomentumPool(StockPoolBase):
    """
    方案B：动量模式
    - 选取条件：近20日涨幅前50
    - 附加：近5日涨幅 > 0
    - 附加：量价齐升
    """
    
    def __init__(self, token: str = None, config: dict = None):
        super().__init__(token)
        self.config = config or MOMENTUM_CONFIG
    
    def get_price_data(self, ts_code: str, days: int = 30) -> pd.DataFrame:
        """获取股价数据"""
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=days+10)).strftime("%Y%m%d")
        
        return self.client.get_daily(ts_code, start_date, end_date)
    
    def calculate_momentum(self, df: pd.DataFrame, period: int) -> float:
        """计算期间涨幅"""
        if df is None or len(df) < period:
            return 0
        
        df = df.sort_values("trade_date").tail(period)
        if len(df) < 2:
            return 0
        
        start_price = df.iloc[0]["close"]
        end_price = df.iloc[-1]["close"]
        
        if start_price == 0:
            return 0
        
        return (end_price - start_price) / start_price * 100
    
    def select(self, date: str = None) -> List[str]:
        """执行选股"""
        cfg = self.config
        
        # 获取全市场股票列表
        all_stocks = self.get_stock_list()
        if all_stocks.empty:
            print("[MomentumPool] 获取股票列表失败")
            return []
        
        results = []
        print(f"[MomentumPool] 开始计算动量指标...")
        
        for idx, row in all_stocks.iterrows():
            ts_code = row.get("ts_code", "")
            if not ts_code:
                continue
            
            try:
                df = self.get_price_data(ts_code, 30)
                if df is None or len(df) < 10:
                    continue
                
                # 近20日涨幅
                ret_20d = self.calculate_momentum(df, cfg["period"])
                
                # 近5日涨幅
                ret_5d = self.calculate_momentum(df, cfg["recent_days"])
                
                # 量价关系
                df = df.sort_values("trade_date")
                recent = df.tail(10)
                
                if len(recent) < 5:
                    continue
                
                # 最近5日平均成交量 / 之前5日平均成交量
                vol_ratio = recent.tail(5)["vol"].mean() / recent.head(5)["vol"].mean() if recent.head(5)["vol"].mean() > 0 else 1
                
                # 价格趋势
                price_5d_ago = recent.iloc[-6]["close"] if len(recent) >= 6 else recent.iloc[0]["close"]
                price_now = recent.iloc[-1]["close"]
                price_up = price_now > price_5d_ago
                
                results.append({
                    "ts_code": ts_code,
                    "name": row.get("name", ""),
                    "ret_20d": ret_20d,
                    "ret_5d": ret_5d,
                    "vol_ratio": vol_ratio,
                    "price_up": price_up,
                })
                
            except Exception as e:
                continue
        
        if not results:
            print("[MomentumPool] 无有效数据")
            return []
        
        df_result = pd.DataFrame(results)
        
        # 过滤条件
        # 近20日涨幅前50
        df_result = df_result.sort_values("ret_20d", ascending=False)
        
        # 近5日涨幅 > 0
        df_result = df_result[df_result["ret_5d"] > cfg["recent_return_min"]]
        
        # 量价齐升：价格上涨 且 成交量放大
        if cfg["price_up_volume_up"]:
            df_result = df_result[
                (df_result["price_up"] == True) &
                (df_result["vol_ratio"] > cfg["volume_ratio_min"])
            ]
        
        # 取前N
        result = df_result.head(cfg["top_n"])
        
        print(f"[MomentumPool] 选股结果: {len(result)} 只")
        print(result[["ts_code", "name", "ret_20d", "ret_5d", "vol_ratio"]].to_string())
        
        return result["ts_code"].tolist()


# ==================== 方案C：题材模式 ====================
class ConceptPool(StockPoolBase):
    """
    方案C：题材模式
    - 选取条件：所属热门题材（AI/新能源/半导体等）
    - 附加：题材内涨幅前3
    - 附加：板块整体涨幅 > 3%
    """
    
    def __init__(self, token: str = None, config: dict = None):
        super().__init__(token)
        self.config = config or CONCEPT_CONFIG
    
    def get_hot_concepts(self) -> pd.DataFrame:
        """获取热门题材列表"""
        df = self.client.get_concept_list()
        
        if df is None or df.empty:
            return pd.DataFrame()
        
        # 按热度排序
        if "hot" in df.columns:
            df = df.sort_values("hot", ascending=False)
        
        # 筛选配置的热门题材
        hot_topics = self.config["hot_topics"]
        
        def match_concept(concept_name):
            if not concept_name:
                return False
            for topic in hot_topics:
                if topic in concept_name:
                    return True
            return False
        
        df["matched"] = df["concept_name"].apply(match_concept)
        df_matched = df[df["matched"]].head(20)
        
        print(f"[ConceptPool] 匹配到 {len(df_matched)} 个热门题材")
        
        return df_matched
    
    def get_concept_return(self, concept: str, days: int = 5) -> float:
        """计算题材板块涨幅"""
        stocks = self.get_concept_stocks(concept)
        
        if stocks is None or len(stocks) < self.config["min_concept_stocks"]:
            return 0
        
        returns = []
        for _, row in stocks.iterrows():
            ts_code = row.get("ts_code", "")
            if not ts_code:
                continue
            
            try:
                df = self.client.get_daily(
                    ts_code,
                    (datetime.now() - timedelta(days=days+10)).strftime("%Y%m%d"),
                    datetime.now().strftime("%Y%m%d")
                )
                
                if df is not None and len(df) >= 2:
                    ret = (df.iloc[-1]["close"] - df.iloc[0]["close"]) / df.iloc[0]["close"] * 100
                    returns.append(ret)
            except:
                continue
        
        if not returns:
            return 0
        
        return np.mean(returns)
    
    def select(self, date: str = None) -> List[str]:
        """执行选股"""
        cfg = self.config
        
        # 1. 获取热门题材
        df_concepts = self.get_hot_concepts()
        if df_concepts.empty:
            print("[ConceptPool] 无热门题材数据")
            return []
        
        # 2. 筛选板块整体涨幅 > 3% 的题材
        valid_concepts = []
        for _, row in df_concepts.iterrows():
            concept_name = row.get("concept_name", "")
            concept_return = self.get_concept_return(concept_name)
            
            print(f"[ConceptPool] 题材 {concept_name}: 涨幅 {concept_return:.2f}%")
            
            if concept_return > cfg["concept_return_min"]:
                valid_concepts.append({
                    "concept": concept_name,
                    "return": concept_return
                })
        
        if not valid_concepts:
            print("[ConceptPool] 无符合条件的题材")
            return []
        
        # 3. 每个题材内选涨幅前3
        result_stocks = []
        
        for concept_info in valid_concepts:
            concept = concept_info["concept"]
            stocks = self.get_concept_stocks(concept)
            
            if stocks is None or stocks.empty:
                continue
            
            # 计算每只股票近5日涨幅
            stock_returns = []
            for _, row in stocks.iterrows():
                ts_code = row.get("ts_code", "")
                if not ts_code:
                    continue
                
                try:
                    df = self.client.get_daily(
                        ts_code,
                        (datetime.now() - timedelta(days=10)).strftime("%Y%m%d"),
                        datetime.now().strftime("%Y%m%d")
                    )
                    
                    if df is not None and len(df) >= 2:
                        ret = (df.iloc[-1]["close"] - df.iloc[0]["close"]) / df.iloc[0]["close"] * 100
                        stock_returns.append({
                            "ts_code": ts_code,
                            "name": row.get("name", ""),
                            "return": ret,
                            "concept": concept
                        })
                except:
                    continue
            
            if stock_returns:
                df_stocks = pd.DataFrame(stock_returns)
                df_stocks = df_stocks.sort_values("return", ascending=False)
                
                # 取前N
                top_stocks = df_stocks.head(cfg["top_n_per_concept"])
                result_stocks.extend(top_stocks.to_dict("records"))
        
        if not result_stocks:
            print("[ConceptPool] 无符合条件的股票")
            return []
        
        df_result = pd.DataFrame(result_stocks)
        
        # 按最终结果数量限制
        if len(df_result) > COMMON_CONFIG["max_stocks"]:
            df_result = df_result.head(COMMON_CONFIG["max_stocks"])
        
        print(f"[ConceptPool] 选股结果: {len(df_result)} 只")
        print(df_result[["ts_code", "name", "concept", "return"]].to_string())
        
        return df_result["ts_code"].tolist()


# ==================== 股票池管理器 ====================
class StockPoolManager:
    """股票池管理器 - 统一接口"""
    
    POOL_CLASSES = {
        "A": FundFlowPool,
        "B": MomentumPool,
        "C": ConceptPool,
    }
    
    POOL_NAMES = {
        "A": "资金流模式",
        "B": "动量模式",
        "C": "题材模式",
    }
    
    def __init__(self, token: str = None):
        self.token = token
        self.pools = {}
        
        # 初始化三个池
        for key in self.POOL_CLASSES:
            self.pools[key] = self.POOL_CLASSES[key](token)
    
    def select(self, pool_type: str, date: str = None) -> List[str]:
        """选股
        
        Args:
            pool_type: "A", "B", 或 "C"
            date: 选股日期
            
        Returns:
            股票代码列表
        """
        if pool_type not in self.pools:
            print(f"[StockPoolManager] 未知池类型: {pool_type}")
            return []
        
        pool = self.pools[pool_type]
        return pool.select(date)
    
    def select_all(self, date: str = None) -> Dict[str, List[str]]:
        """获取所有股票池
        
        Returns:
            {"A": [...], "B": [...], "C": [...]}
        """
        results = {}
        for key in self.POOL_CLASSES:
            print(f"\n{'='*50}")
            print(f"正在运行: {self.POOL_NAMES[key]}")
            print('='*50)
            results[key] = self.select(key, date)
        
        return results
    
    def get_pool_info(self, pool_type: str) -> dict:
        """获取股票池信息"""
        if pool_type not in self.pools:
            return {}
        
        pool = self.pools[pool_type]
        
        return {
            "type": pool_type,
            "name": self.POOL_NAMES[pool_type],
            "class": pool.__class__.__name__,
            "config": pool.config
        }
    
    def compare_pools(self, date: str = None) -> pd.DataFrame:
        """对比所有股票池"""
        results = []
        
        for key in self.POOL_CLASSES:
            stocks = self.select(key, date)
            
            # 计算重叠
            other_keys = [k for k in self.POOL_CLASSES.keys() if k != key]
            overlap = {}
            for other_key in other_keys:
                other_stocks = self.select(other_key, date)
                common = set(stocks) & set(other_stocks)
                overlap[other_key] = len(common)
            
            results.append({
                "方案": self.POOL_NAMES[key],
                "股票数": len(stocks),
                f"与B重叠": overlap.get("B", 0),
                f"与C重叠": overlap.get("C", 0),
            })
        
        return pd.DataFrame(results)


# ==================== 独立运行入口 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("股票池方案 v2 - 三套方案对比实验")
    print("=" * 60)
    
    # 初始化管理器
    manager = StockPoolManager()
    
    # 运行所有方案
    results = manager.select_all()
    
    # 对比结果
    print("\n" + "=" * 60)
    print("股票池对比")
    print("=" * 60)
    df_compare = manager.compare_pools()
    print(df_compare.to_string(index=False))
    
    # 保存结果
    output_file = Path(__file__).parent / "stock_pool_results.json"
    
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "results": {k: list(v) for k, v in results.items()},
        "summary": df_compare.to_dict("records")
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存到: {output_file}")
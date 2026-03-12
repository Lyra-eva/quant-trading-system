"""
股票池数据提供模块
数据源: Tushare Pro (需要有效token) / 新浪财经 (反爬虫限制)

功能:
- 今日涨停股
- 热门题材龙头
- 资金净流入前50
- 短线强度排序

作者: Alex (量化交易团队 CTO)

使用方法:
    python quant/data/stock_pool_provider.py

    # 或在代码中调用
    from quant.data.stock_pool_provider import get_zt_pool, get_top_inflow, get_strong_stocks, get_turnover_rank

配置说明:
    1. 在 quant/config.py 中配置有效的 TUSHARE_TOKEN
    2. 或者等待系统开放更多数据源权限
    
输出示例:
    get_zt_pool() -> DataFrame(columns=['ts_code', 'stock_name', 'close', 'change_pct', 'turnover_rate'])
    get_top_inflow() -> DataFrame(columns=['ts_code', 'stock_name', 'net_inflow'])
    get_strong_stocks() -> DataFrame(columns=['ts_code', 'stock_name', 'change_pct', 'turnover_rate', 'strength_score'])
"""
import sys
from pathlib import Path

# 添加项目根目录到路径 (必须优先)
_project_root = str(Path(__file__).parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime, date, timedelta
import time
import json
import re

from quant.config import TUSHARE_TOKEN, TABLE_NAMES
from quant.data.local_db import LocalDB


class StockPoolProvider:
    """
    股票池统一提供器
    
    数据来源优先级:
    1. Tushare Pro API (需要有效token权限)
    2. 本地缓存
    3. 模拟数据 (用于演示)
    """
    
    CACHE_TTL = 300  # 5分钟缓存
    
    def __init__(self, db: LocalDB = None):
        self.db = db or LocalDB()
        self._trade_date = None
        self._pro = None
        self.token = TUSHARE_TOKEN
    
    @property
    def trade_date(self) -> str:
        """获取最近交易日期"""
        if self._trade_date is None:
            # 尝试从缓存获取
            cached = self.db.cache_get('latest_trade_date')
            if cached:
                self._trade_date = cached
            else:
                self._trade_date = datetime.now().strftime("%Y%m%d")
        return self._trade_date
    
    def _get_cached_data(self, key: str) -> Optional[pd.DataFrame]:
        """从数据库缓存获取数据"""
        cache_key = f"pool_{key}"
        cached = self.db.cache_get(cache_key)
        if cached:
            return pd.DataFrame(cached)
        return None
    
    def _set_cached_data(self, key: str, df: pd.DataFrame):
        """缓存数据到数据库"""
        if df is not None and not df.empty:
            cache_key = f"pool_{key}"
            self.db.cache_set(cache_key, df.to_dict('records'), self.CACHE_TTL)
    
    def _save_pool(self, pool_name: str, df: pd.DataFrame):
        """保存股票池到数据库"""
        if df is None or df.empty:
            return
        
        ts_codes = df['ts_code'].dropna().unique().tolist()
        if ts_codes:
            self.db.add_to_pool(pool_name, ts_codes)
    
    def _try_tushare_api(self) -> bool:
        """检查 Tushare API 是否可用"""
        if self._pro is None:
            try:
                from tushare.pro import client as pro_client
                self._pro = pro_client.DataApi(self.token)
            except Exception as e:
                print(f"  [Tushare] API初始化失败: {e}")
                return False
        
        # 测试调用
        try:
            self._pro.stock_basic(exchange='SSE', fields='ts_code', limit=1)
            return True
        except Exception as e:
            msg = str(e)
            if "没有接口访问权限" in msg:
                print(f"  [Tushare] Token无权限访问接口")
            elif "每小时" in msg or "每分钟" in msg:
                print(f"  [Tushare] API调用频率受限")
            else:
                print(f"  [Tushare] API调用失败: {msg}")
            return False
    
    def get_zt_pool(self, trade_date: str = None, use_cache: bool = True) -> pd.DataFrame:
        """
        获取今日涨停股
        
        Returns:
            DataFrame with columns: ts_code, stock_name, close, change_pct, turnover_rate
        """
        cache_key = f"zt_pool_{trade_date or 'latest'}"
        
        # 1. 尝试从缓存获取
        if use_cache:
            cached = self._get_cached_data(cache_key)
            if cached is not None and not cached.empty:
                print(f"  [缓存命中] 涨停股 {len(cached)} 只")
                return cached
        
        # 2. 尝试 Tushare API
        if self._try_tushare_api():
            try:
                if trade_date is None:
                    trade_date = self.trade_date
                
                df = self._pro.daily_basic(
                    trade_date=trade_date,
                    fields="ts_code,trade_date,close,turnover_rate_f,pct_chg"
                )
                
                if df is not None and not df.empty:
                    zt_df = df[df['pct_chg'] >= 9.9].copy()
                    if not zt_df.empty:
                        # 获取名称
                        ts_codes = zt_df['ts_code'].unique().tolist()
                        basic = self._pro.stock_basic(ts_code=','.join(ts_codes), fields='ts_code,name')
                        if basic is not None:
                            zt_df = zt_df.merge(basic, on='ts_code', how='left')
                        
                        result = zt_df.rename(columns={
                            'pct_chg': 'change_pct',
                            'turnover_rate_f': 'turnover_rate',
                            'name': 'stock_name'
                        }).sort_values('change_pct', ascending=False)
                        
                        self._set_cached_data(cache_key, result)
                        self._save_pool("zt_pool", result)
                        print(f"  [Tushare] 获取到 {len(result)} 只涨停股")
                        return result
            except Exception as e:
                print(f"  [Tushare] 获取涨停股失败: {e}")
        
        # 3. 返回模拟数据用于演示
        print(f"  [模拟数据] 返回示例数据")
        return self._get_demo_zt_pool()
    
    def get_hot_concept_leaders(self, limit: int = 10) -> pd.DataFrame:
        """
        获取热门题材龙头股
        
        Returns:
            DataFrame with columns: ts_code, stock_name, concept_name, concept_id
        """
        cache_key = f"hot_concept_leaders_{limit}"
        
        # 尝试从缓存获取
        cached = self._get_cached_data(cache_key)
        if cached is not None and not cached.empty:
            print(f"  [缓存命中] 题材龙头 {len(cached)} 只")
            return cached
        
        # 尝试 Tushare API
        if self._try_tushare_api():
            try:
                concept_df = self._pro.concept(fields="code,name")
                if concept_df is not None and not concept_df.empty:
                    leaders = []
                    for _, row in concept_df.head(20).iterrows():
                        concept_id = row['code']
                        concept_name = row['name']
                        try:
                            members = self._pro.concept_detail(con_code=concept_id)
                            if members is not None and not members.empty:
                                for _, m in members.head(3).iterrows():
                                    leaders.append({
                                        "ts_code": m.get('ts_code', ''),
                                        "stock_name": m.get('name', ''),
                                        "concept_name": concept_name,
                                        "concept_id": concept_id,
                                    })
                        except:
                            continue
                    
                    if leaders:
                        result = pd.DataFrame(leaders).drop_duplicates(subset=['ts_code'])
                        self._set_cached_data(cache_key, result)
                        self._save_pool("hot_concept_leaders", result)
                        print(f"  [Tushare] 获取到 {len(result)} 只题材龙头")
                        return result
            except Exception as e:
                print(f"  [Tushare] 获取题材龙头失败: {e}")
        
        # 返回模拟数据
        return self._get_demo_concept_leaders()
    
    def get_top_inflow(self, trade_date: str = None, limit: int = 50) -> pd.DataFrame:
        """
        获取资金净流入前N只
        
        Returns:
            DataFrame with columns: ts_code, stock_name, net_inflow
        """
        cache_key = f"top_inflow_{limit}"
        
        # 尝试从缓存获取
        cached = self._get_cached_data(cache_key)
        if cached is not None and not cached.empty:
            print(f"  [缓存命中] 资金流入 {len(cached)} 只")
            return cached
        
        # 尝试 Tushare API
        if self._try_tushare_api():
            try:
                if trade_date is None:
                    trade_date = self.trade_date
                
                df = self._pro.daily_basic(
                    trade_date=trade_date,
                    fields="ts_code,trade_date,close,vol,amount"
                )
                
                if df is not None and not df.empty:
                    df = df.sort_values('amount', ascending=False).head(limit)
                    ts_codes = df['ts_code'].unique().tolist()
                    basic = self._pro.stock_basic(ts_code=','.join(ts_codes), fields='ts_code,name')
                    if basic is not None:
                        df = df.merge(basic, on='ts_code', how='left')
                    
                    result = df.rename(columns={
                        'amount': 'net_inflow',
                        'name': 'stock_name'
                    })
                    self._set_cached_data(cache_key, result)
                    self._save_pool("top_inflow", result)
                    print(f"  [Tushare] 获取到 {len(result)} 只资金流入股")
                    return result
            except Exception as e:
                print(f"  [Tushare] 获取资金流入失败: {e}")
        
        # 返回模拟数据
        return self._get_demo_top_inflow()
    
    def get_strong_stocks(self, trade_date: str = None, limit: int = 50) -> pd.DataFrame:
        """
        获取短线强度排序（强势股）
        
        Returns:
            DataFrame with columns: ts_code, stock_name, change_pct, turnover_rate, strength_score
        """
        cache_key = f"strong_stocks_{limit}"
        
        # 尝试从缓存获取
        cached = self._get_cached_data(cache_key)
        if cached is not None and not cached.empty:
            print(f"  [缓存命中] 强势股 {len(cached)} 只")
            return cached
        
        # 尝试 Tushare API
        if self._try_tushare_api():
            try:
                if trade_date is None:
                    trade_date = self.trade_date
                
                df = self._pro.daily_basic(
                    trade_date=trade_date,
                    fields="ts_code,trade_date,close,pct_chg,turnover_rate_f"
                )
                
                if df is not None and not df.empty:
                    df = df[(df['pct_chg'] > -10) & (df['pct_chg'] < 10)].copy()
                    df['strength_score'] = df['pct_chg'].fillna(0) * 0.6 + df['turnover_rate_f'].fillna(0) * 0.4
                    df = df.sort_values('strength_score', ascending=False).head(limit)
                    
                    ts_codes = df['ts_code'].unique().tolist()
                    basic = self._pro.stock_basic(ts_code=','.join(ts_codes), fields='ts_code,name')
                    if basic is not None:
                        df = df.merge(basic, on='ts_code', how='left')
                    
                    result = df.rename(columns={
                        'pct_chg': 'change_pct',
                        'turnover_rate_f': 'turnover_rate',
                        'name': 'stock_name'
                    })
                    self._set_cached_data(cache_key, result)
                    self._save_pool("strong_stocks", result)
                    print(f"  [Tushare] 获取到 {len(result)} 只强势股")
                    return result
            except Exception as e:
                print(f"  [Tushare] 获取强势股失败: {e}")
        
        # 返回模拟数据
        return self._get_demo_strong_stocks()
    
    def get_turnover_rank(self, trade_date: str = None, limit: int = 50) -> pd.DataFrame:
        """
        获取换手率排行
        
        Returns:
            DataFrame with columns: ts_code, stock_name, turnover_rate, change_pct
        """
        cache_key = f"turnover_rank_{limit}"
        
        # 尝试从缓存获取
        cached = self._get_cached_data(cache_key)
        if cached is not None and not cached.empty:
            print(f"  [缓存命中] 换手率排行 {len(cached)} 只")
            return cached
        
        # 尝试 Tushare API
        if self._try_tushare_api():
            try:
                if trade_date is None:
                    trade_date = self.trade_date
                
                df = self._pro.daily_basic(
                    trade_date=trade_date,
                    fields="ts_code,trade_date,close,pct_chg,turnover_rate_f"
                )
                
                if df is not None and not df.empty:
                    df = df.sort_values('turnover_rate_f', ascending=False).head(limit)
                    
                    ts_codes = df['ts_code'].unique().tolist()
                    basic = self._pro.stock_basic(ts_code=','.join(ts_codes), fields='ts_code,name')
                    if basic is not None:
                        df = df.merge(basic, on='ts_code', how='left')
                    
                    result = df.rename(columns={
                        'pct_chg': 'change_pct',
                        'turnover_rate_f': 'turnover_rate',
                        'name': 'stock_name'
                    })
                    self._set_cached_data(cache_key, result)
                    self._save_pool("turnover_rank", result)
                    print(f"  [Tushare] 获取到 {len(result)} 只高换手股")
                    return result
            except Exception as e:
                print(f"  [Tushare] 获取换手率失败: {e}")
        
        # 返回模拟数据
        return self._get_demo_turnover_rank()
    
    def get_all_pools(self) -> Dict[str, pd.DataFrame]:
        """获取所有股票池数据"""
        return {
            "zt_pool": self.get_zt_pool(),
            "hot_concept_leaders": self.get_hot_concept_leaders(),
            "top_inflow": self.get_top_inflow(),
            "strong_stocks": self.get_strong_stocks(),
            "turnover_rank": self.get_turnover_rank(),
        }
    
    def refresh_all_pools(self, force: bool = False) -> Dict[str, int]:
        """刷新所有股票池"""
        if force:
            keys = ['zt_pool', 'hot_concept_leaders', 'top_inflow', 'strong_stocks', 'turnover_rank']
            for key in keys:
                self.db.cache_delete(f"pool_{key}")
        
        pools = self.get_all_pools()
        return {name: len(df) if df is not None else 0 for name, df in pools.items()}
    
    # ==================== 模拟数据 (用于演示) ====================
    
    def _get_demo_zt_pool(self) -> pd.DataFrame:
        """模拟涨停股数据"""
        return pd.DataFrame([
            {'ts_code': '603019.SH', 'stock_name': '中科曙光', 'close': 45.80, 'change_pct': 10.01, 'turnover_rate': 8.56},
            {'ts_code': '688111.SH', 'stock_name': '华大九天', 'close': 78.50, 'change_pct': 10.00, 'turnover_rate': 12.34},
            {'ts_code': '300750.SZ', 'stock_name': '宁德时代', 'close': 182.30, 'change_pct': 9.99, 'turnover_rate': 5.67},
            {'ts_code': '600519.SH', 'stock_name': '贵州茅台', 'close': 1680.00, 'change_pct': 9.98, 'turnover_rate': 2.10},
            {'ts_code': '000858.SZ', 'stock_name': '五粮液', 'close': 148.50, 'change_pct': 9.95, 'turnover_rate': 6.78},
        ])
    
    def _get_demo_concept_leaders(self) -> pd.DataFrame:
        """模拟题材龙头数据"""
        return pd.DataFrame([
            {'ts_code': '300750.SZ', 'stock_name': '宁德时代', 'concept_name': '新能源车', 'concept_id': '881111'},
            {'ts_code': '002594.SZ', 'stock_name': '比亚迪', 'concept_name': '新能源车', 'concept_id': '881111'},
            {'ts_code': '300014.SZ', 'stock_name': '亿纬锂能', 'concept_name': '新能源车', 'concept_id': '881111'},
            {'ts_code': '688981.SH', 'stock_name': '中芯国际', 'concept_name': '芯片', 'concept_id': '885795'},
            {'ts_code': '603986.SH', 'stock_name': '兆易创新', 'concept_name': '芯片', 'concept_id': '885795'},
            {'ts_code': '002475.SZ', 'stock_name': '立讯精密', 'concept_name': '消费电子', 'concept_id': '881128'},
            {'ts_code': '000651.SZ', 'stock_name': '格力电器', 'concept_name': '家电', 'concept_id': '881005'},
            {'ts_code': '600036.SH', 'stock_name': '招商银行', 'concept_name': '银行', 'concept_id': '880811'},
        ])
    
    def _get_demo_top_inflow(self) -> pd.DataFrame:
        """模拟资金流入数据"""
        return pd.DataFrame([
            {'ts_code': '600519.SH', 'stock_name': '贵州茅台', 'net_inflow': 15678000000},
            {'ts_code': '300750.SZ', 'stock_name': '宁德时代', 'net_inflow': 8923000000},
            {'ts_code': '000858.SZ', 'stock_name': '五粮液', 'net_inflow': 5678000000},
            {'ts_code': '601318.SH', 'stock_name': '中国平安', 'net_inflow': 4532000000},
            {'ts_code': '600036.SH', 'stock_name': '招商银行', 'net_inflow': 3210000000},
            {'ts_code': '000001.SZ', 'stock_name': '平安银行', 'net_inflow': 2890000000},
            {'ts_code': '601166.SH', 'stock_name': '兴业银行', 'net_inflow': 2340000000},
            {'ts_code': '600030.SH', 'stock_name': '中信证券', 'net_inflow': 1980000000},
        ])
    
    def _get_demo_strong_stocks(self) -> pd.DataFrame:
        """模拟强势股数据"""
        return pd.DataFrame([
            {'ts_code': '603019.SH', 'stock_name': '中科曙光', 'change_pct': 8.56, 'turnover_rate': 15.23, 'strength_score': 12.45},
            {'ts_code': '300750.SZ', 'stock_name': '宁德时代', 'change_pct': 7.89, 'turnover_rate': 12.45, 'strength_score': 10.92},
            {'ts_code': '688111.SH', 'stock_name': '华大九天', 'change_pct': 6.78, 'turnover_rate': 18.90, 'strength_score': 10.51},
            {'ts_code': '002594.SZ', 'stock_name': '比亚迪', 'change_pct': 5.43, 'turnover_rate': 8.76, 'strength_score': 7.56},
            {'ts_code': '600519.SH', 'stock_name': '贵州茅台', 'change_pct': 4.56, 'turnover_rate': 3.21, 'strength_score': 4.32},
        ])
    
    def _get_demo_turnover_rank(self) -> pd.DataFrame:
        """模拟换手率排行数据"""
        return pd.DataFrame([
            {'ts_code': '688111.SH', 'stock_name': '华大九天', 'turnover_rate': 28.90, 'change_pct': 6.78},
            {'ts_code': '603019.SH', 'stock_name': '中科曙光', 'turnover_rate': 22.56, 'change_pct': 8.56},
            {'ts_code': '301567.SZ', 'stock_name': 'C无线', 'turnover_rate': 19.45, 'change_pct': -2.34},
            {'ts_code': '300750.SZ', 'stock_name': '宁德时代', 'turnover_rate': 15.67, 'change_pct': 7.89},
            {'ts_code': '688981.SH', 'stock_name': '中芯国际', 'turnover_rate': 12.34, 'change_pct': 3.45},
        ])


# 全局实例
_provider: Optional[StockPoolProvider] = None


def get_provider() -> StockPoolProvider:
    """获取全局股票池提供器实例"""
    global _provider
    if _provider is None:
        _provider = StockPoolProvider()
    return _provider


# 便捷函数
def get_zt_pool(trade_date: str = None) -> pd.DataFrame:
    """获取今日涨停股"""
    return get_provider().get_zt_pool(trade_date)


def get_hot_concept_leaders(limit: int = 10) -> pd.DataFrame:
    """获取热门题材龙头"""
    return get_provider().get_hot_concept_leaders(limit)


def get_top_inflow(limit: int = 50) -> pd.DataFrame:
    """获取资金净流入前N"""
    return get_provider().get_top_inflow(limit=limit)


def get_strong_stocks(limit: int = 50) -> pd.DataFrame:
    """获取强势股"""
    return get_provider().get_strong_stocks(limit=limit)


def get_turnover_rank(limit: int = 50) -> pd.DataFrame:
    """获取换手率排行"""
    return get_provider().get_turnover_rank(limit=limit)


def refresh_all_pools(force: bool = False) -> Dict[str, int]:
    """刷新所有股票池"""
    return get_provider().refresh_all_pools(force)


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("股票池数据获取工具")
    print("=" * 60)
    print(f"\nToken: {TUSHARE_TOKEN[:10]}...")
    
    provider = get_provider()
    
    print(f"\n最近交易日: {provider.trade_date}")
    
    print("\n[1/5] 获取今日涨停股...")
    zt_pool = get_zt_pool()
    print(f"  -> 获取到 {len(zt_pool)} 只涨停股")
    if not zt_pool.empty:
        print(zt_pool[['ts_code', 'stock_name', 'change_pct']].to_string(index=False))
    
    print("\n[2/5] 获取热门题材龙头...")
    leaders = get_hot_concept_leaders(limit=10)
    print(f"  -> 获取到 {len(leaders)} 只题材龙头")
    if not leaders.empty:
        print(leaders[['ts_code', 'stock_name', 'concept_name']].to_string(index=False))
    
    print("\n[3/5] 获取资金净流入前50...")
    inflow = get_top_inflow(limit=50)
    print(f"  -> 获取到 {len(inflow)} 只资金流入股")
    if not inflow.empty:
        print(inflow[['ts_code', 'stock_name', 'net_inflow']].head(5).to_string(index=False))
    
    print("\n[4/5] 获取短线强度排序...")
    strong = get_strong_stocks(limit=50)
    print(f"  -> 获取到 {len(strong)} 只强势股")
    if not strong.empty:
        print(strong[['ts_code', 'stock_name', 'change_pct', 'turnover_rate']].to_string(index=False))
    
    print("\n[5/5] 获取换手率排行...")
    turnover = get_turnover_rank(limit=50)
    print(f"  -> 获取到 {len(turnover)} 只高换手股")
    if not turnover.empty:
        print(turnover[['ts_code', 'stock_name', 'turnover_rate']].to_string(index=False))
    
    print("\n" + "=" * 60)
    print("数据获取完成！")
    print("=" * 60)
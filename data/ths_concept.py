"""
同花顺题材数据获取模块
"""
import requests
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime
import re

from quant.data.local_db import LocalDB


class THSConcept:
    """同花顺题材数据获取器"""
    
    def __init__(self, db: Optional[LocalDB] = None):
        self.db = db or LocalDB()
        self.base_url = "http://q.10jqka.com.cn"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "http://q.10jqka.com.cn/concept/",
        }
    
    def get_concept_list(self) -> List[Dict]:
        """
        获取同花顺题材分类列表
        返回: [{"concept_id": "xxx", "concept_name": "xxx"}, ...]
        """
        # 尝试从缓存获取
        cache_key = "ths_concept_list"
        cached = self.db.cache_get(cache_key)
        if cached:
            return cached
        
        url = f"{self.base_url}/concept/getlist"
        params = {
            "page": 1,
            "ajax": 1,
            "order": "desc",
            "orderby": "change_pct",
            "pageSize": 200,
        }
        
        try:
            resp = requests.get(url, params=params, headers=self.headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            
            concepts = []
            for item in data.get("data", []):
                # 解析 concept_id: 从 board_url 中提取, 如 /concept/detail/code/885851/
                board_url = item.get("board_url", "")
                match = re.search(r'/code/(\d+)/', board_url)
                if match:
                    concept_id = match.group(1)
                    concepts.append({
                        "concept_id": concept_id,
                        "concept_name": item.get("board_name", ""),
                        "source": "ths"
                    })
            
            # 保存到数据库
            self.db.save_concepts(concepts)
            # 缓存1小时
            self.db.cache_set(cache_key, concepts, 3600)
            
            return concepts
            
        except Exception as e:
            print(f"获取题材列表失败: {e}")
            # 返回数据库中已有的题材
            return self.db.get_concepts().to_dict('records')
    
    def get_concept_stocks(self, concept_id: str) -> pd.DataFrame:
        """
        获取指定题材的成分股
        返回: DataFrame with ts_code, stock_name, weight
        """
        # 先查数据库
        db_stocks = self.db.get_concept_stocks(concept_id)
        if not db_stocks.empty:
            return db_stocks
        
        # 从网络获取
        url = f"{self.base_url}/concept/detail/getlist"
        params = {
            "code": concept_id,
            "page": 1,
            "ajax": 1,
            "pageSize": 200,
        }
        
        try:
            resp = requests.get(url, params=params, headers=self.headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            
            stocks = []
            for idx, item in enumerate(data.get("data", [])):
                stocks.append({
                    "ts_code": item.get("code", ""),
                    "stock_name": item.get("name", ""),
                    "weight": 100 - idx * 2,  # 简单权重计算
                    "is_leader": idx < 3,     # 前3只为龙头
                })
            
            # 保存到数据库
            self.db.save_concept_stocks(concept_id, stocks)
            
            return pd.DataFrame(stocks)
            
        except Exception as e:
            print(f"获取题材成分股失败: {e}")
            return pd.DataFrame()
    
    def get_concept_info(self, concept_id: str) -> Optional[Dict]:
        """获取题材基本信息"""
        # 先从题材列表获取
        concepts = self.get_concept_list()
        for c in concepts:
            if c['concept_id'] == concept_id:
                return c
        return None
    
    def get_leaders_by_concept(self, concept_id: str) -> List[str]:
        """获取指定题材的龙头股代码列表"""
        # 先尝试从数据库获取
        leaders = self.db.get_concept_leaders(concept_id)
        if leaders:
            return leaders
        
        # 获取成分股
        stocks = self.get_concept_stocks(concept_id)
        if stocks.empty:
            return []
        
        # 取前3只作为龙头
        return stocks.head(3)['ts_code'].tolist()
    
    def search_concept(self, keyword: str) -> List[Dict]:
        """搜索题材"""
        concepts = self.get_concept_list()
        keyword = keyword.lower()
        return [c for c in concepts if keyword in c['concept_name'].lower()]
    
    def get_hot_concepts(self, limit: int = 10) -> List[Dict]:
        """获取热门题材（通过涨幅排序）"""
        url = f"{self.base_url}/concept/getlist"
        params = {
            "page": 1,
            "ajax": 1,
            "order": "desc",
            "orderby": "change_pct",
            "pageSize": limit,
        }
        
        try:
            resp = requests.get(url, params=params, headers=self.headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            
            hot = []
            for item in data.get("data", []):
                board_url = item.get("board_url", "")
                match = re.search(r'/code/(\d+)/', board_url)
                if match:
                    hot.append({
                        "concept_id": match.group(1),
                        "concept_name": item.get("board_name", ""),
                        "change_pct": item.get("change_pct", 0),
                    })
            
            return hot
            
        except Exception as e:
            print(f"获取热门题材失败: {e}")
            return []
    
    def get_concept_industry_relation(self) -> Dict[str, str]:
        """获取题材与行业的对应关系"""
        # 从同花顺获取行业分类
        url = f"{self.base_url}/industry/getlist"
        params = {"page": 1, "ajax": 1, "pageSize": 100}
        
        try:
            resp = requests.get(url, params=params, headers=self.headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            
            relation = {}
            for item in data.get("data", []):
                industry_name = item.get("board_name", "")
                industry_code = item.get("board_url", "").split("/")[-1].rstrip("/")
                relation[industry_code] = industry_name
            
            return relation
            
        except Exception as e:
            print(f"获取行业分类失败: {e}")
            return {}


# 全局实例
ths_concept = THSConcept()
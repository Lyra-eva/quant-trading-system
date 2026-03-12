"""
SQLite 本地数据库模块
支持增量更新机制
"""
import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime, date
from typing import Optional, List, Dict, Any
import hashlib
import json

from quant.config import DB_PATH, TABLE_NAMES


class LocalDB:
    """本地SQLite数据库管理器"""
    
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = None
        self._init_db()
    
    def _get_conn(self) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
        return self.conn
    
    def _init_db(self):
        """初始化数据库表结构"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        # 日线数据表
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAMES['daily']} (
                ts_code TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL,
                vol REAL, amount REAL,
                PRIMARY KEY (ts_code, trade_date)
            )
        """)
        
        # 分钟线数据表
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAMES['minute']} (
                ts_code TEXT NOT NULL,
                trade_time TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL,
                vol REAL, amount REAL,
                PRIMARY KEY (ts_code, trade_time)
            )
        """)
        
        # 同花顺题材表
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAMES['concept']} (
                concept_id TEXT PRIMARY KEY,
                concept_name TEXT,
                source TEXT,
                updated_at TEXT
            )
        """)
        
        # 题材成分股表
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAMES['concept_stock']} (
                concept_id TEXT,
                ts_code TEXT,
                stock_name TEXT,
                weight REAL,
                is_leader INTEGER DEFAULT 0,
                PRIMARY KEY (concept_id, ts_code)
            )
        """)
        
        # 股票池表
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAMES['pool']} (
                pool_name TEXT,
                ts_code TEXT,
                added_at TEXT,
                PRIMARY KEY (pool_name, ts_code)
            )
        """)
        
        # API缓存表
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAMES['cache']} (
                cache_key TEXT PRIMARY KEY,
                data TEXT,
                created_at TEXT,
                expires_at TEXT
            )
        """)
        
        conn.commit()
    
    # ==================== 日线数据操作 ====================
    
    def get_daily_date_range(self, ts_code: str) -> tuple:
        """获取指定股票日线数据的日期范围"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT MIN(trade_date), MAX(trade_date) FROM {TABLE_NAMES['daily']} WHERE ts_code = ?",
            (ts_code,)
        )
        row = cursor.fetchone()
        return (row[0], row[1]) if row and row[0] else (None, None)
    
    def save_daily_data(self, df: pd.DataFrame, ts_code: str) -> int:
        """
        增量保存日线数据
        只插入新数据，不更新已有数据
        """
        if df.empty:
            return 0
        
        conn = self._get_conn()
        df = df.copy()
        df['ts_code'] = ts_code
        
        # 获取已有日期范围
        min_date, max_date = self.get_daily_date_range(ts_code)
        
        # 过滤新数据
        new_df = df.copy()
        if min_date:
            new_df = new_df[pd.to_datetime(new_df['trade_date']) > pd.to_datetime(max_date)]
        
        if new_df.empty:
            return 0
        
        # 批量插入
        new_df.to_sql(TABLE_NAMES['daily'], conn, if_exists='append', index=False)
        conn.commit()
        return len(new_df)
    
    def get_daily_data(self, ts_code: str, 
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """获取日线数据"""
        conn = self._get_conn()
        query = f"SELECT * FROM {TABLE_NAMES['daily']} WHERE ts_code = ?"
        params = [ts_code]
        
        if start_date:
            query += " AND trade_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND trade_date <= ?"
            params.append(end_date)
        
        query += " ORDER BY trade_date"
        
        return pd.read_sql_query(query, conn, params=params)
    
    # ==================== 题材数据操作 ====================
    
    def save_concepts(self, concepts: List[Dict]) -> int:
        """保存题材列表"""
        conn = self._get_conn()
        now = datetime.now().isoformat()
        
        cursor = conn.cursor()
        for c in concepts:
            cursor.execute(f"""
                INSERT OR REPLACE INTO {TABLE_NAMES['concept']} 
                (concept_id, concept_name, source, updated_at)
                VALUES (?, ?, ?, ?)
            """, (c['concept_id'], c.get('concept_name'), c.get('source', 'ths'), now))
        
        conn.commit()
        return len(concepts)
    
    def get_concepts(self) -> pd.DataFrame:
        """获取所有题材"""
        conn = self._get_conn()
        return pd.read_sql_query(f"SELECT * FROM {TABLE_NAMES['concept']}", conn)
    
    def save_concept_stocks(self, concept_id: str, stocks: List[Dict]) -> int:
        """保存题材成分股"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        # 先删除旧数据
        cursor.execute(f"DELETE FROM {TABLE_NAMES['concept_stock']} WHERE concept_id = ?", (concept_id,))
        
        # 插入新数据
        for s in stocks:
            cursor.execute(f"""
                INSERT INTO {TABLE_NAMES['concept_stock']}
                (concept_id, ts_code, stock_name, weight, is_leader)
                VALUES (?, ?, ?, ?, ?)
            """, (concept_id, s['ts_code'], s.get('stock_name'), 
                  s.get('weight', 0), 1 if s.get('is_leader') else 0))
        
        conn.commit()
        return len(stocks)
    
    def get_concept_stocks(self, concept_id: str) -> pd.DataFrame:
        """获取题材成分股"""
        conn = self._get_conn()
        return pd.read_sql_query(
            f"SELECT * FROM {TABLE_NAMES['concept_stock']} WHERE concept_id = ? ORDER BY weight DESC",
            conn, params=[concept_id]
        )
    
    def get_concept_leaders(self, concept_id: str) -> List[str]:
        """获取题材龙头股代码列表"""
        conn = self._get_conn()
        df = pd.read_sql_query(
            f"SELECT ts_code FROM {TABLE_NAMES['concept_stock']} WHERE concept_id = ? AND is_leader = 1",
            conn, params=[concept_id]
        )
        return df['ts_code'].tolist() if not df.empty else []
    
    # ==================== 股票池操作 ====================
    
    def add_to_pool(self, pool_name: str, ts_codes: List[str]) -> int:
        """添加股票到股票池"""
        conn = self._get_conn()
        now = datetime.now().isoformat()
        cursor = conn.cursor()
        
        for code in ts_codes:
            cursor.execute(f"""
                INSERT OR IGNORE INTO {TABLE_NAMES['pool']} (pool_name, ts_code, added_at)
                VALUES (?, ?, ?)
            """, (pool_name, code, now))
        
        conn.commit()
        return len(ts_codes)
    
    def get_pool_stocks(self, pool_name: str) -> List[str]:
        """获取股票池中的股票"""
        conn = self._get_conn()
        df = pd.read_sql_query(
            f"SELECT ts_code FROM {TABLE_NAMES['pool']} WHERE pool_name = ?",
            conn, params=[pool_name]
        )
        return df['ts_code'].tolist() if not df.empty else []
    
    def remove_from_pool(self, pool_name: str, ts_codes: List[str]) -> int:
        """从股票池移除股票"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        for code in ts_codes:
            cursor.execute(
                f"DELETE FROM {TABLE_NAMES['pool']} WHERE pool_name = ? AND ts_code = ?",
                (pool_name, code)
            )
        
        conn.commit()
        return len(ts_codes)
    
    # ==================== 缓存操作 ====================
    
    def cache_set(self, key: str, data: Any, ttl_seconds: int = 3600):
        """设置缓存"""
        conn = self._get_conn()
        now = datetime.now()
        expires = now.timestamp() + ttl_seconds
        
        cursor = conn.cursor()
        cursor.execute(f"""
            INSERT OR REPLACE INTO {TABLE_NAMES['cache']} (cache_key, data, created_at, expires_at)
            VALUES (?, ?, ?, ?)
        """, (key, json.dumps(data), now.isoformat(), datetime.fromtimestamp(expires).isoformat()))
        
        conn.commit()
    
    def cache_get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        cursor.execute(
            f"SELECT data, expires_at FROM {TABLE_NAMES['cache']} WHERE cache_key = ?",
            (key,)
        )
        row = cursor.fetchone()
        
        if not row:
            return None
        
        # 检查是否过期
        if datetime.now() > datetime.fromisoformat(row['expires_at']):
            cursor.execute(f"DELETE FROM {TABLE_NAMES['cache']} WHERE cache_key = ?", (key,))
            conn.commit()
            return None
        
        return json.loads(row['data'])
    
    def cache_delete(self, key: str):
        """删除缓存"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(f"DELETE FROM {TABLE_NAMES['cache']} WHERE cache_key = ?", (key,))
        conn.commit()
    
    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None


# 全局实例
db = LocalDB()
"""
股票池方案配置文件
可调整参数
"""

# ==================== 方案A：资金流模式 ====================
FUND_FLOW_CONFIG = {
    # 选取条件
    "top_n": 50,                  # 近5日主力净流入前N只
    "days": 5,                    # 统计天数
    
    # 附加条件
    "turnover_rate_min": 5.0,     # 换手率 > 5%
    "market_cap_min": 50e8,       # 流通市值最小(50亿)
    "market_cap_max": 500e8,      # 流通市值最大(500亿)
}

# ==================== 方案B：动量模式 ====================
MOMENTUM_CONFIG = {
    # 选取条件
    "top_n": 50,                  # 近20日涨幅前N只
    "period": 20,                 # 涨幅统计天数
    
    # 附加条件
    "recent_return_min": 0,       # 近5日涨幅 > 0 (%)
    "recent_days": 5,             # 近N日
    
    # 量价齐升条件
    "volume_ratio_min": 1.5,      # 量比 > 1.5
    "price_up_volume_up": True,   # 价格上涨且成交量放大
}

# ==================== 方案C：题材模式 ====================
CONCEPT_CONFIG = {
    # 热门题材列表
    "hot_topics": [
        "AI",
        "人工智能",
        "新能源",
        "光伏",
        "半导体",
        "芯片",
        "新能源汽车",
        "5G",
        "云计算",
        "大数据",
    ],
    
    # 选取条件
    "top_n_per_concept": 3,       # 每个题材内涨幅前N只
    "concept_return_min": 3.0,    # 板块整体涨幅 > 3%
    
    # 附加条件
    "min_concept_stocks": 5,      # 题材最少股票数
}

# ==================== 通用配置 ====================
COMMON_CONFIG = {
    # 数据日期范围
    "start_date": "20250101",
    "end_date": "20250311",
    
    # 选股数量限制
    "max_stocks": 50,             # 最终股票池上限
    
    # 回测参数
    "backtest_days": 20,          # 回测天数
    "rebalance_freq": 5,          # 调仓频率(天)
}
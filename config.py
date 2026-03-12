"""
全局配置
"""
from pathlib import Path

# 路径配置
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "quant.db"

# 初始资金
INITIAL_CAPITAL = 100000

# 数据源配置
TUSHARE_TOKEN = "a184c315fd031d9adc136b0c6519aa481bffc281c1ae114f77a25beb"

# 默认日期范围
DEFAULT_START_DATE = "20250924"
DEFAULT_END_DATE = "20260311"

# PPO 超参数
PPO_CONFIG = {
    "actor_lr": 3e-4,
    "critic_lr": 1e-3,
    "gamma": 0.99,           # 折扣因子
    "gae_lambda": 0.95,      # GAE 参数
    "clip_epsilon": 0.2,     # PPO 裁剪范围
    "ppo_epochs": 10,        # 每次更新轮数
    "batch_size": 64,
    "hidden_dim": 256,
    "value_coef": 0.5,       # Critic 损失权重
    "entropy_coef": 0.01,    # 熵奖励权重
}

# 交易配置
TRADE_CONFIG = {
    "max_position": 1.0,     # 最大持仓比例
    "min_position": 0.0,     # 最小持仓比例
    "commission_rate": 0.0003,  # 手续费
    "slippage": 0.001,       # 滑点
}

# 数据库表名
TABLE_NAMES = {
    "daily": "stock_daily",          # 日线数据
    "minute": "stock_minute",        # 分钟线数据
    "concept": "ths_concept",        # 同花顺题材
    "concept_stock": "concept_stock", # 题材成分股
    "pool": "stock_pool",            # 股票池
    "cache": "api_cache",            # API缓存
}
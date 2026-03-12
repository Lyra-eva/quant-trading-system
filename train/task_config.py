"""
任务配置文件
定义多任务训练的参数和数据配置
"""
from datetime import datetime, timedelta
from typing import Dict, Any
from pathlib import Path

# ==================== 路径配置 ====================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
MULTI_TASK_DIR = CHECKPOINT_DIR / "multi_task"
MULTI_TASK_DIR.mkdir(parents=True, exist_ok=True)

# ==================== 数据时间配置 ====================

# 当前日期（用于计算相对日期）
CURRENT_DATE = "2026-03-11"

# 日线数据训练周期（从 2025-09-24 开始，历史数据充足）
DAILY_TRAIN_START = "2025-09-24"
DAILY_TRAIN_END = CURRENT_DATE

# 分钟线数据训练周期（最近一个月）
MINUTE_TRAIN_START = "2026-02-11"
MINUTE_TRAIN_END = CURRENT_DATE

# ==================== 任务定义 ====================

TASKS: Dict[str, Dict[str, Any]] = {
    "stock_selector": {
        # 日线选股 Agent
        "name": "Stock Selector Agent",
        "description": "基于日线数据的选股策略 Agent",
        "data_type": "daily",           # 数据类型: daily / minute
        "start_date": DAILY_TRAIN_START,
        "end_date": DAILY_TRAIN_END,
        "train_epochs": 100,            # 训练轮数
        
        # 模型配置
        "state_dim": 53,                # 状态维度
        "action_dim": 4,                # 动作维度: [仓位调整, 仓位方向, 止损, 止盈]
        
        # 训练配置
        "batch_size": 64,
        "ppo_epochs": 20,
        "update_interval": 10,
        "log_interval": 10,
        
        # 保存配置
        "save_dir": str(MULTI_TASK_DIR / "stock_selector"),
        "checkpoint_name": "best_model.pt",
    },
    
    "timing_agent": {
        # 分钟线择时 Agent
        "name": "Timing Agent",
        "description": "基于分钟线数据的择时策略 Agent",
        "data_type": "minute",          # 数据类型: daily / minute
        "start_date": MINUTE_TRAIN_START,
        "end_date": MINUTE_TRAIN_END,
        "train_epochs": 50,             # 训练轮数
        
        # 模型配置
        "state_dim": 30,                # 分钟线状态维度（更少特征）
        "action_dim": 1,                # 动作维度: 仓位比例
        
        # 训练配置
        "batch_size": 128,              # 分钟线数据更多，可以用更大 batch
        "ppo_epochs": 10,
        "update_interval": 5,
        "log_interval": 5,
        
        # 保存配置
        "save_dir": str(MULTI_TASK_DIR / "timing_agent"),
        "checkpoint_name": "best_model.pt",
    },
}

# ==================== 多任务训练器全局配置 ====================

MULTI_TASK_CONFIG = {
    # 并行任务数
    "max_parallel_tasks": 2,
    
    # GPU 分配策略: "auto" | "single" | "multi"
    # "auto": 自动分配到可用 GPU
    # "single": 所有任务共享一个 GPU
    # "multi": 每个任务分配独立 GPU（需要多个 GPU）
    "gpu_strategy": "auto",
    
    # 资源限制
    "max_memory_per_task": "4GB",       # 每个任务最大内存
    "max_gpu_memory_per_task": "2GB",   # 每个任务最大 GPU 内存
    
    # 任务队列
    "queue_size": 10,                   # 队列大小
    "task_timeout": 3600,               # 任务超时时间（秒）
    
    # 日志配置
    "log_level": "INFO",                # 日志级别
    "log_to_file": True,                # 是否写入文件
    "log_dir": str(MULTI_TASK_DIR / "logs"),
    
    # 检查点
    "save_interval": 50,                # 保存间隔
    "keep_last_n": 3,                   # 保留最近 n 个检查点
    
    # 任务调度
    "schedule_strategy": "fifo",        # "fifo" | "priority" | "round_robin"
    
    # 验证
    "val_interval": 10,                 # 验证间隔
    "val_episodes": 5,                  # 验证集 episode 数
}

# ==================== 数据加载配置 ====================

DATA_CONFIG = {
    # 日线数据
    "daily": {
        "data_dir": str(DATA_DIR / "daily"),
        "features": [
            "open", "high", "low", "close", "volume",
            "returns_1d", "returns_5d", "returns_20d",
            "ma5", "ma10", "ma20", "ma60",
            "volatility_20d", "volume_ratio",
            "rsi", "macd", "boll",
            # ... 更多特征
        ],
        "normalize": True,
        "fillna_method": "ffill",       # 填充缺失值方法
    },
    
    # 分钟线数据
    "minute": {
        "data_dir": str(DATA_DIR / "minute"),
        "timeframe": "5m",              # 时间周期
        "features": [
            "open", "high", "low", "close", "volume",
            "returns_1m", "returns_5m", "returns_15m",
            "ma5", "ma10", "ma20",
            "volatility_10m", "volume_ratio",
            "rsi_5m", "macd_5m",
        ],
        "normalize": True,
        "fillna_method": "ffill",
    },
}

# ==================== 奖励函数配置 ====================

REWARD_CONFIGS = {
    "stock_selector": {
        "type": "risk_adjusted",        # 风险调整收益
        "drawdown_penalty": 2.0,
        "sharpe_window": 20,
    },
    "timing_agent": {
        "type": "sharpe",              # 夏普比率
        "sharpe_window": 50,           # 分钟线需要更大窗口
    },
}


def get_task_config(task_name: str) -> Dict[str, Any]:
    """获取指定任务的配置"""
    if task_name not in TASKS:
        raise ValueError(f"Unknown task: {task_name}. Available: {list(TASKS.keys())}")
    return TASKS[task_name]


def get_task_list() -> list:
    """获取任务名称列表"""
    return list(TASKS.keys())


def validate_config() -> bool:
    """验证配置有效性"""
    for task_name, config in TASKS.items():
        # 检查日期格式
        try:
            datetime.strptime(config["start_date"], "%Y-%m-%d")
            datetime.strptime(config["end_date"], "%Y-%m-%d")
        except ValueError as e:
            raise ValueError(f"Invalid date format in {task_name}: {e}")
        
        # 检查训练轮数
        if config["train_epochs"] <= 0:
            raise ValueError(f"Invalid train_epochs in {task_name}: {config['train_epochs']}")
    
    return True


if __name__ == "__main__":
    # 验证配置
    validate_config()
    print("✓ 任务配置验证通过")
    print(f"\n任务列表: {get_task_list()}")
    print(f"\n多任务配置: {MULTI_TASK_CONFIG}")
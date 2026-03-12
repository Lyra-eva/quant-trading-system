"""
PPO 训练配置
"""
from pathlib import Path

# 路径配置
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

# 初始资金
INITIAL_CAPITAL = 100000

# ==================== 环境配置 ====================

# 状态/动作维度（对应 Sophia 的设计）
ENV_CONFIG = {
    "state_dim": 53,           # 状态维度
    "action_dim": 4,           # 动作维度: [仓位调整, 仓位方向, 止损, 止盈]
    "max_position": 1.0,       # 最大持仓比例
    "transaction_cost": 0.0003,  # 手续费率
    "slippage": 0.001,         # 滑点
}

# ==================== PPO 超参数 ====================

PPO_CONFIG = {
    # 学习率
    "actor_lr": 3e-4,
    "critic_lr": 1e-3,
    
    # 折扣因子
    "gamma": 0.99,
    
    # GAE (Generalized Advantage Estimation)
    "gae_lambda": 0.95,
    
    # PPO 裁剪
    "clip_epsilon": 0.2,
    
    # 训练参数
    "ppo_epochs": 20,          # 每次更新轮数 (小一点)
    "batch_size": 64,
    "hidden_dim": 256,         # 隐藏层维度
    
    # 损失权重
    "value_coef": 0.5,         # Critic 损失权重
    "entropy_coef": 0.01,      # 熵奖励权重
    
    # 梯度裁剪
    "max_grad_norm": 0.5,
    
    # 训练轮数
    "num_episodes": 500,
    "update_interval": 10,     # 每多少 episode 更新一次
    "log_interval": 10,        # 日志间隔
    
    # 经验回放
    "buffer_size": 100000,
    "min_buffer_size": 1000,   # 开始训练的最小缓冲区大小
}

# ==================== 奖励函数配置 ====================

REWARD_CONFIG = {
    # 奖励类型: "simple", "sharpe", "risk_adjusted"
    "reward_type": "risk_adjusted",
    
    # 夏普比率窗口
    "sharpe_window": 20,
    
    # 回撤惩罚系数
    "drawdown_penalty": 2.0,
    
    # 仓位惩罚（鼓励空仓）
    "position_penalty": 0.0,
    
    # 交易次数惩罚（减少频繁交易）
    "trade_penalty": 0.0,
}

# ==================== 神经网络配置 ====================

NETWORK_CONFIG = {
    # Actor 网络
    "actor": {
        "hidden_dims": [256, 256, 128],
        "activation": "relu",
        "output_activation": "tanh",  # 输出动作到 [-1, 1]
    },
    
    # Critic 网络
    "critic": {
        "hidden_dims": [256, 256, 128],
        "activation": "relu",
    },
    
    # 初始化
    "init_method": "orthogonal",
}

# ==================== 分钟线择时预留接口 ====================

# 为后续分钟线择时 Agent 预留的配置
MINUTE_TRADING_CONFIG = {
    "enabled": False,                  # 是否启用分钟线模式
    "timeframe": "5m",                 # 时间周期: 1m, 5m, 15m, 30m, 1h
    "lookback_window": 20,             # 回看窗口
    "feature_engineering": [           # 特征工程
        "returns",
        "volatility", 
        "volume_ratio",
        "ma_cross",
        "rsi",
    ],
}

# ==================== 设备配置 ====================

DEVICE_CONFIG = {
    "device": "cuda"  # "cuda" 或 "cpu"
}
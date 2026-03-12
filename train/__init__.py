"""
训练模块
"""
import warnings

# 检查 torch 是否可用
TORCH_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    warnings.warn("PyTorch 未安装，PPO 训练模块不可用。功能降级：仅支持基础回测。")

# 只有在 torch 可用时才导入 PPO 相关模块
if TORCH_AVAILABLE:
    from quant.train.ppo_agent import (
        PPOAgent,
        create_agent,
    )
    from quant.train.trainer import (
        PPOTrainer,
        TradingEnvironment,
        MinuteTradingEnvironment,
        RewardFunction,
        SimpleReturnReward,
        SharpeReward,
        RiskAdjustedReward,
        create_reward_function,
        create_trainer,
        run_training,
    )
    from quant.train.config import (
        PPO_CONFIG,
        ENV_CONFIG,
        REWARD_CONFIG,
        NETWORK_CONFIG,
        MINUTE_TRADING_CONFIG,
        INITIAL_CAPITAL,
    )
    
    __all__ = [
        # Agent
        "PPOAgent",
        "create_agent",
        # Trainer
        "PPOTrainer",
        "create_trainer",
        "run_training",
        # Environment
        "TradingEnvironment",
        "MinuteTradingEnvironment",
        # Reward
        "RewardFunction",
        "SimpleReturnReward",
        "SharpeReward",
        "RiskAdjustedReward",
        "create_reward_function",
        # Config
        "PPO_CONFIG",
        "ENV_CONFIG", 
        "REWARD_CONFIG",
        "NETWORK_CONFIG",
        "MINUTE_TRADING_CONFIG",
        "INITIAL_CAPITAL",
        # Torch 可用性标志
        "TORCH_AVAILABLE",
    ]
else:
    # 降级导出：基础模块
    from quant.train.config import (
        PPO_CONFIG,
        ENV_CONFIG,
        REWARD_CONFIG,
        NETWORK_CONFIG,
        MINUTE_TRADING_CONFIG,
        INITIAL_CAPITAL,
    )
    
    __all__ = [
        # Config
        "PPO_CONFIG",
        "ENV_CONFIG", 
        "REWARD_CONFIG",
        "NETWORK_CONFIG",
        "MINUTE_TRADING_CONFIG",
        "INITIAL_CAPITAL",
        # Torch 可用性标志
        "TORCH_AVAILABLE",
    ]
"""
量化交易框架示例
"""
import numpy as np
from datetime import datetime, timedelta

# 导入模块
from quant.data.local_db import LocalDB
from quant.data.ths_concept import THSConcept
from quant.train.ppo_trainer import (
    PPOAgent,
    PPOTrainer,
    TradingEnvironment,
    SimpleReturnReward,
    RiskAdjustedReward,
    create_stock_agent,
    create_trainer,
)
from quant.agents.base import TushareData


def example_database():
    """数据库使用示例"""
    print("=" * 50)
    print("1. 数据库操作示例")
    print("=" * 50)
    
    db = LocalDB()
    
    # 股票池操作
    db.add_to_pool("watch_list", ["000001.SZ", "600519.SH", "300750.SZ"])
    stocks = db.get_pool_stocks("watch_list")
    print(f"监控池股票: {stocks}")
    
    # 缓存操作
    db.cache_set("test_key", {"value": 123}, ttl_seconds=60)
    cached = db.cache_get("test_key")
    print(f"缓存测试: {cached}")
    
    db.close()


def example_ths_concept():
    """同花顺题材示例"""
    print("\n" + "=" * 50)
    print("2. 同花顺题材数据示例")
    print("=" * 50)
    
    ths = THSConcept()
    
    # 获取热门题材
    hot = ths.get_hot_concepts(limit=5)
    print("热门题材:")
    for c in hot[:3]:
        print(f"  - {c['concept_name']}: {c.get('change_pct', 0):.2f}%")
    
    # 搜索题材
    ai_concepts = ths.search_concept("人工智能")
    print(f"\n人工智能相关题材: {[c['concept_name'] for c in ai_concepts[:3]]}")


def example_ppo_training():
    """PPO训练示例"""
    print("\n" + "=" * 50)
    print("3. PPO 训练示例")
    print("=" * 50)
    
    # 生成模拟数据 (1000个时间步, 10个特征)
    np.random.seed(42)
    data = np.random.randn(1000, 10).astype(np.float32)
    # 添加收盘价作为最后一个特征
    data[:, -1] = np.cumsum(np.random.randn(1000) * 0.01) + 100
    
    # 创建环境
    env = TradingEnvironment(
        data=data,
        initial_capital=100000,
        transaction_cost=0.0003,
    )
    
    # 创建 Agent
    state_dim = env.observation_space
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=1,
        config={
            "actor_lr": 3e-4,
            "critic_lr": 1e-3,
            "gamma": 0.99,
            "clip_epsilon": 0.2,
            "ppo_epochs": 5,
            "batch_size": 32,
            "hidden_dim": 128,
            "value_coef": 0.5,
            "entropy_coef": 0.01,
        }
    )
    
    # 创建训练器
    trainer = PPOTrainer(
        agent=agent,
        env=env,
        reward_func=RiskAdjustedReward(),
        save_dir="./checkpoints",
    )
    
    # 快速训练演示
    print("开始训练 (5 episodes)...")
    rewards = trainer.train(num_episodes=5, log_interval=1)
    print(f"训练完成! 最终奖励: {rewards[-1]:.4f}")
    
    # 评估
    result = trainer.evaluate(num_episodes=3)
    print(f"评估结果: 平均奖励={result['mean_reward']:.4f}")


def example_custom_reward():
    """自定义奖励函数示例"""
    print("\n" + "=" * 50)
    print("4. 自定义奖励函数")
    print("=" * 50)
    
    class MyReward:
        """自定义奖励：收益 + 持仓奖励 + 回撤惩罚"""
        
        def __init__(self, position_weight: float = 0.1):
            self.position_weight = position_weight
        
        def calculate(
            self,
            portfolio_value: float,
            initial_capital: float,
            position: float,
            returns: float,
            max_drawdown: float,
        ) -> float:
            # 基础收益奖励
            reward = returns * 10
            
            # 持仓奖励（鼓励持仓）
            if position > 0:
                reward += self.position_weight
            
            # 回撤惩罚
            if max_drawdown > 0.1:
                reward -= max_drawdown * 2
            
            return reward
    
    reward_func = MyReward(position_weight=0.05)
    print("自定义奖励函数创建成功!")


if __name__ == "__main__":
    # 运行示例
    example_database()
    example_ths_concept()
    example_ppo_training()
    example_custom_reward()
    
    print("\n" + "=" * 50)
    print("所有示例完成!")
    print("=" * 50)
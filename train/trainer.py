"""
PPO 训练器
包含交易环境和奖励函数
"""
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json
from datetime import datetime

from quant.train.ppo_agent import PPOAgent, Transition, Trajectory, create_agent
from quant.train.config import (
    PPO_CONFIG, 
    ENV_CONFIG, 
    REWARD_CONFIG,
    INITIAL_CAPITAL,
    CHECKPOINT_DIR,
)


# ==================== 交易环境 ====================

class TradingEnvironment:
    """
    股票交易环境
    
    状态空间 (53维):
    - 价格类特征 (20维): OHLCV, 移动平均线, 布林带等
    - 技术指标 (15维): MACD, RSI, ATR 等
    - 持仓状态 (3维): 当前仓位, 持仓成本, 盈亏
    - 市场状态 (10维): 大盘指数, 市场情绪
    - 时间特征 (5维): 星期, 月份, 季度等
    
    动作空间 (4维):
    - action[0]: 仓位调整 (-1 ~ 1, 0=不变, -1=减仓, 1=加仓)
    - action[1]: 多空方向 (0 ~ 1, 0=空仓, 1=多头)
    - action[2]: 止损触发 (0 或 1)
    - action[3]: 止盈触发 (0 或 1)
    """
    
    def __init__(
        self,
        data: np.ndarray,           # [time_steps, features]
        initial_capital: float = INITIAL_CAPITAL,
        transaction_cost: float = None,
        slippage: float = None,
    ):
        """
        Args:
            data: 历史数据 [time_steps, state_dim]
            initial_capital: 初始资金
            transaction_cost: 交易手续费率
            slippage: 滑点
        """
        self.data = data
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost or ENV_CONFIG["transaction_cost"]
        self.slippage = slippage or ENV_CONFIG["slippage"]
        
        self.state_dim = data.shape[1] if len(data.shape) > 1 else ENV_CONFIG["state_dim"]
        self.action_dim = ENV_CONFIG["action_dim"]
        
        # 状态变量
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        self.position = 0          # 持仓数量（股数）
        self.cash = initial_capital
        self.portfolio_value = initial_capital
        
        # 追踪
        self.position_history = []
        self.portfolio_history = []
        self.trade_count = 0
        
        # 回撤追踪
        self.peak_value = initial_capital
        self.max_drawdown = 0
    
    def reset(self) -> np.ndarray:
        """重置环境，返回初始状态"""
        self.current_step = 0
        self.position = 0
        self.cash = self.initial_capital
        self.portfolio_value = self.initial_capital
        self.peak_value = self.initial_capital
        self.max_drawdown = 0
        
        self.position_history = [0]
        self.portfolio_history = [self.initial_capital]
        self.trade_count = 0
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.data[self.current_step]
    
    def _get_price(self) -> float:
        """获取当前价格（假设倒数第二个特征是收盘价）"""
        # 简化：假设第 4 个特征是收盘价 (OHLCV 中的 Close)
        return max(self.data[self.current_step][4], 0.01)
    
    def _calculate_returns(self) -> float:
        """计算当前收益率"""
        return (self.portfolio_value - self.initial_capital) / self.initial_capital
    
    def _calculate_drawdown(self) -> float:
        """计算当前回撤"""
        if self.portfolio_value > self.peak_value:
            self.peak_value = self.portfolio_value
        drawdown = (self.peak_value - self.portfolio_value) / self.peak_value
        self.max_drawdown = max(self.max_drawdown, drawdown)
        return drawdown
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作
        
        Args:
            action: 动作向量 (4,) 
                - action[0]: 仓位调整 (-1 ~ 1)
                - action[1]: 目标仓位 (0 ~ 1)
                - action[2]: 止损 (0/1)
                - action[3]: 止盈 (0/1)
                
        Returns:
            next_state: 下一状态
            reward: 奖励
            done: 是否结束
            info: 额外信息
        """
        current_price = self._get_price()
        
        # 解析动作
        position_delta = action[0]      # -1 ~ 1
        target_position_ratio = (action[1] + 1) / 2  # 0 ~ 1
        stop_loss = action[2] > 0
        take_profit = action[3] > 0
        
        # 计算目标持仓
        target_position_value = target_position_ratio * self.portfolio_value
        position_diff = target_position_value - self.position * current_price
        
        # 交易成本
        trade_value = abs(position_diff * current_price)
        cost = trade_value * self.transaction_cost
        slippage_cost = trade_value * self.slippage
        
        # 检查止损/止盈
        unrealized_pnl = (current_price * self.position - self.position * 
                         (self.initial_capital / 100))  # 简化：成本 = 1% 初始资金
        pnl_ratio = unrealized_pnl / self.initial_capital
        
        if stop_loss and pnl_ratio < -0.02:  # 止损 2%
            # 强制平仓
            position_diff = -self.position * current_price
            cost += abs(position_diff * current_price) * self.transaction_cost
            self.trade_count += 1
        
        if take_profit and pnl_ratio > 0.05:  # 止盈 5%
            # 强制平仓
            position_diff = -self.position * current_price
            cost += abs(position_diff * current_price) * self.transaction_cost
            self.trade_count += 1
        
        # 执行交易
        self.cash -= (cost + slippage_cost)
        
        if abs(position_diff) > 0.01:  # 有实际交易
            new_position = target_position_value / current_price
            self.position = new_position
            self.trade_count += 1
        
        # 更新组合价值
        self.portfolio_value = self.cash + self.position * current_price
        
        # 计算指标
        returns = self._calculate_returns()
        drawdown = self._calculate_drawdown()
        
        # 前进到下一步
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        # 记录
        self.position_history.append(self.position)
        self.portfolio_history.append(self.portfolio_value)
        
        # 返回信息
        info = {
            "portfolio_value": self.portfolio_value,
            "position": self.position,
            "position_ratio": target_position_ratio,
            "cash": self.cash,
            "cost": cost,
            "returns": returns,
            "drawdown": drawdown,
            "trade_count": self.trade_count,
            "price": current_price,
        }
        
        return self._get_state(), returns, done, info
    
    def get_info(self) -> Dict:
        """获取当前环境信息"""
        return {
            "step": self.current_step,
            "portfolio_value": self.portfolio_value,
            "position": self.position,
            "returns": self._calculate_returns(),
            "max_drawdown": self.max_drawdown,
            "trade_count": self.trade_count,
        }


# ==================== 奖励函数（对接 Sophia 的设计）====================

class RewardFunction:
    """奖励函数基类"""
    
    def calculate(
        self,
        returns: float,
        drawdown: float,
        position: float,
        trade_count: int,
        info: Dict,
    ) -> float:
        """计算奖励"""
        raise NotImplementedError


class SimpleReturnReward(RewardFunction):
    """简单收益率奖励"""
    
    def calculate(self, returns, drawdown, position, trade_count, info):
        return returns


class RiskAdjustedReward(RewardFunction):
    """
    风险调整奖励（对接 Sophia 的设计）
    
    奖励 = 收益率 - 回撤惩罚 - 交易惩罚
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or REWARD_CONFIG
        self.drawdown_penalty = self.config.get("drawdown_penalty", 2.0)
        self.trade_penalty = self.config.get("trade_penalty", 0.001)
        self.position_penalty = self.config.get("position_penalty", 0.0)
    
    def calculate(self, returns, drawdown, position, trade_count, info):
        # 基础收益奖励
        reward = returns * 100  # 放大收益
        
        # 回撤惩罚
        drawdown_penalty = -drawdown * self.drawdown_penalty * 100
        
        # 交易频繁惩罚
        trade_penalty = -trade_count * self.trade_penalty
        
        # 仓位惩罚（可选）
        position_penalty = -abs(position) * self.position_penalty if self.position_penalty > 0 else 0
        
        return reward + drawdown_penalty + trade_penalty + position_penalty


class SharpeReward(RewardFunction):
    """夏普比率奖励（短期收益最大化）"""
    
    def __init__(self, window: int = 20):
        self.window = window
        self.returns_history = []
        self.config = REWARD_CONFIG
    
    def calculate(self, returns, drawdown, position, trade_count, info):
        self.returns_history.append(returns)
        
        if len(self.returns_history) < self.window:
            return returns * 100
        
        # 计算最近 window 期的夏普比率
        recent = self.returns_history[-self.window:]
        mean_return = np.mean(recent) * 100
        std_return = np.std(recent) * 100 + 1e-8
        
        sharpe = mean_return / std_return
        
        # 加上回撤惩罚
        drawdown_penalty = -drawdown * self.config.get("drawdown_penalty", 2.0) * 100
        
        return sharpe + drawdown_penalty


def create_reward_function(reward_type: str = None) -> RewardFunction:
    """创建奖励函数"""
    reward_type = reward_type or REWARD_CONFIG.get("reward_type", "risk_adjusted")
    
    if reward_type == "simple":
        return SimpleReturnReward()
    elif reward_type == "sharpe":
        return SharpeReward(window=REWARD_CONFIG.get("sharpe_window", 20))
    elif reward_type == "risk_adjusted":
        return RiskAdjustedReward()
    else:
        return SimpleReturnReward()


# ==================== PPO 训练器 ====================

class PPOTrainer:
    """PPO 训练器"""
    
    def __init__(
        self,
        agent: PPOAgent = None,
        env: TradingEnvironment = None,
        data: np.ndarray = None,
        reward_func: RewardFunction = None,
        save_dir: str = None,
    ):
        """
        Args:
            agent: PPO 智能体（可选，自动创建）
            env: 交易环境（可选）
            data: 数据（可选，用于创建环境）
            reward_func: 奖励函数
            save_dir: 保存目录
        """
        # 创建 Agent
        if agent is None:
            self.agent = create_agent()
        else:
            self.agent = agent
        
        # 创建环境
        if env is None and data is not None:
            self.env = TradingEnvironment(data)
        else:
            self.env = env
        
        # 奖励函数
        self.reward_func = reward_func or create_reward_function()
        
        # 保存目录
        self.save_dir = Path(save_dir) if save_dir else CHECKPOINT_DIR
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练统计
        self.episode_rewards = []
        self.episode_returns = []
        self.episode_losses = []
        self.episode_infos = []
        
        self.best_reward = -float("inf")
        self.best_return = -float("inf")
        
        # 配置
        self.config = PPO_CONFIG
    
    def collect_trajectory(self, max_steps: int = None) -> Trajectory:
        """收集一条轨迹"""
        if max_steps is None:
            max_steps = self.config.get("max_steps", 1000)
        
        state = self.env.reset()
        
        trajectory = Trajectory(
            states=[],
            actions=[],
            rewards=[],
            dones=[],
            log_probs=[],
            values=[],
        )
        
        for _ in range(max_steps):
            # 选择动作
            action, log_prob, value = self.agent.select_action(state)
            
            # 执行动作
            next_state, base_reward, done, info = self.env.step(action)
            
            # 计算自定义奖励
            reward = self.reward_func.calculate(
                returns=info.get("returns", 0),
                drawdown=info.get("drawdown", 0),
                position=info.get("position_ratio", 0),
                trade_count=info.get("trade_count", 0),
                info=info,
            )
            
            # 存储
            trajectory.states.append(state)
            trajectory.actions.append(action)
            trajectory.rewards.append(reward)
            trajectory.dones.append(done)
            trajectory.log_probs.append(log_prob)
            trajectory.values.append(value)
            
            state = next_state
            
            if done:
                break
        
        return trajectory
    
    def train(
        self,
        num_episodes: int = None,
        update_interval: int = None,
        log_interval: int = None,
    ) -> Dict:
        """
        训练主循环
        
        Args:
            num_episodes: 训练轮数
            update_interval: 更新间隔
            log_interval: 日志间隔
            
        Returns:
            训练历史
        """
        num_episodes = num_episodes or self.config.get("num_episodes", 500)
        update_interval = update_interval or self.config.get("update_interval", 10)
        log_interval = log_interval or self.config.get("log_interval", 10)
        
        print(f"\n{'='*50}")
        print(f"开始 PPO 训练")
        print(f"{'='*50}")
        print(f"状态维度: {ENV_CONFIG['state_dim']}")
        print(f"动作维度: {ENV_CONFIG['action_dim']}")
        print(f"训练轮数: {num_episodes}")
        print(f"设备: {self.agent.device}")
        print(f"{'='*50}\n")
        
        for episode in range(num_episodes):
            # 收集轨迹
            trajectory = self.collect_trajectory()
            
            # 添加到经验池
            self.agent.buffer.push_trajectory(trajectory)
            
            # 计算轨迹统计
            total_reward = sum(trajectory.rewards)
            final_return = trajectory.rewards[-1] if trajectory.rewards else 0
            
            self.episode_rewards.append(total_reward)
            self.episode_returns.append(final_return)
            
            env_info = self.env.get_info()
            self.episode_infos.append(env_info)
            
            # PPO 更新
            min_buffer = self.config.get("min_buffer_size", 1000)
            if len(self.agent.buffer) >= min_buffer:
                # 准备批次数据
                batch = trajectory.to_tensors(self.agent.device)
                
                # 添加 old_log_probs 和 old_values
                batch["log_probs"] = trajectory.to_tensors(self.agent.device)["log_probs"]
                batch["old_values"] = torch.FloatTensor(trajectory.values).to(self.agent.device)
                batch["states"] = trajectory.to_tensors(self.agent.device)["states"]
                batch["actions"] = trajectory.to_tensors(self.agent.device)["actions"]
                batch["rewards"] = trajectory.to_tensors(self.agent.device)["rewards"]
                batch["dones"] = trajectory.to_tensors(self.agent.device)["dones"]
                
                # 修正：重新计算 batch
                batch_data = trajectory.to_tensors(self.agent.device)
                batch = {
                    "states": batch_data["states"],
                    "actions": batch_data["actions"],
                    "rewards": batch_data["rewards"],
                    "dones": batch_data["dones"],
                    "log_probs": torch.FloatTensor(trajectory.log_probs).to(self.agent.device),
                    "old_values": torch.FloatTensor(trajectory.values).to(self.agent.device),
                }
                
                losses = self.agent.update(batch)
                self.episode_losses.append(losses)
            
            # 日志
            if (episode + 1) % log_interval == 0:
                recent_rewards = self.episode_rewards[-log_interval:]
                recent_returns = self.episode_returns[-log_interval:]
                avg_reward = np.mean(recent_rewards)
                avg_return = np.mean(recent_returns)
                
                # 获取最新 info
                latest_info = self.episode_infos[-1] if self.episode_infos else {}
                
                print(f"Episode {episode+1}/{num_episodes} | "
                      f"Avg Reward: {avg_reward:8.2f} | "
                      f"Avg Return: {avg_return:8.4f} | "
                      f"Value: {latest_info.get('portfolio_value', 0):10.2f} | "
                      f"Trades: {latest_info.get('trade_count', 0)} | "
                      f"Buffer: {len(self.agent.buffer)}")
                
                # 保存最佳模型（基于收益）
                if avg_return > self.best_return:
                    self.best_return = avg_return
                    self.best_reward = avg_reward
                    self.save("best_model.pt")
                    print(f"  -> 🔥 保存最佳模型! Return: {self.best_return:.4f}")
            
            # 定期保存
            if (episode + 1) % (update_interval * 10) == 0:
                self.save(f"model_ep{episode+1}.pt")
        
        # 最终保存
        self.save("final_model.pt")
        
        print(f"\n{'='*50}")
        print(f"训练完成!")
        print(f"最佳收益: {self.best_return:.4f}")
        print(f"最佳奖励: {self.best_reward:.4f}")
        print(f"{'='*50}\n")
        
        return {
            "episode_rewards": self.episode_rewards,
            "episode_returns": self.episode_returns,
            "best_return": self.best_return,
            "best_reward": self.best_reward,
        }
    
    def evaluate(
        self, 
        num_episodes: int = 10,
        render: bool = False,
        deterministic: bool = True,
    ) -> Dict:
        """
        评估智能体
        
        Args:
            num_episodes: 评估轮数
            render: 是否打印详细信息
            deterministic: 是否使用确定性策略
            
        Returns:
            评估结果
        """
        eval_rewards = []
        eval_returns = []
        eval_values = []
        eval_trades = []
        
        print(f"\n评估 {num_episodes} 轮...")
        
        for ep in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0
            episode_return = 0
            done = False
            
            while not done:
                action, _, _ = self.agent.select_action(state, deterministic=deterministic)
                state, reward, done, info = self.env.step(action)
                
                episode_reward += reward
                episode_return += info.get("returns", 0)
            
            eval_rewards.append(episode_reward)
            eval_returns.append(episode_return)
            eval_values.append(info.get("portfolio_value", 0))
            eval_trades.append(info.get("trade_count", 0))
            
            if render:
                print(f"  Episode {ep+1}: Reward={episode_reward:.2f}, "
                      f"Return={episode_return:.4f}, "
                      f"Value={info.get('portfolio_value', 0):.2f}")
        
        result = {
            "mean_reward": np.mean(eval_rewards),
            "std_reward": np.std(eval_rewards),
            "mean_return": np.mean(eval_returns),
            "std_return": np.std(eval_returns),
            "mean_final_value": np.mean(eval_values),
            "mean_trades": np.mean(eval_trades),
        }
        
        print(f"\n评估结果:")
        print(f"  平均奖励: {result['mean_reward']:.2f} ± {result['std_reward']:.2f}")
        print(f"  平均收益: {result['mean_return']:.4f} ± {result['std_return']:.4f}")
        print(f"  平均资金: {result['mean_final_value']:.2f}")
        print(f"  平均交易: {result['mean_trades']:.1f} 次")
        
        return result
    
    def save(self, filename: str):
        """保存模型"""
        path = self.save_dir / filename
        self.agent.save(str(path))
    
    def load(self, filename: str):
        """加载模型"""
        path = self.save_dir / filename
        self.agent.load(str(path))


# ==================== 分钟线择时预留接口 ====================

class MinuteTradingEnvironment(TradingEnvironment):
    """
    分钟线交易环境（预留接口）
    
    为后续分钟线择时 Agent 预留
    """
    
    def __init__(self, *args, timeframe: str = "5m", **kwargs):
        super().__init__(*args, **kwargs)
        self.timeframe = timeframe
        # TODO: 添加分钟线特有的特征处理
    
    def _add_minute_features(self, state: np.ndarray) -> np.ndarray:
        """添加分钟线特有特征"""
        # TODO: 实现分钟线特征工程
        # - 更短周期的技术指标
        # - 订单流特征
        # - 成交量分布
        return state


# ==================== 工厂函数 ====================

def create_trainer(
    data: np.ndarray,
    reward_type: str = None,
    save_dir: str = None,
    agent: PPOAgent = None,
) -> PPOTrainer:
    """创建训练器"""
    reward_func = create_reward_function(reward_type)
    return PPOTrainer(
        agent=agent,
        data=data,
        reward_func=reward_func,
        save_dir=save_dir,
    )


def run_training(
    data: np.ndarray,
    num_episodes: int = None,
    reward_type: str = None,
    save_dir: str = None,
) -> Tuple[PPOAgent, Dict]:
    """
    一键训练
    
    Args:
        data: 训练数据
        num_episodes: 训练轮数
        reward_type: 奖励类型
        save_dir: 保存目录
        
    Returns:
        (训练好的 Agent, 训练历史)
    """
    trainer = create_trainer(
        data=data,
        reward_type=reward_type,
        save_dir=save_dir,
    )
    
    history = trainer.train(num_episodes=num_episodes)
    
    return trainer.agent, history
"""
PPO 训练框架
包含 Actor-Critic 网络结构和 PPO 更新逻辑
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Callable, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import random
from collections import deque
import json
from pathlib import Path

from quant.config import PPO_CONFIG, INITIAL_CAPITAL


# ==================== 网络结构 ====================

class ActorNetwork(nn.Module):
    """Actor 网络 - 输出动作均值和标准差"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        
        # 动作均值
        self.mean_layer = nn.Linear(hidden_dim // 2, action_dim)
        # 动作标准差（对数方差，保证为正）
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.net(state)
        mean = self.mean_layer(x)
        # 限制 log_std 的范围，防止方差过大或过小
        log_std = torch.clamp(self.log_std, -20, 2)
        std = torch.exp(log_std)
        return mean, std


class CriticNetwork(nn.Module):
    """Critic 网络 - 评估状态价值"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


# ==================== 经验回放 ====================

@dataclass
class Transition:
    """单步经验"""
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, transition: Transition):
        self.buffer.append(transition)
    
    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self):
        return len(self.buffer)


# ==================== PPO Agent ====================

class PPOAgent:
    """PPO 强化学习智能体"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Optional[Dict] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.config = config or PPO_CONFIG
        self.device = torch.device(device)
        
        # 网络
        self.actor = ActorNetwork(state_dim, action_dim, self.config["hidden_dim"]).to(self.device)
        self.critic = CriticNetwork(state_dim, self.config["hidden_dim"]).to(self.device)
        
        # 优化器
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=self.config["actor_lr"]
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=self.config["critic_lr"]
        )
        
        # 经验缓冲区（用于收集轨迹）
        self.buffer = ReplayBuffer(capacity=100000)
        
        # 统计
        self.training_step = 0
        self.episode_count = 0
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float]:
        """
        根据状态选择动作
        返回: (动作, log_prob)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            mean, std = self.actor(state_tensor)
            
            if deterministic:
                action = mean.cpu().numpy()[0]
                log_prob = 0.0
            else:
                dist = Normal(mean, std)
                action = dist.sample().cpu().numpy()[0]
                log_prob = dist.log_prob(action).sum().item()
        
        # 裁剪动作到合理范围
        action = np.clip(action, -1, 1)
        
        return action, log_prob
    
    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估给定状态-动作对的价值
        返回: (values, log_probs, entropy)
        """
        mean, std = self.actor(states)
        dist = Normal(mean, std)
        
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()
        values = self.critic(states).squeeze(-1)
        
        return values, log_probs, entropy
    
    def update(self, batch: List[Transition]) -> Dict[str, float]:
        """
        PPO 更新
        """
        if len(batch) < self.config["batch_size"]:
            return {}
        
        # 转换为张量
        states = torch.FloatTensor([t.state for t in batch]).to(self.device)
        actions = torch.FloatTensor([t.action for t in batch]).to(self.device)
        rewards = torch.FloatTensor([t.reward for t in batch]).to(self.device)
        next_states = torch.FloatTensor([t.next_state for t in batch]).to(self.device)
        dones = torch.FloatTensor([t.done for t in batch]).to(self.device)
        
        # 计算GAE
        with torch.no_grad():
            values_next = self.critic(next_states).squeeze(-1)
            values = self.critic(states).squeeze(-1)
            
            # TD目标
            td_targets = rewards + self.config["gamma"] * values_next * (1 - dones)
            advantages = td_targets - values
        
        # 归一化 advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 多次更新 (PPO Epochs)
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        
        batch_size = self.config["batch_size"]
        indices = torch.randperm(len(batch))
        
        for _ in range(self.config["ppo_epochs"]):
            # 打乱数据
            for start in range(0, len(batch), batch_size):
                end = min(start + batch_size, len(batch))
                idx = indices[start:end]
                
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_advantages = advantages[idx]
                batch_targets = td_targets[idx]
                
                # 计算新旧策略的概率比
                values, log_probs, entropy = self.evaluate_actions(batch_states, batch_actions)
                
                # 重要性采样比率
                ratio = torch.exp(log_probs)  # 简化的比率
                
                # PPO 裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config["clip_epsilon"],
                    1 + self.config["clip_epsilon"]
                ) * batch_advantages
                
                # Actor 损失 (最小化)
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Critic 损失 (MSE)
                critic_loss = nn.MSELoss()(values, batch_targets)
                
                # 熵奖励（鼓励探索）
                entropy_loss = -entropy * self.config["entropy_coef"]
                
                # 总损失
                loss = actor_loss + self.config["value_coef"] * critic_loss + entropy_loss
                
                # 更新
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
        
        self.training_step += 1
        
        return {
            "actor_loss": total_actor_loss / (self.config["ppo_epochs"] * len(batch) // batch_size),
            "critic_loss": total_critic_loss / (self.config["ppo_epochs"] * len(batch) // batch_size),
            "entropy": total_entropy / (self.config["ppo_epochs"] * len(batch) // batch_size),
            "mean_reward": rewards.mean().item(),
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "training_step": self.training_step,
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.training_step = checkpoint["training_step"]


# ==================== 交易环境 ====================

class TradingEnvironment:
    """交易环境基类"""
    
    def __init__(
        self,
        data: np.ndarray,      # [time_steps, features]
        initial_capital: float = INITIAL_CAPITAL,
        transaction_cost: float = 0.0003,
    ):
        self.data = data
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        self.position = 0      # 持仓数量
        self.cash = initial_capital
        self.portfolio_value = initial_capital
        
        self.action_space = 1  # 仓位比例 (-1 ~ 1)
        self.observation_space = data.shape[1] if len(data.shape) > 1 else 1
    
    def reset(self) -> np.ndarray:
        """重置环境"""
        self.current_step = 0
        self.position = 0
        self.cash = self.initial_capital
        self.portfolio_value = self.initial_capital
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.data[self.current_step]
    
    def _get_price(self) -> float:
        """获取当前价格（假设最后一个特征是收盘价）"""
        return self.data[self.current_step][-1]  # 简化：假设收盘价在最后
    
    def step(self, action: float) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作
        action: 目标仓位比例 (-1 ~ 1)
        """
        # 将动作映射到实际仓位
        target_position = action * self.initial_capital
        
        current_price = self._get_price()
        
        # 计算交易成本
        position_diff = target_position - self.position
        trade_value = abs(position_diff * current_price)
        cost = trade_value * self.transaction_cost
        
        # 更新持仓
        self.position = target_position
        self.cash -= cost
        
        # 计算组合价值
        self.portfolio_value = self.cash + self.position * current_price
        
        # 计算奖励（收益率）
        reward = (self.portfolio_value - self.initial_capital) / self.initial_capital
        
        # 前进到下一步
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        return self._get_state(), reward, done, {
            "portfolio_value": self.portfolio_value,
            "position": self.position,
            "cost": cost,
        }


# ==================== 自定义 Reward Function ====================

class RewardFunction:
    """自定义奖励函数基类"""
    
    def calculate(
        self,
        portfolio_value: float,
        initial_capital: float,
        position: float,
        returns: float,
        max_drawdown: float,
    ) -> float:
        """计算奖励"""
        raise NotImplementedError


class SimpleReturnReward(RewardFunction):
    """简单收益率奖励"""
    
    def calculate(self, portfolio_value, initial_capital, position, returns, max_drawdown):
        return returns


class SharpeReward(RewardFunction):
    """夏普比率奖励"""
    
    def __init__(self, window: int = 20):
        self.window = window
        self.returns_history = []
    
    def calculate(self, portfolio_value, initial_capital, position, returns, max_drawdown):
        self.returns_history.append(returns)
        if len(self.returns_history) < self.window:
            return returns
        
        recent = self.returns_history[-self.window:]
        mean_return = np.mean(recent)
        std_return = np.std(recent) + 1e-8
        
        return mean_return / std_return * np.sqrt(252)  # 年化夏普


class RiskAdjustedReward(RewardFunction):
    """风险调整奖励（考虑回撤）"""
    
    def calculate(self, portfolio_value, initial_capital, position, returns, max_drawdown):
        # 基础收益 + 惩罚回撤
        base_reward = returns
        drawdown_penalty = -max_drawdown * 2  # 回撤惩罚
        return base_reward + drawdown_penalty


# ==================== PPO 训练器 ====================

class PPOTrainer:
    """PPO 训练器"""
    
    def __init__(
        self,
        agent: PPOAgent,
        env: TradingEnvironment,
        reward_func: Optional[RewardFunction] = None,
        save_dir: str = "./checkpoints",
        mlflow_tracking: bool = False,
        experiment_name: str = None,
        run_name: str = None,
    ):
        self.agent = agent
        self.env = env
        self.reward_func = reward_func or SimpleReturnReward()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # MLflow 跟踪配置
        self.mlflow_tracking = mlflow_tracking
        self.experiment_name = experiment_name
        self.run_name = run_name or f"ppo_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 训练统计
        self.episode_rewards = []
        self.episode_losses = []
        self.best_reward = -float("inf")
        
        # 轨迹收集
        self.current_trajectory = []
        
        # 初始化 MLflow
        if self.mlflow_tracking:
            self._init_mlflow()
    
    def _init_mlflow(self):
        """初始化 MLflow"""
        try:
            from quant.mlflow_tracking import init_mlflow, start_run
            
            if self.experiment_name:
                init_mlflow(self.experiment_name)
        except ImportError:
            self.mlflow_tracking = False
            print("Warning: MLflow 未安装，训练过程将不记录到 MLflow")
    
    def _log_to_mlflow(self, episode: int, metrics: Dict):
        """记录指标到 MLflow"""
        if not self.mlflow_tracking:
            return
            
        try:
            from quant.mlflow_tracking import log_metrics, log_params
            
            # 实时记录指标
            log_metrics(metrics, step=episode)
            
            # 记录训练配置
            if episode == 0:
                log_params({
                    "actor_lr": self.agent.config.get("actor_lr"),
                    "critic_lr": self.agent.config.get("critic_lr"),
                    "gamma": self.agent.config.get("gamma"),
                    "batch_size": self.agent.config.get("batch_size"),
                    "ppo_epochs": self.agent.config.get("ppo_epochs"),
                    "hidden_dim": self.agent.config.get("hidden_dim"),
                })
        except Exception as e:
            print(f"MLflow logging error: {e}")
    
    def collect_trajectory(self, max_steps: int = 1000) -> List[Transition]:
        """收集一条轨迹"""
        state = self.env.reset()
        trajectory = []
        
        for _ in range(max_steps):
            # 选择动作
            action, _ = self.agent.select_action(state)
            
            # 执行动作
            next_state, reward, done, info = self.env.step(action[0] if len(action) > 1 else action)
            
            # 存储转换
            trajectory.append(Transition(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
            ))
            
            state = next_state
            
            if done:
                break
        
        return trajectory
    
    def train(
        self,
        num_episodes: int = 1000,
        update_interval: int = 10,
        log_interval: int = 10,
    ):
        """训练主循环"""
        print(f"开始训练 | Episodes: {num_episodes} | Device: {self.agent.device}")
        
        # 开始 MLflow Run
        mlflow_run = None
        if self.mlflow_tracking:
            try:
                from quant.mlflow_tracking import start_run as mlflow_start_run
                mlflow_run = mlflow_start_run(run_name=self.run_name)
            except Exception as e:
                print(f"MLflow start run error: {e}")
        
        try:
            for episode in range(num_episodes):
                # 收集轨迹
                trajectory = self.collect_trajectory()
                
                # 添加到经验池
                for t in trajectory:
                    self.agent.buffer.push(t)
                
                # 计算总奖励
                total_reward = sum(t.reward for t in trajectory)
                self.episode_rewards.append(total_reward)
                
                # PPO 更新
                if len(self.agent.buffer) >= self.agent.config["batch_size"]:
                    batch = self.agent.buffer.sample(self.agent.config["batch_size"])
                    losses = self.agent.update(batch)
                    self.episode_losses.append(losses)
                
                # MLflow 记录
                if self.mlflow_tracking and episode % log_interval == 0:
                    avg_reward = np.mean(self.episode_rewards[-log_interval:]) if len(self.episode_rewards) >= log_interval else total_reward
                    self._log_to_mlflow(episode, {
                        "episode_reward": total_reward,
                        "avg_reward": avg_reward,
                        "buffer_size": len(self.agent.buffer),
                        "training_step": self.agent.training_step,
                    })
                
                # 日志
                if (episode + 1) % log_interval == 0:
                    avg_reward = np.mean(self.episode_rewards[-log_interval:])
                    loss_info = ""
                    if self.episode_losses:
                        last_loss = self.episode_losses[-1]
                        loss_info = f" | Actor: {last_loss.get('actor_loss', 0):.4f} | Critic: {last_loss.get('critic_loss', 0):.4f}"
                    
                    print(f"Episode {episode+1}/{num_episodes} | "
                          f"Avg Reward: {avg_reward:.4f} | "
                          f"Buffer: {len(self.agent.buffer)}"
                          f"{loss_info}")
                    
                    # 记录到 MLflow
                    if self.mlflow_tracking:
                        self._log_to_mlflow(episode, {
                            "avg_reward": avg_reward,
                            "actor_loss": last_loss.get("actor_loss", 0) if self.episode_losses else 0,
                            "critic_loss": last_loss.get("critic_loss", 0) if self.episode_losses else 0,
                            "entropy": last_loss.get("entropy", 0) if self.episode_losses else 0,
                        })
                    
                    # 保存最佳模型
                    if avg_reward > self.best_reward:
                        self.best_reward = avg_reward
                        self.agent.save(str(self.save_dir / "best_model.pt"))
                        print(f"  -> 保存最佳模型! Reward: {self.best_reward:.4f}")
                        
                        # 记录最佳模型到 MLflow
                        if self.mlflow_tracking:
                            try:
                                from quant.mlflow_tracking import log_artifact, log_metric
                                log_artifact(str(self.save_dir / "best_model.pt"))
                                log_metric("best_reward", self.best_reward)
                            except Exception:
                                pass
                
                # 定期保存
                if (episode + 1) % (update_interval * 10) == 0:
                    self.agent.save(str(self.save_dir / f"model_ep{episode+1}.pt"))
            
            # 最终保存
            self.agent.save(str(self.save_dir / "final_model.pt"))
            print(f"训练完成! 最佳奖励: {self.best_reward:.4f}")
            
            # 记录训练完成信息
            if self.mlflow_tracking:
                try:
                    from quant.mlflow_tracking import log_metrics, end_run
                    log_metrics({
                        "final_best_reward": self.best_reward,
                        "total_episodes": num_episodes,
                        "total_buffer_size": len(self.agent.buffer),
                    })
                    end_run()
                except Exception:
                    pass
        
        finally:
            if mlflow_run and self.mlflow_tracking:
                try:
                    from quant.mlflow_tracking import end_run
                    end_run()
                except Exception:
                    pass
        
        return self.episode_rewards
    
    def evaluate(self, num_episodes: int = 10, render: bool = False) -> Dict:
        """评估智能体"""
        eval_rewards = []
        eval_values = []
        
        for _ in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action, _ = self.agent.select_action(state, deterministic=True)
                state, reward, done, info = self.env.step(action[0] if len(action) > 1 else action)
                episode_reward += reward
                
                if render:
                    print(f"State: {state[-5:]} | Action: {action} | Reward: {reward:.4f}")
            
            eval_rewards.append(episode_reward)
            eval_values.append(info.get("portfolio_value", 0))
        
        return {
            "mean_reward": np.mean(eval_rewards),
            "std_reward": np.std(eval_rewards),
            "mean_final_value": np.mean(eval_values),
        }


# ==================== 工厂函数 ====================

def create_stock_agent(
    state_dim: int,
    action_dim: int = 1,
    config: Optional[Dict] = None,
) -> PPOAgent:
    """创建股票交易 Agent"""
    return PPOAgent(state_dim, action_dim, config)


def create_trainer(
    agent: PPOAgent,
    data: np.ndarray,
    reward_func: Optional[RewardFunction] = None,
    save_dir: str = "./checkpoints",
) -> PPOTrainer:
    """创建训练器"""
    env = TradingEnvironment(data)
    return PPOTrainer(agent, env, reward_func, save_dir)
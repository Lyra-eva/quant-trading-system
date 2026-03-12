"""
PPO 智能体
包含 Actor-Critic 网络和 PPO 更新逻辑
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import random
from collections import deque

from quant.train.config import PPO_CONFIG, ENV_CONFIG, NETWORK_CONFIG, DEVICE_CONFIG


# ==================== 网络结构 ====================

class ActorNetwork(nn.Module):
    """
    Actor 网络 - 输出动作概率分布
    支持离散动作（Categorical）和连续动作（Gaussian）
    """
    
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int,
        hidden_dims: List[int] = None,
        action_type: str = "discrete",  # "discrete" or "continuous"
    ):
        super().__init__()
        
        hidden_dims = hidden_dims or NETWORK_CONFIG["actor"]["hidden_dims"]
        self.action_type = action_type
        
        # 构建 MLP
        layers = []
        input_dim = state_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, h_dim),
                nn.ReLU(),
            ])
            input_dim = h_dim
        
        self.net = nn.Sequential(*layers)
        
        if action_type == "discrete":
            # 离散动作：输出每个动作的 logit
            self.action_head = nn.Linear(input_dim, action_dim)
        else:
            # 连续动作：输出均值和标准差
            self.mean_layer = nn.Linear(input_dim, action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播，返回 (action_logits 或 mean, std 或 probs)"""
        x = self.net(state)
        
        if self.action_type == "discrete":
            logits = self.action_head(x)
            probs = torch.softmax(logits, dim=-1)
            return probs, logits
        else:
            mean = torch.tanh(self.mean_layer(x))  # 限制到 [-1, 1]
            log_std = torch.clamp(self.log_std, -20, 2)
            std = torch.exp(log_std)
            return mean, std
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取动作及 log_prob"""
        if self.action_type == "discrete":
            probs, _ = self.forward(state)
            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                dist = Categorical(probs)
                action = dist.sample()
            log_prob = dist.log_prob(action)
            return action, log_prob
        else:
            mean, std = self.forward(state)
            dist = Normal(mean, std)
            if deterministic:
                action = torch.tanh(mean)  # 使用均值
            else:
                action = dist.sample()
                action = torch.tanh(action)  # 裁剪到 [-1, 1]
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob


class CriticNetwork(nn.Module):
    """
    Critic 网络 - 评估状态价值 V(s)
    """
    
    def __init__(
        self, 
        state_dim: int,
        hidden_dims: List[int] = None,
    ):
        super().__init__()
        
        hidden_dims = hidden_dims or NETWORK_CONFIG["critic"]["hidden_dims"]
        
        layers = []
        input_dim = state_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, h_dim),
                nn.ReLU(),
            ])
            input_dim = h_dim
        
        layers.append(nn.Linear(input_dim, 1))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


# ==================== 经验数据结构 ====================

@dataclass
class Transition:
    """单步经验"""
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool
    log_prob: float = 0.0
    value: float = 0.0


@dataclass
class Trajectory:
    """完整轨迹"""
    states: List[np.ndarray]
    actions: List[np.ndarray]
    rewards: List[float]
    dones: List[bool]
    log_probs: List[float]
    values: List[float]
    
    def to_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        """转换为张量"""
        return {
            "states": torch.FloatTensor(np.array(self.states)).to(device),
            "actions": torch.FloatTensor(np.array(self.actions)).to(device),
            "rewards": torch.FloatTensor(self.rewards).to(device),
            "dones": torch.FloatTensor(self.dones).to(device),
            "log_probs": torch.FloatTensor(self.log_probs).to(device),
            "values": torch.FloatTensor(self.values).to(device),
        }


# ==================== 经验回放 ====================

class ReplayBuffer:
    """经验回放缓冲区（用于收集轨迹）"""
    
    def __init__(self, capacity: int = None):
        capacity = capacity or PPO_CONFIG["buffer_size"]
        self.buffer = deque(maxlen=capacity)
    
    def push(self, transition: Transition):
        self.buffer.append(transition)
    
    def push_trajectory(self, trajectory: Trajectory):
        """将轨迹拆分为转换存入"""
        for i in range(len(trajectory.states)):
            self.buffer.append(Transition(
                state=trajectory.states[i],
                action=trajectory.actions[i],
                reward=trajectory.rewards[i],
                next_state=trajectory.states[i+1] if i+1 < len(trajectory.states) else trajectory.states[-1],
                done=trajectory.dones[i],
                log_prob=trajectory.log_probs[i],
                value=trajectory.values[i],
            ))
    
    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self):
        return len(self.buffer)


# ==================== PPO Agent ====================

class PPOAgent:
    """
    PPO 强化学习智能体
    
    动作空间（4维）:
    - action[0]: 仓位调整 (-1~1, -1=清仓, 1=满仓)
    - action[1]: 仓位方向 (0=空, 1=多)  
    - action[2]: 止损触发 (0=不, 1=是)
    - action[3]: 止盈触发 (0=不, 1=是)
    """
    
    def __init__(
        self,
        state_dim: int = None,
        action_dim: int = None,
        config: Dict = None,
        device: str = None,
    ):
        # 配置
        self.config = config or PPO_CONFIG
        state_dim = state_dim or ENV_CONFIG["state_dim"]
        action_dim = action_dim or ENV_CONFIG["action_dim"]
        
        self.device = torch.device(
            device or DEVICE_CONFIG["device"] 
            if torch.cuda.is_available() else "cpu"
        )
        
        # 网络
        self.actor = ActorNetwork(
            state_dim, 
            action_dim,
            action_type="continuous"
        ).to(self.device)
        
        self.critic = CriticNetwork(state_dim).to(self.device)
        
        # 优化器
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), 
            lr=self.config["actor_lr"]
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), 
            lr=self.config["critic_lr"]
        )
        
        # 经验缓冲区
        self.buffer = ReplayBuffer()
        
        # 统计
        self.training_step = 0
        self.episode_count = 0
        
        # 用于 GAE 计算
        self.gamma = self.config["gamma"]
        self.gae_lambda = self.config["gae_lambda"]
    
    def select_action(
        self, 
        state: np.ndarray, 
        deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        根据状态选择动作
        
        Args:
            state: 状态向量 (state_dim,)
            deterministic: 是否使用确定性策略（用于评估）
            
        Returns:
            action: 动作向量 (action_dim,)
            log_prob: log 概率
            value: 状态价值
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            value = self.critic(state_tensor).item()
        
        action, log_prob = self.actor.get_action(state_tensor, deterministic)
        
        action = action.cpu().numpy()[0]
        log_prob = log_prob.item()
        
        # 裁剪动作到 [-1, 1]
        action = np.clip(action, -1, 1)
        
        return action, log_prob, value
    
    def evaluate_actions(
        self, 
        states: torch.Tensor, 
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估给定状态-动作对的价值
        
        Returns:
            values: 状态价值
            log_probs: log 概率
            entropy: 熵
        """
        values = self.critic(states)
        
        mean, std = self.actor(states)
        
        # 连续动作
        dist = Normal(mean, std)
        
        # 注意：actions 可能被 tanh 裁剪过，需要计算修正的 log_prob
        # 简化版本：直接计算
        raw_actions = actions  # 假设输入已经是裁剪后的
        log_probs = dist.log_prob(raw_actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()
        
        return values.squeeze(-1), log_probs, entropy
    
    def compute_gae(
        self, 
        rewards: torch.Tensor, 
        values: torch.Tensor, 
        dones: torch.Tensor,
        next_values: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算 GAE (Generalized Advantage Estimation)
        
        Returns:
            advantages: 优势估计
            returns: 回报（用于 Critic 训练）
        """
        batch_size = len(rewards)
        
        if next_values is None:
            next_values = torch.zeros_like(values)
        
        advantages = torch.zeros(batch_size)
        gae = 0
        
        # 反向计算 GAE
        for t in reversed(range(batch_size)):
            if t == batch_size - 1:
                next_value = 0  # 终止状态
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        PPO 更新
        
        Args:
            batch: 包含 states, actions, rewards, dones, old_log_probs, old_values
            
        Returns:
            losses: 各种损失统计
        """
        states = batch["states"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        dones = batch["dones"]
        old_log_probs = batch["log_probs"]
        old_values = batch["values"]
        
        # 计算 GAE
        with torch.no_grad():
            values = self.critic(states).squeeze(-1)
            _, next_values = values[1:], values[-1]
            advantages, returns = self.compute_gae(rewards, old_values, dones, next_values)
        
        # 归一化 advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 多次更新 (PPO Epochs)
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        update_count = 0
        
        batch_size = self.config["batch_size"]
        indices = torch.randperm(len(states))
        
        for epoch in range(self.config["ppo_epochs"]):
            # 打乱数据
            for start in range(0, len(states), batch_size):
                end = min(start + batch_size, len(states))
                idx = indices[start:end]
                
                if len(idx) < 4:  # 太小跳过
                    continue
                
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_advantages = advantages[idx]
                batch_returns = returns[idx]
                batch_old_log_probs = old_log_probs[idx]
                
                # 计算当前策略的概率
                values, log_probs, entropy = self.evaluate_actions(batch_states, batch_actions)
                
                # 重要性采样比率
                ratio = torch.exp(log_probs - batch_old_log_probs)
                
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
                critic_loss = nn.MSELoss()(values, batch_returns)
                
                # 熵奖励（鼓励探索）
                entropy_loss = -entropy * self.config["entropy_coef"]
                
                # 总损失
                loss = actor_loss + self.config["value_coef"] * critic_loss + entropy_loss
                
                # 更新
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), 
                    self.config["max_grad_norm"]
                )
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 
                    self.config["max_grad_norm"]
                )
                
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                update_count += 1
        
        self.training_step += 1
        
        if update_count == 0:
            update_count = 1
        
        return {
            "actor_loss": total_actor_loss / update_count,
            "critic_loss": total_critic_loss / update_count,
            "entropy": total_entropy / update_count,
            "mean_reward": rewards.mean().item(),
            "mean_advantage": advantages.mean().item(),
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "training_step": self.training_step,
            "episode_count": self.episode_count,
            "config": self.config,
        }, path)
        print(f"模型已保存: {path}")
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.training_step = checkpoint.get("training_step", 0)
        self.episode_count = checkpoint.get("episode_count", 0)
        print(f"模型已加载: {path}")


# ==================== 工厂函数 ====================

def create_agent(
    state_dim: int = None,
    action_dim: int = None,
    config: Dict = None,
    device: str = None,
) -> PPOAgent:
    """创建 PPO Agent"""
    return PPOAgent(
        state_dim=state_dim or ENV_CONFIG["state_dim"],
        action_dim=action_dim or ENV_CONFIG["action_dim"],
        config=config,
        device=device,
    )
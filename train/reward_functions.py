"""
Reward 函数对比方案
用于 PPO 训练的 reward function 选择

方案 A: 简单收益 - 只关注收益率
方案 B: 风险调整收益 - 考虑夏普比率和回撤惩罚
方案 C: 高波动收益（激进）- 放大收益，关注交易频率惩罚
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class RewardScheme(Enum):
    """Reward 方案枚举"""
    SCHEME_A_SIMPLE = "scheme_a_simple"        # 简单收益
    SCHEME_B_RISK_ADJUSTED = "scheme_b_risk"   # 风险调整收益
    SCHEME_C_AGGRESSIVE = "scheme_c_aggressive"  # 激进高波动


@dataclass
class RewardConfig:
    """Reward 函数配置"""
    # 方案 A 配置
    scale_factor: float = 100.0  # 收益缩放因子
    
    # 方案 B 配置
    return_weight: float = 10.0
    sharpe_weight: float = 5.0
    drawdown_penalty_weight: float = 2.0
    
    # 方案 C 配置
    aggressive_return_weight: float = 20.0
    volume_penalty_weight: float = 0.1
    trade_frequency_penalty_weight: float = 0.5
    
    # 通用配置
    max_drawdown_limit: float = 0.3  # 最大允许回撤


@dataclass
class RewardState:
    """Reward 计算所需的状态"""
    name: str = ""  # 场景名称（可选）
    portfolio_value: float = 0.0
    initial_capital: float = 100000.0
    position: float = 0.0  # 当前持仓比例 (-1 ~ 1)
    returns: float = 0.0  # 当前收益率
    max_drawdown: float = 0.0  # 最大回撤
    sharpe_ratio: float = 0.0  # 夏普比率
    trade_count: int = 0  # 交易次数
    volume: float = 0.0  # 成交量/交易量
    price_volatility: float = 0.0  # 价格波动率
    
    # 历史数据（用于滑动窗口计算）
    returns_history: List[float] = field(default_factory=list)
    portfolio_history: List[float] = field(default_factory=list)


class BaseRewardFunction:
    """Reward 函数基类"""
    
    def __init__(self, config: Optional[RewardConfig] = None):
        self.config = config or RewardConfig()
        self.state = RewardState()
    
    def calculate(self, state: RewardState) -> float:
        """计算 reward - 子类实现"""
        raise NotImplementedError
    
    def reset(self):
        """重置状态"""
        self.state = RewardState()
    
    def update_state(self, **kwargs):
        """更新状态"""
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)


# ==================== 方案 A: 简单收益 ====================

class SimpleReturnReward(BaseRewardFunction):
    """
    方案 A：简单收益
    
    reward = portfolio_return * 100
    
    特点：
    - 只关注收益率，无风险惩罚
    - 简单直接，易于优化
    - 可能导致过度交易或高风险持仓
    """
    
    def calculate(self, state: RewardState) -> float:
        """
        计算简单收益率 reward
        
        Args:
            state: 当前状态
            
        Returns:
            reward: 缩放后的收益率
        """
        return state.returns * self.config.scale_factor
    
    def __repr__(self):
        return f"SimpleReturnReward(scale={self.config.scale_factor})"


# ==================== 方案 B: 风险调整收益 ====================

class RiskAdjustedReward(BaseRewardFunction):
    """
    方案 B：风险调整收益
    
    reward = return * 10 + sharpe * 5 - drawdown_penalty * 2
    
    特点：
    - 综合考虑收益和风险
    - 夏普比率鼓励稳定收益
    - 回撤惩罚防止大幅亏损
    - 平衡风险与收益
    """
    
    def __init__(self, config: Optional[RewardConfig] = None):
        super().__init__(config)
        self.returns_window = []
    
    def calculate(self, state: RewardState) -> float:
        """
        计算风险调整后的 reward
        
        Args:
            state: 当前状态
            
        Returns:
            reward: 风险调整后的综合得分
        """
        # 基础收益项
        return_component = state.returns * self.config.return_weight
        
        # 夏普比率项（如果有足够的历史数据）
        if len(state.returns_history) >= 10:
            sharpe_component = state.sharpe_ratio * self.config.sharpe_weight
        else:
            sharpe_component = 0.0
        
        # 回撤惩罚项
        drawdown_component = -state.max_drawdown * self.config.drawdown_penalty_weight
        
        # 总 reward
        reward = return_component + sharpe_component + drawdown_component
        
        return reward
    
    def calculate_sharpe(self, returns: List[float], window: int = 20) -> float:
        """计算滚动夏普比率"""
        if len(returns) < window:
            return 0.0
        
        recent = returns[-window:]
        mean_ret = np.mean(recent)
        std_ret = np.std(recent) + 1e-8  # 避免除零
        
        # 年化夏普比率（假设日频）
        sharpe = mean_ret / std_ret * np.sqrt(252)
        return sharpe
    
    def __repr__(self):
        return f"RiskAdjustedReward(return_w={self.config.return_weight}, sharpe_w={self.config.sharpe_weight}, dd_w={self.config.drawdown_penalty_weight})"


# ==================== 方案 C: 高波动收益（激进） ====================

class AggressiveReturnReward(BaseRewardFunction):
    """
    方案 C：高波动收益（激进）
    
    reward = return * 20 + volume_penalty - trade_frequency_penalty
    
    特点：
    - 高收益权重，鼓励追求高回报
    - 交易频率惩罚，避免过度交易
    - 成交量惩罚，管理持仓规模
    - 适合高波动市场环境
    """
    
    def __init__(self, config: Optional[RewardConfig] = None):
        super().__init__(config)
        self.prev_position = 0.0
        self.trade_history = []
    
    def calculate(self, state: RewardState) -> float:
        """
        计算激进收益 reward
        
        Args:
            state: 当前状态
            
        Returns:
            reward: 高波动环境下的收益得分
        """
        # 高权重收益项
        return_component = state.returns * self.config.aggressive_return_weight
        
        # 成交量惩罚（管理持仓规模）
        volume_component = -abs(state.volume) * self.config.volume_penalty_weight
        
        # 交易频率惩罚（避免过度交易）
        trade_frequency_component = -self._calculate_trade_frequency_penalty(state)
        
        # 总 reward
        reward = return_component + volume_component + trade_frequency_component
        
        # 更新交易历史
        self.prev_position = state.position
        
        return reward
    
    def _calculate_trade_frequency_penalty(self, state: RewardState) -> float:
        """
        计算交易频率惩罚
        
        基于交易次数和持仓变化
        """
        # 简单计数方式
        trade_count = state.trade_count
        
        # 累积惩罚：交易越多，惩罚越重
        penalty = self.config.trade_frequency_penalty_weight * np.log1p(trade_count)
        
        return penalty
    
    def __repr__(self):
        return f"AggressiveReturnReward(return_w={self.config.aggressive_return_weight}, vol_w={self.config.volume_penalty_weight}, freq_w={self.config.trade_frequency_penalty_weight})"


# ==================== Reward Factory ====================

class RewardFunctionFactory:
    """Reward 函数工厂类"""
    
    @staticmethod
    def create(scheme: RewardScheme, config: Optional[RewardConfig] = None) -> BaseRewardFunction:
        """
        创建指定方案的 reward 函数
        
        Args:
            scheme: Reward 方案枚举
            config: 可选的配置
            
        Returns:
            对应的 reward 函数实例
        """
        if config is None:
            config = RewardConfig()
        
        scheme_map = {
            RewardScheme.SCHEME_A_SIMPLE: SimpleReturnReward,
            RewardScheme.SCHEME_B_RISK_ADJUSTED: RiskAdjustedReward,
            RewardScheme.SCHEME_C_AGGRESSIVE: AggressiveReturnReward,
        }
        
        reward_class = scheme_map.get(scheme)
        if reward_class is None:
            raise ValueError(f"Unknown reward scheme: {scheme}")
        
        return reward_class(config)
    
    @staticmethod
    def get_available_schemes() -> List[str]:
        """获取所有可用的方案"""
        return [s.value for s in RewardScheme]


# ==================== 对比分析工具 ====================

class RewardComparator:
    """Reward 方案对比分析工具"""
    
    def __init__(self):
        self.results = {}
    
    def compare(
        self,
        schemes: List[RewardScheme],
        test_scenarios: List[Dict],
    ) -> Dict[str, Dict]:
        """
        对比不同方案的 reward 得分
        
        Args:
            schemes: 要对比的方案列表
            test_scenarios: 测试场景列表
            
        Returns:
            对比结果
        """
        results = {}
        
        for scheme in schemes:
            reward_func = RewardFunctionFactory.create(scheme)
            scheme_results = []
            
            for scenario in test_scenarios:
                state = RewardState(**scenario)
                reward = reward_func.calculate(state)
                scheme_results.append({
                    "scenario": scenario.get("name", "unnamed"),
                    "reward": reward,
                    "state": scenario,
                })
            
            results[scheme.value] = scheme_results
        
        self.results = results
        return results
    
    def print_comparison(self):
        """打印对比结果"""
        if not self.results:
            print("No comparison results available.")
            return
        
        print("\n" + "=" * 80)
        print("Reward 方案对比结果")
        print("=" * 80)
        
        for scheme, results in self.results.items():
            print(f"\n【{scheme}】")
            for r in results:
                print(f"  场景: {r['scenario']:.30s} | Reward: {r['reward']:10.4f}")
        
        print("\n" + "=" * 80)


# ==================== 示例用法 ====================

if __name__ == "__main__":
    # 创建测试场景
    test_scenarios = [
        {
            "name": "高收益低风险",
            "portfolio_value": 120000,
            "initial_capital": 100000,
            "position": 0.5,
            "returns": 0.20,
            "max_drawdown": 0.05,
            "sharpe_ratio": 2.0,
            "trade_count": 5,
            "volume": 0.3,
        },
        {
            "name": "中等收益中等风险",
            "portfolio_value": 110000,
            "initial_capital": 100000,
            "position": 0.3,
            "returns": 0.10,
            "max_drawdown": 0.15,
            "sharpe_ratio": 1.0,
            "trade_count": 10,
            "volume": 0.5,
        },
        {
            "name": "低收益高回撤",
            "portfolio_value": 105000,
            "initial_capital": 100000,
            "position": 0.8,
            "returns": 0.05,
            "max_drawdown": 0.25,
            "sharpe_ratio": 0.3,
            "trade_count": 20,
            "volume": 0.8,
        },
        {
            "name": "亏损场景",
            "portfolio_value": 90000,
            "initial_capital": 100000,
            "position": -0.2,
            "returns": -0.10,
            "max_drawdown": 0.30,
            "sharpe_ratio": -0.5,
            "trade_count": 15,
            "volume": 0.6,
        },
    ]
    
    # 对比三种方案
    schemes = [
        RewardScheme.SCHEME_A_SIMPLE,
        RewardScheme.SCHEME_B_RISK_ADJUSTED,
        RewardScheme.SCHEME_C_AGGRESSIVE,
    ]
    
    comparator = RewardComparator()
    comparator.compare(schemes, test_scenarios)
    comparator.print_comparison()
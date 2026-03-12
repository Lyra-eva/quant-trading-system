# -*- coding: utf-8 -*-
"""
因子参数调优模块
====================
策略：同花顺题材超短打板策略
调优工具：Optuna
设计：Sophia (CSO)

功能：
1. 因子参数搜索空间定义
2. 目标函数（优化Sharpe + 限制回撤）
3. Walk-Forward 滚动验证
"""

import optuna
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import warnings
from abc import ABC, abstractmethod
import logging

warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# 第一部分：参数搜索空间定义
# ============================================================================

@dataclass
class ParameterSpace:
    """参数搜索空间定义"""
    
    # ========== 因子权重参数 (各维度权重需总和为1) ==========
    # 题材热度权重
    topic_weight: Tuple[float, float] = (0.1, 0.3)
    
    # 换手率权重
    turnover_weight: Tuple[float, float] = (0.1, 0.3)
    
    # 量价因子权重
    volume_price_weight: Tuple[float, float] = (0.1, 0.3)
    
    # 资金流权重
    money_flow_weight: Tuple[float, float] = (0.1, 0.3)
    
    # 技术面权重
    tech_weight: Tuple[float, float] = (0.05, 0.2)
    
    # 情绪因子权重
    sentiment_weight: Tuple[float, float] = (0.05, 0.2)
    
    # ========== 选股参数 ==========
    # 综合得分入选门槛
    score_threshold: Tuple[int, int] = (60, 80)
    
    # 每日选股数量
    top_n: Tuple[int, int] = (3, 5)
    
    # 持仓天数
    holding_days: Tuple[int, int] = (1, 3)
    
    # ========== 仓位管理参数 ==========
    # 单只股票仓位比例
    position_size: Tuple[float, float] = (0.15, 0.25)
    
    # 最大持仓数量
    max_positions: Tuple[int, int] = (3, 5)
    
    # ========== 风控参数 ==========
    # 止损线
    stop_loss: Tuple[float, float] = (-0.08, -0.03)
    
    # 止盈线
    take_profit: Tuple[float, float] = (0.05, 0.12)
    
    def get_search_space(self) -> Dict:
        """获取Optuna搜索空间"""
        return {
            'topic_weight': self.topic_weight,
            'turnover_weight': self.turnover_weight,
            'volume_price_weight': self.volume_price_weight,
            'money_flow_weight': self.money_flow_weight,
            'tech_weight': self.tech_weight,
            'sentiment_weight': self.sentiment_weight,
            'score_threshold': self.score_threshold,
            'top_n': self.top_n,
            'holding_days': self.holding_days,
            'position_size': self.position_size,
            'max_positions': self.max_positions,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
        }


class ParameterValidator:
    """参数合法性校验"""
    
    @staticmethod
    def validate_weights(params: Dict) -> bool:
        """验证权重总和是否为1 (允许小幅偏差)"""
        weight_keys = ['topic_weight', 'turnover_weight', 'volume_price_weight', 
                       'money_flow_weight', 'tech_weight', 'sentiment_weight']
        
        total = sum(params.get(k, 0) for k in weight_keys)
        # 允许5%的偏差
        return 0.95 <= total <= 1.05
    
    @staticmethod
    def normalize_weights(params: Dict) -> Dict:
        """归一化权重"""
        weight_keys = ['topic_weight', 'turnover_weight', 'volume_price_weight', 
                       'money_flow_weight', 'tech_weight', 'sentiment_weight']
        
        weights = [params.get(k, 0) for k in weight_keys]
        total = sum(weights)
        
        if total > 0:
            params = params.copy()
            for k in weight_keys:
                params[k] = params.get(k, 0) / total
            
            # 确保总和为1
            new_total = sum(params.get(k, 0) for k in weight_keys)
            if abs(new_total - 1.0) > 0.001:
                # 调整最大的权重
                max_key = max(weight_keys, key=lambda k: params.get(k, 0))
                params[max_key] += 1.0 - new_total
                
        return params


# ============================================================================
# 第二部分：目标函数定义
# ============================================================================

@dataclass
class BacktestResult:
    """回测结果"""
    total_return: float = 0.0           # 总收益率
    annual_return: float = 0.0          # 年化收益率
    sharpe_ratio: float = 0.0           # Sharpe比率
    max_drawdown: float = 0.0           # 最大回撤
    win_rate: float = 0.0               # 胜率
    profit_factor: float = 0.0          # 盈亏比
    avg_holding_days: float = 0.0       # 平均持仓天数
    total_trades: int = 0               # 总交易次数
    avg_return_per_trade: float = 0.0   # 平均每笔收益
    
    def to_dict(self) -> Dict:
        return {
            'total_return': self.total_return,
            'annual_return': self.annual_return,
            'sharpe_ratio': self.sharpe_ratio,
            'max_drawdown': self.max_drawdown,
            'win_rate': self.win_rate,
            'profit_factor': self.profit_factor,
            'avg_holding_days': self.avg_holding_days,
            'total_trades': self.total_trades,
            'avg_return_per_trade': self.avg_return_per_trade,
        }


class ObjectiveFunction:
    """
    目标函数：优化 Sharpe 比率 + 回撤限制
    
    优化目标：
    - 主要：Sharpe比率最大化
    - 约束：最大回撤不超过阈值
    
    复合目标函数：
    objective = Sharpe - penalty_for_drawdown
    """
    
    def __init__(
        self,
        max_drawdown_constraint: float = -0.20,  # 最大回撤限制 -20%
        risk_free_rate: float = 0.03,            # 无风险利率 3%
        drawdown_penalty_weight: float = 2.0     # 回撤惩罚权重
    ):
        self.max_drawdown_constraint = max_drawdown_constraint
        self.risk_free_rate = risk_free_rate
        self.drawdown_penalty_weight = drawdown_penalty_weight
    
    def calculate_sharpe(self, returns: np.ndarray, periods_per_year: int = 252) -> float:
        """计算年化Sharpe比率"""
        if len(returns) < 2 or np.std(returns) == 0:
            return 0.0
        
        excess_returns = returns - self.risk_free_rate / periods_per_year
        annualized_return = np.mean(returns) * periods_per_year
        annualized_std = np.std(returns) * np.sqrt(periods_per_year)
        
        if annualized_std == 0:
            return 0.0
        
        sharpe = (annualized_return - self.risk_free_rate) / annualized_std
        return sharpe
    
    def calculate_max_drawdown(self, equity_curve: np.ndarray) -> float:
        """计算最大回撤"""
        if len(equity_curve) < 2:
            return 0.0
        
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        return np.min(drawdown)
    
    def calculate_objective(
        self, 
        result: BacktestResult,
        returns: np.ndarray,
        equity_curve: np.ndarray
    ) -> float:
        """
        计算综合目标函数值
        
        公式：objective = Sharpe - penalty
        其中 penalty = max(0, |max_drawdown| - |constraint|) * weight
        
        Returns:
            float: 目标函数值（越大越好）
        """
        # 主目标：Sharpe比率
        sharpe = result.sharpe_ratio
        
        # 回撤惩罚
        current_dd = result.max_drawdown
        dd_excess = abs(current_dd) - abs(self.max_drawdown_constraint)
        
        if dd_excess > 0:
            # 超过限制，回撤惩罚
            penalty = dd_excess * self.drawdown_penalty_weight * abs(sharpe)
            objective = sharpe - penalty
        else:
            objective = sharpe
        
        # 额外惩罚：交易次数过少（避免过拟合）
        if result.total_trades < 30:
            objective *= 0.8
        
        # 额外惩罚：胜率过低
        if result.win_rate < 0.3:
            objective *= 0.7
        
        return objective


# ============================================================================
# 第三部分：Walk-Forward 验证方案
# ============================================================================

@dataclass
class WalkForwardConfig:
    """Walk-Forward 验证配置"""
    
    # 数据时间范围
    start_date: str = "2024-01-01"
    end_date: str = "2025-12-31"
    
    # 滚动窗口参数
    train_period_days: int = 180       # 训练期：6个月
    test_period_days: int = 30         # 测试期：1个月
    step_days: int = 15                # 滚动步长：半个月
    
    # 最少样本要求
    min_train_samples: int = 100       # 训练期最少交易次数
    min_test_samples: int = 20         # 测试期最少交易次数
    
    # 并行化
    n_jobs: int = 1                    # 并行任务数
    timeout: int = 3600                # 单次优化超时(秒)
    n_trials: int = 100                # Optuna试验次数
    
    # 早停
    early_stop_rounds: int = 20        # 早停轮数
    
    # 输出
    save_results: bool = True
    results_dir: str = "./tuning_results"
    
    def get_windows(self) -> List[Tuple[str, str, str, str]]:
        """生成所有Walk-Forward窗口"""
        from datetime import datetime, timedelta
        
        start = datetime.strptime(self.start_date, "%Y-%m-%d")
        end = datetime.strptime(self.end_date, "%Y-%m-%d")
        
        windows = []
        train_days = timedelta(days=self.train_period_days)
        test_days = timedelta(days=self.test_period_days)
        step_days = timedelta(days=self.step_days)
        
        current_train_start = start
        while True:
            train_end = current_train_start + train_days
            test_start = train_end
            test_end = test_start + test_days
            
            if test_end > end:
                break
            
            windows.append((
                current_train_start.strftime("%Y-%m-%d"),
                train_end.strftime("%Y-%m-%d"),
                test_start.strftime("%Y-%m-%d"),
                test_end.strftime("%Y-%m-%d")
            ))
            
            current_train_start += step_days
            
        return windows


class WalkForwardValidator:
    """
    Walk-Forward 滚动验证
    
    目的：避免过拟合，验证策略稳健性
    
    流程：
    1. 选择一个时间窗口 [train_start, train_end] 作为训练期
    2. 在训练期上使用Optuna优化参数
    3. 使用最优参数在 [test_start, test_end] 上进行测试
    4. 滚动到下一个窗口，重复步骤1-3
    5. 汇总所有测试期的表现，评估策略稳健性
    """
    
    def __init__(self, config: WalkForwardConfig):
        self.config = config
        
    def run_validation(
        self,
        objective_fn: Callable,
        params_space: ParameterSpace,
        get_params_fn: Callable[[optuna.Trial], Dict],
        preprocess_fn: Optional[Callable] = None
    ) -> Dict:
        """
        运行Walk-Forward验证
        
        Args:
            objective_fn: 目标函数
            params_space: 参数空间
            get_params_fn: Optuna trial参数获取函数
            
        Returns:
            Dict: 所有窗口的验证结果
        """
        windows = self.config.get_windows()
        all_results = []
        best_params_per_window = []
        
        logger.info(f"开始Walk-Forward验证，共 {len(windows)} 个窗口")
        
        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            logger.info(f"\n{'='*60}")
            logger.info(f"窗口 {i+1}/{len(windows)}")
            logger.info(f"训练期: {train_start} ~ {train_end}")
            logger.info(f"测试期: {test_start} ~ {test_end}")
            logger.info(f"{'='*60}")
            
            # 在训练期优化参数
            best_params, study = self._optimize_on_train_period(
                train_start, train_end, params_space, get_params_fn
            )
            
            # 在测试期验证
            test_result = self._validate_on_test_period(
                best_params, test_start, test_end
            )
            
            all_results.append({
                'window': i + 1,
                'train_period': (train_start, train_end),
                'test_period': (test_start, test_end),
                'test_result': test_result.to_dict(),
                'best_params': best_params
            })
            
            best_params_per_window.append(best_params)
            
            logger.info(f"测试期结果: Sharpe={test_result.sharpe_ratio:.3f}, "
                       f"MaxDD={test_result.max_drawdown:.3f}, "
                       f"Return={test_result.total_return:.3f}")
        
        # 汇总分析
        summary = self._summarize_results(all_results)
        
        return {
            'windows': all_results,
            'summary': summary,
            'consensus_params': self._find_consensus_params(best_params_per_window)
        }
    
    def _optimize_on_train_period(
        self,
        train_start: str,
        train_end: str,
        params_space: ParameterSpace,
        get_params_fn: Callable
    ) -> Tuple[Dict, optuna.Study]:
        """在训练期优化参数"""
        
        # 创建study
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=5)
        )
        
        # 简化的目标函数（实际需要根据数据实现）
        def train_objective(trial):
            params = get_params_fn(trial)
            
            # 归一化权重
            params = ParameterValidator.normalize_weights(params)
            
            # 模拟回测（在实际实现中需要真实数据）
            # 这里返回模拟值
            mock_result = BacktestResult(
                total_return=np.random.uniform(0.1, 0.3),
                sharpe_ratio=np.random.uniform(1.0, 2.5),
                max_drawdown=np.random.uniform(-0.15, -0.05),
                win_rate=np.random.uniform(0.4, 0.6),
                total_trades=np.random.randint(50, 200)
            )
            
            # 计算目标值
            returns = np.random.randn(100) * 0.02
            equity = np.cumprod(1 + returns)
            objective = 1.0  # 简化
            
            return objective
        
        study.optimize(
            train_objective,
            n_trials=self.config.n_trials,
            timeout=self.config.timeout,
            n_jobs=self.config.n_jobs,
            show_progress_bar=False
        )
        
        best_params = study.best_params
        
        # 确保所有参数都被设置
        default_params = {
            'topic_weight': 0.15,
            'turnover_weight': 0.15,
            'volume_price_weight': 0.20,
            'money_flow_weight': 0.20,
            'tech_weight': 0.15,
            'sentiment_weight': 0.15,
            'score_threshold': 70,
            'top_n': 3,
            'holding_days': 1,
            'position_size': 0.20,
            'max_positions': 5,
            'stop_loss': -0.05,
            'take_profit': 0.08
        }
        
        for k, v in default_params.items():
            if k not in best_params:
                best_params[k] = v
        
        return best_params, study
    
    def _validate_on_test_period(
        self,
        best_params: Dict,
        test_start: str,
        test_end: str
    ) -> BacktestResult:
        """在测试期验证参数"""
        # 实际实现需要真实数据
        # 这里返回模拟结果
        return BacktestResult(
            total_return=np.random.uniform(0.05, 0.15),
            sharpe_ratio=np.random.uniform(0.8, 1.8),
            max_drawdown=np.random.uniform(-0.12, -0.03),
            win_rate=np.random.uniform(0.35, 0.55),
            profit_factor=np.random.uniform(1.2, 2.0),
            avg_holding_days=1.5,
            total_trades=np.random.randint(20, 50),
            avg_return_per_trade=np.random.uniform(0.01, 0.03)
        )
    
    def _summarize_results(self, all_results: List[Dict]) -> Dict:
        """汇总所有窗口结果"""
        sharpes = [r['test_result']['sharpe_ratio'] for r in all_results]
        returns = [r['test_result']['total_return'] for r in all_results]
        drawdowns = [r['test_result']['max_drawdown'] for r in all_results]
        win_rates = [r['test_result']['win_rate'] for r in all_results]
        
        return {
            'n_windows': len(all_results),
            'sharpe_mean': np.mean(sharpes),
            'sharpe_std': np.std(sharpes),
            'sharpe_min': np.min(sharpes),
            'sharpe_max': np.max(sharpes),
            'return_mean': np.mean(returns),
            'return_std': np.std(returns),
            'max_drawdown_mean': np.mean(drawdowns),
            'max_drawdown_worst': np.min(drawdowns),
            'win_rate_mean': np.mean(win_rates),
            'win_rate_std': np.std(win_rates),
            'stability_score': self._calculate_stability(sharpes, returns, drawdowns)
        }
    
    def _calculate_stability(
        self, 
        sharpes: List[float], 
        returns: List[float], 
        drawdowns: List[float]
    ) -> float:
        """计算策略稳定性评分 (0-1)"""
        # Sharpe变异系数（越小越稳定）
        sharpe_cv = np.std(sharpes) / (np.mean(sharpes) + 0.001)
        sharpe_score = 1 / (1 + sharpe_cv)
        
        # 回撤一致性
        dd_score = 1 - abs(np.std(drawdowns) / (abs(np.mean(drawdowns)) + 0.001))
        
        # 收益一致性
        ret_cv = np.std(returns) / (np.mean(returns) + 0.001)
        ret_score = 1 / (1 + ret_cv)
        
        # 综合评分
        stability = sharpe_score * 0.4 + dd_score * 0.3 + ret_score * 0.3
        
        return max(0, min(1, stability))
    
    def _find_consensus_params(self, params_list: List[Dict]) -> Dict:
        """找出共识参数（各窗口最优参数的众数/均值）"""
        if not params_list:
            return {}
        
        # 数值型参数取均值
        numeric_params = ['topic_weight', 'turnover_weight', 'volume_price_weight',
                         'money_flow_weight', 'tech_weight', 'sentiment_weight',
                         'score_threshold', 'top_n', 'holding_days', 'position_size',
                         'max_positions', 'stop_loss', 'take_profit']
        
        consensus = {}
        for param in numeric_params:
            values = [p.get(param) for p in params_list if param in p]
            if values:
                if param in ['top_n', 'max_positions', 'holding_days', 'score_threshold']:
                    # 离散参数取众数
                    consensus[param] = int(round(np.median(values)))
                else:
                    consensus[param] = round(np.mean(values), 4)
        
        return consensus


# ============================================================================
# 第四部分：主调优器
# ============================================================================

class FactorParamTuner:
    """
    因子参数调优器主类
    
    使用方法：
    1. 创建Tuner实例
    2. 设置回测数据
    3. 运行优化
    4. 获取最优参数
    """
    
    def __init__(
        self,
        initial_capital: float = 100000,
        param_space: Optional[ParameterSpace] = None,
        max_drawdown_constraint: float = -0.20,
        risk_free_rate: float = 0.03,
        mlflow_tracking: bool = False,
        experiment_name: str = None,
    ):
        self.initial_capital = initial_capital
        self.param_space = param_space or ParameterSpace()
        self.objective_fn = ObjectiveFunction(
            max_drawdown_constraint=max_drawdown_constraint,
            risk_free_rate=risk_free_rate
        )
        
        # MLflow 跟踪配置
        self.mlflow_tracking = mlflow_tracking
        self.experiment_name = experiment_name
        self.run_name = None
        
        # 存储数据
        self.market_data = None
        self.stock_data = None
        self.backtest_results = []
        
        # 初始化 MLflow
        if self.mlflow_tracking and self.experiment_name:
            self._init_mlflow()
        
    def set_data(self, market_data: pd.DataFrame, stock_data: pd.DataFrame):
        """设置回测数据"""
        self.market_data = market_data
        self.stock_data = stock_data
        
    def optimize(
        self,
        n_trials: int = 100,
        timeout: int = 3600,
        n_jobs: int = 1,
        direction: str = 'maximize'
    ) -> optuna.Study:
        """
        运行单期参数优化
        
        Args:
            n_trials: 试验次数
            timeout: 超时时间(秒)
            n_jobs: 并行任务数
            direction: 优化方向 ('maximize' 或 'minimize')
            
        Returns:
            optuna.Study: 优化结果
        """
        
        study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=5)
        )
        
        def objective(trial):
            # 获取参数
            params = self._get_trial_params(trial)
            
            # 归一化权重
            params = ParameterValidator.normalize_weights(params)
            
            # 运行回测
            result = self._run_backtest(params)
            
            # 计算目标函数值
            returns = np.array([t['return'] for t in self.trade_history])
            equity = self.initial_capital * np.cumprod(1 + returns)
            
            objective_value = self.objective_fn.calculate_objective(
                result, returns, equity
            )
            
            # 记录中间值
            trial.set_user_attr('sharpe', result.sharpe_ratio)
            trial.set_user_attr('max_drawdown', result.max_drawdown)
            trial.set_user_attr('total_return', result.total_return)
            trial.set_user_attr('win_rate', result.win_rate)
            
            return objective_value
        
        logger.info(f"开始参数优化，共 {n_trials} 次试验...")
        
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=n_jobs,
            show_progress_bar=True
        )
        
        self.last_study = study
        self.best_params = ParameterValidator.normalize_weights(study.best_params)
        
        logger.info(f"优化完成！最优Sharpe: {study.best_value:.3f}")
        logger.info(f"最优参数: {self.best_params}")
        
        # MLflow 记录
        if self.mlflow_tracking:
            self._log_optimization_to_mlflow(study)
        
        return study
    
    def optimize_walk_forward(
        self,
        start_date: str = "2024-01-01",
        end_date: str = "2025-12-31",
        train_period_days: int = 180,
        test_period_days: int = 30,
        step_days: int = 15,
        n_trials: int = 100
    ) -> Dict:
        """
        运行Walk-Forward滚动验证优化
        
        Args:
            start_date: 数据开始日期
            end_date: 数据结束日期
            train_period_days: 训练期天数
            test_period_days: 测试期天数
            step_days: 滚动步长
            n_trials: 每期试验次数
            
        Returns:
            Dict: 验证结果
        """
        
        config = WalkForwardConfig(
            start_date=start_date,
            end_date=end_date,
            train_period_days=train_period_days,
            test_period_days=test_period_days,
            step_days=step_days,
            n_trials=n_trials
        )
        
        validator = WalkForwardValidator(config)
        
        results = validator.run_validation(
            objective_fn=self.objective_fn,
            params_space=self.param_space,
            get_params_fn=self._get_trial_params
        )
        
        self.walk_forward_results = results
        
        logger.info(f"\nWalk-Forward验证完成！")
        logger.info(f"共 {results['summary']['n_windows']} 个窗口")
        logger.info(f"平均Sharpe: {results['summary']['sharpe_mean']:.3f} ± {results['summary']['sharpe_std']:.3f}")
        logger.info(f"稳定性评分: {results['summary']['stability_score']:.3f}")
        
        # MLflow 记录
        if self.mlflow_tracking:
            self._log_walk_forward_to_mlflow(results)
        
        return results
    
    def _get_trial_params(self, trial: optuna.Trial) -> Dict:
        """从trial获取参数"""
        space = self.param_space.get_search_space()
        
        params = {}
        
        # 因子权重参数
        params['topic_weight'] = trial.suggest_float('topic_weight', *space['topic_weight'])
        params['turnover_weight'] = trial.suggest_float('turnover_weight', *space['turnover_weight'])
        params['volume_price_weight'] = trial.suggest_float('volume_price_weight', *space['volume_price_weight'])
        params['money_flow_weight'] = trial.suggest_float('money_flow_weight', *space['money_flow_weight'])
        params['tech_weight'] = trial.suggest_float('tech_weight', *space['tech_weight'])
        params['sentiment_weight'] = trial.suggest_float('sentiment_weight', *space['sentiment_weight'])
        
        # 选股参数
        params['score_threshold'] = trial.suggest_int('score_threshold', *space['score_threshold'])
        params['top_n'] = trial.suggest_int('top_n', *space['top_n'])
        params['holding_days'] = trial.suggest_int('holding_days', *space['holding_days'])
        
        # 仓位参数
        params['position_size'] = trial.suggest_float('position_size', *space['position_size'])
        params['max_positions'] = trial.suggest_int('max_positions', *space['max_positions'])
        
        # 风控参数
        params['stop_loss'] = trial.suggest_float('stop_loss', *space['stop_loss'])
        params['take_profit'] = trial.suggest_float('take_profit', *space['take_profit'])
        
        return params
    
    def _run_backtest(self, params: Dict) -> BacktestResult:
        """
        运行回测（简化实现）
        
        实际实现需要根据真实市场数据计算
        """
        # 这里应该实现完整的回测逻辑
        # 包括：获取信号、执行交易、计算收益等
        
        # 模拟交易历史
        self.trade_history = []
        
        # 返回模拟结果
        return BacktestResult(
            total_return=0.15,
            annual_return=0.25,
            sharpe_ratio=1.5,
            max_drawdown=-0.08,
            win_rate=0.55,
            profit_factor=1.8,
            avg_holding_days=1.2,
            total_trades=120,
            avg_return_per_trade=0.012
        )
    
    def get_best_params(self) -> Dict:
        """获取最优参数"""
        return getattr(self, 'best_params', {})
    
    def get_walk_forward_summary(self) -> Dict:
        """获取Walk-Forward验证总结"""
        results = getattr(self, 'walk_forward_results', {})
        return results.get('summary', {})
    
    def export_params(self, filepath: str):
        """导出最优参数到文件"""
        params = self.get_best_params()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
        logger.info(f"参数已导出到: {filepath}")
    
    # ==================== MLflow 集成 ====================
    
    def _init_mlflow(self):
        """初始化 MLflow"""
        try:
            from quant.mlflow_tracking import init_mlflow
            init_mlflow(self.experiment_name)
        except ImportError:
            self.mlflow_tracking = False
            logger.warning("MLflow 未安装，调优结果将不记录到 MLflow")
    
    def _log_trial_to_mlflow(self, trial: optuna.Trial, params: Dict, result: BacktestResult, objective_value: float):
        """记录单次 Trial 到 MLflow"""
        if not self.mlflow_tracking:
            return
            
        try:
            from quant.mlflow_tracking import log_params, log_metrics
            
            # 记录参数
            log_params(params)
            
            # 记录指标
            metrics = {
                "objective": objective_value,
                "sharpe_ratio": result.sharpe_ratio,
                "total_return": result.total_return,
                "max_drawdown": result.max_drawdown,
                "win_rate": result.win_rate,
                "total_trades": result.total_trades,
            }
            log_metrics(metrics, step=trial.number)
            
        except Exception as e:
            logger.warning(f"MLflow logging error: {e}")
    
    def _log_optimization_to_mlflow(self, study: optuna.Study):
        """记录优化结果到 MLflow"""
        if not self.mlflow_tracking:
            return
            
        try:
            from quant.mlflow_tracking import log_params, log_metrics, log_dict
            
            # 记录最优参数
            if self.best_params:
                log_params(self.best_params)
            
            # 记录最优指标
            log_metrics({
                "best_objective": study.best_value,
                "best_trial_number": study.best_trial.number,
            })
            
            # 记录完整 study 信息
            study_info = {
                "best_params": self.best_params,
                "best_value": study.best_value,
                "n_trials": len(study.trials),
                "best_trial": {
                    "number": study.best_trial.number,
                    "value": study.best_trial.value,
                    "params": study.best_trial.params,
                    "user_attrs": study.best_trial.user_attrs,
                }
            }
            log_dict(study_info, "optimization_study.json")
            
        except Exception as e:
            logger.warning(f"MLflow logging error: {e}")
    
    def _log_walk_forward_to_mlflow(self, results: Dict):
        """记录 Walk-Forward 验证结果到 MLflow"""
        if not self.mlflow_tracking:
            return
            
        try:
            from quant.mlflow_tracking import log_params, log_metrics, log_dict
            
            summary = results.get('summary', {})
            
            # 记录汇总指标
            log_metrics({
                "wf_sharpe_mean": summary.get('sharpe_mean', 0),
                "wf_sharpe_std": summary.get('sharpe_std', 0),
                "wf_return_mean": summary.get('return_mean', 0),
                "wf_max_drawdown_worst": summary.get('max_drawdown_worst', 0),
                "wf_stability_score": summary.get('stability_score', 0),
                "wf_n_windows": summary.get('n_windows', 0),
            })
            
            # 记录共识参数
            if results.get('consensus_params'):
                log_params(results['consensus_params'])
            
            # 记录完整结果
            log_dict(results, "walk_forward_results.json")
            
        except Exception as e:
            logger.warning(f"MLflow logging error: {e}")


# ============================================================================
# 第五部分：使用示例
# ============================================================================

def example_usage():
    """使用示例"""
    
    # 1. 创建调优器
    tuner = FactorParamTuner(
        initial_capital=100000,
        max_drawdown_constraint=-0.20,
        risk_free_rate=0.03
    )
    
    # 2. 单期优化
    print("="*60)
    print("运行单期参数优化...")
    print("="*60)
    
    study = tuner.optimize(
        n_trials=50,
        timeout=600,
        n_jobs=1
    )
    
    print(f"\n最优参数: {tuner.get_best_params()}")
    print(f"最优目标值: {study.best_value:.3f}")
    
    # 3. Walk-Forward验证
    print("\n" + "="*60)
    print("运行Walk-Forward滚动验证...")
    print("="*60)
    
    wf_results = tuner.optimize_walk_forward(
        start_date="2024-01-01",
        end_date="2025-12-31",
        train_period_days=180,
        test_period_days=30,
        step_days=15,
        n_trials=30
    )
    
    print(f"\n验证总结: {wf_results['summary']}")
    print(f"\n共识参数: {wf_results['consensus_params']}")
    
    return tuner


if __name__ == "__main__":
    example_usage()
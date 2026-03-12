# -*- coding: utf-8 -*-
"""
MLflow 实验跟踪封装
====================
作者: Alex (CTO)
功能:
  - 训练参数记录
  - 指标实时记录（收益率、Sharpe、回撤）
  - 模型版本管理
  - 实验对比功能

使用方式:
    from quant.mlflow_tracking import init_mlflow, log_metrics, log_params
    
    # 初始化
    init_mlflow(experiment_name="a_stock_quant")
    
    # 记录
    log_params({"lr": 0.001, "gamma": 0.99})
    log_metrics({"sharpe": 1.5, "return": 0.2, "drawdown": -0.1})
"""

import os
import sys
from typing import Dict, Any, Optional, List
from pathlib import Path
from datetime import datetime
import functools

# 导入 pandas 用于数据处理
try:
    import pandas as pd
except ImportError:
    pd = None

# MLflow 可选导入
try:
    import mlflow
    from mlflow.tracking import MlflowClient
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    warnings.warn("MLflow 未安装，请运行: pip install mlflow")

import warnings

# 默认配置
DEFAULT_TRACKING_URI = "./mlruns"
DEFAULT_ARTIFACT_LOCATION = "./mlartifacts"


class MLflowTracker:
    """MLflow 跟踪器封装类"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, tracking_uri: str = None, artifact_location: str = None):
        if self._initialized:
            return
            
        self.tracking_uri = tracking_uri or DEFAULT_TRACKING_URI
        self.artifact_location = artifact_location or DEFAULT_ARTIFACT_LOCATION
        self.experiment_name = None
        self.current_run_id = None
        self.run_name = None
        
        # 确保目录存在
        Path(self.tracking_uri).mkdir(parents=True, exist_ok=True)
        Path(self.artifact_location).mkdir(parents=True, exist_ok=True)
        
        if MLFLOW_AVAILABLE:
            mlflow.set_tracking_uri(self.tracking_uri)
            # 设置 artifact uri (新版本 API)
            try:
                mlflow.set_experiment_tag(mlflow.entities.ExperimentTag.MANAGED_BY, "mlflow")
            except:
                pass
            # 使用环境变量设置 artifact location
            os.environ["MLFLOW_ARTIFACT_LOCATION"] = self.artifact_location
        
        self._initialized = True
    
    def set_experiment(self, experiment_name: str) -> str:
        """设置当前实验"""
        self.experiment_name = experiment_name
        
        if MLFLOW_AVAILABLE:
            # 创建或获取实验
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                mlflow.create_experiment(
                    experiment_name, 
                    artifact_location=self.artifact_location
                )
            mlflow.set_experiment(experiment_name)
        
        return experiment_name
    
    def start_run(
        self, 
        run_name: str = None, 
        nested: bool = False,
        tags: Dict[str, str] = None
    ) -> Optional[Any]:
        """
        开始一个新的 MLflow Run
        
        Args:
            run_name: Run 名称
            nested: 是否为嵌套 Run
            tags: Run 标签
            
        Returns:
            MLflow Run 对象
        """
        self.run_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if MLFLOW_AVAILABLE:
            run = mlflow.start_run(
                run_name=self.run_name,
                nested=nested,
                tags=tags
            )
            self.current_run_id = run.info.run_id
            return run
        else:
            self.current_run_id = self.run_name
            return None
    
    def end_run(self, status: str = "FINISHED"):
        """结束当前 Run"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.end_run(status=status)
        self.current_run_id = None
    
    def log_params(self, params: Dict[str, Any]):
        """记录参数"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_params(params)
    
    def log_metrics(
        self, 
        metrics: Dict[str, float], 
        step: int = None
    ):
        """记录指标"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_metrics(metrics, step=step)
    
    def log_metric(self, key: str, value: float, step: int = None):
        """记录单个指标"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_metric(key, value, step=step)
    
    def log_dict(self, dictionary: Dict, artifact_file: str):
        """记录字典为 JSON 文件"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_dict(dictionary, artifact_file)
    
    def log_text(self, text: str, artifact_file: str):
        """记录文本文件"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_text(text, artifact_file)
    
    def log_figure(self, figure, artifact_file: str):
        """记录 matplotlib figure"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_figure(figure, artifact_file)
    
    def log_model(
        self, 
        model, 
        artifact_path: str, 
        registered_model_name: str = None,
        **kwargs
    ):
        """记录模型"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.sklearn.log_model(model, artifact_path, registered_model_name=registered_model_name, **kwargs)
    
    def log_pytorch_model(self, model, artifact_path: str, **kwargs):
        """记录 PyTorch 模型"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.pytorch.log_model(model, artifact_path, **kwargs)
    
    def log_artifact(self, local_path: str, artifact_path: str = None):
        """记录本地文件"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.log_artifact(local_path, artifact_path)
    
    def set_tag(self, key: str, value: str):
        """设置标签"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.set_tag(key, value)
    
    def set_tags(self, tags: Dict[str, str]):
        """批量设置标签"""
        if MLFLOW_AVAILABLE and mlflow.active_run():
            mlflow.set_tags(tags)
    
    def get_run(self, run_id: str = None) -> Optional[Dict]:
        """获取 Run 信息"""
        if not MLFLOW_AVAILABLE:
            return None
            
        run_id = run_id or self.current_run_id
        if not run_id:
            return None
            
        return mlflow.get_run(run_id)
    
    def get_experiment(self, experiment_name: str = None) -> Optional[Any]:
        """获取实验信息"""
        if not MLFLOW_AVAILABLE:
            return None
            
        name = experiment_name or self.experiment_name
        if not name:
            return None
            
        return mlflow.get_experiment_by_name(name)
    
    def search_runs(
        self, 
        experiment_ids: List[str] = None,
        filter_string: str = None,
        max_results: int = 100,
        order_by: List[str] = None
    ) -> Optional[Any]:
        """搜索 Runs"""
        if not MLFLOW_AVAILABLE:
            return None
            
        return mlflow.search_runs(
            experiment_ids=experiment_ids,
            filter_string=filter_string,
            max_results=max_results,
            order_by=order_by
        )
    
    def compare_runs(self, experiment_name: str = None, metric: str = "sharpe_ratio") -> pd.DataFrame:
        """
        对比实验中的 Runs
        
        Args:
            experiment_name: 实验名称
            metric: 对比指标
            
        Returns:
            DataFrame: 对比结果
        """
        if not MLFLOW_AVAILABLE:
            import pandas as pd
            return pd.DataFrame()
        
        try:
            import pandas as pd
        except ImportError:
            import pandas as pd
        
        exp_name = experiment_name or self.experiment_name
        if not exp_name:
            return pd.DataFrame()
        
        experiment = mlflow.get_experiment_by_name(exp_name)
        if experiment is None:
            return pd.DataFrame()
        
        df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} DESC"],
            max_results=50
        )
        
        return df
    
    def get_best_run(
        self, 
        experiment_name: str = None, 
        metric: str = "sharpe_ratio",
        mode: str = "max"
    ) -> Optional[Dict]:
        """
        获取最优 Run
        
        Args:
            experiment_name: 实验名称
            metric: 优化指标
            mode: 'max' 或 'min'
            
        Returns:
            最优 Run 的信息字典
        """
        if not MLFLOW_AVAILABLE:
            return None
            
        exp_name = experiment_name or self.experiment_name
        if not exp_name:
            return None
        
        experiment = mlflow.get_experiment_by_name(exp_name)
        if experiment is None:
            return None
        
        order_by = f"metrics.{metric} {'DESC' if mode == 'max' else 'ASC'}"
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[order_by],
            max_results=1
        )
        
        if runs.empty:
            return None
        
        best_run = runs.iloc[0]
        return {
            "run_id": best_run.run_id,
            "metrics": {k.replace("metrics.", ""): v for k, v in best_run.items() if k.startswith("metrics.")},
            "params": {k.replace("params.", ""): v for k, v in best_run.items() if k.startswith("params.")},
            "start_time": best_run.start_time,
            "end_time": best_run.end_time,
        }


# 全局单例
_tracker = None


def get_tracker() -> MLflowTracker:
    """获取全局跟踪器实例"""
    global _tracker
    if _tracker is None:
        _tracker = MLflowTracker()
    return _tracker


# ==================== 便捷函数 ====================

def init_mlflow(
    experiment_name: str,
    tracking_uri: str = None,
    artifact_location: str = None
) -> str:
    """
    初始化 MLflow
    
    Args:
        experiment_name: 实验名称
        tracking_uri: 跟踪服务器 URI
        artifact_location: artifact 存储位置
        
    Returns:
        实验名称
    """
    tracker = MLflowTracker(
        tracking_uri=tracking_uri,
        artifact_location=artifact_location
    )
    return tracker.set_experiment(experiment_name)


def start_run(
    run_name: str = None, 
    nested: bool = False,
    tags: Dict[str, str] = None
):
    """开始一个 Run（上下文管理器）"""
    return _start_run_context(run_name, nested, tags)


class _start_run_context:
    """Run 上下文管理器"""
    
    def __init__(self, run_name, nested, tags):
        self.run_name = run_name
        self.nested = nested
        self.tags = tags
        self.tracker = get_tracker()
    
    def __enter__(self):
        self.tracker.start_run(self.run_name, self.nested, self.tags)
        return self.tracker
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.tracker.end_run()


def log_params(params: Dict[str, Any]):
    """记录参数"""
    get_tracker().log_params(params)


def log_metrics(metrics: Dict[str, float], step: int = None):
    """记录指标"""
    get_tracker().log_metrics(metrics, step=step)


def log_metric(key: str, value: float, step: int = None):
    """记录单个指标"""
    get_tracker().log_metric(key, value, step)


def log_dict(dictionary: Dict, artifact_file: str):
    """记录字典为 JSON"""
    get_tracker().log_dict(dictionary, artifact_file)


def log_text(text: str, artifact_file: str):
    """记录文本"""
    get_tracker().log_text(text, artifact_file)


def log_figure(figure, artifact_file: str):
    """记录 matplotlib figure"""
    get_tracker().log_figure(figure, artifact_file)


def log_model(model, artifact_path: str, registered_model_name: str = None):
    """记录模型"""
    get_tracker().log_model(model, artifact_path, registered_model_name)


def log_pytorch_model(model, artifact_path: str, **kwargs):
    """记录 PyTorch 模型"""
    get_tracker().log_pytorch_model(model, artifact_path, **kwargs)


def log_artifact(local_path: str, artifact_path: str = None):
    """记录本地文件"""
    get_tracker().log_artifact(local_path, artifact_path)


def set_tag(key: str, value: str):
    """设置标签"""
    get_tracker().set_tag(key, value)


def set_tags(tags: Dict[str, str]):
    """批量设置标签"""
    get_tracker().set_tags(tags)


def end_run(status: str = "FINISHED"):
    """结束当前 Run"""
    get_tracker().end_run(status)


def get_best_run(
    experiment_name: str = None, 
    metric: str = "sharpe_ratio",
    mode: str = "max"
) -> Optional[Dict]:
    """获取最优 Run"""
    return get_tracker().get_best_run(experiment_name, metric, mode)


def compare_runs(experiment_name: str = None, metric: str = "sharpe_ratio"):
    """对比 Runs"""
    return get_tracker().compare_runs(experiment_name, metric)


# ==================== 装饰器 ====================

def track_training(func):
    """训练过程跟踪装饰器"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        tracker = get_tracker()
        
        # 自动创建 run
        run_name = f"train_{func.__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        with tracker.start_run(run_name=run_name):
            # 记录函数参数
            tracker.log_params({
                f"arg_{k}": v for k, v in kwargs.items()
            })
            
            # 执行函数
            result = func(*args, **kwargs)
            
            # 如果返回了指标字典，记录它
            if isinstance(result, dict):
                tracker.log_metrics(result)
            
            return result
    
    return wrapper


def track_backtest(func):
    """回测跟踪装饰器"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        tracker = get_tracker()
        
        run_name = f"backtest_{func.__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        with tracker.start_run(run_name=run_name):
            result = func(*args, **kwargs)
            
            if isinstance(result, dict):
                # 记录回测关键指标
                metrics = {
                    "total_return": result.get("total_return", 0),
                    "annual_return": result.get("annual_return", 0),
                    "sharpe_ratio": result.get("sharpe_ratio", 0),
                    "max_drawdown": result.get("max_drawdown", 0),
                    "win_rate": result.get("win_rate", 0),
                    "trade_count": result.get("trade_count", 0),
                }
                tracker.log_metrics(metrics)
                
                # 记录完整结果为 artifact
                import json
                tracker.log_dict(result, "backtest_results.json")
            
            return result
    
    return wrapper


# ==================== 与现有模块集成 ====================

def patch_ppo_trainer():
    """为 PPOTrainer 添加 MLflow 跟踪支持"""
    # 此函数在更新 ppo_trainer.py 后调用
    pass


def patch_backtest_engine():
    """为 BacktestEngine 添加 MLflow 跟踪支持"""
    # 此函数在更新 engine.py 后调用
    pass


def patch_param_tuner():
    """为 FactorParamTuner 添加 MLflow 跟踪支持"""
    # 此函数在更新 param_tuner.py 后调用
    pass


if __name__ == "__main__":
    # 测试
    print("MLflow Tracking 模块测试")
    print(f"MLflow 可用: {MLFLOW_AVAILABLE}")
    
    if not MLFLOW_AVAILABLE:
        print("\n请先安装 MLflow:")
        print("  pip install mlflow")
        sys.exit(1)
    
    # 初始化
    init_mlflow("test_experiment")
    
    # 使用上下文管理器
    with start_run(run_name="test_run"):
        log_params({"lr": 0.001, "gamma": 0.99})
        log_metrics({"sharpe": 1.5, "return": 0.2, "drawdown": -0.1})
        
        print("成功记录参数和指标!")
    
    print("\n查看实验结果:")
    print(f"  mlflow ui --backend-store-uri {DEFAULT_TRACKING_URI}")
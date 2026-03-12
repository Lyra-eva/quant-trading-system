# -*- coding: utf-8 -*-
"""
MLflow 集成示例
================
展示如何在量化系统中使用 MLflow 进行实验跟踪
"""

import numpy as np
import pandas as pd


def example_basic_usage():
    """基础使用示例"""
    print("=" * 60)
    print("1. 基础使用示例")
    print("=" * 60)
    
    try:
        from quant.mlflow_tracking import (
            init_mlflow, 
            start_run, 
            log_params, 
            log_metrics,
            end_run
        )
        
        # 初始化实验
        init_mlflow(experiment_name="a_stock_quant")
        
        # 使用上下文管理器
        with start_run(run_name="test_run"):
            # 记录参数
            log_params({
                "lr": 0.001,
                "gamma": 0.99,
                "batch_size": 256,
                "hidden_dim": 256,
            })
            
            # 记录指标
            log_metrics({
                "sharpe": 1.5,
                "return": 0.2,
                "drawdown": -0.1,
                "win_rate": 0.55,
            })
            
            print("  ✓ 成功记录参数和指标!")
        
        print("\n查看实验结果:")
        print("  mlflow ui --backend-store-uri ./mlruns")
        
    except ImportError as e:
        print(f"  ✗ MLflow 未安装: {e}")
        print("  请运行: pip install mlflow")


def example_backtest_tracking():
    """回测跟踪示例"""
    print("\n" + "=" * 60)
    print("2. 回测跟踪示例")
    print("=" * 60)
    
    try:
        from quant.backtest.engine import BacktestEngine
        
        # 创建带 MLflow 跟踪的回测引擎
        engine = BacktestEngine(
            initial_capital=100000,
            commission_rate=0.0003,
            mlflow_tracking=True,
            experiment_name="a_stock_quant",
            run_name="backtest_ma_cross"
        )
        
        # 模拟回测数据
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
        
        # 简单策略函数
        def simple_strategy(date, engine, day_data, prices, positions):
            return []  # 无操作
        
        print("  ⚠ 注意: 需要真实市场数据才能运行完整回测")
        print("  回测完成后自动记录结果到 MLflow")
        
    except ImportError as e:
        print(f"  ✗ 错误: {e}")


def example_training_tracking():
    """训练跟踪示例"""
    print("\n" + "=" * 60)
    print("3. 训练跟踪示例")
    print("=" * 60)
    
    try:
        from quant.train.ppo_trainer import PPOAgent, PPOTrainer, TradingEnvironment
        import numpy as np
        
        # 创建带 MLflow 跟踪的训练器
        state_dim = 10
        agent = PPOAgent(state_dim=state_dim, action_dim=1)
        
        # 模拟数据
        data = np.random.randn(1000, state_dim)
        env = TradingEnvironment(data)
        
        trainer = PPOTrainer(
            agent=agent,
            env=env,
            mlflow_tracking=True,
            experiment_name="a_stock_quant",
            run_name="ppo_train_v1"
        )
        
        # 训练（减少episodes用于演示）
        # trainer.train(num_episodes=10, log_interval=5)
        
        print("  ⚠ 注意: 需要真实环境才能运行完整训练")
        print("  训练过程实时记录指标到 MLflow")
        
    except ImportError as e:
        print(f"  ✗ 错误: {e}")


def example_param_tuner():
    """参数调优示例"""
    print("\n" + "=" * 60)
    print("4. 参数调优跟踪示例")
    print("=" * 60)
    
    try:
        from quant.strategy.param_tuner import FactorParamTuner
        
        # 创建带 MLflow 跟踪的调优器
        tuner = FactorParamTuner(
            initial_capital=100000,
            mlflow_tracking=True,
            experiment_name="a_stock_quant",
        )
        
        print("  ⚠ 注意: 需要真实数据才能运行完整调优")
        print("  调优过程自动记录参数和指标到 MLflow")
        
    except ImportError as e:
        print(f"  ✗ 错误: {e}")


def example_compare_runs():
    """实验对比示例"""
    print("\n" + "=" * 60)
    print("5. 实验对比示例")
    print("=" * 60)
    
    try:
        from quant.mlflow_tracking import compare_runs, get_best_run
        
        # 对比所有 runs
        df = compare_runs(experiment_name="a_stock_quant", metric="sharpe_ratio")
        if not df.empty:
            print(f"  找到 {len(df)} 条实验记录")
            print(df[['run_id', 'metrics.sharpe_ratio', 'metrics.total_return']].head())
        else:
            print("  暂无实验记录")
        
        # 获取最优 run
        best = get_best_run(experiment_name="a_stock_quant", metric="sharpe_ratio")
        if best:
            print(f"\n  最优实验: {best.get('run_id')}")
            print(f"  Sharpe: {best.get('metrics', {}).get('sharpe_ratio', 0):.3f}")
        
    except ImportError as e:
        print(f"  ✗ 错误: {e}")
    except Exception as e:
        print(f"  ✗ 对比失败: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MLflow 量化系统集成示例")
    print("=" * 60 + "\n")
    
    example_basic_usage()
    example_backtest_tracking()
    example_training_tracking()
    example_param_tuner()
    example_compare_runs()
    
    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
    print("\n启动 MLflow UI:")
    print("  mlflow ui --backend-store-uri ./mlruns")
    print("\n或指定端口:")
    print("  mlflow ui --backend-store-uri ./mlruns --port 5000")
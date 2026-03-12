"""
多任务训练器 (MultiTaskTrainer)
支持同时训练多个 Agent，独立的数据加载器和 GPU 资源分配
"""
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import queue
import threading
import logging
import json
import time
from enum import Enum
import copy
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import gc

from quant.train.ppo_trainer import (
    PPOAgent, TradingEnvironment, PPOTrainer,
    SimpleReturnReward, SharpeReward, RiskAdjustedReward,
    Transition
)
from quant.train.task_config import (
    TASKS, MULTI_TASK_CONFIG, DATA_CONFIG, REWARD_CONFIGS,
    get_task_config, MULTI_TASK_DIR
)
from quant.config import PPO_CONFIG, INITIAL_CAPITAL


# ==================== 任务状态 ====================

class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


# ==================== 任务定义 ====================

@dataclass
class TrainingTask:
    """训练任务定义"""
    task_id: str
    task_name: str
    config: Dict[str, Any]
    status: TaskStatus = TaskStatus.PENDING
    progress: float = 0.0           # 0.0 - 1.0
    current_epoch: int = 0
    best_reward: float = -float("inf")
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error_message: Optional[str] = None
    device: Optional[str] = None
    checkpoint_path: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "status": self.status.value,
            "progress": self.progress,
            "current_epoch": self.current_epoch,
            "best_reward": self.best_reward,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "error_message": self.error_message,
            "device": self.device,
            "checkpoint_path": self.checkpoint_path,
        }


# ==================== 数据加载器 ====================

class TaskDataLoader:
    """独立的数据加载器"""
    
    def __init__(self, task_config: Dict[str, Any]):
        self.task_config = task_config
        self.data_type = task_config["data_type"]
        self.start_date = task_config["start_date"]
        self.end_date = task_config["end_date"]
        
        self._data: Optional[np.ndarray] = None
        self._loaded = False
    
    def load_data(self) -> np.ndarray:
        """加载训练数据"""
        if self._loaded:
            return self._data
        
        config = DATA_CONFIG.get(self.data_type, {})
        data_dir = Path(config.get("data_dir", ""))
        
        # 尝试加载数据文件
        data_file = data_dir / f"train_{self.data_type}.npy"
        
        if data_file.exists():
            self._data = np.load(data_file)
        else:
            # 生成模拟数据（实际使用时替换为真实数据加载）
            logging.warning(f"数据文件不存在: {data_file}，使用模拟数据")
            self._data = self._generate_mock_data()
        
        # 数据预处理
        if config.get("normalize", True):
            self._data = self._normalize(self._data)
        
        self._loaded = True
        return self._data
    
    def _generate_mock_data(self) -> np.ndarray:
        """生成模拟数据（用于测试）"""
        data_type = self.task_config["data_type"]
        state_dim = self.task_config.get("state_dim", 53)
        
        if data_type == "daily":
            # 日线数据：约 150 天
            num_samples = 150
        else:
            # 分钟线数据：约 2000 个 5 分钟 K 线（一个月）
            num_samples = 2000
        
        # 生成随机数据
        data = np.random.randn(num_samples, state_dim).astype(np.float32)
        
        # 添加一些时间序列特征
        for i in range(1, num_samples):
            data[i] = data[i] * 0.1 + data[i-1] * 0.9
        
        return data
    
    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """归一化数据"""
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0) + 1e-8
        return (data - mean) / std
    
    def get_dataloader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        """获取 PyTorch DataLoader"""
        data = self.load_data()
        
        class TransitionDataset(Dataset):
            def __init__(self, data):
                self.data = data
            
            def __len__(self):
                return len(self.data) - 1
            
            def __getitem__(self, idx):
                return self.data[idx], self.data[idx + 1]
        
        dataset = TransitionDataset(data)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def get_env(self) -> TradingEnvironment:
        """获取交易环境"""
        data = self.load_data()
        return TradingEnvironment(data, initial_capital=INITIAL_CAPITAL)


# ==================== 任务训练器 ====================

class SingleTaskTrainer:
    """单个任务的训练器（独立运行）"""
    
    def __init__(
        self,
        task: TrainingTask,
        device: Optional[str] = None,
    ):
        self.task = task
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 创建数据加载器
        self.data_loader = TaskDataLoader(task.config)
        
        # 创建 Agent
        self.agent = PPOAgent(
            state_dim=task.config["state_dim"],
            action_dim=task.config["action_dim"],
            config=PPO_CONFIG,
            device=self.device,
        )
        
        # 创建环境
        self.env = self.data_loader.get_env()
        
        # 创建奖励函数
        reward_config = REWARD_CONFIGS.get(task.task_name, {})
        self.reward_func = self._create_reward_func(reward_config)
        
        # 创建训练器
        self.trainer = PPOTrainer(
            agent=self.agent,
            env=self.env,
            reward_func=self.reward_func,
            save_dir=task.config["save_dir"],
        )
        
        self._stop_event = threading.Event()
    
    def _create_reward_func(self, config: Dict) -> Callable:
        """创建奖励函数"""
        reward_type = config.get("type", "simple")
        
        if reward_type == "sharpe":
            return SharpeReward(window=config.get("sharpe_window", 20))
        elif reward_type == "risk_adjusted":
            return RiskAdjustedReward()
        else:
            return SimpleReturnReward()
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个 epoch"""
        # 收集轨迹
        trajectory = self.trainer.collect_trajectory()
        
        # 添加到经验池
        for t in trajectory:
            self.agent.buffer.push(t)
        
        # 计算总奖励
        total_reward = sum(t.reward for t in trajectory)
        
        # PPO 更新
        losses = {}
        if len(self.agent.buffer) >= self.agent.config["batch_size"]:
            batch = self.agent.buffer.sample(self.agent.config["batch_size"])
            losses = self.agent.update(batch)
        
        # 更新任务进度
        self.task.current_epoch = epoch + 1
        self.task.progress = (epoch + 1) / self.task.config["train_epochs"]
        
        if total_reward > self.task.best_reward:
            self.task.best_reward = total_reward
            self.agent.save(f"{self.task.config['save_dir']}/{self.task.config['checkpoint_name']}")
        
        return {
            "epoch": epoch + 1,
            "total_reward": total_reward,
            "best_reward": self.task.best_reward,
            "buffer_size": len(self.agent.buffer),
            **losses,
        }
    
    def train(self, callbacks: Optional[List[Callable]] = None) -> Dict:
        """执行完整训练"""
        self.task.status = TaskStatus.RUNNING
        self.task.start_time = datetime.now()
        self.task.device = self.device
        
        logging.info(f"开始训练任务: {self.task.task_name} | Device: {self.device}")
        
        try:
            num_epochs = self.task.config["train_epochs"]
            log_interval = self.task.config.get("log_interval", 10)
            
            for epoch in range(num_epochs):
                if self._stop_event.is_set():
                    self.task.status = TaskStatus.CANCELLED
                    break
                
                # 训练一个 epoch
                metrics = self.train_epoch(epoch)
                
                # 日志输出
                if (epoch + 1) % log_interval == 0:
                    logging.info(
                        f"[{self.task.task_name}] Epoch {epoch+1}/{num_epochs} | "
                        f"Reward: {metrics['total_reward']:.4f} | "
                        f"Best: {metrics['best_reward']:.4f}"
                    )
                
                # 回调
                if callbacks:
                    for cb in callbacks:
                        cb(self.task, metrics)
            
            # 训练完成
            if self.task.status == TaskStatus.RUNNING:
                self.task.status = TaskStatus.COMPLETED
                self.task.end_time = datetime.now()
                logging.info(f"任务完成: {self.task.task_name}")
        
        except Exception as e:
            self.task.status = TaskStatus.FAILED
            self.task.error_message = str(e)
            self.task.end_time = datetime.now()
            logging.error(f"任务失败: {self.task.task_name} | Error: {e}")
            raise
        
        return self.task.to_dict()
    
    def stop(self):
        """停止训练"""
        self._stop_event.set()
    
    def pause(self):
        """暂停训练"""
        self.task.status = TaskStatus.PAUSED
    
    def resume(self):
        """恢复训练"""
        self.task.status = TaskStatus.RUNNING


# ==================== 多任务训练器 ====================

class MultiTaskTrainer:
    """
    多任务并行训练器
    
    支持功能：
    - 同时训练多个 Agent
    - 独立的数据加载器
    - GPU 资源分配
    - 任务队列管理
    - 任务状态监控
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or MULTI_TASK_CONFIG
        self.tasks: Dict[str, TrainingTask] = {}
        self.task_trainers: Dict[str, SingleTaskTrainer] = {}
        self.task_threads: Dict[str, threading.Thread] = {}
        
        # 任务队列
        self.task_queue: queue.Queue = queue.Queue(maxsize=self.config.get("queue_size", 10))
        
        # 线程池
        self.executor = ThreadPoolExecutor(max_workers=self.config.get("max_parallel_tasks", 2))
        
        # 日志
        self._setup_logging()
        
        # 设备管理
        self._device_manager = DeviceManager()
        
        # 统计
        self._training_stats: Dict[str, List[Dict]] = {}
    
    def _setup_logging(self):
        """设置日志"""
        log_level = self.config.get("log_level", "INFO")
        log_dir = Path(self.config.get("log_dir", str(MULTI_TASK_DIR / "logs")))
        log_dir.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=getattr(logging, log_level),
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_dir / f"multi_task_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            ],
        )
    
    def add_task(self, task_name: str, custom_config: Optional[Dict] = None) -> str:
        """添加训练任务"""
        # 获取任务配置
        base_config = get_task_config(task_name)
        
        # 合并自定义配置
        if custom_config:
            base_config = {**base_config, **custom_config}
        
        # 生成任务 ID
        task_id = f"{task_name}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # 创训练任务
        task = TrainingTask(
            task_id=task_id,
            task_name=task_name,
            config=base_config,
        )
        
        self.tasks[task_id] = task
        self._training_stats[task_id] = []
        
        logging.info(f"添加任务: {task_name} -> {task_id}")
        
        return task_id
    
    def add_tasks(self, task_names: List[str]) -> List[str]:
        """批量添加任务"""
        task_ids = []
        for name in task_names:
            task_id = self.add_task(name)
            task_ids.append(task_id)
        return task_ids
    
    def remove_task(self, task_id: str) -> bool:
        """移除任务"""
        if task_id not in self.tasks:
            return False
        
        # 停止正在运行的任务
        if task_id in self.task_threads:
            self.stop_task(task_id)
        
        del self.tasks[task_id]
        del self._training_stats[task_id]
        
        logging.info(f"移除任务: {task_id}")
        return True
    
    def start_task(self, task_id: str) -> bool:
        """启动单个任务"""
        if task_id not in self.tasks:
            logging.error(f"任务不存在: {task_id}")
            return False
        
        task = self.tasks[task_id]
        
        if task.status == TaskStatus.RUNNING:
            logging.warning(f"任务已在运行: {task_id}")
            return False
        
        # 分配设备
        device = self._device_manager.allocate_device()
        task.device = device
        
        # 创建训练器
        trainer = SingleTaskTrainer(task, device=device)
        self.task_trainers[task_id] = trainer
        
        # 创建训练线程
        def train_wrapper():
            try:
                # 回调函数：记录统计
                def stats_callback(t: TrainingTask, metrics: Dict):
                    self._training_stats[task_id].append({
                        "timestamp": datetime.now().isoformat(),
                        **metrics,
                    })
                
                trainer.train(callbacks=[stats_callback])
            finally:
                # 释放设备
                self._device_manager.release_device(device)
                # 清理资源
                if task_id in self.task_trainers:
                    del self.task_trainers[task_id]
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        thread = threading.Thread(target=train_wrapper, daemon=True)
        thread.start()
        
        self.task_threads[task_id] = thread
        
        logging.info(f"启动任务: {task_id} on {device}")
        return True
    
    def start_all(self) -> Dict[str, bool]:
        """启动所有待处理任务"""
        results = {}
        
        for task_id, task in self.tasks.items():
            if task.status == TaskStatus.PENDING:
                results[task_id] = self.start_task(task_id)
            else:
                results[task_id] = False
        
        return results
    
    def stop_task(self, task_id: str) -> bool:
        """停止任务"""
        if task_id not in self.task_trainers:
            return False
        
        self.task_trainers[task_id].stop()
        
        if task_id in self.task_threads:
            self.task_threads[task_id].join(timeout=5)
            del self.task_threads[task_id]
        
        logging.info(f"停止任务: {task_id}")
        return True
    
    def pause_task(self, task_id: str) -> bool:
        """暂停任务"""
        if task_id not in self.task_trainers:
            return False
        
        self.task_trainers[task_id].pause()
        return True
    
    def resume_task(self, task_id: str) -> bool:
        """恢复任务"""
        if task_id not in self.task_trainers:
            return False
        
        self.task_trainers[task_id].resume()
        return True
    
    def get_task_status(self, task_id: str) -> Optional[Dict]:
        """获取任务状态"""
        if task_id not in self.tasks:
            return None
        return self.tasks[task_id].to_dict()
    
    def get_all_status(self) -> Dict[str, Dict]:
        """获取所有任务状态"""
        return {task_id: task.to_dict() for task_id, task in self.tasks.items()}
    
    def get_task_stats(self, task_id: str) -> List[Dict]:
        """获取任务训练统计"""
        return self._training_stats.get(task_id, [])
    
    def wait_all(self, timeout: Optional[float] = None) -> Dict[str, bool]:
        """等待所有任务完成"""
        results = {}
        start_time = time.time()
        
        while True:
            all_completed = True
            
            for task_id, task in self.tasks.items():
                if task.status == TaskStatus.RUNNING:
                    all_completed = False
                    break
            
            if all_completed:
                break
            
            if timeout and (time.time() - start_time) > timeout:
                logging.warning("等待任务完成超时")
                break
            
            time.sleep(1)
        
        # 返回结果
        for task_id, task in self.tasks.items():
            results[task_id] = task.status == TaskStatus.COMPLETED
        
        return results
    
    def save_checkpoint(self, path: Optional[str] = None) -> str:
        """保存检查点"""
        if path is None:
            path = str(MULTI_TASK_DIR / f"checkpoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        checkpoint = {
            "timestamp": datetime.now().isoformat(),
            "tasks": self.get_all_status(),
            "config": self.config,
        }
        
        with open(path, "w") as f:
            json.dump(checkpoint, f, indent=2)
        
        logging.info(f"保存检查点: {path}")
        return path
    
    def load_checkpoint(self, path: str) -> bool:
        """加载检查点"""
        try:
            with open(path, "r") as f:
                checkpoint = json.load(f)
            
            # 恢复任务状态
            for task_id, task_data in checkpoint["tasks"].items():
                if task_id in self.tasks:
                    self.tasks[task_id].status = TaskStatus(task_data["status"])
                    self.tasks[task_id].progress = task_data["progress"]
                    self.tasks[task_id].best_reward = task_data["best_reward"]
            
            logging.info(f"加载检查点: {path}")
            return True
        
        except Exception as e:
            logging.error(f"加载检查点失败: {e}")
            return False
    
    def shutdown(self):
        """关闭训练器"""
        logging.info("关闭多任务训练器...")
        
        # 停止所有任务
        for task_id in list(self.task_trainers.keys()):
            self.stop_task(task_id)
        
        # 关闭线程池
        self.executor.shutdown(wait=True)
        
        # 保存最终检查点
        self.save_checkpoint()
        
        logging.info("多任务训练器已关闭")


# ==================== 设备管理器 ====================

class DeviceManager:
    """GPU 设备管理器"""
    
    def __init__(self):
        self.available_devices = self._detect_devices()
        self.allocated_devices = set()
        self.lock = threading.Lock()
        
        logging.info(f"可用设备: {self.available_devices}")
    
    def _detect_devices(self) -> List[str]:
        """检测可用设备"""
        devices = []
        
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                devices.append(f"cuda:{i}")
        
        # 添加 CPU
        devices.append("cpu")
        
        return devices
    
    def allocate_device(self, preferred: Optional[str] = None) -> str:
        """分配设备"""
        with self.lock:
            # 优先使用首选设备
            if preferred and preferred not in self.allocated_devices:
                self.allocated_devices.add(preferred)
                return preferred
            
            # 查找空闲设备
            for device in self.available_devices:
                if device not in self.allocated_devices:
                    self.allocated_devices.add(device)
                    return device
            
            # 如果没有空闲设备，返回 CPU
            return "cpu"
    
    def release_device(self, device: str):
        """释放设备"""
        with self.lock:
            if device in self.allocated_devices:
                self.allocated_devices.remove(device)


# ==================== 工厂函数 ====================

def create_multi_task_trainer(config: Optional[Dict] = None) -> MultiTaskTrainer:
    """创建多任务训练器"""
    return MultiTaskTrainer(config)


def create_default_tasks() -> List[str]:
    """创建默认任务列表"""
    return list(TASKS.keys())


def run_training(
    tasks: Optional[List[str]] = None,
    parallel: bool = True,
    wait: bool = True,
) -> Dict[str, Any]:
    """
    便捷训练函数
    
    Args:
        tasks: 任务列表，默认使用所有配置的任务
        parallel: 是否并行训练
        wait: 是否等待完成
    
    Returns:
        训练结果
    """
    # 创建训练器
    trainer = create_multi_task_trainer()
    
    # 添加任务
    if tasks is None:
        tasks = create_default_tasks()
    
    task_ids = trainer.add_tasks(tasks)
    
    # 启动训练
    if parallel:
        trainer.start_all()
    else:
        for task_id in task_ids:
            trainer.start_task(task_id)
    
    # 等待完成
    if wait:
        results = trainer.wait_all()
        trainer.shutdown()
        return results
    
    return {"task_ids": task_ids, "status": "started"}


# ==================== 示例 ====================

if __name__ == "__main__":
    # 示例：运行多任务训练
    print("=" * 50)
    print("多任务训练器示例")
    print("=" * 50)
    
    # 创建训练器
    trainer = create_multi_task_trainer()
    
    # 添加任务
    trainer.add_tasks(["stock_selector", "timing_agent"])
    
    # 打印任务配置
    print("\n任务配置:")
    for task_id, task in trainer.tasks.items():
        print(f"  {task_id}: {task.task_name}")
        print(f"    - 数据类型: {task.config['data_type']}")
        print(f"    - 训练周期: {task.config['start_date']} ~ {task.config['end_date']}")
        print(f"    - 训练轮数: {task.config['train_epochs']}")
    
    # 启动训练（异步）
    print("\n启动训练...")
    trainer.start_all()
    
    # 监控状态
    for _ in range(5):
        time.sleep(2)
        status = trainer.get_all_status()
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 任务状态:")
        for task_id, s in status.items():
            print(f"  {s['task_name']}: {s['status']} ({s['progress']*100:.1f}%)")
        
        # 检查是否全部完成
        if all(s['status'] in ['completed', 'failed'] for s in status.values()):
            break
    
    print("\n训练完成!")
    trainer.shutdown()
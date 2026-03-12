# -*- coding: utf-8 -*-
"""
系统监控 - 负责监控各模块运行状态和心跳
Lily's System Monitor
"""

import time
import psutil
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from threading import Thread, Event
from enum import Enum
from collections import defaultdict
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModuleStatus(Enum):
    """模块状态"""
    HEALTHY = "healthy"       # 健康
    WARNING = "warning"       # 警告
    CRITICAL = "critical"     # 严重
    UNKNOWN = "unknown"       # 未知
    OFFLINE = "offline"       # 离线


@dataclass
class Module:
    """监控模块"""
    name: str
    status: ModuleStatus = ModuleStatus.UNKNOWN
    last_heartbeat: Optional[datetime] = None
    heartbeat_timeout: int = 300  # 心跳超时（秒）
    metrics: Dict[str, Any] = field(default_factory=dict)
    error_count: int = 0
    error_history: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def is_alive(self) -> bool:
        """检查模块是否还存活"""
        if self.last_heartbeat is None:
            return False
        elapsed = (datetime.now() - self.last_heartbeat).total_seconds()
        return elapsed < self.heartbeat_timeout
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "is_alive": self.is_alive(),
            "heartbeat_timeout": self.heartbeat_timeout,
            "metrics": self.metrics,
            "error_count": self.error_count,
            "error_history": self.error_history[-5:],  # 最近5条错误
            "metadata": self.metadata
        }


@dataclass
class SystemMetrics:
    """系统指标"""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    disk_percent: float
    network_sent_mb: float = 0
    network_recv_mb: float = 0
    custom_metrics: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "disk_percent": self.disk_percent,
            "network_sent_mb": self.network_sent_mb,
            "network_recv_mb": self.network_recv_mb,
            **self.custom_metrics
        }


class SystemMonitor:
    """
    系统监控器
    监控各模块运行状态、心跳、系统资源
    """
    
    def __init__(
        self,
        check_interval: int = 60,  # 默认每分钟检查
        heartbeat_timeout: int = 300  # 默认5分钟超时
    ):
        self.check_interval = check_interval
        self.heartbeat_timeout = heartbeat_timeout
        
        # 模块管理
        self.modules: Dict[str, Module] = {}
        
        # 系统指标历史
        self.metrics_history: List[SystemMetrics] = []
        self.max_history = 1440  # 保留24小时（每分钟一条）
        
        # 告警回调
        self.alert_callbacks: List[Callable[[str, ModuleStatus], None]] = []
        
        # 控制
        self._stop_event = Event()
        self._monitor_thread: Optional[Thread] = None
        
        # 统计数据
        self.stats = {
            "total_heartbeats": 0,
            "total_alerts": 0,
            "modules_ever_registered": 0
        }
    
    def register_module(
        self,
        name: str,
        heartbeat_timeout: int = None,
        metadata: Dict[str, Any] = None
    ):
        """注册一个监控模块"""
        module = Module(
            name=name,
            heartbeat_timeout=heartbeat_timeout or self.heartbeat_timeout,
            metadata=metadata or {}
        )
        self.modules[name] = module
        self.stats["modules_ever_registered"] += 1
        logger.info(f"📝 Module registered: {name}")
    
    def unregister_module(self, name: str):
        """注销模块"""
        if name in self.modules:
            del self.modules[name]
            logger.info(f"🗑️ Module unregistered: {name}")
    
    def heartbeat(
        self,
        module_name: str,
        metrics: Dict[str, Any] = None,
        status: ModuleStatus = ModuleStatus.HEALTHY
    ):
        """模块心跳"""
        self.stats["total_heartbeats"] += 1
        
        if module_name not in self.modules:
            # 自动注册未知模块
            self.register_module(module_name)
        
        module = self.modules[module_name]
        module.last_heartbeat = datetime.now()
        module.status = status
        
        if metrics:
            module.metrics.update(metrics)
        
        logger.debug(f"💓 Heartbeat from {module_name}: {status.value}")
    
    def report_error(self, module_name: str, error: str):
        """报告模块错误"""
        if module_name not in self.modules:
            self.register_module(module_name)
        
        module = self.modules[module_name]
        module.error_count += 1
        module.error_history.append(f"[{datetime.now().isoformat()}] {error}")
        
        # 保持错误历史在最近20条
        if len(module.error_history) > 20:
            module.error_history = module.error_history[-20:]
        
        # 更新状态
        if module.error_count >= 5:
            module.status = ModuleStatus.CRITICAL
        elif module.error_count >= 2:
            module.status = ModuleStatus.WARNING
        
        logger.warning(f"⚠️ Error from {module_name}: {error}")
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """收集系统指标"""
        try:
            cpu = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            net = psutil.net_io_counters()
            
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=cpu,
                memory_percent=memory.percent,
                disk_percent=disk.percent,
                network_sent_mb=net.bytes_sent / 1024 / 1024,
                network_recv_mb=net.bytes_recv / 1024 / 1024
            )
        except Exception as e:
            logger.error(f"Error collecting system metrics: {e}")
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=0,
                memory_percent=0,
                disk_percent=0
            )
    
    def _check_modules(self):
        """检查所有模块状态"""
        current_time = datetime.now()
        
        for name, module in self.modules.items():
            if module.last_heartbeat is None:
                # 从未收到心跳
                if module.status != ModuleStatus.OFFLINE:
                    module.status = ModuleStatus.OFFLINE
                    self._trigger_alert(name, ModuleStatus.OFFLINE, "No heartbeat received")
                continue
            
            # 检查心跳超时
            elapsed = (current_time - module.last_heartbeat).total_seconds()
            if elapsed > module.heartbeat_timeout:
                if module.status != ModuleStatus.OFFLINE:
                    module.status = ModuleStatus.OFFLINE
                    self._trigger_alert(name, ModuleStatus.OFFLINE, f"Heartbeat timeout ({elapsed:.0f}s)")
            
            # 检查系统资源影响
            if module.status == ModuleStatus.HEALTHY:
                current_metrics = self.metrics_history[-1] if self.metrics_history else None
                if current_metrics:
                    if current_metrics.cpu_percent > 90:
                        module.status = ModuleStatus.WARNING
                        self._trigger_alert(name, ModuleStatus.WARNING, "High CPU usage")
                    if current_metrics.memory_percent > 90:
                        module.status = ModuleStatus.WARNING
                        self._trigger_alert(name, ModuleStatus.WARNING, "High memory usage")
    
    def _trigger_alert(self, module_name: str, status: ModuleStatus, message: str):
        """触发告警"""
        self.stats["total_alerts"] += 1
        logger.warning(f"🚨 Alert: {module_name} - {status.value}: {message}")
        
        for callback in self.alert_callbacks:
            try:
                callback(module_name, status, message)
            except Exception as e:
                logger.error(f"Error in alert callback: {e}")
    
    def register_alert_callback(self, callback: Callable[[str, ModuleStatus, str], None]):
        """注册告警回调"""
        self.alert_callbacks.append(callback)
    
    def _monitoring_loop(self):
        """监控主循环"""
        while not self._stop_event.is_set():
            self._stop_event.wait(self.check_interval)
            
            if self._stop_event.is_set():
                break
            
            try:
                # 收集系统指标
                metrics = self._collect_system_metrics()
                self.metrics_history.append(metrics)
                
                # 保持历史在限制内
                if len(self.metrics_history) > self.max_history:
                    self.metrics_history = self.metrics_history[-self.max_history:]
                
                # 检查模块状态
                self._check_modules()
                
                logger.debug(
                    f"📊 System: CPU={metrics.cpu_percent:.1f}% "
                    f"MEM={metrics.memory_percent:.1f}% "
                    f"DISK={metrics.disk_percent:.1f}%"
                )
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
    
    def start(self):
        """启动监控"""
        logger.info("🚀 Starting System Monitor...")
        
        self._monitor_thread = Thread(target=self._monitoring_loop, daemon=True)
        self._monitor_thread.start()
        
        logger.info("✅ System Monitor started successfully")
    
    def stop(self):
        """停止监控"""
        logger.info("🛑 Stopping System Monitor...")
        self._stop_event.set()
        
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        
        logger.info("✅ System Monitor stopped")
    
    def get_module_status(self, module_name: str = None) -> Dict[str, Any]:
        """获取模块状态"""
        if module_name:
            if module_name in self.modules:
                return self.modules[module_name].to_dict()
            return {"error": "Module not found"}
        
        return {
            name: module.to_dict()
            for name, module in self.modules.items()
        }
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        current_metrics = self.metrics_history[-1] if self.metrics_history else None
        
        return {
            "timestamp": datetime.now().isoformat(),
            "system": current_metrics.to_dict() if current_metrics else None,
            "modules": self.get_module_status(),
            "stats": self.stats
        }
    
    def get_health_summary(self) -> Dict[str, Any]:
        """获取健康摘要"""
        total = len(self.modules)
        healthy = sum(1 for m in self.modules.values() if m.status == ModuleStatus.HEALTHY)
        warning = sum(1 for m in self.modules.values() if m.status == ModuleStatus.WARNING)
        critical = sum(1 for m in self.modules.values() if m.status == ModuleStatus.CRITICAL)
        offline = sum(1 for m in self.modules.values() if m.status == ModuleStatus.OFFLINE)
        
        return {
            "total_modules": total,
            "healthy": healthy,
            "warning": warning,
            "critical": critical,
            "offline": offline,
            "health_score": (healthy / total * 100) if total > 0 else 0
        }


# 集成调度器和汇报器的管理器
class QuantManager:
    """
    量化交易管理器
    整合任务调度、定期汇报、系统监控
    """
    
    def __init__(self):
        # 延迟导入避免循环依赖
        from task_scheduler import TaskScheduler, TrainingPipeline
        from reporter import BossReporter
        
        # 核心组件
        self.scheduler = TaskScheduler(check_interval=3600)
        self.pipeline = TrainingPipeline(self.scheduler)
        self.reporter = BossReporter(report_interval=3600)
        self.monitor = SystemMonitor(check_interval=60)
        
        # 状态
        self._running = False
    
    def start(self):
        """启动管理器"""
        logger.info("=" * 60)
        logger.info("🌸 Starting Quant Trading Manager")
        logger.info("=" * 60)
        
        # 设置回调
        self.monitor.register_alert_callback(self._on_alert)
        
        # 注册核心模块
        self.monitor.register_module("task_scheduler", heartbeat_timeout=600)
        self.monitor.register_module("reporter", heartbeat_timeout=600)
        self.monitor.register_module("data_fetcher", heartbeat_timeout=300)
        self.monitor.register_module("training", heartbeat_timeout=3600)
        self.monitor.register_module("backtest", heartbeat_timeout=1800)
        
        # 启动各组件
        self.monitor.start()
        self.scheduler.start()
        self.reporter.start()
        
        self._running = True
        
        # 模拟心跳更新（实际应该在各组件中调用）
        self._start_heartbeat_thread()
        
        logger.info("=" * 60)
        logger.info("✅ Quant Trading Manager Started")
        logger.info("=" * 60)
    
    def _start_heartbeat_thread(self):
        """启动心跳线程"""
        def heartbeat_loop():
            while self._running:
                try:
                    # 更新各模块心跳
                    self.monitor.heartbeat("task_scheduler", {
                        "queue_size": self.scheduler.task_queue.qsize(),
                        "running": len(self.scheduler.running_tasks)
                    })
                    
                    # 更新任务状态到汇报器
                    self.reporter.update_task_status(self.scheduler.get_status())
                    
                    # 更新系统指标
                    if self.monitor.metrics_history:
                        latest = self.monitor.metrics_history[-1]
                        self.reporter.update_metrics({
                            "cpu": f"{latest.cpu_percent:.1f}%",
                            "memory": f"{latest.memory_percent:.1f}%",
                            "disk": f"{latest.disk_percent:.1f}%"
                        })
                    
                except Exception as e:
                    logger.error(f"Error in heartbeat: {e}")
                
                time.sleep(30)  # 每30秒更新一次
        
        thread = Thread(target=heartbeat_loop, daemon=True)
        thread.start()
    
    def _on_alert(self, module_name: str, status: ModuleStatus, message: str):
        """告警回调"""
        logger.warning(f"🚨 ALERT: {module_name} - {status.value}: {message}")
        
        # 生成紧急汇报
        self.reporter.send_report()
    
    def stop(self):
        """停止管理器"""
        logger.info("🛑 Stopping Quant Trading Manager...")
        self._running = False
        
        self.reporter.stop()
        self.scheduler.stop()
        self.monitor.stop()
        
        logger.info("✅ Quant Trading Manager Stopped")
    
    def get_status(self) -> Dict[str, Any]:
        """获取整体状态"""
        return {
            "running": self._running,
            "scheduler": self.scheduler.get_status(),
            "monitor": self.monitor.get_system_status(),
            "health": self.monitor.get_health_summary()
        }
    
    def run_training_pipeline(self, metadata: Dict[str, Any] = None):
        """运行训练流水线"""
        self.pipeline.run_full_pipeline(metadata)


# 示例用法
if __name__ == "__main__":
    # 创建管理器
    manager = QuantManager()
    
    # 启动
    manager.start()
    
    # 模拟运行
    try:
        while True:
            time.sleep(60)
            status = manager.get_status()
            print("\n" + "=" * 50)
            print("📊 Status:")
            print(f"  Health Score: {status['health']['health_score']:.1f}%")
            print(f"  Healthy Modules: {status['health']['healthy']}/{status['health']['total_modules']}")
            print("=" * 50)
    except KeyboardInterrupt:
        manager.stop()
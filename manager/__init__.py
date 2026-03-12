# -*- coding: utf-8 -*-
"""
量化交易团队管理模块
"""
import warnings

# 检查 psutil 是否可用
PSUTIL_AVAILABLE = False
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    warnings.warn("psutil 未安装，SystemMonitor 不可用")

from .task_scheduler import (
    TaskScheduler,
    TrainingPipeline,
    Task,
    TaskStatus,
    TaskType
)

from .reporter import (
    Reporter,
    BossReporter,
    Report,
    ReportLevel
)

if PSUTIL_AVAILABLE:
    from .monitor import (
        SystemMonitor,
        QuantManager,
        Module,
        ModuleStatus,
        SystemMetrics
    )
    __all__ = [
        # Task Scheduler
        "TaskScheduler",
        "TrainingPipeline",
        "Task",
        "TaskStatus",
        "TaskType",
        
        # Reporter
        "Reporter",
        "BossReporter",
        "Report",
        "ReportLevel",
        
        # Monitor
        "SystemMonitor",
        "QuantManager",
        "Module",
        "ModuleStatus",
        "SystemMetrics",
        
        # 标志
        "PSUTIL_AVAILABLE",
    ]
else:
    __all__ = [
        # Task Scheduler
        "TaskScheduler",
        "TrainingPipeline",
        "Task",
        "TaskStatus",
        "TaskType",
        
        # Reporter
        "Reporter",
        "BossReporter",
        "Report",
        "ReportLevel",
        
        # 标志
        "PSUTIL_AVAILABLE",
    ]

__version__ = "1.0.0"
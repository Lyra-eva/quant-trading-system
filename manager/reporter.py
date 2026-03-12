# -*- coding: utf-8 -*-
"""
定期汇报器 - 负责向 Boss 汇报训练状态
Lily's Regular Reporter
"""

import time
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from threading import Thread, Event
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReportLevel(Enum):
    """汇报级别"""
    BRIEF = "brief"         # 简短汇报
    NORMAL = "normal"       # 正常汇报
    DETAILED = "detailed"   # 详细汇报
    ALERT = "alert"         # 警报汇报


@dataclass
class Report:
    """汇报内容"""
    timestamp: datetime
    level: ReportLevel
    title: str
    content: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    tasks_summary: Dict[str, Any] = field(default_factory=dict)
    alerts: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


class Reporter:
    """
    定期汇报器
    支持定时汇报、自定义汇报模板、多种输出渠道
    """
    
    def __init__(
        self,
        report_interval: int = 3600,  # 默认每小时汇报
        on_report: Optional[Callable[[Report], None]] = None
    ):
        self.report_interval = report_interval
        self.on_report = on_report
        
        # 状态追踪
        self.last_report_time: Optional[datetime] = None
        self.report_history: List[Report] = []
        self._stop_event = Event()
        self._reporter_thread: Optional[Thread] = None
        
        # 指标数据
        self.current_metrics = {}
        self.task_status = {}
        
        # 汇报模板
        self._templates = {
            ReportLevel.BRIEF: self._template_brief,
            ReportLevel.NORMAL: self._template_normal,
            ReportLevel.DETAILED: self._template_detailed,
            ReportLevel.ALERT: self._template_alert,
        }
    
    def update_metrics(self, metrics: Dict[str, Any]):
        """更新当前指标"""
        self.current_metrics.update(metrics)
    
    def update_task_status(self, status: Dict[str, Any]):
        """更新任务状态"""
        self.task_status = status
    
    def _template_brief(self, report: Report) -> str:
        """简短汇报模板"""
        return f"""
🌸 **训练简报** - {report.timestamp.strftime('%H:%M')}

✅ 任务完成: {report.tasks_summary.get('completed', 0)}
⏳ 进行中: {report.tasks_summary.get('running', 0)}
❌ 失败: {report.tasks_summary.get('failed', 0)}

{report.alerts[0] if report.alerts else '状态正常'}
"""
    
    def _template_normal(self, report: Report) -> str:
        """正常汇报模板"""
        lines = [
            f"🌸 **量化训练汇报** - {report.timestamp.strftime('%Y-%m-%d %H:%M')}",
            "",
            "📊 **任务概览**",
            f"  • 待处理: {report.tasks_summary.get('pending', 0)}",
            f"  • 进行中: {report.tasks_summary.get('running', 0)}",
            f"  • 已完成: {report.tasks_summary.get('completed', 0)}",
            f"  • 失败: {report.tasks_summary.get('failed', 0)}",
            "",
        ]
        
        if report.metrics:
            lines.append("📈 **关键指标**")
            for key, value in report.metrics.items():
                if isinstance(value, float):
                    lines.append(f"  • {key}: {value:.4f}")
                else:
                    lines.append(f"  • {key}: {value}")
            lines.append("")
        
        if report.alerts:
            lines.append("⚠️ **提醒**")
            for alert in report.alerts:
                lines.append(f"  • {alert}")
            lines.append("")
        
        if report.recommendations:
            lines.append("💡 **建议**")
            for rec in report.recommendations:
                lines.append(f"  • {rec}")
        
        return "\n".join(lines)
    
    def _template_detailed(self, report: Report) -> str:
        """详细汇报模板"""
        lines = [
            f"🌸 **量化训练详细汇报** - {report.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 50,
            "",
            "📋 **任务状态详情**",
            json.dumps(report.tasks_summary, indent=2, ensure_ascii=False),
            "",
        ]
        
        if report.metrics:
            lines.append("📊 **性能指标**")
            lines.append(json.dumps(report.metrics, indent=2, ensure_ascii=False))
            lines.append("")
        
        if report.alerts:
            lines.append("⚠️ **告警信息**")
            for alert in report.alerts:
                lines.append(f"  ❗ {alert}")
            lines.append("")
        
        if report.recommendations:
            lines.append("💡 **优化建议**")
            for rec in report.recommendations:
                lines.append(f"  → {rec}")
            lines.append("")
        
        lines.append("=" * 50)
        return "\n".join(lines)
    
    def _template_alert(self, report: Report) -> str:
        """警报汇报模板"""
        lines = [
            "🚨 **训练警报**",
            f"时间: {report.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        ]
        
        for alert in report.alerts:
            lines.append(f"❗ {alert}")
        
        return "\n".join(lines)
    
    def _generate_report(self, level: ReportLevel = ReportLevel.NORMAL) -> Report:
        """生成汇报"""
        # 构建任务摘要
        task_summary = {
            "pending": self.task_status.get("queue_size", 0),
            "running": self.task_status.get("running_tasks", 0),
            "completed": self.task_status.get("stats", {}).get("completed_tasks", 0),
            "failed": self.task_status.get("stats", {}).get("failed_tasks", 0),
        }
        
        # 生成告警
        alerts = []
        recommendations = []
        
        if task_summary["failed"] > 0:
            alerts.append(f"有 {task_summary['failed']} 个任务失败，请检查日志")
            recommendations.append("建议查看失败任务详情，进行问题排查")
        
        if task_summary["running"] > 3:
            alerts.append("同时运行任务过多，可能资源不足")
            recommendations.append("建议调整并发设置，优化资源分配")
        
        if self.task_status.get("running_task_details"):
            # 检查是否有长时间运行的任务
            for task in self.task_status["running_task_details"]:
                started = task.get("started_at")
                if started:
                    start_time = datetime.fromisoformat(started.replace('Z', '+00:00'))
                    duration = (datetime.now() - start_time).total_seconds()
                    if duration > 7200:  # 2小时
                        alerts.append(f"任务 {task['task_id']} 运行超过2小时，可能卡住")
        
        # 构建汇报对象
        report = Report(
            timestamp=datetime.now(),
            level=level,
            title=f"训练汇报 - {datetime.now().strftime('%H:%M')}",
            content="",  # 由模板生成
            metrics=self.current_metrics.copy(),
            tasks_summary=task_summary,
            alerts=alerts,
            recommendations=recommendations
        )
        
        # 使用模板生成内容
        report.content = self._templates[level](report)
        
        return report
    
    def _reporting_loop(self):
        """汇报主循环"""
        while not self._stop_event.is_set():
            # 等待下一个汇报周期
            self._stop_event.wait(self.report_interval)
            
            if self._stop_event.is_set():
                break
            
            # 生成汇报
            try:
                report = self._generate_report()
                self.report_history.append(report)
                self.last_report_time = datetime.now()
                
                logger.info(f"📋 Generating report: {report.title}")
                
                # 调用汇报回调
                if self.on_report:
                    self.on_report(report)
                else:
                    # 默认打印到日志
                    logger.info(report.content)
                    
            except Exception as e:
                logger.error(f"Error generating report: {e}")
    
    def start(self):
        """启动汇报器"""
        logger.info("🚀 Starting Reporter...")
        
        self._reporter_thread = Thread(target=self._reporting_loop, daemon=True)
        self._reporter_thread.start()
        
        # 立即生成一次汇报
        report = self._generate_report()
        if self.on_report:
            self.on_report(report)
        else:
            logger.info(report.content)
        
        logger.info("✅ Reporter started successfully")
    
    def stop(self):
        """停止汇报器"""
        logger.info("🛑 Stopping Reporter...")
        self._stop_event.set()
        
        if self._reporter_thread:
            self._reporter_thread.join(timeout=5)
        
        logger.info("✅ Reporter stopped")
    
    def send_report(self, level: ReportLevel = ReportLevel.NORMAL):
        """手动发送汇报"""
        report = self._generate_report(level)
        
        if self.on_report:
            self.on_report(report)
        
        return report
    
    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取汇报历史"""
        return [
            {
                "timestamp": r.timestamp.isoformat(),
                "level": r.level.value,
                "title": r.title,
                "content": r.content,
                "metrics": r.metrics,
                "tasks_summary": r.tasks_summary,
                "alerts": r.alerts,
                "recommendations": r.recommendations
            }
            for r in self.report_history[-limit:]
        ]


# Boss 汇报格式化器
class BossReporter(Reporter):
    """
    专门向 Boss 汇报的报告器
    继承自 Reporter，使用更适合 Boss 阅读的格式
    """
    
    def __init__(self, report_interval: int = 3600, boss_callback=None):
        super().__init__(report_interval, boss_callback)
        self.boss_name = "Boss"
    
    def _template_brief(self, report: Report) -> str:
        """Boss 简短汇报 - 更加友好"""
        completed = report.tasks_summary.get('completed', 0)
        failed = report.tasks_summary.get('failed', 0)
        
        status_emoji = "✅" if failed == 0 else "⚠️"
        status_text = "一切顺利" if failed == 0 else "需要关注"
        
        return f"""
🌸 **训练进度汇报**

{status_emoji} {status_text}

📊 今日完成: {completed} 个任务
⏳ 进行中: {report.tasks_summary.get('running', 0)} 个

{f"⚠️ 有 {failed} 个任务失败，已自动重试" if failed > 0 else "无异常"}
"""
    
    def _template_normal(self, report: Report) -> str:
        """Boss 正常汇报 - 更加详细但清晰"""
        completed = report.tasks_summary.get('completed', 0)
        failed = report.tasks_summary.get('failed', 0)
        running = report.tasks_summary.get('running', 0)
        
        lines = [
            f"🌸 **训练汇报** - {report.timestamp.strftime('%H:%M')}",
            "",
        ]
        
        # 核心指标
        if report.metrics:
            lines.append("📈 核心表现")
            for key, value in list(report.metrics.items())[:3]:  # 最多显示3个
                if isinstance(value, float):
                    lines.append(f"   {key}: {value:.4f}")
                else:
                    lines.append(f"   {key}: {value}")
            lines.append("")
        
        # 任务状态
        lines.append(f"📊 任务状态: ✅ {completed} | ⏳ {running} | ❌ {failed}")
        
        # 告警
        if report.alerts:
            lines.append("")
            lines.append("⚠️ 需要关注:")
            for alert in report.alerts[:2]:  # 最多显示2条
                lines.append(f"   • {alert}")
        
        # 建议
        if report.recommendations:
            lines.append("")
            lines.append("💡 建议:")
            for rec in report.recommendations[:2]:
                lines.append(f"   • {rec}")
        
        return "\n".join(lines)


# 示例用法
if __name__ == "__main__":
    # 示例回调函数 - 实际使用时连接到消息系统
    def on_report_to_boss(report: Report):
        print("\n" + "=" * 50)
        print("发送给 Boss:")
        print("=" * 50)
        print(report.content)
        print("=" * 50)
    
    # 创建 Boss 汇报器（每小时汇报）
    reporter = BossReporter(report_interval=60, boss_callback=on_report_to_boss)
    
    # 模拟更新一些指标
    reporter.update_metrics({
        "sharpe_ratio": 1.85,
        "total_return": 0.152,
        "max_drawdown": -0.08,
        "win_rate": 0.62
    })
    
    # 模拟任务状态
    reporter.update_task_status({
        "queue_size": 3,
        "running_tasks": 2,
        "stats": {
            "completed_tasks": 15,
            "failed_tasks": 1,
            "total_tasks": 18
        },
        "running_task_details": [
            {"task_id": "training_20260311_143000", "started_at": "2026-03-11T14:30:00"}
        ]
    })
    
    # 启动（使用较短的间隔以便演示）
    reporter.start()
    
    # 模拟运行
    try:
        while True:
            time.sleep(30)
    except KeyboardInterrupt:
        reporter.stop()
# -*- coding: utf-8 -*-
"""
Web 监控面板 - 纯Python内置模块，无需额外安装
Boss's Training Monitor Dashboard
"""

import json
import os
import time
import logging
import threading
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 状态文件路径
STATUS_FILE = "/home/admin/.openclaw/workspace/quant/manager/status.json"
PORT = 5000

# =====================
# 模拟数据（实际运行时从真实系统读取）
# =====================
def get_status_data():
    """获取状态数据（从文件或模拟）"""
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load status file: {e}")
    
    # 默认模拟数据
    return {
        "timestamp": datetime.now().isoformat(),
        "training": {
            "overall_status": "running",
            "current_epoch": 45,
            "total_epochs": 100,
            "progress": 45,
            "start_time": "2026-03-11T20:00:00",
            "estimated_finish": "2026-03-12T02:00:00"
        },
        "backtest": {
            "status": "running",
            "progress": 68,
            "symbols_tested": 68,
            "total_symbols": 100,
            "current_symbol": "600519"
        },
        "agents": {
            "data_fetcher": {"status": "healthy", "last_update": "2026-03-11T23:45:00", "data_loaded": "1.2GB"},
            "feature_engineer": {"status": "healthy", "last_update": "2026-03-11T23:44:00", "features_created": 156},
            "model_trainer": {"status": "training", "last_update": "2026-03-11T23:45:00", "current_model": "DQN-v3"},
            "risk_manager": {"status": "healthy", "last_update": "2026-03-11T23:45:00", "positions": 5},
            "portfolio_optimizer": {"status": "idle", "last_update": "2026-03-11T23:30:00"}
        },
        "metrics": {
            "total_return": 23.5,
            "sharpe_ratio": 1.85,
            "max_drawdown": -8.2,
            "win_rate": 62.3,
            "profit_factor": 1.92,
            "total_trades": 1247
        },
        "system": {
            "cpu": 45.2,
            "memory": 62.8,
            "disk": 35.1,
            "gpu": 78.5
        }
    }


# =====================
# HTML 页面
# =====================
HTML_PAGE = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Quant Training Monitor</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #eee;
        }
        .container { max-width: 1400px; margin: 0 auto; padding: 20px; }
        header { 
            text-align: center; 
            padding: 30px 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 30px;
        }
        h1 { 
            font-size: 2.5em; 
            background: linear-gradient(90deg, #00d4ff, #7b2cbf);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }
        .last-update { color: #888; font-size: 0.9em; }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .card {
            background: rgba(255,255,255,0.05);
            border-radius: 15px;
            padding: 25px;
            border: 1px solid rgba(255,255,255,0.1);
            transition: transform 0.3s, box-shadow 0.3s;
        }
        .card:hover { transform: translateY(-5px); box-shadow: 0 10px 30px rgba(0,0,0,0.3); }
        .card-title { font-size: 1.2em; color: #00d4ff; margin-bottom: 20px; display: flex; align-items: center; gap: 10px; }
        
        .status-badge {
            display: inline-block; padding: 4px 12px; border-radius: 20px;
            font-size: 0.8em; font-weight: bold;
        }
        .status-healthy { background: #10b981; color: white; }
        .status-training { background: #f59e0b; color: white; }
        .status-running { background: #3b82f6; color: white; }
        .status-idle { background: #6b7280; color: white; }
        
        .metric-row { display: flex; justify-content: space-between; padding: 12px 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
        .metric-label { color: #888; }
        .metric-value { font-weight: bold; color: #fff; }
        .metric-value.positive { color: #10b981; }
        .metric-value.negative { color: #ef4444; }
        
        .progress-bar { height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; overflow: hidden; margin-top: 10px; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #00d4ff, #7b2cbf); border-radius: 4px; transition: width 0.5s; }
        
        .agents-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 15px; }
        .agent-item { background: rgba(0,0,0,0.2); padding: 15px; border-radius: 10px; text-align: center; }
        .agent-name { font-weight: bold; margin-bottom: 8px; color: #ddd; }
        
        .metrics-highlight { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 30px; }
        .highlight-card { background: linear-gradient(135deg, rgba(0,212,255,0.1), rgba(123,44,191,0.1)); padding: 20px; border-radius: 12px; text-align: center; border: 1px solid rgba(0,212,255,0.2); }
        .highlight-value { font-size: 2em; font-weight: bold; margin-bottom: 5px; }
        .highlight-label { color: #888; font-size: 0.9em; }
        
        .btn-refresh { background: linear-gradient(90deg, #00d4ff, #7b2cbf); border: none; color: white; padding: 10px 25px; border-radius: 20px; cursor: pointer; font-size: 1em; margin-top: 20px; }
        .btn-refresh:hover { opacity: 0.9; }
        
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        .live-indicator { display: inline-block; width: 8px; height: 8px; background: #10b981; border-radius: 50%; margin-left: 10px; animation: pulse 2s infinite; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 Quant Training Monitor <span class="live-indicator"></span></h1>
            <p class="last-update">Last updated: <span id="lastUpdate">--</span></p>
        </header>
        
        <div class="metrics-highlight">
            <div class="highlight-card"><div class="highlight-value positive" id="totalReturn">--</div><div class="highlight-label">Total Return</div></div>
            <div class="highlight-card"><div class="highlight-value" id="sharpeRatio">--</div><div class="highlight-label">Sharpe Ratio</div></div>
            <div class="highlight-card"><div class="highlight-value negative" id="maxDrawdown">--</div><div class="highlight-label">Max Drawdown</div></div>
            <div class="highlight-card"><div class="highlight-value" id="winRate">--</div><div class="highlight-label">Win Rate</div></div>
        </div>
        
        <div class="grid">
            <div class="card">
                <div class="card-title">🏋️ Training Status <span class="status-badge status-training" id="trainingStatus">--</span></div>
                <div class="metric-row"><span class="metric-label">Current Epoch</span><span class="metric-value" id="currentEpoch">--</span></div>
                <div class="metric-row"><span class="metric-label">Total Epochs</span><span class="metric-value" id="totalEpochs">--</span></div>
                <div class="metric-row"><span class="metric-label">Progress</span><span class="metric-value" id="trainingProgress">--</span></div>
                <div class="progress-bar"><div class="progress-fill" id="trainingProgressBar" style="width: 0%"></div></div>
            </div>
            
            <div class="card">
                <div class="card-title">🔄 Backtest Status <span class="status-badge status-running" id="backtestStatus">--</span></div>
                <div class="metric-row"><span class="metric-label">Progress</span><span class="metric-value" id="backtestProgress">--</span></div>
                <div class="progress-bar"><div class="progress-fill" id="backtestProgressBar" style="width: 0%"></div></div>
                <div class="metric-row"><span class="metric-label">Symbols Tested</span><span class="metric-value" id="symbolsTested">--</span></div>
                <div class="metric-row"><span class="metric-label">Current Symbol</span><span class="metric-value" id="currentSymbol">--</span></div>
            </div>
            
            <div class="card">
                <div class="card-title">💻 System Resources</div>
                <div class="metric-row"><span class="metric-label">CPU</span><span class="metric-value" id="cpuUsage">--</span></div>
                <div class="metric-row"><span class="metric-label">Memory</span><span class="metric-value" id="memoryUsage">--</span></div>
                <div class="metric-row"><span class="metric-label">Disk</span><span class="metric-value" id="diskUsage">--</span></div>
                <div class="metric-row"><span class="metric-label">GPU</span><span class="metric-value" id="gpuUsage">--</span></div>
            </div>
        </div>
        
        <div class="card">
            <div class="card-title">🤖 Agent Status</div>
            <div class="agents-grid" id="agentsGrid"></div>
        </div>
        
        <div style="text-align: center;">
            <button class="btn-refresh" onclick="refreshData()">🔄 Refresh</button>
        </div>
    </div>
    
    <script>
        function getStatusBadge(status) {
            const m = {'healthy': 'status-healthy', 'training': 'status-training', 'running': 'status-running', 'idle': 'status-idle'};
            return m[status] || 'status-idle';
        }
        
        function formatTime(iso) { return iso ? new Date(iso).toLocaleString('zh-CN') : '--'; }
        
        function updateMetrics(data) {
            const m = data.metrics || {};
            document.getElementById('totalReturn').textContent = (m.total_return || 0) + '%';
            document.getElementById('sharpeRatio').textContent = m.sharpe_ratio || '--';
            document.getElementById('maxDrawdown').textContent = (m.max_drawdown || 0) + '%';
            document.getElementById('winRate').textContent = (m.win_rate || 0) + '%';
            
            const t = data.training || {};
            document.getElementById('trainingStatus').textContent = t.overall_status || '--';
            document.getElementById('currentEpoch').textContent = t.current_epoch || '--';
            document.getElementById('totalEpochs').textContent = t.total_epochs || '--';
            document.getElementById('trainingProgress').textContent = (t.progress || 0) + '%';
            document.getElementById('trainingProgressBar').style.width = (t.progress || 0) + '%';
            
            const b = data.backtest || {};
            document.getElementById('backtestStatus').textContent = b.status || '--';
            document.getElementById('backtestProgress').textContent = (b.progress || 0) + '%';
            document.getElementById('backtestProgressBar').style.width = (b.progress || 0) + '%';
            document.getElementById('symbolsTested').textContent = (b.symbols_tested || 0) + '/' + (b.total_symbols || 0);
            document.getElementById('currentSymbol').textContent = b.current_symbol || '--';
            
            const s = data.system || {};
            document.getElementById('cpuUsage').textContent = (s.cpu || 0) + '%';
            document.getElementById('memoryUsage').textContent = (s.memory || 0) + '%';
            document.getElementById('diskUsage').textContent = (s.disk || 0) + '%';
            document.getElementById('gpuUsage').textContent = (s.gpu || 0) + '%';
            
            const agents = data.agents || {};
            const grid = document.getElementById('agentsGrid');
            grid.innerHTML = '';
            for (const [name, info] of Object.entries(agents)) {
                grid.innerHTML += `<div class="agent-item"><div class="agent-name">${name}</div><span class="status-badge ${getStatusBadge(info.status)}">${info.status}</span></div>`;
            }
            
            document.getElementById('lastUpdate').textContent = formatTime(data.timestamp);
        }
        
        async function refreshData() {
            try {
                const r = await fetch('/api/status');
                const data = await r.json();
                updateMetrics(data);
            } catch(e) { console.error(e); }
        }
        
        refreshData();
        setInterval(refreshData, 5000);
    </script>
</body>
</html>
'''


class RequestHandler(BaseHTTPRequestHandler):
    """HTTP请求处理"""
    
    def log_message(self, format, *args):
        logger.info(f"{self.address_string()} - {format % args}")
    
    def do_GET(self):
        parsed = urlparse(self.path)
        
        if parsed.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
        
        elif parsed.path == '/api/status':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            data = get_status_data()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        parsed = urlparse(self.path)
        
        if parsed.path == '/api/save-status':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            
            try:
                data = json.loads(body)
                with open(STATUS_FILE, 'w') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"success": true}')
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        
        else:
            self.send_response(404)
            self.end_headers()


def generate_demo_data():
    """生成演示数据"""
    import random
    
    while True:
        data = {
            "timestamp": datetime.now().isoformat(),
            "training": {
                "overall_status": "running",
                "current_epoch": random.randint(40, 55),
                "total_epochs": 100,
                "progress": random.randint(40, 55),
                "start_time": "2026-03-11T20:00:00"
            },
            "backtest": {
                "status": "running",
                "progress": random.randint(60, 85),
                "symbols_tested": random.randint(60, 85),
                "total_symbols": 100,
                "current_symbol": f"60051{random.randint(0,9)}"
            },
            "agents": {
                "data_fetcher": {"status": "healthy", "last_update": datetime.now().isoformat()},
                "feature_engineer": {"status": "healthy", "last_update": datetime.now().isoformat()},
                "model_trainer": {"status": "training", "last_update": datetime.now().isoformat()},
                "risk_manager": {"status": "healthy", "last_update": datetime.now().isoformat()},
                "portfolio_optimizer": {"status": "idle", "last_update": datetime.now().isoformat()}
            },
            "metrics": {
                "total_return": round(random.uniform(20, 30), 1),
                "sharpe_ratio": round(random.uniform(1.5, 2.2), 2),
                "max_drawdown": round(random.uniform(-10, -5), 1),
                "win_rate": round(random.uniform(55, 70), 1),
                "profit_factor": round(random.uniform(1.5, 2.5), 2),
                "total_trades": random.randint(1000, 1500)
            },
            "system": {
                "cpu": round(random.uniform(30, 70), 1),
                "memory": round(random.uniform(50, 80), 1),
                "disk": round(random.uniform(30, 50), 1),
                "gpu": round(random.uniform(50, 95), 1)
            }
        }
        
        with open(STATUS_FILE, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        time.sleep(5)


def start_demo_mode():
    """启动演示模式"""
    thread = threading.Thread(target=generate_demo_data, daemon=True)
    thread.start()
    logger.info("🎯 Demo mode started")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Quant Training Web Monitor')
    parser.add_argument('--demo', action='store_true', help='Run with demo data')
    parser.add_argument('--port', type=int, default=5000, help='Port')
    args = parser.parse_args()
    
    if args.demo:
        start_demo_mode()
    
    server = HTTPServer(('0.0.0.0', args.port), RequestHandler)
    logger.info(f"🚀 Starting Web Monitor on http://0.0.0.0:{args.port}")
    logger.info(f"   Open http://localhost:{args.port} in your browser")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("🛑 Shutting down...")
        server.shutdown()
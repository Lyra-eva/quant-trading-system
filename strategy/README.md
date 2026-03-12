# 股票池方案 V2

三套股票池方案对比实验系统

## 方案概述

| 方案 | 名称 | 核心逻辑 | 风险等级 |
|------|------|----------|----------|
| 方案A | 资金流模式 | 主力资金净流入 + 换手率筛选 | 稳健 |
| 方案B | 动量模式 | 20日涨幅排名 + 量价齐升 | 平衡 |
| 方案C | 题材模式 | 热门题材 + 板块内涨幅排名 | 激进 |

## 文件结构

```
quant/strategy/
├── stock_pool_v2.py           # 三套方案实现
├── stock_pool_config.py       # 配置文件
├── stock_pool_backtest.py     # 快速回测脚本
├── stock_pool_demo.py         # 演示脚本
└── README.md                  # 本文档
```

## 使用方法

### 1. 运行演示

```bash
cd /home/admin/.openclaw/workspace
python quant/strategy/stock_pool_demo.py
```

### 2. 运行选股

```bash
python quant/strategy/stock_pool_v2.py
```

### 3. 运行回测

```bash
python quant/strategy/stock_pool_backtest.py
```

## 方案详解

### 方案A：资金流模式

**选取条件：**
- 近5日主力净流入前50

**附加条件：**
- 换手率 > 5%
- 流通市值 50亿-500亿

**适用场景：** 偏好稳健收益，关注资金面

### 方案B：动量模式

**选取条件：**
- 近20日涨幅前50

**附加条件：**
- 近5日涨幅 > 0
- 量比 > 1.5 且价格上涨

**适用场景：** 趋势跟踪，中等风险偏好

### 方案C：题材模式

**选取条件：**
- 所属热门题材（AI/新能源/半导体等）
- 题材内涨幅前3
- 板块整体涨幅 > 3%

**适用场景：** 追求高收益，能承受较大波动

## 配置参数

在 `stock_pool_config.py` 中修改：

```python
# 方案A配置
FUND_FLOW_CONFIG = {
    "top_n": 50,                  # 选股数量
    "days": 5,                    # 统计天数
    "turnover_rate_min": 5.0,     # 换手率要求
    "market_cap_min": 50e8,       # 最小市值
    "market_cap_max": 500e8,      # 最大市值
}

# 方案B配置
MOMENTUM_CONFIG = {
    "top_n": 50,
    "period": 20,
    "recent_return_min": 0,
    "volume_ratio_min": 1.5,
}

# 方案C配置
CONCEPT_CONFIG = {
    "hot_topics": ["AI", "新能源", ...],
    "top_n_per_concept": 3,
    "concept_return_min": 3.0,
}
```

## 独立使用

```python
from quant.strategy.stock_pool_v2 import (
    FundFlowPool,
    MomentumPool,
    ConceptPool,
)

# 只使用方案A
pool_a = FundFlowPool()
stocks_a = pool_a.select()

# 只使用方案B
pool_b = MomentumPool()
stocks_b = pool_b.select()

# 只使用方案C
pool_c = ConceptPool()
stocks_c = pool_c.select()
```

## 回测

回测脚本支持：
- 单次回测
- 滚动回测
- 模拟回测（无需API）

```python
from quant.strategy.stock_pool_backtest import QuickBacktest

backtest = QuickBacktest()
result = backtest.run_backtest("A")  # 回测方案A
```

## 输出

运行后会生成：
- `stock_pool_results.json` - 选股结果
- `backtest_results.json` - 回测结果

## 注意事项

1. 需要有效的 Tushare Token
2. 方案C需要概念板块数据支持
3. 建议先用模拟回测验证策略效果
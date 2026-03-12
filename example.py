"""量化交易示例脚本

Usage:
    python3 example.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from quant.tushare import DataFetcher, VectorBTAdapter


def main():
    # 初始化
    fetcher = DataFetcher()
    adapter = VectorBTAdapter()
    
    # 1. 获取日线数据
    print("=" * 50)
    print("1. 获取日线数据")
    print("=" * 50)
    df = fetcher.get_daily_data("000001.SZ", "20240101", "20240301")
    print(f"获取到 {len(df)} 条数据")
    print(df.head(3))
    
    # 2. 数据清洗
    print("\n" + "=" * 50)
    print("2. 数据清洗")
    print("=" * 50)
    df_clean = fetcher.clean_data(df)
    print(f"清洗后 {len(df_clean)} 条")
    
    # 3. 转换为 VectorBT 格式
    print("\n" + "=" * 50)
    print("3. VectorBT 格式转换")
    print("=" * 50)
    vbt_df = adapter.to_vectorbt(df_clean)
    print(vbt_df.head(3))
    print(f"Index: {type(vbt_df.index).__name__}")
    
    # 4. 批量获取多只股票
    print("\n" + "=" * 50)
    print("4. 批量获取股票")
    print("=" * 50)
    stocks = fetcher.get_multiple_stocks(
        ["000001.SZ", "600519.SH"],
        "20240101", "20240301"
    )
    for code, data in stocks.items():
        print(f"{code}: {len(data)} 条")
    
    print("\n完成!")


if __name__ == "__main__":
    main()
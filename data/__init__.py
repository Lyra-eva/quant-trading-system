"""
数据模块
"""
from quant.data.local_db import LocalDB, db
from quant.data.ths_concept import THSConcept, ths_concept

__all__ = ["LocalDB", "db", "THSConcept", "ths_concept"]
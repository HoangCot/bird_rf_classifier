"""Đưa thư mục gốc dự án vào sys.path để chạy ``pytest`` từ mọi thư mục."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

"""LLM이 손끝 좌표를 정하고 로컬 코드가 SO-101을 움직이는 에이전트."""

import os
import sys
from pathlib import Path

# conda 환경을 활성화하지 않고 실행하면 numpy가 BLAS DLL을 찾지 못해 프로세스가 죽는다.
_dlls = Path(sys.prefix) / "Library" / "bin"
if _dlls.is_dir():
    os.environ["PATH"] = f"{_dlls}{os.pathsep}{os.environ.get('PATH', '')}"
# lerobot이 불러오는 libomp와 MKL의 libiomp5가 충돌하므로 MKL은 OpenMP 없이 쓴다.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

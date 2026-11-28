"""
medir.py — corre el evaluador oficial (tp_cifar100/evaluar.py) sin tocarlo.

Por qué existe: evaluar.py fija PYTHONHASHSEED=0 relanzándose con os.execv, y en
Windows eso deja la consola sin salida. Acá la variable ya viene fijada (y la
salida en UTF-8), así que evaluar.py corre de una.

Uso (desde la raíz del repo; todos los argumentos pasan tal cual a evaluar.py):
    uv run python medir.py corridas/b_res/b_res.onnx --rapido
    uv run python medir.py corridas/b_res/b_res.onnx --json corridas/b_res/evaluacion.json
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

EVALUAR = Path(__file__).resolve().parent / "tp_cifar100" / "evaluar.py"

if __name__ == "__main__":
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}
    sys.exit(subprocess.call([sys.executable, str(EVALUAR), *sys.argv[1:]], env=env))

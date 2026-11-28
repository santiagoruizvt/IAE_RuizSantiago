"""
Utilidades compartidas: hace importables los módulos de la cátedra (tp_cifar100/)
sin copiarlos ni modificarlos.

    import comun  # noqa: F401  (antes de importar datos / modelos / evaluar)
    from datos import cargar_splits
"""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
TP = RAIZ / "tp_cifar100"
CORRIDAS = RAIZ / "corridas"      # salida de los entrenamientos
ENTREGA = RAIZ / "entrega"        # .onnx finales (bronce.onnx, plata.onnx, oro.onnx)

if str(TP) not in sys.path:
    sys.path.insert(0, str(TP))

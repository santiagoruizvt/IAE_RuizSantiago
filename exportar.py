"""
exportar.py — genera el .onnx a partir de un .pth guardado por entrenar.py.

Sirve para rescatar un entrenamiento cuyo export falló (o para re-exportar).
El .onnx queda al lado del .pth, con el mismo nombre (o en --salida).

Uso (desde la raíz):
    uv run python exportar.py corridas/b_res_32x3_64x1/b_res_32x3_64x1.pth
    python exportar.py corridas/scr_b_res_32x2_64x1/scr_b_res_32x2_64x1.pth     # en Colab
"""

from __future__ import annotations

import argparse
from pathlib import Path

import comun  # noqa: F401
import torch

from modelos import construir, exportar_onnx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pth", type=Path)
    ap.add_argument("--salida", type=Path, default=None, help="ruta del .onnx (default: junto al .pth)")
    args = ap.parse_args()

    ck = torch.load(args.pth, map_location="cpu")
    modelo = construir(ck["cfg"])
    modelo.load_state_dict(ck["state_dict"])
    salida = args.salida or args.pth.with_suffix(".onnx")
    exportar_onnx(modelo, salida)
    print(f"exportado: {salida}")


if __name__ == "__main__":
    main()

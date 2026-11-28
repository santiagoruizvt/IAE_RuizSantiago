"""
Arquitecturas candidatas, descritas con el constructor declarativo de la cátedra
(tp_cifar100/modelos.py):

    cfg = {"stem": (canales, stride),
           "stages": [(tipo, canales, n_bloques, stride, expansion), ...],
           "head": canales | None}

    tipo: "basic" (residual ResNet), "ir" (inverted residual MobileNetV2), "dws" (depthwise separable)

Reglas de bolsillo para el presupuesto (ver README.md):
  - Pico de activaciones: 1 canal = 1 KB a 32x32, 256 B a 16x16, 64 B a 8x8, 16 B a 4x4.
    Un bloque "basic" tiene vivos 3 tensores (entrada que espera + 2 convs) → a 16x16, C <= 42 para 32 KB.
    Un "ir" tiene vivos entrada + expandido + depthwise → a 8x8, C + 2·C·t <= 512 para 32 KB.
  - Los parámetros son la restricción más dura de Bronce: ~1 byte/peso + overhead por capa en el .espdl.

Medir siempre con:  uv run python explorar.py <nombre> [--espdl]
"""

from __future__ import annotations

import comun  # noqa: F401
from modelos import CONFIGS as CONFIGS_CATEDRA

ARQUITECTURAS: dict[str, dict] = {
    # Bronce (<=160 KB, <=32 KB pico, <=30 M MACs). Descartadas por pesos (explorar.py --espdl):
    #   stem16 + basic 32x4 + basic 48x2 (179 KB) y stem32/s2 + basic 40x3 + basic 64x1 (173 KB).
    # --- ResNet sin la etapa a 32x32: stem 16 a 32x32, después 16x16 y 8x8 ---------------------------
    "b_res_32x2_64x1": {"stem": (16, 1), "stages": [("basic", 32, 2, 2, 1), ("basic", 64, 1, 2, 1)]},
    "b_res_32x3_64x1": {"stem": (16, 1), "stages": [("basic", 32, 3, 2, 1), ("basic", 64, 1, 2, 1)]},
    # --- Stem más angosto (12) para poder ensanchar la etapa de 16x16 a 40 canales -------------------
    "b_res_s12_40x2_64x1": {"stem": (12, 1), "stages": [("basic", 40, 2, 2, 1), ("basic", 64, 1, 2, 1)]},
    # --- Una depthwise separable extra a 32x32 (barata en pesos, más cómputo a resolución completa) --
    "b_dws16_res_32x3_64x1": {"stem": (16, 1), "stages": [
        ("dws", 16, 1, 1, 1), ("basic", 32, 3, 2, 1), ("basic", 64, 1, 2, 1)]},
    # --- Residual a 16x16 + inverted residual (MobileNetV2) a 8x8 y 4x4 ------------------------------
    "b_mix_32x2_ir64x2_ir96x1": {"stem": (16, 1), "stages": [
        ("basic", 32, 2, 2, 1), ("ir", 64, 2, 2, 3), ("ir", 96, 1, 2, 3)]},
    "b_mix_32x3_ir64x3": {"stem": (16, 1), "stages": [("basic", 32, 3, 2, 1), ("ir", 64, 3, 2, 3)]},
}

# Las de la cátedra también se pueden usar por nombre (resnet56, resnet20).
TODAS: dict[str, dict] = {**CONFIGS_CATEDRA, **ARQUITECTURAS}


def obtener_cfg(nombre: str) -> dict:
    if nombre not in TODAS:
        raise KeyError(f"arquitectura desconocida: {nombre}. Opciones: {', '.join(sorted(TODAS))}")
    return TODAS[nombre]

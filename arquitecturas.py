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

Prefijos: b_ = Bronce, p_ = Plata, o_ = Oro.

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

    # Plata (<=128 KB, <=24 KB pico, <=8 M MACs). Salen de un barrido de ~1000 configuraciones:
    # lo que limita son los pesos (~85-92 K params como mucho), no los MACs (~5 M). Todas usan
    # stem 16 a 32x32 → depthwise separable con stride 2 a 16x16 (la residual de Bronce a 16x16
    # costaba ~12 M MACs) → inverted residual a 8x8 → (opcional) un inverted residual a 4x4.
    # A 8x8 con 64 canales el pico permite expansión 2 como mucho (con 3 serían 28 KB).
    "p_d32x1_ir64t2x4_ir96": {"stem": (16, 1), "stages": [
        ("dws", 32, 1, 2, 1), ("ir", 64, 4, 2, 2), ("ir", 96, 1, 2, 2)]},
    "p_d32x3_ir64t2x3_ir128": {"stem": (16, 1), "stages": [
        ("dws", 32, 3, 2, 1), ("ir", 64, 3, 2, 2), ("ir", 128, 1, 2, 2)]},
    "p_d24x3_ir48t3x4_ir128": {"stem": (16, 1), "stages": [
        ("dws", 24, 3, 2, 1), ("ir", 48, 4, 2, 3), ("ir", 128, 1, 2, 2)]},
    "p_d32x1_ir64t2x3_ir128": {"stem": (16, 1), "stages": [
        ("dws", 32, 1, 2, 1), ("ir", 64, 3, 2, 2), ("ir", 128, 1, 2, 2)]},
    "p_d32x2_ir64t2x4": {"stem": (16, 1), "stages": [("dws", 32, 2, 2, 1), ("ir", 64, 4, 2, 2)]},
    # Descartada: dws 48 a 16x16 → 36 KB de pico al expandir para bajar a 8x8.
    # Descartada: dws 32x1 + ir 64 t2 x4 + ir 128 → 126,8 KB, sin margen para los pesos entrenados.
    "p_d32x2_ir64t2x5": {"stem": (16, 1), "stages": [("dws", 32, 2, 2, 1), ("ir", 64, 5, 2, 2)]},
    # Segunda ronda. El screening mostró que la etapa a 4x4 no rinde: p_d32x2_ir64t2x4 (68 K, sin 4x4)
    # le ganó a p_d32x1_ir64t2x4_ir96 (92 K) y a p_d32x1_ir64t2x3_ir128 (82 K). Estas gastan esos
    # parámetros en más bloques a 8x8.
    "p_d32x2_ir56t2x6": {"stem": (16, 1), "stages": [("dws", 32, 2, 2, 1), ("ir", 56, 6, 2, 2)]},
    "p_d24x3_ir48t3x5": {"stem": (16, 1), "stages": [("dws", 24, 3, 2, 1), ("ir", 48, 5, 2, 3)]},

    # Oro (<=64 KB, <=16 KB pico, <=2 M MACs). Salen de un barrido de ~80.000 configuraciones (12.400
    # factibles). El stem baja directo a 16x16 (stride 2): a 32x32 el pico deja <=13 canales y se lleva
    # MACs. Sin etapa a 4x4 limitan los MACs (~2 M con sólo 29-34 K params, sobran pesos); con una etapa
    # a 4x4 (4 veces menos MACs por bloque que a 8x8) se llega a 43-48 K params. En Plata la 4x4 no
    # rindió, pero acá es la única forma de gastar el presupuesto de pesos: se prueban las dos familias.
    # --- Sin 4x4: profundidad a 8x8 -------------------------------------------------------------------
    "o_s16_d32_ir72t1x5": {"stem": (16, 2), "stages": [("dws", 32, 1, 1, 1), ("ir", 72, 5, 2, 1)]},
    "o_s24_d16x2_ir48t2x3": {"stem": (24, 2), "stages": [("dws", 16, 2, 1, 1), ("ir", 48, 3, 2, 2)]},
    # --- Con 4x4: más parámetros ---------------------------------------------------------------------
    "o_s16_ir72t3_ir128": {"stem": (16, 2), "stages": [("ir", 72, 1, 2, 3), ("ir", 128, 1, 2, 2)]},
    "o_s32_ir56t1x3_ir128": {"stem": (32, 2), "stages": [("ir", 56, 3, 2, 1), ("ir", 128, 1, 2, 2)]},
    "o_s16_ir40t2x3_ir96": {"stem": (16, 2), "stages": [("ir", 40, 3, 2, 2), ("ir", 96, 1, 2, 2)]},
    "o_s16_ir72t1x4_ir128t1": {"stem": (16, 2), "stages": [("ir", 72, 4, 2, 1), ("ir", 128, 1, 2, 1)]},
    # Descartadas por pesos (con los pesos entrenados el .espdl crece 1,3-1,9 KB y el límite es 64,0 KB):
    #   stem16 + ir 48 t2 x3 + ir 128 t1 (62,6 KB) y stem32 + ir 72 t1 x4 + ir 128 t1 (62,1 KB).
}

# Las de la cátedra también se pueden usar por nombre (resnet56, resnet20).
TODAS: dict[str, dict] = {**CONFIGS_CATEDRA, **ARQUITECTURAS}


def obtener_cfg(nombre: str) -> dict:
    if nombre not in TODAS:
        raise KeyError(f"arquitectura desconocida: {nombre}. Opciones: {', '.join(sorted(TODAS))}")
    return TODAS[nombre]

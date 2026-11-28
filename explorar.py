"""
explorar.py — mide arquitecturas candidatas SIN entrenarlas.

Arma cada arquitectura de arquitecturas.py con pesos aleatorios, la exporta a ONNX
y calcula con las MISMAS funciones de tp_cifar100/evaluar.py:
  - parámetros, MACs y pico de activaciones (segundos);
  - con --espdl, además el tamaño real del .espdl cuantizando con esp-ppq sobre
    datos aleatorios (el tamaño no depende del valor de los pesos ni de los datos).

Marca qué niveles cumple en memoria y cómputo (la accuracy sólo se sabe entrenando).

Uso (desde la raíz):
    uv run python explorar.py                     # todas las de arquitecturas.ARQUITECTURAS
    uv run python explorar.py b_res_32x3_64x1 b_s2_40x3_64x1 --espdl
    uv run python explorar.py --prefijo b_ --espdl --json corridas/exploracion.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import comun  # noqa: F401
import onnx
import torch

import evaluar as ev
from arquitecturas import ARQUITECTURAS, obtener_cfg
from modelos import construir, exportar_onnx


def medir(nombre: str, con_espdl: bool) -> dict:
    torch.manual_seed(0)
    modelo = construir(obtener_cfg(nombre)).eval()
    r: dict = {"nombre": nombre}
    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / f"{nombre}.onnx"
        exportar_onnx(modelo, ruta)
        m = onnx.load(str(ruta))
        errores = ev.verificar_interfaz(m)
        m = ev.simplificar(m)
        malos = ev.ops_no_permitidos(m)
        if malos:
            errores.append(f"ops no permitidos: {sorted(malos)}")
        shapes = ev._shapes(m)
        r["parametros"] = ev.contar_parametros(m)
        r["macs"] = ev.contar_macs(m, shapes)
        r["pico_activaciones_bytes"], r["pico_en"] = ev.pico_activaciones(m, shapes)
        r["capas"] = sum(n.op_type in ("Conv", "Gemm", "MatMul") for n in m.graph.node)
        if errores:
            r["errores"] = errores
        if con_espdl and not errores:
            ruta_s = Path(tmp) / "simpl.onnx"
            onnx.save(m, str(ruta_s))
            calib = [torch.randn(8, 3, 32, 32) for _ in range(8)]
            with ev.silencio(True):
                ev.cuantizar(ruta_s, Path(tmp) / f"{nombre}.espdl", calib, "cpu")
            r["pesos_bytes"] = (Path(tmp) / f"{nombre}.espdl").stat().st_size
    return r


def cumple_sin_acc(r: dict, nivel: tuple) -> bool:
    _, pmax, amax, mmax, _ = nivel
    ok = r["pico_activaciones_bytes"] <= amax and r["macs"] <= mmax
    if "pesos_bytes" in r:
        ok = ok and r["pesos_bytes"] <= pmax
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("nombres", nargs="*", help="arquitecturas a medir (default: todas las propias)")
    ap.add_argument("--prefijo", default=None, help="sólo las que empiezan con este prefijo")
    ap.add_argument("--espdl", action="store_true", help="medir también el tamaño real del .espdl (lento)")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    nombres = args.nombres or [n for n in ARQUITECTURAS if not args.prefijo or n.startswith(args.prefijo)]
    filas = []
    print(f"{'arquitectura':28s} {'params':>8s} {'capas':>5s} {'MACs':>8s} {'pico':>8s} {'espdl':>9s}  "
          f"{'score*':>6s}  cumple (sin acc)")
    for nombre in nombres:
        r = medir(nombre, args.espdl)
        if r.get("errores"):
            print(f"{nombre:28s} ERROR: {r['errores']}")
            filas.append(r)
            continue
        niveles = [n[0] for n in ev.NIVELES if cumple_sin_acc(r, n)]
        r["niveles_sin_acc"] = niveles
        if "pesos_bytes" in r:
            r["score"] = ev.score(r)
        espdl = ev.kb(r["pesos_bytes"]) if "pesos_bytes" in r else "-"
        score = f"{r['score']:.3f}" if "score" in r else "-"
        print(f"{nombre:28s} {r['parametros']:8,d} {r['capas']:5d} {r['macs'] / 1e6:7.2f}M "
              f"{ev.kb(r['pico_activaciones_bytes']):>8s} {espdl:>9s}  {score:>6s}  {', '.join(niveles) or '-'}",
              flush=True)
        filas.append(r)
    if not args.espdl:
        print("\n(sin --espdl el chequeo de pesos no se hace: el .espdl suma overhead por capa)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(filas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

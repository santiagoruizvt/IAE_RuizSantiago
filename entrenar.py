"""
entrenar.py — entrena una arquitectura de arquitecturas.py sobre CIFAR-100.

Parte de la receta de tp_cifar100/entrenar.py (SGD nesterov, OneCycle coseno, wd 5e-4,
batch 128, crop+flip en GPU, AMP, KD de Hinton opcional) y agrega:
  - cualquier arquitectura de arquitecturas.py (no sólo las de la cátedra);
  - cutout y label smoothing opcionales;
  - checkpoint periódico y --reanudar (Colab corta sesiones);
  - --lotes-por-epoca para una prueba de humo rápida en CPU.

Sólo usa train (45 000) para entrenar y val (5 000) para medir: el test es de evaluar.py.

Uso (desde la raíz):
    uv run python entrenar.py b_res_32x3_64x1 --epocas 200
    uv run python entrenar.py b_res_32x3_64x1 --epocas 200 --teacher tp_cifar100/baseline_resnet56.pth
    uv run python entrenar.py b_res_32x3_64x1 --epocas 1 --lotes-por-epoca 5     # prueba de humo

Salida en corridas/<nombre>/ (o --salidas):
    <nombre>.pth (cfg + state_dict), <nombre>.onnx, <nombre>.log.json, checkpoint.pth
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import comun
import torch
import torch.nn.functional as F

from arquitecturas import obtener_cfg
from datos import augment, batches, cargar_splits, normalizar
from modelos import construir, exportar_onnx


def verificar_export() -> None:
    """El export a ONNX es lo último del entrenamiento: si falta `onnx`, mejor enterarse ahora y no
    después de 200 épocas (pasó en Colab con `!pip install` instalando en otro intérprete)."""
    import importlib.util
    faltan = [m for m in ("onnx", "onnxscript") if importlib.util.find_spec(m) is None]
    if faltan:
        raise SystemExit(f"Faltan {', '.join(faltan)} para exportar a ONNX. Instalar con:\n"
                         f"    python -m pip install {' '.join(faltan)}")


@torch.no_grad()
def evaluar(modelo, x, y, bs=1000):
    modelo.eval()
    ok = 0
    for xb, yb in batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            ok += (modelo(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def cutout(x: torch.Tensor, tam: int) -> torch.Tensor:
    """Pone en 0 (= la media, porque x ya está normalizado) un cuadrado tam×tam por imagen."""
    n, _, h, w = x.shape
    dev = x.device
    cy = torch.randint(0, h, (n, 1, 1), device=dev)
    cx = torch.randint(0, w, (n, 1, 1), device=dev)
    ys = torch.arange(h, device=dev).view(1, h, 1)
    xs = torch.arange(w, device=dev).view(1, 1, w)
    tapar = ((ys - cy).abs() <= tam // 2) & ((xs - cx).abs() <= tam // 2)
    return x * (~tapar).unsqueeze(1).to(x.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquitectura")
    ap.add_argument("--nombre", default=None, help="nombre de la corrida (default: el de la arquitectura)")
    ap.add_argument("--salidas", type=Path, default=None, help="carpeta de salida (default: corridas/<nombre>)")
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--cutout", type=int, default=0, help="lado del cuadrado de cutout (0 = sin cutout)")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--teacher", type=Path, default=None, help=".pth del teacher para KD (ej. el baseline)")
    ap.add_argument("--alpha", type=float, default=0.9, help="peso de la pérdida de KD")
    ap.add_argument("--T", type=float, default=4.0, help="temperatura de KD")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-cada", type=int, default=5, help="épocas entre mediciones de val")
    ap.add_argument("--checkpoint-cada", type=int, default=10, help="épocas entre checkpoints")
    ap.add_argument("--reanudar", action="store_true", help="seguir desde <salidas>/checkpoint.pth")
    ap.add_argument("--lotes-por-epoca", type=int, default=0, help="cortar cada época (prueba de humo)")
    args = ap.parse_args()
    verificar_export()

    nombre = args.nombre or args.arquitectura
    salidas = args.salidas or comun.CORRIDAS / nombre
    salidas.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    cfg = obtener_cfg(args.arquitectura)
    modelo = construir(cfg).to(dev).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"[{nombre}] {args.arquitectura}: {n_params:,} parámetros, device {dev}")

    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        print(f"[{nombre}] KD desde {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f}), "
              f"T={args.T}, alpha={args.alpha}")

    lotes = (len(xtr) + args.bs - 1) // args.bs
    if args.lotes_por_epoca:
        lotes = min(lotes, args.lotes_por_epoca)
    opt = torch.optim.SGD(modelo.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epocas * lotes,
                                                pct_start=0.05, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=1000)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    hist, ep0, t_previo = [], 1, 0.0
    ruta_ck = salidas / "checkpoint.pth"
    if args.reanudar and ruta_ck.exists():
        ck = torch.load(ruta_ck, map_location=dev)
        modelo.load_state_dict(ck["modelo"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng"])
        if dev == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        hist, ep0, t_previo = ck["hist"], ck["epoca"] + 1, ck["seg"]
        print(f"[{nombre}] reanudando desde la época {ep0}")

    t0 = time.time() - t_previo
    for ep in range(ep0, args.epocas + 1):
        modelo.train()
        for i, (xb, yb) in enumerate(batches(xtr, ytr, args.bs, shuffle=True)):
            if i >= lotes:
                break
            xb = augment(xb)
            if args.cutout:
                xb = cutout(xb, args.cutout)
            xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                s = modelo(xb)
                loss = F.cross_entropy(s, yb, label_smoothing=args.label_smoothing)
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(F.log_softmax(s.float() / args.T, 1), F.softmax(t.float() / args.T, 1),
                                  reduction="batchmean") * args.T ** 2
                    loss = args.alpha * kd + (1 - args.alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        if ep % args.eval_cada == 0 or ep == args.epocas:
            acc = evaluar(modelo, xva, yva)
            hist.append({"epoca": ep, "val": acc, "loss": round(loss.item(), 4), "seg": round(time.time() - t0)})
            print(f"[{nombre}] ep {ep:3d}  val {acc:.4f}  loss {loss.item():.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)
        if ep % args.checkpoint_cada == 0 and ep < args.epocas:
            torch.save({"modelo": modelo.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
                        "hist": hist, "epoca": ep, "seg": time.time() - t0}, ruta_ck)

    modelo = modelo.float().to(memory_format=torch.contiguous_format)
    # Primero lo que no puede fallar (pesos y log); el export a ONNX al final. Si el export falla,
    # el modelo no se pierde: `python exportar.py <salidas>/<nombre>.pth` lo reintenta.
    torch.save({"cfg": cfg, "state_dict": modelo.state_dict()}, salidas / f"{nombre}.pth")
    (salidas / f"{nombre}.log.json").write_text(json.dumps(
        {"arquitectura": args.arquitectura, "cfg": cfg, "args": {k: str(v) for k, v in vars(args).items()},
         "parametros": n_params, "device": dev, "val_final": hist[-1]["val"], "historia": hist}, indent=2))
    ruta_ck.unlink(missing_ok=True)
    exportar_onnx(modelo, salidas / f"{nombre}.onnx")
    print(f"[{nombre}] listo: val final {hist[-1]['val']:.4f}, {time.time() - t0:.0f}s → {salidas}")


if __name__ == "__main__":
    main()

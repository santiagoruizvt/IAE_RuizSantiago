# TP final IA Embebida: guía de trabajo

Trabajo individual. Un modelo por nivel, empezando por **Bronce**
Entrenamiento en **Google Colab**; medición oficial en la PC.

El enunciado completo está en [tp_cifar100/ENUNCIADO.md](tp_cifar100/ENUNCIADO.md).

## 1. El problema en una línea

Comprimir una ResNet-56 para CIFAR-100 (72 % de accuracy, 949 KB, 126 M de MACs, 48 KB de pico de activaciones) hasta que entre en un ESP32-S3 sin PSRAM.
Se entrega el modelo **float en `.onnx`** y `evaluar.py` lo cuantiza a int8 con esp-ppq (configuración fija) y mide todo.

## 2. Requisitos (los niveles son independientes)

| Nivel | Pesos `.espdl` | Pico activaciones | MACs | Acc int8 | Nota |
|---|---:|---:|---:|---:|---|
| Bronce | ≤ 160 KB | ≤ 32 KB | ≤ 30 M | ≥ 63 % | 1 nivel → 6 |
| Plata | ≤ 128 KB | ≤ 24 KB | ≤ 8 M | ≥ 62 % | 2 niveles → 8 |
| Oro | ≤ 64 KB | ≤ 16 KB | ≤ 2 M | ≥ 52 % | 3 niveles → 10 |
| *Baseline* | *949 KB* | *48 KB* | *125,8 M* | *71,8 %* | — |

- **Competencia** (no suma nota): entre los que cumplen Bronce gana el menor
  `score = ½·pesos/971 760 + ½·MACs/125 753 600`.
- Entrada fija `[1,3,32,32]` normalizada con `datos.MEAN/STD`; salida 100 logits; sólo ops de `OPS_PERMITIDOS`.

### Cómo se miden (lo que aprendimos midiendo)

- **Pesos** = tamaño del `.espdl` ≈ 1 byte por peso + **~1,8 KB de overhead por capa** (Conv/Gemm).
  Menos capas = menos KB. Ej.: ResNet-20 → 277 K parámetros, 22 capas, 312 KB.
- **Pico de activaciones**: 1 canal cuesta 1 KB a 32×32, 256 B a 16×16, 64 B a 8×8.
  Un bloque residual tiene 3 tensores vivos; en un bloque con stride 2 la entrada a 32×32 sigue viva mientras se calculan el atajo y la primera conv.
- **MACs**: sólo Conv/Gemm/MatMul.
- El pruning no estructurado no reduce nada (el `.espdl` guarda los ceros).

## 3. Estructura del repo

```
tp_cifar100/            código de la cátedra, tal cual (NO se modifica)
  evaluar.py, reglas.json, datos.py, modelos.py, entrenar.py, baseline_resnet56.{pth,onnx}, ENUNCIADO.*
comun.py                hace importables los módulos de tp_cifar100/ desde la raíz
arquitecturas.py        mis arquitecturas (formato declarativo de modelos.py)
explorar.py             mide arquitecturas SIN entrenar: params, MACs, pico y .espdl real
entrenar.py             entrenamiento (receta de la cátedra + cutout, label smoothing, checkpoints, --reanudar)
exportar.py             genera el .onnx desde un .pth (rescatar un export fallido)
medir.py                corre tp_cifar100/evaluar.py (arregla el problema de Windows, ver abajo)
notebooks/colab_entrenar.ipynb   entrenamiento en Colab, resultados en Drive
resultados/             JSON de medir.py / explorar.py que van al informe (versionado)
entrega/                bronce.onnx, plata.onnx, oro.onnx (cuando existan)
corridas/               salidas de entrenamiento (NO versionado; en la PC y en Drive)
referencia/             ejemplos de clase (sólo lectura)
README.md               será el informe final
```

## 4. Entorno local (ya instalado)

```powershell
cd E:\UBA\5B2026\IAE\IAE_RuizSantiago       # SIEMPRE correr desde la raíz
uv sync --system-certs                         # ya hecho; Python 3.11 fijado en .python-version
uv run python medir.py tp_cifar100/baseline_resnet56.onnx --rapido
```

Problemas encontrados y resueltos:
- **Certificado TLS** (`invalid peer certificate: UnknownIssuer`): algo en la red/antivirus intercepta HTTPS. Usar `uv sync --system-certs`.
- **Python 3.10**: uv lo elegía y `onnxruntime` no tiene wheel. Se fijó 3.11 (`.python-version`).
- **Correr desde `tp_cifar100/`** hace que uv use el `pyproject.toml` de la cátedra y arme otro entorno → correr todo desde la raíz.
- **`evaluar.py` sin salida en Windows**: se relanza con `os.execv` para fijar `PYTHONHASHSEED=0` y en Windows la salida se pierde. `medir.py` fija la variable antes y lo llama: usar siempre `medir.py`.

Verificado: `medir.py` sobre el baseline reproduce exactamente lo oficial (949,0 KB, 72,06 % float, 71,83 % int8)
→ [resultados/baseline_resnet56.json](resultados/baseline_resnet56.json). La evaluación completa tarda ~10 min en esta PC.

## 5. Ciclo de trabajo

```
arquitecturas.py ──► explorar.py --espdl ──► Colab: entrenar.py ──► bajar .onnx de Drive ──► medir.py
 (definir red)       (¿cumple memoria/       (GPU, guarda en        a corridas/<nombre>/      (accuracy int8
                      cómputo? segundos)      Drive)                                           oficial)
```

```powershell
uv run python explorar.py --prefijo b_ --espdl                    # candidatas de Bronce
uv run python medir.py corridas/<nombre>/<nombre>.onnx --json resultados/<nombre>.json
```

En Colab: abrir `notebooks/colab_entrenar.ipynb` desde GitHub (Archivo → Abrir cuaderno → GitHub →
`santiagoruizvt/IAE_RuizSantiago`), elegir GPU T4 y correr las celdas en orden.
**Colab clona el repo desde GitHub: hay que hacer push de los cambios antes de usarlo.**

## 6. Bronce: estado y plan

Candidatas medidas con `explorar.py --espdl` (todas cumplen memoria y cómputo; falta la accuracy):

| Arquitectura | Idea | Params | Capas | MACs | Pico | `.espdl` | Score |
|---|---|---:|---:|---:|---:|---:|---:|
| `b_res_32x2_64x1` | ResNet sin etapa 32×32, liviana | 97 K | 10 | 12,5 M | 32,0 KB | 112,6 KB | 0,109 |
| `b_res_32x3_64x1` | ídem, un bloque más a 16×16 | 116 K | 12 | 17,2 M | 32,0 KB | 134,4 KB | 0,139 |
| `b_res_s12_40x2_64x1` | stem 12 → etapa 16×16 más ancha (40) | 117 K | 10 | 16,6 M | 32,0 KB | 132,7 KB | 0,136 |
| `b_dws16_res_32x3_64x1` | + depthwise separable a 32×32 | 116 K | 14 | 17,6 M | 32,0 KB | 137,1 KB | 0,142 |
| `b_mix_32x2_ir64x2_ir96x1` | residual 16×16 + MobileNetV2 a 8×8/4×4 | 112 K | 16 | 12,9 M | 32,0 KB | 136,7 KB | 0,123 |
| `b_mix_32x3_ir64x3` | residual 16×16 + MobileNetV2 a 8×8 | 121 K | 18 | 18,2 M | 32,0 KB | 149,5 KB | 0,151 |

Por qué así: con 32 KB de pico no entra ningún bloque residual a 32×32 con 16 canales (48 KB), así que se baja a 16×16
después del stem. A 16×16 el máximo es ~32–40 canales. Lo que más aprieta es el límite de **pesos** (no los MACs: sobran),
así que no hay lugar para muchos bloques de 64 canales.

Pasos:
1. **[hecho]** Entorno, baseline reproducido, herramientas, candidatas medidas.
2. **[Colab]** Screening: las 6 candidatas a 60 épocas sin KD → ordenar por val (sección 3 de la notebook).
3. **[Colab]** Las 1–2 mejores a 200 épocas, sin KD y con KD del baseline (sección 4).
4. **[PC]** `medir.py` sobre esos `.onnx` → accuracy int8 oficial. Si cae > 1–2 puntos respecto de la float: ReLU6/QAT.
5. Si nada llega a 63 %: probar cutout, ajustar KD (T, alpha), más épocas, o rediseñar.
6. Copiar el ganador a `entrega/bronce.onnx` y su resultado a `resultados/`.

Riesgo principal: no sabemos todavía si ~115 K parámetros alcanzan para 63 % int8. Como referencia, ResNet-20
(277 K) da ~68–69 % en CIFAR-100. La cátedra dice que su modelo de referencia de Bronce queda "unos puntos" arriba de 63 %.

## 7. Reglas a no romper

1. El **test no se usa** para entrenar ni elegir modelos: sólo `val` (lo respetan `entrenar.py` y el screening).
2. Nada de datos ni pesos preentrenados externos (sólo CIFAR-100 y el baseline como teacher).
3. Código de entrenamiento reproducible: cada corrida guarda en `<nombre>.log.json` la arquitectura, los argumentos y la semilla.
4. Sin ensembles ni TTA.
# TP final IA Embebida: compresión de ResNet-56 para ESP32-S3

**Santiago Ruiz** · Inteligencia Artificial Embebida · CEIA, FIUBA · trabajo individual.

El enunciado completo está en [tp_cifar100/ENUNCIADO.md](tp_cifar100/ENUNCIADO.md) y la presentación de la defensa en
[entrega/Ruiz Santiago TP Final IA Embebida.pdf](entrega/Ruiz%20Santiago%20TP%20Final%20IA%20Embebida.pdf).

## Resumen

Se entregan los tres niveles. Todos los números salen de `tp_cifar100/evaluar.py` (int8 con esp-ppq, sobre test):

| Entrega | Arquitectura | Pesos `.espdl` | Pico | MACs | Acc float | **Acc int8** | Score | Cumple |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [entrega/bronce.onnx](entrega/bronce.onnx) | `b_mix_32x3_ir64x3` + KD | 150,8 KB | 32,0 KB | 18,2 M | 69,16 % | **67,99 %** | 0,1517 | Bronce |
| [entrega/plata.onnx](entrega/plata.onnx) | `p_d24x3_ir48t3x5` + KD | 108,8 KB | 24,0 KB | 5,56 M | 66,59 % | **64,30 %** | **0,0794** | Bronce, Plata (compite) |
| [entrega/oro.onnx](entrega/oro.onnx) | `o_s16_d32_ir72t1x5` + KD | 57,4 KB | 13,5 KB | 1,94 M | 57,08 % | **54,81 %** | 0,0380 | Oro |
| *Baseline* | *ResNet-56* | *949,0 KB* | *48,0 KB* | *125,8 M* | *72,06 %* | *71,83 %* | *1* | — |

Para la competencia se presenta **`plata.onnx`**: cumple también la fila de Bronce y tiene el menor score entre los
modelos que la cumplen (0,0794, 8,7 veces menos pesos y 22,6 veces menos MACs que el baseline, con 7,5 puntos menos
de accuracy int8).

### Frontera de Pareto

![Accuracy int8 contra score de las 20 corridas evaluadas y el baseline](resultados/graficos/pareto.png)

Cada punto es una corrida evaluada con `evaluar.py` (los JSON están en [resultados/](resultados/)). Los huecos son
screenings de 60 épocas sin KD; los llenos, entrenamientos de 200 épocas. Los tres modelos entregados están sobre la
frontera: ninguna otra corrida tiene a la vez más accuracy y menor score que ellos.

### Qué limita a cada modelo

![Porcentaje de cada límite del nivel que usa cada modelo entregado](resultados/graficos/restricciones.png)

La restricción que manda cambia con el nivel: en Bronce y Plata el **pico de activaciones** queda en el límite exacto
(decide cuántos canales entran a cada resolución) y los **pesos** deciden cuántos bloques caben; en Oro lo que manda
son los **MACs** (97 %).

### Conclusiones

Qué funcionó:
- **Bajar la resolución temprano.** Ningún bloque residual de 16 canales entra a 32×32 en 32 KB de pico: todas las
  redes pasan a 16×16 en el stem o en el primer bloque, y la mayor parte de la capacidad está a 8×8.
- **Bloques baratos en cada resolución**: depthwise separable a 16×16 (pocos MACs) e inverted residual
  (MobileNetV2) a 8×8. En Bronce le ganaron por 3–5 puntos a los bloques residuales comunes con parámetros parecidos.
- **Profundidad a 8×8 antes que ancho o etapas a 4×4.** Se repitió en los tres niveles: un bloque más a 8×8 sumó
  1,8 puntos en Plata, y en Oro 5 bloques sin expansión le ganaron a 3 con expansión 2. La etapa a 4×4 cuesta pesos
  (y agranda el `Linear` final) sin aportar accuracy.
- **Medir antes de entrenar.** `explorar.py` mide pesos (con el `.espdl` real), MACs y pico en segundos, sin
  entrenar. Con eso se barrieron miles de configuraciones y sólo se entrenaron candidatas que ya cumplían.
- **Knowledge distillation desde el baseline** (T = 4, alpha = 0,9) cuando el modelo sobreajusta: +2 puntos en Bronce y
  +1,9 a +4,7 en Plata (en val).

Qué no funcionó, o no hizo falta:
- **KD en Oro**: con ~35 K parámetros el modelo está limitado por capacidad, no sobreajusta, y KD aportó poco o restó.
- **Entrenar más largo en modelos muy chicos**: en Oro, 200 épocas sumaron sólo 0,7–1,7 puntos sobre 60.
- **Expansión 3 en inverted residual**: pierde más al cuantizar (−2,3 puntos contra −1,7 con expansión 2, ambas a 200 épocas con KD).
  Igual se eligió en Plata, porque con el score más bajo seguía 1,3 puntos arriba del 63 %.
- **Angostar para ganar profundidad** (56 canales × 6 bloques en vez de 64 × 5): 0,8 puntos menos con el mismo peso.
- **Pruning no estructurado**: no reduce nada, porque el `.espdl` guarda los ceros. No se usó.
- **No se probó QAT ni ReLU6**: la caída int8 (0,5–2,7 puntos) dejó a los tres modelos con margen sobre el mínimo.
  Con más tiempo sería lo primero a probar para Plata, junto con varias semillas por candidata.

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
resultados/             JSON de medir.py / explorar.py, logs de entrenamiento y gráficos del informe
graficos.py             genera resultados/graficos/*.png a partir de los JSON
entrega/                bronce.onnx, plata.onnx, oro.onnx (+ .pth) y la presentación en PDF
corridas/               salidas de entrenamiento (NO versionado; en la PC y en Drive)
referencia/             ejemplos de clase (sólo lectura)
README.md               este informe
```

## 4. Entorno local

```powershell
cd E:\UBA\5B2026\IAE\IAE_RuizSantiago       # SIEMPRE correr desde la raíz
uv sync --system-certs                         # Python 3.11 fijado en .python-version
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

### Knowledge distillation (KD)

Las corridas marcadas "con KD" (sufijo `_kd`) se entrenan con *knowledge distillation* (Hinton et al., 2015):
la red chica (alumno) aprende de las etiquetas y también de las predicciones del ResNet-56 de la cátedra
(maestro, `tp_cifar100/baseline_resnet56.pth`, 72 % de accuracy).

- Con etiquetas solas, el alumno sólo sabe que la imagen es "manzana" y no otra clase. Las salidas del maestro
  dicen además *cuánto* se parece a las otras clases (por ejemplo: 70 % manzana, 15 % pera, 5 % naranja...).
  Esa información, que las etiquetas no tienen, se llama *dark knowledge*.
- La temperatura `T = 4` divide los logits antes del softmax, así esas probabilidades chicas quedan visibles.
- La loss es `alpha · KL(maestro_T ‖ alumno_T) · T² + (1 − alpha) · CE(alumno, etiqueta)`, con `alpha = 0,9`.
- El maestro sólo se usa durante el entrenamiento. El modelo entregado es únicamente el alumno: ni pesos ni
  MACs del maestro llegan al ESP32. Tampoco rompe las reglas: el maestro es el baseline entregado por la cátedra
  y se entrenó con los mismos datos, sin datos externos.
- En la práctica, KD funciona como regularizador: en Plata, sin KD, 200 épocas sobreajustan (ver sección 7).

## 6. Bronce

Candidatas medidas con `explorar.py --espdl` antes de entrenar (todas cumplen memoria y cómputo de Bronce):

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

### Screening (60 épocas, sin KD, accuracy float en val)

| Arquitectura | Val |
|---|---:|
| `b_mix_32x3_ir64x3` | **66,50 %** |
| `b_mix_32x2_ir64x2_ir96x1` | 64,88 % |
| `b_dws16_res_32x3_64x1` | 61,86 % |
| `b_res_32x3_64x1` | 61,38 % |
| `b_res_s12_40x2_64x1` | 60,68 % |
| `b_res_32x2_64x1` | 59,74 % |

Las dos con inverted residual (MobileNetV2) a 8×8 ganan por 3–5 puntos con parámetros parecidos:
a igual presupuesto de pesos, rinden más que los bloques residuales comunes.

### Resultados oficiales (`medir.py`, int8 simulado en CPU sobre test)

| Corrida | Épocas | KD | Val (float) | `.espdl` | MACs | Pico | Acc float | **Acc int8** | Score |
|---|---:|:-:|---:|---:|---:|---:|---:|---:|---:|
| `scr_b_mix_32x3_ir64x3` | 60 | no | 66,50 % | 151,5 KB | 18,2 M | 32,0 KB | 66,00 % | 65,43 % | 0,1520 |
| `b_mix_32x3_ir64x3_e200` | 200 | no | 67,92 % | 150,8 KB | 18,2 M | 32,0 KB | 67,02 % | 65,84 % | 0,1517 |
| **`b_mix_32x3_ir64x3_e200_kd`** | 200 | sí | **69,84 %** | 150,8 KB | 18,2 M | 32,0 KB | 69,16 % | **67,99 %** | 0,1517 |
| `scr_b_mix_32x2_ir64x2_ir96x1` | 60 | no | 64,88 % | 137,9 KB | 12,9 M | 32,0 KB | 64,40 % | 63,35 % | 0,1238 |
| `b_mix_32x2_ir64x2_ir96x1_e200` | 200 | no | 67,30 % | 137,2 KB | 12,9 M | 32,0 KB | 66,24 % | 65,69 % | 0,1235 |
| `b_mix_32x2_ir64x2_ir96x1_e200_kd` | 200 | sí | 69,28 % | 137,9 KB | 12,9 M | 32,0 KB | 68,27 % | 66,08 % | 0,1238 |

Todas cumplen Bronce. JSON de cada evaluación en [resultados/](resultados/) y logs de entrenamiento en
[resultados/entrenamiento/](resultados/entrenamiento/).

Observaciones:
- 200 épocas en vez de 60 suman 1,5–3 puntos; KD desde el baseline (T=4, alpha=0,9) suma ~2 puntos más en val.
- La cuantización int8 cuesta 0,5–2,2 puntos: no hizo falta ReLU6 ni QAT.
  En el modelo chico con KD la caída es la mayor (2,2): la ganancia de KD se achica en int8 (+0,4 en vez de +2).
- El `.espdl` con pesos entrenados pesa 0,5–1,5 KB más que lo que estima `explorar.py` con pesos aleatorios:
  dejar ~3 KB de margen al diseñar.

### Modelo entregado: `entrega/bronce.onnx`

`b_mix_32x3_ir64x3_e200_kd`, elegido por **accuracy en val** (el test sólo confirma que cumple la fila):
150,8 KB, 18,2 M MACs, 32,0 KB de pico, **67,99 % int8**, score 0,1517.

```powershell
# Reproducir (en Colab con GPU, ~23 min en una T4):
python entrenar.py b_mix_32x3_ir64x3 --nombre b_mix_32x3_ir64x3_e200_kd --epocas 200 --teacher tp_cifar100/baseline_resnet56.pth --T 4 --alpha 0.9 --seed 0
# Medir (en la PC):
uv run python medir.py entrega/bronce.onnx
```

## 7. Plata

Límites: ≤ 128 KB, ≤ 24 KB de pico, ≤ 8 M MACs, ≥ 62 % int8 (≥ 63 % para que además cumpla Bronce y compita,
con un score mucho menor que el del modelo de Bronce).

De Bronce a Plata:
- La etapa residual a 16×16 del Bronce se lleva ~12 de sus 18 M MACs → se reemplaza por **depthwise separable**
  (0,34 M MACs por bloque de 32 canales a 16×16).
- Un barrido de ~1000 configuraciones (sólo MACs y pico, segundos) mostró que **lo que limita son los pesos**:
  las factibles con más capacidad tienen ~85–92 K parámetros y usan sólo ~5 M de los 8 M MACs.
- El overhead real del `.espdl` en estas redes es ~1,4 KB por capa (no 1,8): hay algo más de margen.
- A 8×8 con 64 canales el pico permite expansión 2 como mucho (con 3 serían 28 KB); con 48 canales, expansión 3.

Candidatas (`explorar.py --espdl`, antes de entrenar; todas cumplen memoria y cómputo de Plata):

| Arquitectura | Idea | Params | Capas | MACs | Pico | `.espdl` | Score |
|---|---|---:|---:|---:|---:|---:|---:|
| `p_d32x1_ir64t2x4_ir96` | la de más parámetros | 92 K | 19 | 5,55 M | 24,0 KB | 119,6 KB | 0,085 |
| `p_d32x2_ir64t2x5` | más profundidad a 8×8, sin 4×4 | 86 K | 21 | 6,27 M | 24,0 KB | 116,5 KB | 0,086 |
| `p_d24x3_ir48t3x4_ir128` | 8×8 más angosta con expansión 3 | 85 K | 23 | 5,11 M | 24,0 KB | 117,3 KB | 0,082 |
| `p_d32x3_ir64t2x3_ir128` | más profundidad a 16×16 | 84 K | 20 | 5,17 M | 24,0 KB | 112,2 KB | 0,080 |
| `p_d32x1_ir64t2x3_ir128` | menos capas (16) | 82 K | 16 | 4,50 M | 24,0 KB | 104,7 KB | 0,073 |
| `p_d32x2_ir64t2x4` | la más chica | 68 K | 18 | 5,14 M | 24,0 KB | 95,1 KB | 0,071 |

Descartadas: depthwise separable de 48 canales a 16×16 (36 KB de pico) y una variante de 126,8 KB (sin margen).

### Screening (60 épocas, sin KD, accuracy float en val)

| Arquitectura | Val | `.espdl` | Score |
|---|---:|---:|---:|
| `p_d32x2_ir64t2x5` | **64,92 %** | 116,5 KB | 0,086 |
| `p_d24x3_ir48t3x4_ir128` | 64,68 % | 117,3 KB | 0,082 |
| `p_d32x2_ir64t2x4` | 63,12 % | 95,1 KB | 0,071 |
| `p_d32x3_ir64t2x3_ir128` | 62,36 % | 112,2 KB | 0,080 |
| `p_d32x1_ir64t2x4_ir96` | 62,12 % | 119,6 KB | 0,085 |
| `p_d32x1_ir64t2x3_ir128` | 62,06 % | 104,7 KB | 0,073 |

Evaluación oficial (`medir.py`) de las tres más interesantes del screening, antes de los entrenamientos largos:

| Arquitectura | Val (float) | `.espdl` | MACs | Pico | Acc float (test) | **Acc int8** | Caída int8 | Nivel |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `scr_p_d32x2_ir64t2x5` | 64,92 % | 117,8 KB | 6,27 M | 24,0 KB | 63,45 % | **62,78 %** | −0,67 | **Plata** |
| `scr_p_d24x3_ir48t3x4_ir128` | 64,68 % | 118,6 KB | 5,11 M | 24,0 KB | 63,13 % | 61,49 % | −1,64 | ninguno |
| `scr_p_d32x2_ir64t2x4` | 63,12 % | 95,7 KB | 5,14 M | 24,0 KB | 62,51 % | 61,85 % | −0,66 | ninguno |

- Con sólo 60 épocas y sin KD, `p_d32x2_ir64t2x5` **ya cumple Plata**. Ninguna llega a 63 % int8, así que todavía
  no compiten: eso queda para los entrenamientos largos.
- **Val sobreestima al test en ~0,6–1,5 puntos** en float (en Bronce pasó lo mismo): para estimar si un modelo llega
  al mínimo, descontar eso más la caída de int8.
- **La de expansión 3 pierde más en int8** (−1,64 contra −0,67 de las de expansión 2). Eso se tuvo en cuenta
  con `p_d24x3_ir48t3x5` (segunda ronda), que también usa expansión 3.

Todas pasan 62 % en val con sólo 60 épocas (en Bronce, 200 épocas + KD sumaron 3–5 puntos más), así que
el nivel parece alcanzable con cualquiera. Pero el ranking no sigue a la cantidad de parámetros: la tercera
(`p_d32x2_ir64t2x4`, 71 K) le gana a tres que tienen entre 84 y 95 K. Eso motivó mirar **en qué parte de la red
rinde cada parámetro**.

### Por qué una segunda ronda: dónde rinden los parámetros

Costo de cada pieza (parámetros entrenables, con BatchNorm; cada capa suma además ~1,4 KB al `.espdl`):

| Pieza | Params | Capas |
|---|---:|---:|
| Un bloque inverted residual a 8×8 (64 canales, expansión 2) | 18,2 K | 3 |
| La etapa a 4×4 con 96 canales (bloque + `Linear` más ancho: 64→96 entradas) | 25,5 K | 3 |
| La etapa a 4×4 con 128 canales (bloque + `Linear` 64→128 entradas) | 32,9 K | 3 |
| Una depthwise separable a 16×16 (32 canales) | 1,4 K | 2 |

Pares de candidatas del screening que difieren en una sola pieza (o casi):

| De → a | Qué cambia | Δ params | Δ val |
|---|---|---:|---:|
| `p_d32x2_ir64t2x4` → `p_d32x2_ir64t2x5` | + 1 bloque a 8×8 | +18,2 K | **+1,80** |
| `p_d32x2_ir64t2x4` → `p_d32x1_ir64t2x4_ir96` | + etapa 4×4 (96), − 1 depthwise a 16×16 | +24,1 K | **−1,00** |
| `p_d32x1_ir64t2x3_ir128` → `p_d32x3_ir64t2x3_ir128` | + 2 depthwise a 16×16 | +2,9 K | +0,30 |

Lectura:
- **Profundidad a 8×8 sí rinde**: un bloque más suma 1,8 puntos.
- **La etapa a 4×4 no rinde**: cuesta más parámetros que un bloque a 8×8 (también agranda el `Linear` final) y
  el modelo que la tiene queda 1 punto abajo. Lo que le sacamos en ese par (una depthwise a 16×16) no alcanza
  para explicarlo: según la tercera fila, dos depthwise valen sólo 0,3 puntos.
- A 4×4 el mapa tiene 16 posiciones: es poca información espacial para que una etapa entera aporte, y
  entonces el ancho extra termina siendo sobre todo costo en el clasificador.

Salvedad: es un screening de 60 épocas con una sola semilla. Diferencias de 0,3 puntos pueden ser ruido; las
de 1–2 puntos, y el hecho de que las tres comparaciones apunten al mismo lado, son más confiables.

**Segunda ronda**: sacar la etapa a 4×4 y gastar ese presupuesto en más bloques a 8×8. Con 64 canales, 6 bloques
no entran en 128 KB (5 ya pesan 116,5 KB), así que se prueba angostar para ganar profundidad:

| Arquitectura | Idea | Params | Capas | MACs | Pico | `.espdl` | Score |
|---|---|---:|---:|---:|---:|---:|---:|
| `p_d32x2_ir56t2x6` | 6 bloques a 8×8 de 56 canales | 82 K | 24 | 6,08 M | 24,0 KB | 117,2 KB | 0,086 |
| `p_d24x3_ir48t3x5` | la 2.ª del screening con su etapa 4×4 cambiada por un 5.º bloque a 8×8 | 74 K | 23 | 5,56 M | 24,0 KB | 107,5 KB | 0,079 |

En paralelo, las dos mejores de la primera ronda (`p_d32x2_ir64t2x5` y `p_d24x3_ir48t3x4_ir128`) se entrenan a
200 épocas, con y sin KD, para no frenar el nivel esperando la segunda ronda.

Resultado de la segunda ronda (60 épocas, sin KD, val float), junto a su referencia de la primera:

| Arquitectura | Val | `.espdl` | Score | Comparar con | Δ `.espdl` | Δ val |
|---|---:|---:|---:|---|---:|---:|
| `p_d24x3_ir48t3x5` | 64,66 % | 107,5 KB | 0,079 | `p_d24x3_ir48t3x4_ir128` (64,68 %) | −9,8 KB | −0,02 |
| `p_d32x2_ir56t2x6` | 64,14 % | 117,2 KB | 0,086 | `p_d32x2_ir64t2x5` (64,92 %) | +0,7 KB | −0,78 |

- **Se confirma que la etapa a 4×4 no rinde**: cambiarla por un bloque más a 8×8 da la misma accuracy con
  ~10 KB menos de pesos (score 0,079 contra 0,082).
- **El ancho a 8×8 también importa**: con 56 canales y 6 bloques se pierden 0,8 puntos frente a 64 canales y
  5 bloques, con el mismo peso. Pasar de 64 a 56 canales le quita capacidad a cada bloque, y el bloque extra no
  alcanza a compensarlo. `p_d32x2_ir64t2x5` sigue siendo la mejor en val.
- `p_d24x3_ir48t3x5` usa expansión 3, y su hermana de la primera ronda perdió 1,64 puntos en int8. Por eso se
  midió con `medir.py` antes de entrenarla a 200 épocas: el score más bajo sólo sirve si llega a 63 % en int8.

Evaluación oficial (`medir.py`):

| Arquitectura | Val (float) | `.espdl` | MACs | Pico | Acc float (test) | **Acc int8** | Caída int8 | Score | Nivel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scr_p_d24x3_ir48t3x5` | 64,66 % | 109,4 KB | 5,56 M | 24,0 KB | 63,13 % | **61,93 %** | −1,20 | 0,0798 | ninguno |

- Cae 1,20 puntos al cuantizar: menos que su hermana con etapa a 4×4 (−1,64), pero más que las de expansión 2
  (~−0,67). Queda a 0,85 puntos de `scr_p_d32x2_ir64t2x5` en int8, con un score 0,007 menor.
- En Bronce, pasar de 60 épocas sin KD a 200 con KD sumó 2,6–2,7 puntos en int8. Con una ganancia parecida
  llegaría a ~64,5 %: cumpliría Plata y Bronce y competiría con score ~0,080. Por eso se entrena a 200 épocas
  con KD.

### Entrenamientos largos (200 épocas): resultados oficiales

| Corrida | Val (float) | `.espdl` | MACs | Pico | Acc float (test) | **Acc int8** | Caída int8 | Score | Nivel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p_d32x2_ir64t2x5_e200_kd` | **67,12 %** | 117,8 KB | 6,27 M | 24,0 KB | 66,99 % | **65,25 %** | −1,74 | 0,0870 | Bronce, Plata |
| `p_d24x3_ir48t3x5_e200_kd` | 66,84 % | 108,8 KB | 5,56 M | 24,0 KB | 66,59 % | **64,30 %** | −2,29 | **0,0794** | Bronce, Plata |
| `p_d32x2_ir64t2x5_e200` | 65,26 % | 117,8 KB | 6,27 M | 24,0 KB | 64,24 % | 62,64 % | −1,60 | 0,0870 | Plata |
| `p_d24x3_ir48t3x5_e200` | 62,16 % | 108,8 KB | 5,56 M | 24,0 KB | 62,10 % | 60,01 % | −2,09 | 0,0794 | ninguno |

- **Las dos con KD cumplen Plata y también Bronce**, así que compiten, con un score de casi la mitad del modelo de
  Bronce (0,1517).
- **Acá KD es decisivo**: suma 1,9 y 4,7 puntos en val. Sin KD, 200 épocas rinden igual o *peor* que el screening de
  60 (`p_d24x3_ir48t3x5`: 64,66 % → 62,16 %). La loss de entrenamiento baja mucho más que la de val: estos modelos
  chicos sobreajustan con la receta larga, y el KD actúa como regularizador (en Bronce, 200 épocas sin KD sí
  mejoraban el screening).
- **Con 200 épocas la caída int8 es mayor** que en el screening (−1,6 a −2,3 contra −0,7 a −1,2). La de expansión 3
  sigue perdiendo más.
- Entre las dos que cumplen, la diferencia en val (0,28 puntos) es chica, y la de score es de 0,0076 a favor de
  `p_d24x3_ir48t3x5_e200_kd`.

### Modelo entregado: `entrega/plata.onnx`

`p_d24x3_ir48t3x5_e200_kd`: 108,8 KB, 5,56 M MACs, 24,0 KB de pico, **64,30 % int8**, score **0,0794**.
Cumple Plata y Bronce, así que también compite.

Por qué esta y no la de mejor val (`p_d32x2_ir64t2x5_e200_kd`, 67,12 % contra 66,84 %):
- Lo que se compite es el score, y éste depende sólo de pesos y MACs, no del test: es 9 % menor (0,0794 contra
  0,0870), con 9 KB menos de pesos y 0,7 M MACs menos.
- En val la diferencia es de 0,28 puntos, del orden del ruido de una sola semilla.
- El test sólo se usó para confirmar que las dos cumplen la fila de Plata y la de Bronce, no para ordenarlas.
  La elegida queda 1,3 puntos arriba del 63 % (la otra, 2,25).

Arquitectura: stem de 16 canales a 32×32 → 3 depthwise separable de 24 canales a 16×16 (la primera con stride 2)
→ 5 inverted residual de 48 canales con expansión 3 a 8×8 (el primero con stride 2) → GAP → `Linear` 48→100.
77 K parámetros, de los cuales el 90 % está en la etapa a 8×8. El diagrama está en `RELEASE_NOTES.md`.

```powershell
# Reproducir (en Colab con GPU, ~23 min en una T4):
python entrenar.py p_d24x3_ir48t3x5 --nombre p_d24x3_ir48t3x5_e200_kd --epocas 200 --teacher tp_cifar100/baseline_resnet56.pth --T 4 --alpha 0.9 --seed 0
# Medir (en la PC):
uv run python medir.py entrega/plata.onnx
```

## 8. Oro

Límites: ≤ 64 KB (65.536 bytes), ≤ 16 KB de pico, ≤ 2 M MACs, ≥ 52 % int8. Para competir haría falta además
≥ 63 % int8 (fila de Bronce), lo que con 64 KB no se espera: el objetivo es cumplir Oro.

De Plata a Oro:
- **El stem baja directo a 16×16 (stride 2).** A 32×32 el pico deja como mucho 13 canales (entrada 3 KB +
  salida ≤ 13 KB), y sólo el stem ya se lleva 0,2–0,4 M MACs de los 2 M.
- **El overhead por capa pesa mucho más.** Cada Conv/Gemm suma ~1,4–1,8 KB al `.espdl`: 14 capas son ~22 KB, un
  tercio del presupuesto. Conviene tener pocas capas.
- **Con los pesos entrenados, el `.espdl` crece 1,3–1,9 KB** respecto de lo que mide `explorar.py` (medido en
  Plata). Por eso ninguna candidata supera los ~61 KB.

Barrido de ~80.000 configuraciones (sólo pesos estimados, MACs y pico): 12.400 cumplen Oro. Muestra dos familias:

| Familia | Qué limita | Params posibles | MACs |
|---|---|---:|---:|
| Sin etapa a 4×4 (todo a 8×8) | los **MACs**: un bloque a 8×8 es caro | 29–34 K (sobran ~10 KB de pesos) | 1,9–2,0 M |
| Con etapa a 4×4 | los **pesos** | 43–48 K | 1,4–1,8 M |

Un bloque a 4×4 cuesta 4 veces menos MACs que el mismo bloque a 8×8. En Plata la etapa a 4×4 no rindió, porque
competía por pesos con un bloque a 8×8. En Oro es la única forma de gastar los pesos que los MACs dejan sin usar,
así que se prueban las dos familias.

Candidatas (`explorar.py --espdl`, antes de entrenar; todas cumplen memoria y cómputo de Oro):

| Arquitectura | Idea | Params | Capas | MACs | Pico | `.espdl` |
|---|---|---:|---:|---:|---:|---:|
| `o_s16_d32_ir72t1x5` | sin 4×4, 5 bloques a 8×8 sin expansión | 34 K | 14 | 1,94 M | 13,5 KB | 56,1 KB |
| `o_s24_d16x2_ir48t2x3` | sin 4×4, 3 bloques a 8×8 con expansión 2 | 29 K | 15 | 1,96 M | 15,0 KB | 50,1 KB |
| `o_s16_ir72t3_ir128` | la de más parámetros y menos capas (8) | 48 K | 8 | 1,55 M | 16,0 KB | 59,7 KB |
| `o_s32_ir56t1x3_ir128` | 3 bloques a 8×8 sin expansión + 4×4 | 45 K | 11 | 1,48 M | 11,0 KB | 61,1 KB |
| `o_s16_ir40t2x3_ir96` | 3 bloques a 8×8 con expansión 2 + 4×4 | 38 K | 14 | 1,60 M | 12,5 KB | 58,8 KB |
| `o_s16_ir72t1x4_ir128t1` | 4 bloques a 8×8 sin expansión + 4×4 | 42 K | 12 | 1,48 M | 13,5 KB | 60,2 KB |

`t1` = inverted residual sin expansión: depthwise 3×3 y proyección 1×1, con atajo. Es más barata que expansión 2,
pero tiene menos capacidad por bloque.

Descartadas por pesos: dos variantes de 62,1 y 62,6 KB que, con los pesos entrenados, podían pasar los 64 KB.

### Screening (60 épocas, sin KD, accuracy float en val)

| Arquitectura | Familia | Val | Params | Capas | Bloques a 8×8 | `.espdl` |
|---|---|---:|---:|---:|---:|---:|
| `o_s16_d32_ir72t1x5` | sin 4×4 | **56,10 %** | 34 K | 14 | 5 | 56,1 KB |
| `o_s24_d16x2_ir48t2x3` | sin 4×4 | 54,78 % | 29 K | 15 | 3 | 50,1 KB |
| `o_s16_ir40t2x3_ir96` | con 4×4 | 54,48 % | 38 K | 14 | 3 | 58,8 KB |
| `o_s32_ir56t1x3_ir128` | con 4×4 | 53,52 % | 45 K | 11 | 3 | 61,1 KB |
| `o_s16_ir72t1x4_ir128t1` | con 4×4 | 52,28 % | 42 K | 12 | 4 | 60,2 KB |
| `o_s16_ir72t3_ir128` | con 4×4 | 45,90 % | 48 K | 8 | 1 | 59,7 KB |

- **La etapa a 4×4 tampoco rinde en Oro.** Las dos mejores son las que no la tienen, aunque tienen menos
  parámetros (29–34 K contra 38–48 K). Los pesos que la 4×4 permite usar no se traducen en accuracy.
- **Lo que más pesa es la profundidad.** La que tiene más parámetros y menos capas (`o_s16_ir72t3_ir128`, 48 K,
  8 capas, un solo bloque a 8×8) es por lejos la peor: 10 puntos debajo de la mejor. En general la val sigue a la
  cantidad de capas más que a la de parámetros.
- **Bloques sin expansión (`t1`), pero muchos, le ganan a pocos con expansión 2**: la mejor tiene 5 bloques a 8×8
  con `t1` y le gana por 1,3 puntos a la de 3 bloques con `t2`, con MACs casi iguales.
- Es la misma conclusión que en Plata, ahora con otra restricción dominante: **profundidad a 8×8 antes que ancho
  o etapas a 4×4**.
- Margen sobre el 52 %: la mejor tiene 56,10 % en val. Descontando ~1 punto de val a test y ~1,5 de int8 quedaba
  arriba del mínimo, y en Bronce y Plata 200 épocas con KD habían sumado 2–5 puntos.

No se hizo una segunda ronda: en Oro sólo hay que pasar el 52 % (con 64 KB no se llega al 63 % para competir), y
las dos mejores ya tenían margen. Pasaron directo a 200 épocas, con y sin KD.

### Resultados oficiales (`medir.py`, int8 simulado en CPU sobre test)

| Corrida | Épocas | KD | Val (float) | `.espdl` | MACs | Pico | Acc float (test) | **Acc int8** | Caída int8 | Nivel |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `o_s16_d32_ir72t1x5_e200_kd` | 200 | sí | **58,40 %** | 57,4 KB | 1,94 M | 13,5 KB | 57,08 % | **54,81 %** | −2,27 | Oro |
| `o_s16_d32_ir72t1x5_e200` | 200 | no | 56,74 % | 56,8 KB | 1,94 M | 13,5 KB | 57,09 % | 54,43 % | −2,66 | Oro |
| `o_s24_d16x2_ir48t2x3_e200` | 200 | no | 56,34 % | 51,4 KB | 1,96 M | 15,0 KB | 56,26 % | 54,57 % | −1,69 | Oro |
| `o_s24_d16x2_ir48t2x3_e200_kd` | 200 | sí | 55,56 % | 51,4 KB | 1,96 M | 15,0 KB | 55,28 % | 53,07 % | −2,21 | Oro |
| `scr_o_s16_d32_ir72t1x5` | 60 | no | 56,10 % | 57,4 KB | 1,94 M | 13,5 KB | 55,52 % | 54,02 % | −1,50 | Oro |
| `scr_o_s24_d16x2_ir48t2x3` | 60 | no | 54,78 % | 51,4 KB | 1,96 M | 15,0 KB | 54,55 % | 53,26 % | −1,29 | Oro |

- **Las 6 cumplen Oro**, incluso los screenings de 60 épocas sin KD.
- **Entrenar más largo rinde poco**: de 60 a 200 épocas se ganan 0,7–1,7 puntos en test float (en Bronce y Plata,
  con KD, más de 3). Con 30–35 K parámetros el modelo está limitado por capacidad: la loss de entrenamiento queda
  alta (~1,3–1,4 sin KD, contra ~0,7–0,9 en Plata) y no aparece el sobreajuste que había en Plata.
- **KD casi no aporta, y en la red más chica resta**: +1,66 puntos en val para `o_s16_d32_ir72t1x5` (y nada en test
  float), −0,78 para `o_s24_d16x2_ir48t2x3`. En Plata KD servía como regularizador contra el sobreajuste; acá el
  problema es la falta de capacidad, y un alumno tan chico no puede imitar bien al maestro.
- **La caída int8 crece con el entrenamiento largo**, como en Plata: −1,3 a −1,5 en los screenings, −1,7 a −2,7 a
  200 épocas.
- **La val oscila mucho durante el entrenamiento** (30–45 % hasta la época ~130) y se estabiliza recién cuando
  baja el learning rate: sólo tiene sentido comparar la val final.

### Modelo entregado: `entrega/oro.onnx`

`o_s16_d32_ir72t1x5_e200_kd`, elegido por **accuracy en val** (58,40 %, la mejor), con el test sólo como
confirmación: 57,4 KB, 1,94 M MACs, 13,5 KB de pico, **54,81 % int8**, 2,8 puntos por encima del mínimo de Oro.
Score 0,0380, aunque no compite porque no cumple la fila de Bronce.

Arquitectura: stem de 16 canales con stride 2 (directo a 16×16) → 1 depthwise separable de 32 canales a 16×16 →
5 inverted residual de 72 canales sin expansión a 8×8 (el primero con stride 2) → GAP → `Linear` 72→100.
36 K parámetros: 76 % en la etapa a 8×8 y 20 % en el `Linear`. El diagrama está en `RELEASE_NOTES.md`.

```powershell
# Reproducir (en Colab con GPU, ~22 min en una T4):
python entrenar.py o_s16_d32_ir72t1x5 --nombre o_s16_d32_ir72t1x5_e200_kd --epocas 200 --teacher tp_cifar100/baseline_resnet56.pth --T 4 --alpha 0.9 --seed 0
# Medir (en la PC):
uv run python medir.py entrega/oro.onnx
```

## 9. Cómo reproducir todo

1. **Entorno** (sección 4): `uv sync --system-certs` desde la raíz del repo.
2. **Medir arquitecturas sin entrenar**: `uv run python explorar.py --prefijo b_ --espdl` (y `p_`, `o_`).
   Las salidas están en `resultados/exploracion_{bronce,plata,oro}.json`.
3. **Entrenar** en Colab con [notebooks/colab_entrenar.ipynb](notebooks/colab_entrenar.ipynb) (GPU T4): la celda de
   screening entrena `CANDIDATAS` a 60 épocas sin KD, y la de entrenamientos largos entrena `MEJORES` a 200 épocas,
   con y sin KD. Los comandos exactos de cada modelo entregado están en las secciones 6, 7 y 8 (semilla 0). Cada
   corrida guarda su configuración en `<nombre>.log.json` (copias en [resultados/entrenamiento/](resultados/entrenamiento/)).
4. **Medir** cada `.onnx` en la PC: `uv run python medir.py corridas/<nombre>/<nombre>.onnx --json resultados/<nombre>.json`.
5. **Gráficos** del informe a partir de los JSON:

   ```powershell
   uv run --system-certs --no-project --with matplotlib python graficos.py
   ```

## 10. Reglas respetadas

1. El **test no se usa** para entrenar ni elegir modelos: sólo `val` (lo respetan `entrenar.py` y el screening).
2. Nada de datos ni pesos preentrenados externos (sólo CIFAR-100 y el baseline como teacher).
3. Código de entrenamiento reproducible: cada corrida guarda en `<nombre>.log.json` la arquitectura, los argumentos y la semilla.
4. Sin ensembles ni TTA.
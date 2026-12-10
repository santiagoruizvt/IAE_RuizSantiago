# Release Notes

## Informe final y entrega

- `README.md` pasa de guía de trabajo a informe final: resumen con los tres modelos entregados y sus métricas de `evaluar.py`, el modelo que compite (`plata.onnx`, score 0,0794), conclusiones (qué funcionó, qué no y qué no se probó) y cómo reproducir todo. Se sacan las listas de pasos y los textos en futuro.
- Se agrega `graficos.py`, que genera desde los JSON de `resultados/` los dos gráficos incluidos en el informe:
  - `resultados/graficos/pareto.png`: accuracy int8 contra score de las 20 corridas evaluadas y el baseline, con la frontera de Pareto y los mínimos de cada nivel. Los tres modelos entregados están sobre la frontera.
  - `resultados/graficos/restricciones.png`: qué porcentaje de cada límite (pesos, pico, MACs) usa cada modelo entregado. Muestra que la restricción dominante es el pico en Bronce y Plata y los MACs en Oro.
- Se agrega la presentación de la defensa: `entrega/Ruiz Santiago TP Final IA Embebida.pdf`.

## Nivel Oro

- Se agrega `entrega/oro.onnx`: arquitectura `o_s16_d32_ir72t1x5` (stem con stride 2 + depthwise separable a 16×16 + inverted residual sin expansión a 8×8) entrenada 200 épocas con KD desde el baseline. Según `evaluar.py`: 57,4 KB, 1,94 M MACs, 13,5 KB de pico y 54,81 % de accuracy int8. Cumple Oro.

  ```mermaid
  flowchart TB
      IN["Entrada · 3×32×32"] --> STEM["Stem · Conv 3×3 3→16 /2<br/>16×16×16 · 0,5 K params"]
      STEM --> D1

      subgraph E1["Etapa 1 · depthwise separable · 32 canales a 16×16 · 0,8 K params"]
          D1["Bloque 1<br/>DW 3×3 16 → 1×1 16→32"]
      end

      subgraph E2["Etapa 2 · inverted residual sin expansión · 72 canales a 8×8 · 27,3 K params"]
          direction TB
          I1["Bloque 2 · stride 2, sin atajo<br/>DW 3×3 32 /2 → 1×1 32→72"]
          I2["Bloque 3<br/>DW 3×3 72 → 1×1 72→72<br/>atajo: identidad<br/>⚠ pico de activaciones: 13,5 KB"]
          I3["Bloques 4, 5 y 6<br/>iguales al bloque 3"]
          I1 --> I2 --> I3
      end

      D1 --> I1
      I3 --> GAP["Global Average Pooling · 72"]
      GAP --> FC["Linear 72→100 · 7,3 K params"]
      FC --> OUT["100 logits"]
  ```

  Cada convolución va seguida de BatchNorm y ReLU, salvo la 1×1 final de cada inverted residual, que es lineal. "Sin expansión" (`t1`) significa que el bloque no tiene la 1×1 que ensancha: es depthwise 3×3 + proyección 1×1, con atajo. `DW` = depthwise (una conv 3×3 por canal) y `/2` = stride 2. El pico ocurre en la proyección 1×1 del bloque 3: están vivos a la vez la entrada que espera para el atajo, la salida de la depthwise y la de la proyección (72×8×8 = 4,5 KB cada una).
- Diferencias con Plata:
  - El stem baja directo a 16×16 (stride 2): a 32×32 el pico de 16 KB deja como mucho 13 canales.
  - La etapa a 8×8 usa bloques sin expansión: con 2 M MACs, más bloques baratos rinden más que pocos con expansión.
- Cómo se llegó, documentado en la sección 6c del README:
  - Un barrido de ~80.000 configuraciones mostró dos familias: sin etapa a 4×4 limitan los MACs (29–34 K params); con etapa a 4×4 limitan los pesos (43–48 K params).
  - El screening de 6 candidatas mostró que la etapa a 4×4 tampoco rinde en Oro: las dos mejores no la tienen, y la val sigue a la profundidad más que a los parámetros.
  - Las dos mejores se entrenaron 200 épocas, con y sin KD; las 4 corridas cumplen Oro. Se eligió la de mejor val.
  - A diferencia de Plata, ni el entrenamiento largo ni KD aportan mucho: con ~35 K parámetros el modelo está limitado por capacidad, no por sobreajuste.
- Se agregan a `arquitecturas.py` las candidatas de Oro, y a `resultados/` la exploración, las evaluaciones oficiales y los logs de entrenamiento.
- La notebook de Colab queda configurada para el screening de Oro.

## Nivel Plata

- Se agrega `entrega/plata.onnx`: arquitectura `p_d24x3_ir48t3x5` (depthwise separable a 16×16 + inverted residual a 8×8) entrenada 200 épocas con KD desde el baseline. Según `evaluar.py`: 108,8 KB, 5,56 M MACs, 24,0 KB de pico y 64,30 % de accuracy int8. Cumple Plata y también Bronce, así que compite con score **0,0794** (el modelo de Bronce tiene 0,1517).

  ```mermaid
  flowchart TB
      IN["Entrada · 3×32×32"] --> STEM["Stem · Conv 3×3, 3→16<br/>16×32×32 · 0,5 K params"]
      STEM --> D1

      subgraph E1["Etapa 1 · depthwise separable · 24 canales a 16×16 · 2,4 K params"]
          direction TB
          D1["Bloque 1 · stride 2<br/>DW 3×3 16 /2 → 1×1 16→24"]
          D2["Bloque 2<br/>DW 3×3 24 → 1×1 24→24"]
          D3["Bloque 3<br/>igual al bloque 2"]
          D1 --> D2 --> D3
      end

      subgraph E2["Etapa 2 · inverted residual (MobileNetV2, expansión 3) · 48 canales a 8×8 · 69,4 K params"]
          direction TB
          I1["Bloque 4 · stride 2, sin atajo<br/>1×1 24→72 → DW 3×3 72 /2 → 1×1 72→48<br/>⚠ pico de activaciones: 24,0 KB"]
          I2["Bloque 5<br/>1×1 48→144 → DW 3×3 144 → 1×1 144→48<br/>atajo: identidad"]
          I3["Bloques 6, 7 y 8<br/>iguales al bloque 5"]
          I1 --> I2 --> I3
      end

      D3 --> I1
      I3 --> GAP["Global Average Pooling · 48"]
      GAP --> FC["Linear 48→100 · 4,9 K params"]
      FC --> OUT["100 logits"]
  ```

  Cada convolución va seguida de BatchNorm y ReLU, salvo la última 1×1 de cada inverted residual, que es lineal (no tiene ReLU). Los bloques depthwise separable no tienen atajo. `DW` = depthwise (una conv 3×3 por canal) y `/2` = stride 2. El pico ocurre en la primera conv del bloque 4, la expansión 1×1 a 16×16: están vivos a la vez la entrada (24×16×16 = 6 KB) y la salida expandida (72×16×16 = 18 KB).
- Diferencias con Bronce:
  - La etapa residual a 16×16 se reemplaza por depthwise separable: baja de 18,2 a 5,6 M MACs.
  - La etapa a 8×8 queda más angosta (48 canales) y más profunda (5 bloques).
- Cómo se llegó, documentado en la sección 6b del README:
  - Un barrido de ~1000 configuraciones mostró que en Plata lo que limita son los pesos, no los MACs.
  - El primer screening (6 candidatas) mostró que la etapa a 4×4 no rinde: cuesta más parámetros que un bloque a 8×8 y resta accuracy.
  - La segunda ronda (2 candidatas) cambió esa etapa por más profundidad a 8×8: misma accuracy con ~10 KB menos. Angostar a 56 canales para agregar un 6.º bloque no funcionó.
  - Las dos mejores se entrenaron 200 épocas, con y sin KD, y las dos con KD cumplen Plata y Bronce. Se eligió la de menor score: la diferencia en val es de sólo 0,28 puntos.
  - Sin KD, 200 épocas sobreajustan estos modelos chicos y no superan al screening de 60; con KD suman 2–5 puntos.
- Se agregan a `arquitecturas.py` las candidatas de Plata, y a `resultados/` las evaluaciones oficiales y los logs de entrenamiento del screening y de las corridas de 200 épocas.
- La notebook de Colab queda configurada para el screening de Plata.
- El README explica qué es knowledge distillation (KD) y cómo se usa.

## Nivel Bronce

- Se agrega `entrega/bronce.onnx`: arquitectura `b_mix_32x3_ir64x3` (residual a 16×16 + inverted residual a 8×8) entrenada 200 épocas con KD desde el baseline. Según `evaluar.py`: 150,8 KB, 18,2 M MACs, 32,0 KB de pico y 67,99 % de accuracy int8 (score 0,1517).

  ```mermaid
  flowchart TB
      IN["Entrada · 3×32×32"] --> STEM["Stem · Conv 3×3, 3→16<br/>16×32×32 · 0,5 K params"]
      STEM --> B1

      subgraph E1["Etapa 1 · residual (basic) · 32 canales a 16×16 · 51,6 K params"]
          direction TB
          B1["Bloque 1 · stride 2<br/>Conv 3×3 16→32 /2 → Conv 3×3 32→32<br/>atajo: Conv 1×1 16→32 /2<br/>⚠ pico de activaciones: 32,0 KB"]
          B2["Bloque 2<br/>Conv 3×3 32→32 → Conv 3×3 32→32<br/>atajo: identidad"]
          B3["Bloque 3<br/>igual al bloque 2"]
          B1 --> B2 --> B3
      end

      subgraph E2["Etapa 2 · inverted residual (MobileNetV2, expansión 3) · 64 canales a 8×8 · 65,0 K params"]
          direction TB
          I1["Bloque 4 · stride 2, sin atajo<br/>1×1 32→96 → DW 3×3 96 /2 → 1×1 96→64"]
          I2["Bloque 5<br/>1×1 64→192 → DW 3×3 192 → 1×1 192→64<br/>atajo: identidad"]
          I3["Bloque 6<br/>igual al bloque 5"]
          I1 --> I2 --> I3
      end

      B3 --> I1
      I3 --> GAP["Global Average Pooling · 64"]
      GAP --> FC["Linear 64→100 · 6,5 K params"]
      FC --> OUT["100 logits"]
  ```

  Cada convolución va seguida de BatchNorm y ReLU, salvo la última de cada bloque, que no tiene ReLU: en los residuales la ReLU va después de la suma con el atajo. esp-ppq pliega los BatchNorm en las convoluciones. `DW` = depthwise (una conv 3×3 por canal) y `/2` = stride 2. El pico ocurre en la primera conv del bloque 1: están vivos a la vez la entrada (16×32×32 = 16 KB), la salida del atajo (8 KB) y la de la conv (8 KB).
- Se agregan a `resultados/` las evaluaciones oficiales y los logs de entrenamiento del screening y de las corridas de 200 épocas.
- El README documenta el screening de las 6 candidatas, los resultados oficiales y cómo reproducir el modelo entregado.
- Se elimina `PASOS_TP.md`, duplicado del README.

## Export a ONNX en Colab

- Se corrige el error `Module onnx is not installed!` al final del entrenamiento en Colab: la notebook instala `onnx` y `onnxscript` con `python -m pip` (el mismo intérprete que corre `entrenar.py`) y verifica que se puedan importar.
- `entrenar.py` verifica al arrancar que estén `onnx` y `onnxscript`, en vez de fallar recién al exportar después de entrenar.
- `entrenar.py` guarda el `.pth` y el `.log.json` antes de exportar, así un export fallido no hace perder el entrenamiento.
- Se agrega `exportar.py` para generar el `.onnx` a partir de un `.pth` ya entrenado.

## Workflows compartidos

- Se incorporan los workflows de pre-release y release automático gestionados por santiagoruizvt/sr-workflows.


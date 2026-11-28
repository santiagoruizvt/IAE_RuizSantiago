# Release Notes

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


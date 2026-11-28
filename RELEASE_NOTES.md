# Release Notes

## Export a ONNX en Colab

- Se corrige el error `Module onnx is not installed!` al final del entrenamiento en Colab: la notebook instala `onnx` y `onnxscript` con `python -m pip` (el mismo intérprete que corre `entrenar.py`) y verifica que se puedan importar.
- `entrenar.py` verifica al arrancar que estén `onnx` y `onnxscript`, en vez de fallar recién al exportar después de entrenar.
- `entrenar.py` guarda el `.pth` y el `.log.json` antes de exportar, así un export fallido no hace perder el entrenamiento.
- Se agrega `exportar.py` para generar el `.onnx` a partir de un `.pth` ya entrenado.

## Workflows compartidos

- Se incorporan los workflows de pre-release y release automático gestionados por santiagoruizvt/sr-workflows.


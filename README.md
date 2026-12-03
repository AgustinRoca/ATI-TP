# ATI

Trabajos prácticos de Análisis y Tratamiento de Imágenes (ITBA, 2021): una aplicación de escritorio en Tkinter para
abrir imágenes y aplicarles los algoritmos vistos en la materia.

- Operaciones básicas: leer y modificar píxeles, suma, resta y producto de imágenes, negativo, potencia gamma,
  ecualización e histogramas.
- Ruido y filtros: generadores de ruido, filtros de media, mediana, mediana ponderada, gaussiano y bilateral, y difusión
  isotrópica y anisotrópica.
- Umbralización y bordes: Prewitt, Sobel, direccional, laplaciano, LoG, Canny, S.U.S.A.N., transformada de Hough,
  contornos activos (en imágenes y videos) y esquinas de Harris.
- Descriptores: SIFT en imágenes y videos.

## Uso

Requiere Python 3.9 con Tkinter.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

`photos/` tiene imágenes de prueba y `videos/` secuencias de cuadros para contornos activos y SIFT en video.

## Licencia

El código está bajo la [licencia MIT](LICENSE). Las imágenes y videos de prueba son de terceros.

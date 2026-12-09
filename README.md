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

`photos/` tiene imágenes de prueba y `videos/` secuencias de cuadros para contornos activos y SIFT en video. Una
carpeta de video es una secuencia de imágenes (`Frame1.jpeg`, `Frame2.jpeg`, ... o `001.jpg`, `002.jpg`, ...); para SIFT
en video, la última imagen de la carpeta (la de nombre más largo) es la plantilla que se busca en los cuadros.

Los umbrales de Canny y de Harris van de 0 a 255: en Canny sobre la magnitud del gradiente, y en Harris sobre la
respuesta R escalada para que la esquina más fuerte valga 255. Canny, S.U.S.A.N., Harris y Hough trabajan sobre la
luminancia de las imágenes color.

## Tests

`src/utils` tiene tests sobre imágenes sintéticas, sin interfaz:

```bash
pip install pytest
python -m pytest
```

GitHub Actions los corre en cada push (`.github/workflows/ci.yml`), con Python 3.9 en un contenedor.

## Imágenes y videos de prueba

No son nuestros y no tienen licencia conocida; están para probar la aplicación.

- `photos/test_images`: las imágenes clásicas de la materia en RAW, PGM y PPM (entre ellas Lena, que viene de una
  revista de 1972). `info.txt` tiene el ancho y alto de cada RAW.
- `videos/`: secuencias de cuadros de 320×240, probablemente de la materia. Algunas muestran logos de marcas
  (Coca-Cola, Pepsi, McDonald's, Starbucks, Mercado Libre) y `seniora` a una persona en la calle.
- `photos/TP4`: fotos de autos, arcos y "El pintor caminante" (Alonso), de origen no identificado.

## Licencia

El código está bajo la [licencia MIT](LICENSE). No cubre las imágenes y videos de prueba.

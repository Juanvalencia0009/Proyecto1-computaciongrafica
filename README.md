# Visor de Imágenes

Aplicación de escritorio para cargar, visualizar, transformar, fusionar y
analizar imágenes RGB. La interfaz está hecha con Tkinter; el procesamiento
usa NumPy, Pillow y OpenCV, y los histogramas se muestran con Matplotlib.

## Estructura del proyecto

- `proyecto1.py`: ventana Tkinter, controles, vista previa, selección de
  regiones, historial y ventanas de histogramas.
- `procesamiento_imagenes.py`: carga y guardado de archivos y funciones
  independientes para las transformaciones y el análisis.
- `requirements.txt`: dependencias de procesamiento.

## Instalación

Se requiere Python 3.10 o posterior. En Windows, abra una terminal en esta
carpeta y ejecute:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tkinter suele venir con Python. En algunas distribuciones de Linux se instala
por separado (por ejemplo, el paquete `python3-tk`).

## Ejecución

Desde la carpeta del proyecto:

```powershell
python proyecto1.py
```

Atajos: `Ctrl+O` abrir, `Ctrl+S` guardar, `Ctrl+Z` deshacer y `Ctrl+R`
restaurar el original.

## Manual de usuario

1. Use **Explorar** para elegir un archivo JPG, JPEG, PNG o BMP y pulse
   **Cargar imagen**. También se puede escribir una ruta directamente.
2. Ajuste brillo, contraste, rotación, umbral o zoom con los controles. La vista
   se actualiza automáticamente y cada resultado se calcula desde la imagen
   original, no desde la vista ya transformada.
3. Para ampliar una región, escriba las coordenadas iniciales X e Y y su ancho
   y alto, y pulse **Aplicar región**. También puede pulsar **Seleccionar con
   mouse** y arrastrar un rectángulo sobre la imagen. El control Zoom amplía el
   centro de la región seleccionada sin deformar sus proporciones.
4. Active **Resaltar zonas claras/oscuras**, **Binarizar** o **Negativo** para
   aplicar esos filtros. El umbral solo cambia el resultado cuando Binarizar
   está activo.
5. Active o desactive los canales RGB y CMY de forma independiente. Los canales
   CMY se calculan como los complementos de RGB y luego se convierten de nuevo
   a RGB para mostrarlos.
6. Para fusionar, elija una segunda imagen. El deslizador de opacidad controla
   la contribución de esa imagen entre 0 % y 100 %. Si sus dimensiones son
   diferentes, se redimensiona a las de la imagen principal para poder
   combinarlas.
7. Pulse **Ver histogramas RGB y gris** para abrir una ventana con cuatro
   histogramas de 256 niveles.
8. Use **Deshacer último cambio** para recuperar el ajuste previo o
   **Restaurar original** para quitar todos los ajustes y la segunda imagen.
   **Guardar imagen modificada** exporta el resultado visible a PNG, JPG o BMP.

La barra inferior muestra el estado, las dimensiones y el formato de la imagen
principal. Las regiones se expresan en píxeles, comenzando desde la esquina
superior izquierda (X es columna, Y es fila).

## Transformaciones matemáticas

- **Brillo:** cada componente se multiplica por un factor `b` y se limita al
  rango de 0 a 255: `I' = clip(b * I, 0, 255)`.
- **Contraste:** se escala la distancia al gris medio: `I' = clip(127.5 +
  c * (I - 127.5), 0, 255)`.
- **Rotación:** OpenCV aplica una transformación afín alrededor del centro de la
  imagen. El lienzo conserva el ancho y el alto; los bordes se completan
  reflejando píxeles cercanos.
- **Zoom/región:** se recorta una región de la matriz y se presenta ajustada al
  visor. No se estira la matriz ni se reemplaza el archivo original.
- **Canales CMY:** `C = 255 - R`, `M = 255 - G`, `Y = 255 - B`. Al convertir a
  RGB se aplica la operación inversa.
- **Binarización:** se calcula intensidad en escala de grises `G` y se aplica
  `B = 255` si `G > umbral`; en caso contrario, `B = 0`.
- **Negativo:** cada componente se transforma mediante `I' = 255 - I`.
- **Fusión:** `F = (1 - α) * A + α * B`, donde `α` es la opacidad de la segunda
  imagen entre 0 y 1.
- **Histogramas:** se cuenta la cantidad de píxeles en cada nivel entero entre
  0 y 255 para rojo, verde, azul e intensidad en gris.

El botón de histogramas analiza la imagen procesada que se ve en el visor. El
archivo original se conserva en memoria para que los ajustes no se acumulen.

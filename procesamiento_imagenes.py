"""Funciones de carga, procesamiento y guardado para el Visor de Imagenes."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class AjustesImagen:
    brillo: float = 1.0
    contraste: float = 1.0
    rotacion: float = 0.0
    zoom: float = 1.0
    region: tuple[int, int, int, int] | None = None
    zonas_claras: bool = False
    zonas_oscuras: bool = False
    canales_rgb: tuple[bool, bool, bool] = (True, True, True)
    canales_cmy: tuple[bool, bool, bool] = (True, True, True)
    binarizar: bool = False
    umbral: int = 128
    negativo: bool = False
    opacidad_fusion: float = 0.5


def validar_rgb(imagen: np.ndarray) -> np.ndarray:
    """Valida una matriz RGB y devuelve una copia uint8."""
    arreglo = np.asarray(imagen)
    if arreglo.ndim != 3 or arreglo.shape[2] != 3:
        raise ValueError("La imagen debe ser una matriz RGB de tres canales.")
    if not np.issubdtype(arreglo.dtype, np.number) or np.iscomplexobj(arreglo):
        raise ValueError("La imagen debe contener valores numericos.")
    if not np.all(np.isfinite(arreglo)):
        raise ValueError("La imagen contiene valores no finitos.")
    return np.clip(np.rint(arreglo), 0, 255).astype(np.uint8)


def cargar_imagen(ruta: str | Path) -> tuple[np.ndarray, str]:
    """Carga una imagen compatible y devuelve sus pixeles RGB y formato."""
    archivo = Path(ruta).expanduser()
    if not archivo.is_file():
        raise FileNotFoundError(f"No existe el archivo: {archivo}")

    with Image.open(archivo) as imagen:
        formato = imagen.format or archivo.suffix.lstrip(".").upper()
        pixeles = np.asarray(
            ImageOps.exif_transpose(imagen).convert("RGB"), dtype=np.uint8
        ).copy()
    return pixeles, formato


def guardar_imagen(imagen: np.ndarray, ruta: str | Path) -> None:
    """Guarda una matriz RGB en PNG, JPG, JPEG o BMP."""
    archivo = Path(ruta).expanduser()
    formatos = {
        ".png": "PNG",
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".bmp": "BMP",
    }
    formato = formatos.get(archivo.suffix.lower())
    if formato is None:
        raise ValueError("El formato de salida debe ser PNG, JPG, JPEG o BMP.")

    pixeles = validar_rgb(imagen)
    opciones = {"quality": 95} if formato == "JPEG" else {}
    Image.fromarray(pixeles).save(archivo, format=formato, **opciones)


def ajustar_brillo(imagen: np.ndarray, factor: float) -> np.ndarray:
    """Multiplica la intensidad de cada pixel por un factor de brillo."""
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("El brillo debe ser finito y no negativo.")
    # Se escala cada componente y se recorta al rango valido de 8 bits.
    resultado = validar_rgb(imagen).astype(np.float32) * factor
    return np.clip(np.rint(resultado), 0, 255).astype(np.uint8)


def ajustar_contraste(imagen: np.ndarray, factor: float) -> np.ndarray:
    """Ajusta el contraste alrededor del gris medio 127.5."""
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("El contraste debe ser finito y no negativo.")
    pixeles = validar_rgb(imagen).astype(np.float32)
    # El gris medio queda fijo; se aumenta o reduce la distancia respecto a el.
    resultado = (pixeles - 127.5) * factor + 127.5
    return np.clip(np.rint(resultado), 0, 255).astype(np.uint8)


def rotar_imagen(imagen: np.ndarray, angulo: float) -> np.ndarray:
    """Rota sin cambiar el tamaño de salida y refleja los bordes."""
    pixeles = validar_rgb(imagen)
    if not np.isfinite(angulo):
        raise ValueError("El angulo debe ser finito.")
    angulo = float(angulo) % 360
    if np.isclose(angulo, 0.0):
        return pixeles

    alto, ancho = pixeles.shape[:2]
    centro = ((ancho - 1) / 2.0, (alto - 1) / 2.0)
    matriz_rotacion = cv2.getRotationMatrix2D(centro, angulo, 1.0)
    return cv2.warpAffine(
        pixeles,
        matriz_rotacion,
        (ancho, alto),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def fusionar_imagenes(
    imagen_principal: np.ndarray,
    segunda_imagen: np.ndarray,
    opacidad: float,
) -> np.ndarray:
    """Combina dos imagenes RGB con una opacidad entre 0 y 1."""
    if not 0 <= opacidad <= 1:
        raise ValueError("La opacidad debe estar entre 0 y 1.")

    principal = validar_rgb(imagen_principal)
    secundaria = validar_rgb(segunda_imagen)
    alto, ancho = principal.shape[:2]
    if secundaria.shape[:2] != (alto, ancho):
        interpolacion = (
            cv2.INTER_AREA
            if secundaria.shape[0] > alto or secundaria.shape[1] > ancho
            else cv2.INTER_LINEAR
        )
        secundaria = cv2.resize(secundaria, (ancho, alto), interpolation=interpolacion)

    # La suma ponderada mezcla ambas imagenes sin depender de sus dimensiones originales.
    return cv2.addWeighted(principal, 1.0 - opacidad, secundaria, opacidad, 0)


def filtrar_canales_rgb(
    imagen: np.ndarray,
    canales_activos: tuple[bool, bool, bool],
) -> np.ndarray:
    """Conserva o apaga individualmente los canales rojo, verde y azul."""
    resultado = validar_rgb(imagen)
    if len(canales_activos) != 3:
        raise ValueError("Se requieren tres estados para los canales RGB.")
    for indice, activo in enumerate(canales_activos):
        if not activo:
            resultado[..., indice] = 0
    return resultado


def filtrar_canales_cmy(
    imagen: np.ndarray,
    canales_activos: tuple[bool, bool, bool],
) -> np.ndarray:
    """Manipula canales CMY y convierte el resultado nuevamente a RGB."""
    resultado = validar_rgb(imagen).astype(np.int16)
    if len(canales_activos) != 3:
        raise ValueError("Se requieren tres estados para los canales CMY.")

    # CMY es el complemento de RGB; los canales desactivados se omiten antes
    # de aplicar la conversion inversa para mostrar la imagen nuevamente en RGB.
    cian_magenta_amarillo = 255 - resultado
    for indice, activo in enumerate(canales_activos):
        if not activo:
            cian_magenta_amarillo[..., indice] = 0
    return (255 - cian_magenta_amarillo).astype(np.uint8)


def binarizar_imagen(imagen: np.ndarray, umbral: int) -> np.ndarray:
    """Convierte a gris y asigna blanco o negro segun el umbral."""
    if not 0 <= umbral <= 255:
        raise ValueError("El umbral debe estar entre 0 y 255.")
    pixeles = validar_rgb(imagen)
    gris = cv2.cvtColor(pixeles, cv2.COLOR_RGB2GRAY)
    # El umbral convierte cada intensidad en uno de dos niveles: negro o blanco.
    _, mascara = cv2.threshold(gris, int(umbral), 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(mascara, cv2.COLOR_GRAY2RGB)


def resaltar_zonas(
    imagen: np.ndarray,
    zonas_claras: bool,
    zonas_oscuras: bool,
) -> np.ndarray:
    """Resalta pixeles claros en magenta y oscuros en cian."""
    resultado = validar_rgb(imagen)
    gris = cv2.cvtColor(resultado, cv2.COLOR_RGB2GRAY)

    if zonas_claras:
        resultado[gris >= 200] = (255, 0, 255)
    if zonas_oscuras:
        resultado[gris <= 55] = (0, 255, 255)
    return resultado


def recortar_y_acercar(
    imagen: np.ndarray,
    region: tuple[int, int, int, int] | None,
    zoom: float,
) -> np.ndarray:
    """Recorta una region y aplica zoom sin estirar la imagen."""
    pixeles = validar_rgb(imagen)
    if not np.isfinite(zoom) or zoom < 1:
        raise ValueError("El zoom debe ser un numero finito igual o mayor que 1.")

    alto, ancho = pixeles.shape[:2]
    x0, y0, x1, y1 = region or (0, 0, ancho, alto)
    if not (0 <= x0 < x1 <= ancho and 0 <= y0 < y1 <= alto):
        raise ValueError("La region seleccionada esta fuera de los limites de la imagen.")

    recorte = pixeles[y0:y1, x0:x1]
    if zoom > 1:
        alto_recorte, ancho_recorte = recorte.shape[:2]
        nuevo_ancho = max(1, round(ancho_recorte / zoom))
        nuevo_alto = max(1, round(alto_recorte / zoom))
        inicio_x = (ancho_recorte - nuevo_ancho) // 2
        inicio_y = (alto_recorte - nuevo_alto) // 2
        recorte = recorte[
            inicio_y : inicio_y + nuevo_alto,
            inicio_x : inicio_x + nuevo_ancho,
        ]
    return recorte.copy()


def procesar_imagen(
    imagen_original: np.ndarray,
    ajustes: AjustesImagen,
    segunda_imagen: np.ndarray | None = None,
) -> np.ndarray:
    """Aplica todos los ajustes desde la imagen original, sin acumular cambios."""
    resultado = validar_rgb(imagen_original)

    if segunda_imagen is not None:
        resultado = fusionar_imagenes(
            resultado, segunda_imagen, ajustes.opacidad_fusion
        )

    resultado = ajustar_brillo(resultado, ajustes.brillo)
    resultado = ajustar_contraste(resultado, ajustes.contraste)
    resultado = rotar_imagen(resultado, ajustes.rotacion)
    resultado = filtrar_canales_rgb(resultado, ajustes.canales_rgb)
    resultado = filtrar_canales_cmy(resultado, ajustes.canales_cmy)

    if ajustes.binarizar:
        resultado = binarizar_imagen(resultado, ajustes.umbral)
    if ajustes.negativo:
        resultado = 255 - resultado

    resultado = resaltar_zonas(
        resultado, ajustes.zonas_claras, ajustes.zonas_oscuras
    )
    return recortar_y_acercar(resultado, ajustes.region, ajustes.zoom)


def generar_histogramas(imagen: np.ndarray) -> dict[str, np.ndarray]:
    """Calcula histogramas RGB y de intensidad con 256 niveles."""
    pixeles = validar_rgb(imagen)
    histogramas = {
        nombre: np.histogram(pixeles[..., indice], bins=256, range=(0, 256))[0]
        for indice, nombre in enumerate(("Rojo", "Verde", "Azul"))
    }
    gris = cv2.cvtColor(pixeles, cv2.COLOR_RGB2GRAY)
    histogramas["Intensidad"] = np.histogram(
        gris, bins=256, range=(0, 256)
    )[0]
    return histogramas

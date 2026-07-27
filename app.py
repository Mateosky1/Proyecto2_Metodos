"""
Proyecto de Métodos Numéricos — Generador de Mapa Topográfico 3D del Ecuador
=============================================================================

Aplicación de escritorio (Tkinter + Matplotlib) que:
  1. Lee datos de elevación (DEM) oficiales en formato SRTM .hgt o GeoTIFF
     .tif (por ejemplo, el mosaico unificado del Ecuador exportado en QGIS).
  2. Recorta el DEM por coordenadas geográficas (bounding box) o por la
     forma exacta de una provincia (Shapefile / GeoPackage de división
     política, requerimiento 4).
  3. Limpia valores nulos / nodata / negativos (mar) asignándoles 0 m
     (requerimiento 1.3), con opción de reparar huecos SRTM por
     interpolación de vecino más cercano (mejora de realismo).
  4. Suaviza la malla mediante Convolución Discreta 2D con un Kernel
     Gaussiano programado desde cero, con tratamiento de bordes por
     reflexión simétrica (boundary='symm') (requerimiento 2).
  5. Visualiza el resultado en lienzos Matplotlib embebidos: mapa 2D con
     sombreado de relieve (hillshade), curvas de nivel, coordenadas
     geográficas reales y colorbar en metros; y una vista previa 3D
     interactiva del sólido (requerimiento 3).
  6. Exporta un sólido STL hermético (relieve + 4 paredes + piso) en
     MILÍMETROS reales, con proporciones geográficas exactas (corrección
     de anisotropía lat/lon), escala de impresión 1:N calculada, y
     exageración vertical configurable (requerimiento 5). Compatible con
     Bambu Studio y cualquier slicer.

Todo el flujo es 100 % gráfico: no requiere consola en ningún paso.
"""

import os
import tempfile
import threading
import time
import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)
from matplotlib.colors import LightSource, LinearSegmentedColormap
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_bounds
from rasterio.transform import Affine
import geopandas as gpd
from shapely.geometry import box
from stl import mesh
from stl import Mode as stl_mode
from scipy.signal import convolve2d, fftconvolve
from scipy.ndimage import distance_transform_edt

# ---------------------------------------------------------------------------
# Límites geográficos del Ecuador continental
# ---------------------------------------------------------------------------
EC_LAT_MIN, EC_LAT_MAX = -5.05, 1.50
EC_LON_MIN, EC_LON_MAX = -81.10, -75.15

# Longitud de un grado de latitud / longitud en metros (esferoide WGS84,
# aproximación válida en latitudes ecuatoriales, error < 0.3 %).
METROS_POR_GRADO_LAT = 110_574.0
METROS_POR_GRADO_LON_EC = 111_320.0  # se multiplica por cos(latitud)

# Paleta hipsométrica personalizada (mar→costa→sierra→nieve), más realista
# que 'terrain' para el Ecuador porque no pinta de azul las llanuras a 0 m.
CMAP_RELIEVE = LinearSegmentedColormap.from_list("relieve_ec", [
    (0.00, "#0b4f6c"),   # mar / 0 m
    (0.02, "#1b7f5c"),   # llanura costera / amazónica baja
    (0.15, "#4caf50"),   # selva y valles
    (0.35, "#c9b458"),   # estribaciones
    (0.55, "#8d6e63"),   # cordillera media
    (0.75, "#6d4c41"),   # páramo alto
    (0.90, "#e0e0e0"),   # roca / arenales
    (1.00, "#ffffff"),   # glaciares (Chimborazo, Cotopaxi, Cayambe)
])


def resoluciones_metros_por_pixel(transform, filas=None):
    """
    Resolución espacial real del raster en metros por píxel, calculada por
    separado para el eje X (longitud) y el eje Y (latitud).

    Es importante calcularlas por separado: un píxel de DEM en grados NO es
    cuadrado en metros — un grado de longitud se acorta con cos(latitud)
    mientras el de latitud es casi constante. Ignorar esto deforma las
    proporciones horizontales del modelo (y del cálculo de escala 1:N).

    Se evalúa en la LATITUD CENTRAL del recorte (no en la esquina) para
    minimizar el error sobre recortes extensos.

    Devuelve (res_x_metros, res_y_metros).
    """
    res_x_grados = abs(transform.a)
    res_y_grados = abs(transform.e)
    if filas is not None:
        lat_centro = transform.f + transform.e * (filas / 2.0)
    else:
        lat_centro = transform.f
    res_x_m = res_x_grados * METROS_POR_GRADO_LON_EC * math.cos(math.radians(lat_centro))
    res_y_m = res_y_grados * METROS_POR_GRADO_LAT
    return res_x_m, res_y_m


def reducir_por_bloques(matriz, factor):
    """
    Reduce la resolución promediando bloques de factor×factor píxeles
    (con borde replicado si las dimensiones no son múltiplos exactos).

    MEJORA DE REALISMO frente a la decimación cruda (matriz[::f, ::f]):
    tomar 1 píxel de cada f×f descarta el 96–99 % de la información y
    puede, por puro azar del muestreo, saltarse la cumbre exacta de un
    volcán o introducir ruido de aliasing en las laderas. El promedio de
    bloques es el filtro anti-alias correcto: cada vértice de la malla
    reducida representa fielmente TODO el terreno de su celda.

    Devuelve una matriz de ceil(filas/f) × ceil(columnas/f), la misma
    forma que produciría la decimación, por lo que es un reemplazo
    directo sin cambiar ninguna otra parte del código.
    """
    if factor <= 1:
        return matriz
    filas, columnas = matriz.shape
    f_out = -(-filas // factor)      # ceil
    c_out = -(-columnas // factor)
    pad_f = f_out * factor - filas
    pad_c = c_out * factor - columnas
    if pad_f or pad_c:
        matriz = np.pad(matriz, ((0, pad_f), (0, pad_c)), mode='edge')
    return matriz.reshape(f_out, factor, c_out, factor).mean(axis=(1, 3))


# ---------------------------------------------------------------------------
# 1. MÉTODOS NUMÉRICOS
# ---------------------------------------------------------------------------
class MetodosNumericos:
    """Algoritmos matemáticos y métodos numéricos del proyecto."""

    # Umbral (nº de multiplicaciones) por debajo del cual se usa la
    # convolución directa literal (convolve2d, boundary='symm'). Por encima,
    # la vía FFT con padding simétrico manual — matemáticamente idéntica —
    # evita esperas de minutos en recortes a escala de país.
    UMBRAL_OPERACIONES_DIRECTA = 4e8

    @staticmethod
    def kernel_gaussiano_2d(tamano, sigma):
        """
        Calcula DESDE CERO (sin funciones de kernel pre-armadas) un Kernel
        Gaussiano 2D discreto de tamaño `tamano x tamano`, en función del
        parámetro sigma (σ) ingresado por el usuario (requerimiento 2.1):

            G(x, y) = (1 / (2·π·σ²)) · exp( -(x² + y²) / (2·σ²) )

        La normalización final (dividir por la suma total) garantiza que la
        convolución conserve el promedio de elevación de la malla
        (conservación de "masa"): el factor 1/(2πσ²) queda absorbido por
        esta normalización, por lo que no altera el resultado.
        """
        if tamano < 3:
            tamano = 3
        if tamano % 2 == 0:
            tamano += 1
        k = tamano // 2
        x, y = np.mgrid[-k:k + 1, -k:k + 1]
        kernel = (1.0 / (2.0 * np.pi * sigma ** 2)) * \
            np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel

    @staticmethod
    def convolucion_2d(matriz, kernel):
        """
        Convolución discreta bidimensional con tratamiento de bordes por
        REFLEXIÓN SIMÉTRICA (requerimientos 2.2 y 2.3):

            S(i, j) = Σ_m Σ_n  M(i+m, j+n) · K(m, n)

        - Para matrices de tamaño moderado se ejecuta literalmente con
          scipy.signal.convolve2d(..., mode='same', boundary='symm'), que
          implementa la doble sumatoria discreta con frontera simétrica.
        - Para matrices grandes (recortes a escala de todo el Ecuador,
          decenas de millones de píxeles) la convolución directa tardaría
          minutos u horas; en ese caso el borde simétrico se aplica
          manualmente con np.pad(mode='symmetric') y la sumatoria se evalúa
          vía FFT (teorema de convolución). El resultado es NUMÉRICAMENTE
          IDÉNTICO al de convolve2d con boundary='symm' (verificado con
          np.allclose en los tests del proyecto); solo cambia el costo:
          O(N·k²) directo frente a O(N·log N) por FFT.
        """
        k = kernel.shape[0]
        operaciones = matriz.size * k * k
        if operaciones <= MetodosNumericos.UMBRAL_OPERACIONES_DIRECTA:
            return convolve2d(matriz, kernel, mode='same', boundary='symm')

        pad = k // 2
        matriz_pad = np.pad(matriz, pad_width=pad, mode='symmetric')
        resultado = fftconvolve(matriz_pad, kernel, mode='valid')
        return resultado[:matriz.shape[0], :matriz.shape[1]]

    @staticmethod
    def suavizado_enmascarado(matriz, kernel, mascara_fuera):
        """
        Suavizado Gaussiano restringido a una región (convolución
        NORMALIZADA). En el modo provincia, el exterior del polígono vale
        0 m; una convolución ordinaria promediaría el borde del terreno con
        ese exterior artificial y lo "hundiría". La solución estándar es la
        convolución normalizada:

            S = (M·w ∗ G) / (w ∗ G),   con w = 1 dentro y w = 0 fuera,

        que en cada punto re-normaliza los pesos del kernel usando SOLO los
        vecinos interiores. Sigue siendo una combinación convexa de valores
        del interior (los pesos re-normalizados son >= 0 y suman 1), así
        que conserva el principio del máximo y la estabilidad del método.
        El exterior se mantiene exactamente en 0 m para el sólido.
        """
        w = (~mascara_fuera).astype(np.float64)
        numerador = MetodosNumericos.convolucion_2d(matriz * w, kernel)
        denominador = MetodosNumericos.convolucion_2d(w, kernel)
        suavizada = np.where(denominador > 1e-12,
                             numerador / np.maximum(denominador, 1e-12),
                             0.0)
        suavizada[mascara_fuera] = 0.0
        return suavizada

    _CONSTANTE_CALIBRADA = None  # cache: segundos / (N·log2 N) medidos aquí

    @staticmethod
    def estimar_tiempo_convolucion(filas, columnas, tamano_kernel):
        """
        Estima el tiempo de la convolución para mostrar un cronómetro
        honesto en la GUI. La constante de proporcionalidad se calibra la
        primera vez con un micro-benchmark real (~50 ms) en la máquina del
        usuario, en vez de asumir una velocidad de CPU inventada.
        """
        if MetodosNumericos._CONSTANTE_CALIBRADA is None:
            n_cal = 400
            m_cal = np.random.rand(n_cal, n_cal).astype(np.float32)
            k_cal = MetodosNumericos.kernel_gaussiano_2d(9, 2.0)
            MetodosNumericos.convolucion_2d(m_cal, k_cal)  # calentamiento
            t0 = time.time()
            MetodosNumericos.convolucion_2d(m_cal, k_cal)
            t1 = time.time()
            n_total_cal = (n_cal + 8) ** 2
            MetodosNumericos._CONSTANTE_CALIBRADA = max(
                (t1 - t0) / (n_total_cal * math.log2(n_total_cal)), 1e-10)

        k = tamano_kernel // 2
        n_total = (filas + 2 * k) * (columnas + 2 * k)
        segundos = (MetodosNumericos._CONSTANTE_CALIBRADA
                    * n_total * math.log2(max(n_total, 2)))
        return segundos * 1.5  # margen de seguridad


# ---------------------------------------------------------------------------
# 2. PROCESAMIENTO GEOESPACIAL
# ---------------------------------------------------------------------------
class ProcesadorGeoespacial:
    """Lectura, limpieza, recorte y segmentación de datos DEM y vectoriales."""

    # Presupuesto de píxeles para que el suavizado y la vista previa 2D
    # sigan siendo interactivos (segundos) sin importar el tamaño del
    # recorte. Independiente del presupuesto de triángulos del STL.
    # 2.5M px ya supera lo que cualquier monitor puede mostrar (~2 Mpx),
    # así que bajar este presupuesto no pierde detalle VISIBLE en pantalla
    # y multiplica la fluidez del suavizado y el hillshade en equipos
    # modestos. El STL nunca usa esta copia: siempre parte de la nativa.
    MAX_PIXELES_PROCESAMIENTO_INTERACTIVO = 2_500_000

    @staticmethod
    def reducir_para_procesamiento_interactivo(
            elevacion, transform,
            max_pixeles=MAX_PIXELES_PROCESAMIENTO_INTERACTIVO):
        """
        Si el recorte excede `max_pixeles` (p. ej. todo el Ecuador a 30 m,
        cientos de millones de píxeles), lo submuestrea SOLO para la vista
        previa interactiva. La copia nativa completa se conserva aparte y
        es la que se usa al exportar el STL (máximo realismo).

        Ajusta la transformación afín para que los cálculos de escala sobre
        la copia reducida sigan siendo geométricamente correctos.

        Devuelve (elevacion_reducida, transform_ajustado, factor_aplicado).
        """
        filas, columnas = elevacion.shape
        total = filas * columnas
        if total <= max_pixeles:
            return elevacion, transform, 1
        factor = math.ceil(math.sqrt(total / max_pixeles))
        # Promedio de bloques (anti-alias): la vista previa representa
        # fielmente el terreno completo, sin ruido de decimación.
        elev_red = np.ascontiguousarray(reducir_por_bloques(elevacion, factor))
        t = transform
        transform_aj = Affine(t.a * factor, t.b, t.c, t.d, t.e * factor, t.f)
        return elev_red, transform_aj, factor

    def __init__(self, dem_path):
        self.dem_path = dem_path

    @staticmethod
    def limpiar_elevacion(matriz, nodata=None, reparar_vacios=True):
        """
        Tratamiento de valores nulos (requerimiento 1.3):
          - El valor 'nodata' del raster (si existe) se convierte a NaN.
          - Elevaciones negativas (batimetría / mar) se convierten a 0 m.
          - NaN/nodata restantes → 0 m.

        MEJORA DE REALISMO (reparar_vacios=True, por defecto): los DEM SRTM
        tienen "huecos" de sombra de radar en laderas andinas empinadas que
        NO son mar. Convertirlos ciegamente a 0 m perfora cráteres
        artificiales en plena cordillera. En su lugar se rellenan con la
        elevación del vecino válido más cercano (transformada de distancia
        euclídea). Con reparar_vacios=False se obtiene el comportamiento
        literal del requerimiento (todo NaN/nodata → 0 m).
        """
        m = matriz.astype(np.float64)
        if nodata is not None:
            m = np.where(m == nodata, np.nan, m)

        vacios = np.isnan(m)
        if reparar_vacios and vacios.any() and not vacios.all():
            idx = distance_transform_edt(vacios, return_distances=False,
                                         return_indices=True)
            m = m[tuple(idx)]
        else:
            m = np.where(np.isnan(m), 0.0, m)

        m = np.where(m < 0, 0.0, m)
        return m

    def obtener_extent_wgs84(self):
        """(lon_min, lat_min, lon_max, lat_max) del DEM en WGS84."""
        with rasterio.open(self.dem_path) as src:
            bounds = src.bounds
            if src.crs is not None and src.crs.to_epsg() != 4326:
                bounds = transform_bounds(src.crs, "EPSG:4326", *bounds)
        return bounds

    def leer_y_recortar_bbox(self, lat_min, lat_max, lon_min, lon_max,
                             reparar_vacios=True):
        """Recorta el DEM con un cuadro delimitador de coordenadas reales."""
        bbox = box(lon_min, lat_min, lon_max, lat_max)
        geo = gpd.GeoDataFrame({'geometry': [bbox]}, crs="EPSG:4326")

        with rasterio.open(self.dem_path) as src:
            if src.crs is not None and src.crs.to_epsg() != 4326:
                geo = geo.to_crs(src.crs)
            out_image, out_transform = mask(src, geo.geometry, crop=True)
            nodata_val = src.nodata

        if out_image.size == 0 or 0 in out_image.shape[1:]:
            raise ValueError(
                "El recorte resultó vacío. Verifique que las coordenadas "
                "estén dentro del área cubierta por el archivo DEM cargado.")

        elevacion = self.limpiar_elevacion(out_image[0], nodata_val,
                                           reparar_vacios=reparar_vacios)
        return elevacion, out_transform

    def segmentar_por_poligono(self, geometria, crs_shp="EPSG:4326"):
        """
        Recorta el DEM con la forma EXACTA de un polígono (provincia /
        cantón), requerimiento 4.2. Devuelve además la máscara booleana de
        "fuera del polígono" para su uso en la visualización.

        Nota: aquí siempre se usa reparar_vacios=False porque rasterio.mask
        marca con el mismo valor nodata tanto los vacíos reales del DEM
        como el EXTERIOR del polígono; interpolar aquí rellenaría el
        exterior con terreno vecino real y arruinaría la silueta.
        """
        with rasterio.open(self.dem_path) as src:
            geo = gpd.GeoDataFrame({'geometry': [geometria]}, crs=crs_shp)
            if src.crs is not None and src.crs.to_epsg() != 4326:
                geo = geo.to_crs(src.crs)
            out_image, out_transform = mask(src, geo.geometry, crop=True)
            nodata_val = src.nodata

        if out_image.size == 0 or 0 in out_image.shape[1:]:
            raise ValueError(
                "El polígono de la provincia no intersecta con el DEM cargado.")

        cruda = out_image[0]
        fuera = (cruda == nodata_val) if nodata_val is not None else (cruda == 0)
        elevacion = self.limpiar_elevacion(cruda, nodata_val,
                                           reparar_vacios=False)
        return elevacion, out_transform, fuera


# ---------------------------------------------------------------------------
# 3. GENERACIÓN DEL SÓLIDO 3D
# ---------------------------------------------------------------------------
class GeneradorSTL:
    """
    Convierte la matriz de elevación en un sólido hermético (watertight):
    superficie topográfica + 4 paredes laterales rectas + piso plano,
    con TODAS las aristas del perímetro compartidas exactamente entre
    superficie, paredes y piso (sin T-junctions).

    El STL se genera directamente en MILÍMETROS con proporciones
    geográficas reales: el espaciado X e Y de la malla usa la resolución
    física del DEM (metros/píxel, distinta en lon y lat) multiplicada por
    la escala de impresión, y el eje Z usa esa misma escala multiplicada
    por la exageración vertical elegida (1.0 = proporción real 1:1).

    Implementación vectorizada con NumPy: topológicamente idéntica a la
    versión con bucles anidados, pero miles de veces más rápida, lo que
    permite exportar a la máxima resolución posible (máximo realismo).
    """

    @staticmethod
    def calcular_reduccion_automatica(filas, columnas,
                                      max_triangulos=3_000_000):
        """
        Factor de submuestreo mínimo para que la malla (superficie + piso,
        ambos completamente subdivididos) no exceda `max_triangulos`.
        Devuelve 1 (resolución completa) siempre que sea posible.
        """
        tri_completo = 4 * max(filas - 1, 1) * max(columnas - 1, 1)
        if tri_completo <= max_triangulos:
            return 1
        reduccion = max(1, int(math.floor(math.sqrt(tri_completo / max_triangulos))))
        for _ in range(200):
            f = max(2, (filas + reduccion - 1) // reduccion)
            c = max(2, (columnas + reduccion - 1) // reduccion)
            if 4 * (f - 1) * (c - 1) <= max_triangulos:
                return reduccion
            reduccion += 1
        return reduccion

    @staticmethod
    def matriz_a_solido_stl(elevacion, dx_mm, dy_mm, mm_por_metro_z,
                            base_mm=4.0, reduccion=1,
                            nombre_archivo="mapa.stl"):
        """
        Genera y guarda el sólido STL.

        Parámetros físicos (todos en unidades reales):
          dx_mm          : ancho de un píxel NATIVO del DEM en mm impresos (eje X, longitud)
          dy_mm          : alto  de un píxel NATIVO del DEM en mm impresos (eje Y, latitud)
          mm_por_metro_z : mm impresos por cada metro real de elevación
                           (= escala_horizontal · exageración vertical)
          base_mm        : grosor mínimo del bloque bajo el punto más bajo
          reduccion      : submuestreo aplicado (los espaciados se
                           multiplican por él, así la geografía conserva
                           su tamaño real aunque haya menos vértices)

        ORIENTACIÓN GEOGRÁFICA: la fila 0 de un raster es el NORTE. Si se
        usara directamente el índice de fila como coordenada Y creciente,
        el modelo saldría ESPEJADO norte-sur (una imagen especular del
        Ecuador). Por eso la matriz se voltea verticalmente (flipud) antes
        de construir la malla: así +Y = norte y +X = este, como en la
        realidad.
        """
        # Reducción por PROMEDIO DE BLOQUES (anti-alias), no decimación:
        # cada vértice representa todo el terreno de su celda, sin riesgo
        # de saltarse cumbres ni introducir ruido de muestreo.
        z_data = (reducir_por_bloques(elevacion, reduccion).astype(np.float32)
                  * np.float32(mm_por_metro_z))
        z_data = np.flipud(z_data)  # fila 0 pasa a ser el SUR → +Y = norte
        filas, columnas = z_data.shape
        if filas < 2 or columnas < 2:
            raise ValueError(
                "El área recortada es demasiado pequeña para generar un sólido 3D.")

        paso_x = np.float32(dx_mm * reduccion)
        paso_y = np.float32(dy_mm * reduccion)
        base_z = np.float32(np.min(z_data) - base_mm)

        # Coordenadas físicas de la grilla, precalculadas UNA sola vez y
        # reutilizadas por superficie, piso y paredes: garantiza que los
        # vértices compartidos coincidan bit a bit en float32 (si cada
        # pieza recalculara i*paso por su cuenta, el redondeo produciría
        # aristas microscópicamente separadas y la malla dejaría de ser
        # watertight).
        ys = np.arange(filas, dtype=np.float32) * paso_y
        xs = np.arange(columnas, dtype=np.float32) * paso_x

        # --- 1. Superficie superior (topografía), vectorizada ---
        ii, jj = np.meshgrid(ys, xs, indexing='ij')
        top = np.dstack([jj, ii, z_data])  # (X=lon, Y=lat, Z)

        v1 = top[:-1, :-1]; v2 = top[1:, :-1]
        v3 = top[1:, 1:];   v4 = top[:-1, 1:]
        tri_top_a = np.stack([v1, v3, v2], axis=2).reshape(-1, 3, 3)
        tri_top_b = np.stack([v1, v4, v3], axis=2).reshape(-1, 3, 3)

        # --- 2. Piso plano, triangulado con la MISMA grilla que la
        # superficie para que cada arista del perímetro coincida exactamente
        # con las paredes (garantiza watertight real, sin T-junctions) ---
        floor = np.dstack([jj, ii, np.full_like(z_data, base_z)])
        f1 = floor[:-1, :-1]; f2 = floor[1:, :-1]
        f3 = floor[1:, 1:];   f4 = floor[:-1, 1:]
        tri_piso_a = np.stack([f1, f2, f3], axis=2).reshape(-1, 3, 3)
        tri_piso_b = np.stack([f1, f3, f4], axis=2).reshape(-1, 3, 3)

        # --- 3. Paredes laterales (4), tejidas vértice a vértice ---
        base_col = np.full(filas - 1, base_z, dtype=np.float32)

        def pared_vertical(col_idx):
            x = np.full(filas - 1, xs[col_idx], dtype=np.float32)
            top0 = np.stack([x, ys[:-1], z_data[:-1, col_idx]], axis=-1)
            top1 = np.stack([x, ys[1:], z_data[1:, col_idx]], axis=-1)
            bot0 = np.stack([x, ys[:-1], base_col], axis=-1)
            bot1 = np.stack([x, ys[1:], base_col], axis=-1)
            return top0, top1, bot0, bot1

        t0, t1, b0, b1 = pared_vertical(0)               # Oeste (normal −X)
        tri_o_a = np.stack([t0, b1, b0], axis=1)
        tri_o_b = np.stack([t0, t1, b1], axis=1)
        t0, t1, b0, b1 = pared_vertical(columnas - 1)    # Este (normal +X)
        tri_e_a = np.stack([t0, b0, b1], axis=1)
        tri_e_b = np.stack([t0, b1, t1], axis=1)

        base_fila = np.full(columnas - 1, base_z, dtype=np.float32)

        def pared_horizontal(fila_idx):
            y = np.full(columnas - 1, ys[fila_idx], dtype=np.float32)
            top0 = np.stack([xs[:-1], y, z_data[fila_idx, :-1]], axis=-1)
            top1 = np.stack([xs[1:], y, z_data[fila_idx, 1:]], axis=-1)
            bot0 = np.stack([xs[:-1], y, base_fila], axis=-1)
            bot1 = np.stack([xs[1:], y, base_fila], axis=-1)
            return top0, top1, bot0, bot1

        t0, t1, b0, b1 = pared_horizontal(0)             # Sur (normal −Y)
        tri_s_a = np.stack([t0, b0, b1], axis=1)
        tri_s_b = np.stack([t0, b1, t1], axis=1)
        t0, t1, b0, b1 = pared_horizontal(filas - 1)     # Norte (normal +Y)
        tri_n_a = np.stack([t0, b1, b0], axis=1)
        tri_n_b = np.stack([t0, t1, b1], axis=1)

        caras = np.concatenate([
            tri_top_a, tri_top_b, tri_piso_a, tri_piso_b,
            tri_o_a, tri_o_b, tri_e_a, tri_e_b,
            tri_s_a, tri_s_b, tri_n_a, tri_n_b,
        ], axis=0)

        solido = mesh.Mesh(np.zeros(caras.shape[0], dtype=mesh.Mesh.dtype))
        solido.vectors[:] = caras
        # Recalcular normales a partir del sentido de giro de los vértices,
        # necesario para que slicers como Bambu Studio interpreten el sólido
        # de forma consistente.
        solido.update_normals()
        # Modo binario explícito (sin inferencias por extensión) y
        # verificación de que el archivo quedó realmente en disco: si un
        # antivirus interceptó la escritura, aquí se detecta y se avisa.
        solido.save(nombre_archivo, mode=stl_mode.BINARY,
                    update_normals=False)
        if (not os.path.exists(nombre_archivo)
                or os.path.getsize(nombre_archivo) <= 84):
            raise IOError(
                f"El archivo '{nombre_archivo}' no se escribió en disco "
                "(¿antivirus con 'Acceso controlado a carpetas'? ¿carpeta "
                "OneDrive?). Elija otra carpeta, por ejemplo Descargas.")

        dims = (float(jj.max()), float(ii.max()),
                float(z_data.max() - base_z))
        return caras.shape[0], dims

    _SEGUNDOS_POR_TRIANGULO = None

    @staticmethod
    def estimar_tiempo_malla(filas, columnas):
        """Estimación calibrada del tiempo de generación de la malla."""
        if GeneradorSTL._SEGUNDOS_POR_TRIANGULO is None:
            n_cal = 120
            m_cal = np.random.rand(n_cal, n_cal).astype(np.float32) * 1000
            # Carpeta temporal del sistema, válida en Windows/macOS/Linux
            # (tempfile respeta %TEMP% en Windows y $TMPDIR en Unix).
            tmp_cal = os.path.join(tempfile.gettempdir(), "_calib_tmp.stl")
            t0 = time.time()
            n_tri, _ = GeneradorSTL.matriz_a_solido_stl(
                m_cal, 1.0, 1.0, 0.01, nombre_archivo=tmp_cal)
            t1 = time.time()
            try:
                os.remove(tmp_cal)
            except OSError:
                pass
            GeneradorSTL._SEGUNDOS_POR_TRIANGULO = max((t1 - t0) / n_tri, 1e-9)
        f, c = max(2, filas), max(2, columnas)
        return 4 * (f - 1) * (c - 1) * GeneradorSTL._SEGUNDOS_POR_TRIANGULO * 1.25


# ---------------------------------------------------------------------------
# 4. VALIDACIÓN DE ENTRADAS
# ---------------------------------------------------------------------------
def validar_coordenadas(txt_lat_min, txt_lat_max, txt_lon_min, txt_lon_max):
    """Valida los 4 campos de coordenadas. → (ok, mensaje, valores|None)."""
    try:
        lat_min = float(txt_lat_min.strip())
        lat_max = float(txt_lat_max.strip())
        lon_min = float(txt_lon_min.strip())
        lon_max = float(txt_lon_max.strip())
    except (ValueError, AttributeError):
        return False, ("Todos los campos de coordenadas deben ser valores "
                       "numéricos válidos (ej. -0.75)."), None

    if lat_min >= lat_max:
        return False, "La Latitud Mínima debe ser menor que la Latitud Máxima.", None
    if lon_min >= lon_max:
        return False, "La Longitud Mínima debe ser menor que la Longitud Máxima.", None
    if lat_min < EC_LAT_MIN or lat_max > EC_LAT_MAX:
        return False, (f"La Latitud debe estar dentro del rango del Ecuador "
                       f"continental [{EC_LAT_MIN}° a {EC_LAT_MAX}°].\n"
                       f"Valores ingresados: [{lat_min}° a {lat_max}°]."), None
    if lon_min < EC_LON_MIN or lon_max > EC_LON_MAX:
        return False, (f"La Longitud debe estar dentro del rango del Ecuador "
                       f"continental [{EC_LON_MIN}° a {EC_LON_MAX}°].\n"
                       f"Valores ingresados: [{lon_min}° a {lon_max}°]."), None
    return True, "OK", (lat_min, lat_max, lon_min, lon_max)


def validar_numero_en_rango(texto, nombre_campo, minimo=None, maximo=None):
    """Valida numérico y dentro de un rango físico razonable."""
    try:
        valor = float(str(texto).strip())
    except (ValueError, AttributeError):
        return False, f"El campo '{nombre_campo}' debe ser un valor numérico.", None
    if minimo is not None and valor < minimo:
        return False, f"'{nombre_campo}' debe ser ≥ {minimo}.", None
    if maximo is not None and valor > maximo:
        return False, f"'{nombre_campo}' debe ser ≤ {maximo}.", None
    return True, "OK", valor


# ---------------------------------------------------------------------------
# 5. INTERFAZ GRÁFICA
# ---------------------------------------------------------------------------
class InterfazMapa3D(tk.Tk):
    # Paleta profesional consistente
    COLOR_FONDO_PANEL = "#f1f5f9"
    COLOR_HEADER_BG = "#0f172a"
    COLOR_HEADER_FG = "#f8fafc"
    COLOR_HEADER_SUB = "#94a3b8"
    COLOR_TEXTO = "#1e293b"
    COLOR_TEXTO_SEC = "#64748b"
    COLOR_ACCION_1 = "#2563eb"   # azul: recortar / graficar
    COLOR_ACCION_2 = "#7c3aed"   # violeta: suavizado
    COLOR_ACCION_3 = "#ea580c"   # naranja: exportar STL
    COLOR_NEUTRO = "#64748b"
    COLOR_OK = "#16a34a"
    COLOR_ERROR = "#dc2626"

    def __init__(self):
        super().__init__()
        self.title("Métodos Numéricos · Generador de Mapas Topográficos 3D del Ecuador")
        self.geometry("1360x820")
        self.minsize(1180, 720)

        # ----- Estado -----
        self.elevacion_actual = None      # vista previa (posiblemente reducida)
        self.transform_actual = None
        self.mascara_fuera_actual = None  # exterior del polígono (vista previa)
        self.mascara_fuera_nativa = None  # exterior a resolución nativa (export)
        self.elevacion_suavizada = None
        self.elevacion_nativa = None      # resolución completa para el STL
        self.transform_nativo = None
        self.ultimo_sigma_aplicado = None
        self.ruta_dem = None
        self.ruta_shp = None
        self.geodf = None
        self.columna_nombre_provincia = None
        self.dem_bounds = None
        self.titulo_actual = ""

        self.var_sigma = tk.DoubleVar(value=2.0)
        self.var_reparar_vacios = tk.BooleanVar(value=True)
        self.var_curvas_nivel = tk.BooleanVar(value=True)

        self.crear_widgets()

    # ==================================================================
    #  CONSTRUCCIÓN DE LA INTERFAZ
    # ==================================================================
    def crear_widgets(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=self.COLOR_FONDO_PANEL, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 5), font=("Segoe UI", 9))
        style.configure("Seccion.TLabelframe", background=self.COLOR_FONDO_PANEL,
                        bordercolor="#cbd5e1", relief=tk.SOLID, borderwidth=1)
        style.configure("Seccion.TLabelframe.Label",
                        background=self.COLOR_FONDO_PANEL,
                        foreground=self.COLOR_TEXTO, font=("Segoe UI", 10, "bold"))
        style.configure("TCombobox", padding=4)
        style.configure("Horizontal.TProgressbar", troughcolor="#e2e8f0",
                        background=self.COLOR_ACCION_2, thickness=8)

        # --- ENCABEZADO ---
        header = tk.Frame(self, bg=self.COLOR_HEADER_BG, height=64)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)
        tk.Label(header, text="🏔  Generador de Mapas Topográficos 3D — Ecuador",
                 bg=self.COLOR_HEADER_BG, fg=self.COLOR_HEADER_FG,
                 font=("Segoe UI", 14, "bold")).pack(anchor=tk.W, padx=18, pady=(10, 0))
        tk.Label(header,
                 text="DEM (.tif / .hgt) → Recorte geográfico → Suavizado Gaussiano → Sólido STL hermético en mm reales",
                 bg=self.COLOR_HEADER_BG, fg=self.COLOR_HEADER_SUB,
                 font=("Segoe UI", 9)).pack(anchor=tk.W, padx=18, pady=(0, 8))

        cuerpo = tk.Frame(self, bg=self.COLOR_FONDO_PANEL)
        cuerpo.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # ============== PANEL IZQUIERDO (controles, con scroll) ==============
        cont_izq = tk.Frame(cuerpo, width=370, bg=self.COLOR_FONDO_PANEL)
        cont_izq.pack(side=tk.LEFT, fill=tk.Y)
        cont_izq.pack_propagate(False)

        canvas_scroll = tk.Canvas(cont_izq, bg=self.COLOR_FONDO_PANEL,
                                  highlightthickness=0, width=352)
        scrollbar = ttk.Scrollbar(cont_izq, orient=tk.VERTICAL,
                                  command=canvas_scroll.yview)
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas_scroll.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        panel = tk.Frame(canvas_scroll, bg=self.COLOR_FONDO_PANEL,
                         padx=14, pady=12)
        ventana_panel = canvas_scroll.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda e: canvas_scroll.configure(
            scrollregion=canvas_scroll.bbox("all")))
        canvas_scroll.bind("<Configure>", lambda e: canvas_scroll.itemconfigure(
            ventana_panel, width=e.width))

        def _rueda(evento):
            canvas_scroll.yview_scroll(int(-1 * (evento.delta / 120)), "units")
        canvas_scroll.bind_all("<MouseWheel>", _rueda)
        canvas_scroll.bind_all("<Button-4>", lambda e: canvas_scroll.yview_scroll(-1, "units"))
        canvas_scroll.bind_all("<Button-5>", lambda e: canvas_scroll.yview_scroll(1, "units"))

        # ---------- 1 · CARGA DE DATOS ----------
        sec1 = ttk.LabelFrame(panel, text=" 1 · Carga de Datos ",
                              style="Seccion.TLabelframe")
        sec1.pack(fill=tk.X, pady=(0, 10))

        tk.Button(sec1, text="📂 Cargar DEM (.tif / .hgt)", command=self.cargar_dem,
                  bg="white", fg=self.COLOR_TEXTO, relief=tk.GROOVE,
                  cursor="hand2").pack(fill=tk.X, padx=8, pady=(8, 2))
        self.lbl_dem = tk.Label(sec1, text="DEM: No cargado",
                                bg=self.COLOR_FONDO_PANEL, fg=self.COLOR_ERROR,
                                font=("Segoe UI", 8), wraplength=310, justify=tk.LEFT)
        self.lbl_dem.pack(anchor=tk.W, padx=8, pady=(2, 0))
        self.lbl_dem_extent = tk.Label(sec1, text="", bg=self.COLOR_FONDO_PANEL,
                                       fg=self.COLOR_TEXTO_SEC, font=("Segoe UI", 7),
                                       wraplength=310, justify=tk.LEFT)
        self.lbl_dem_extent.pack(anchor=tk.W, padx=8, pady=(0, 6))

        tk.Button(sec1, text="🗺  Cargar Provincias (.shp / .gpkg) — opcional",
                  command=self.cargar_shp, bg="white", fg=self.COLOR_TEXTO,
                  relief=tk.GROOVE, cursor="hand2").pack(fill=tk.X, padx=8, pady=(2, 2))
        self.lbl_shp = tk.Label(sec1, text="Vectorial: No cargado",
                                bg=self.COLOR_FONDO_PANEL, fg=self.COLOR_TEXTO_SEC,
                                font=("Segoe UI", 8), wraplength=310, justify=tk.LEFT)
        self.lbl_shp.pack(anchor=tk.W, padx=8, pady=(2, 8))

        # ---------- 2 · SEGMENTACIÓN ----------
        sec2 = ttk.LabelFrame(panel, text=" 2 · Segmentación del Área ",
                              style="Seccion.TLabelframe")
        sec2.pack(fill=tk.X, pady=(0, 10))

        tk.Label(sec2, text=(f"Rango válido Ecuador continental:\n"
                             f"Lat [{EC_LAT_MIN}°, {EC_LAT_MAX}°]   "
                             f"Lon [{EC_LON_MIN}°, {EC_LON_MAX}°]"),
                 bg=self.COLOR_FONDO_PANEL, fg=self.COLOR_TEXTO_SEC,
                 font=("Segoe UI", 7), justify=tk.LEFT
                 ).pack(anchor=tk.W, padx=8, pady=(8, 4))

        self.tabs = ttk.Notebook(sec2)
        self.tabs.pack(fill=tk.X, padx=8, pady=(0, 6))
        tab_coords = ttk.Frame(self.tabs)
        tab_prov = ttk.Frame(self.tabs)
        self.tabs.add(tab_coords, text="Por Coordenadas")
        self.tabs.add(tab_prov, text="Por División Política")

        etiquetas = ("Lat Mín:", "Lat Máx:", "Lon Mín:", "Lon Máx:")
        defaults = ("-0.75", "-0.55", "-78.60", "-78.35")
        self.entradas_coord = []
        for i, (et, de) in enumerate(zip(etiquetas, defaults)):
            tk.Label(tab_coords, text=et).grid(row=i, column=0, padx=5,
                                               pady=3, sticky=tk.E)
            ent = tk.Entry(tab_coords, width=10)
            ent.insert(0, de)
            ent.grid(row=i, column=1, pady=3, sticky=tk.W)
            self.entradas_coord.append(ent)
        (self.ent_lat_min, self.ent_lat_max,
         self.ent_lon_min, self.ent_lon_max) = self.entradas_coord

        frame_presets = tk.Frame(tab_coords)
        frame_presets.grid(row=0, column=2, rowspan=4, padx=(12, 4), sticky=tk.N)
        tk.Label(frame_presets, text="Áreas rápidas:",
                 font=("Segoe UI", 7)).pack(anchor=tk.W)
        tk.Button(frame_presets, text="🇪🇨 Todo el Ecuador",
                  command=self.preset_todo_ecuador, font=("Segoe UI", 8),
                  bg="#fde68a", relief=tk.GROOVE, cursor="hand2"
                  ).pack(fill=tk.X, pady=1)
        tk.Button(frame_presets, text="Volcán Cotopaxi",
                  command=lambda: self.preset_coords(-0.80, -0.55, -78.55, -78.30),
                  font=("Segoe UI", 8), bg="white", relief=tk.GROOVE,
                  cursor="hand2").pack(fill=tk.X, pady=1)
        tk.Button(frame_presets, text="Chimborazo",
                  command=lambda: self.preset_coords(-1.60, -1.35, -78.95, -78.70),
                  font=("Segoe UI", 8), bg="white", relief=tk.GROOVE,
                  cursor="hand2").pack(fill=tk.X, pady=1)

        tk.Label(tab_prov, text="Seleccione Provincia:").pack(pady=(6, 2))
        self.combo_provincia = ttk.Combobox(tab_prov, state="disabled")
        self.combo_provincia.pack(fill=tk.X, padx=6, pady=(0, 8))

        tk.Checkbutton(sec2, text="Reparar vacíos SRTM por interpolación (más realista)",
                       variable=self.var_reparar_vacios, bg=self.COLOR_FONDO_PANEL,
                       fg=self.COLOR_TEXTO_SEC, font=("Segoe UI", 7), anchor=tk.W,
                       activebackground=self.COLOR_FONDO_PANEL
                       ).pack(anchor=tk.W, padx=8, pady=(0, 2))
        tk.Checkbutton(sec2, text="Dibujar curvas de nivel en la vista 2D",
                       variable=self.var_curvas_nivel, bg=self.COLOR_FONDO_PANEL,
                       fg=self.COLOR_TEXTO_SEC, font=("Segoe UI", 7), anchor=tk.W,
                       activebackground=self.COLOR_FONDO_PANEL,
                       command=self._regraficar_actual
                       ).pack(anchor=tk.W, padx=8, pady=(0, 4))

        self.btn_procesar = tk.Button(sec2, text="✂  Recortar y Graficar",
                                      command=self.procesar_y_graficar,
                                      bg=self.COLOR_ACCION_1, fg="white",
                                      relief=tk.FLAT, font=("Segoe UI", 9, "bold"),
                                      cursor="hand2", pady=6)
        self.btn_procesar.pack(fill=tk.X, padx=8, pady=(0, 10))

        # ---------- 3 · SUAVIZADO ----------
        sec3 = ttk.LabelFrame(panel, text=" 3 · Suavizado (Kernel Gaussiano 2D) ",
                              style="Seccion.TLabelframe")
        sec3.pack(fill=tk.X, pady=(0, 10))

        self.lbl_sigma_val = tk.Label(sec3, text="Sigma (σ): 2.0",
                                      bg=self.COLOR_FONDO_PANEL,
                                      fg=self.COLOR_TEXTO, font=("Segoe UI", 9))
        self.lbl_sigma_val.pack(anchor=tk.W, padx=8, pady=(8, 0))

        self.scale_sigma = tk.Scale(sec3, from_=0.1, to=10.0, resolution=0.1,
                                    orient=tk.HORIZONTAL, variable=self.var_sigma,
                                    command=self._on_sigma_slide, showvalue=False,
                                    bg=self.COLOR_FONDO_PANEL, highlightthickness=0,
                                    troughcolor="#e2e8f0",
                                    activebackground=self.COLOR_ACCION_2)
        self.scale_sigma.pack(fill=tk.X, padx=8)
        self.scale_sigma.bind("<ButtonRelease-1>", lambda e: self.aplicar_suavizado())

        tk.Label(sec3, text=("La convolución usa frontera de reflexión simétrica "
                             "(boundary='symm'): los bordes del mapa no se hunden."),
                 bg=self.COLOR_FONDO_PANEL, fg=self.COLOR_TEXTO_SEC,
                 font=("Segoe UI", 7), wraplength=310, justify=tk.LEFT
                 ).pack(anchor=tk.W, padx=8, pady=(4, 0))

        self.btn_suavizado = tk.Button(sec3, text="🌊  Aplicar Suavizado",
                                       command=self.aplicar_suavizado,
                                       bg=self.COLOR_ACCION_2, fg="white",
                                       relief=tk.FLAT, font=("Segoe UI", 9, "bold"),
                                       cursor="hand2", pady=6)
        self.btn_suavizado.pack(fill=tk.X, padx=8, pady=(6, 4))

        self.btn_quitar_suavizado = tk.Button(
            sec3, text="↺  Quitar suavizado (ver original)",
            command=self.quitar_suavizado, bg="white", fg=self.COLOR_TEXTO,
            relief=tk.GROOVE, font=("Segoe UI", 8), cursor="hand2")
        self.btn_quitar_suavizado.pack(fill=tk.X, padx=8, pady=(0, 10))

        # ---------- 4 · GENERACIÓN 3D ----------
        sec4 = ttk.LabelFrame(panel, text=" 4 · Sólido 3D para Impresión (mm reales) ",
                              style="Seccion.TLabelframe")
        sec4.pack(fill=tk.X, pady=(0, 10))

        grid4 = tk.Frame(sec4, bg=self.COLOR_FONDO_PANEL)
        grid4.pack(fill=tk.X, padx=8, pady=(8, 2))

        tk.Label(grid4, text="Ancho del modelo (mm):", bg=self.COLOR_FONDO_PANEL,
                 fg=self.COLOR_TEXTO, font=("Segoe UI", 8)
                 ).grid(row=0, column=0, sticky=tk.W, pady=2)
        self.ent_ancho_mm = tk.Entry(grid4, width=8)
        self.ent_ancho_mm.insert(0, "200")
        self.ent_ancho_mm.grid(row=0, column=1, sticky=tk.W, padx=6)

        tk.Label(grid4, text="Exageración vertical (×):", bg=self.COLOR_FONDO_PANEL,
                 fg=self.COLOR_TEXTO, font=("Segoe UI", 8)
                 ).grid(row=1, column=0, sticky=tk.W, pady=2)
        self.ent_exageracion = tk.Entry(grid4, width=8)
        self.ent_exageracion.insert(0, "1.5")
        self.ent_exageracion.grid(row=1, column=1, sticky=tk.W, padx=6)

        tk.Label(grid4, text="Grosor de base (mm):", bg=self.COLOR_FONDO_PANEL,
                 fg=self.COLOR_TEXTO, font=("Segoe UI", 8)
                 ).grid(row=2, column=0, sticky=tk.W, pady=2)
        self.ent_base_mm = tk.Entry(grid4, width=8)
        self.ent_base_mm.insert(0, "4")
        self.ent_base_mm.grid(row=2, column=1, sticky=tk.W, padx=6)

        # La línea informativa (escala 1:N, huella, relieve) se refresca en
        # vivo mientras el usuario escribe en cualquiera de los 3 campos.
        for ent in (self.ent_ancho_mm, self.ent_exageracion, self.ent_base_mm):
            ent.bind("<KeyRelease>",
                     lambda e: self._actualizar_info_escala())

        fila_btns = tk.Frame(sec4, bg=self.COLOR_FONDO_PANEL)
        fila_btns.pack(fill=tk.X, padx=8, pady=(4, 2))
        tk.Button(fila_btns, text="Proporción real 1:1",
                  command=self.fijar_escala_1_1, bg=self.COLOR_NEUTRO,
                  fg="white", font=("Segoe UI", 8), relief=tk.FLAT,
                  cursor="hand2").pack(side=tk.LEFT, fill=tk.X, expand=True,
                                       padx=(0, 3))
        tk.Button(fila_btns, text="Sugerir exageración",
                  command=self.sugerir_exageracion, bg=self.COLOR_ACCION_2,
                  fg="white", font=("Segoe UI", 8), relief=tk.FLAT,
                  cursor="hand2").pack(side=tk.LEFT, fill=tk.X, expand=True,
                                       padx=(3, 0))

        self.lbl_info_escala = tk.Label(sec4, text="", bg=self.COLOR_FONDO_PANEL,
                                        fg=self.COLOR_TEXTO_SEC,
                                        font=("Segoe UI", 7), wraplength=310,
                                        justify=tk.LEFT)
        self.lbl_info_escala.pack(anchor=tk.W, padx=8, pady=(2, 2))

        self.btn_exportar = tk.Button(sec4, text="⬇  Generar Sólido STL",
                                      command=self.exportar_stl,
                                      bg=self.COLOR_ACCION_3, fg="white",
                                      relief=tk.FLAT, font=("Segoe UI", 10, "bold"),
                                      cursor="hand2", pady=8)
        self.btn_exportar.pack(fill=tk.X, padx=8, pady=(2, 10))

        # ---------- ESTADO / PROGRESO ----------
        self.lbl_status = tk.Label(panel, text="✓ Listo. Cargue un DEM para comenzar.",
                                   bg=self.COLOR_FONDO_PANEL, fg=self.COLOR_TEXTO,
                                   font=("Segoe UI", 8), wraplength=310,
                                   justify=tk.LEFT, anchor=tk.W)
        self.lbl_status.pack(fill=tk.X, pady=(2, 0))
        self.lbl_tiempo = tk.Label(panel, text="", bg=self.COLOR_FONDO_PANEL,
                                   fg=self.COLOR_ACCION_2,
                                   font=("Segoe UI", 8, "bold"), anchor=tk.W)
        self.lbl_tiempo.pack(fill=tk.X)
        self.progreso = ttk.Progressbar(panel, mode="indeterminate", length=100,
                                        style="Horizontal.TProgressbar")

        tk.Frame(cuerpo, bg="#cbd5e1", width=1).pack(side=tk.LEFT, fill=tk.Y)

        # ============== PANEL DERECHO (visualización) ==============
        frame_der = tk.Frame(cuerpo, bg="white")
        frame_der.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.tabs_vista = ttk.Notebook(frame_der)
        self.tabs_vista.pack(fill=tk.BOTH, expand=True)

        # --- pestaña Vista 2D ---
        tab2d = tk.Frame(self.tabs_vista, bg="white")
        self.tabs_vista.add(tab2d, text="  🗺  Vista 2D (hillshade)  ")
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab2d)
        toolbar = NavigationToolbar2Tk(self.canvas, tab2d)
        toolbar.update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.ax.set_title("Cargue un DEM y recorte un área para comenzar")
        self.ax.set_xlabel("Longitud (°)")
        self.ax.set_ylabel("Latitud (°)")
        self.canvas.draw()

        # --- pestaña Vista 3D ---
        tab3d = tk.Frame(self.tabs_vista, bg="white")
        self.tabs_vista.add(tab3d, text="  ⛰  Vista previa 3D  ")
        barra3d = tk.Frame(tab3d, bg="white")
        barra3d.pack(fill=tk.X)
        tk.Button(barra3d, text="🔄  Actualizar Vista 3D",
                  command=self.actualizar_vista_3d, bg=self.COLOR_ACCION_1,
                  fg="white", relief=tk.FLAT, font=("Segoe UI", 9, "bold"),
                  cursor="hand2", pady=4).pack(side=tk.LEFT, padx=8, pady=6)
        tk.Label(barra3d, text="Calidad 3D:", bg="white",
                 fg=self.COLOR_TEXTO_SEC, font=("Segoe UI", 8)
                 ).pack(side=tk.LEFT, padx=(10, 2))
        self.combo_calidad_3d = ttk.Combobox(
            barra3d, state="readonly", width=14,
            values=("100 px (fluida)", "140 px (media)", "200 px (alta)"))
        self.combo_calidad_3d.set("140 px (media)")
        self.combo_calidad_3d.pack(side=tk.LEFT)
        tk.Label(barra3d, text=("Muestra el modelo con sus proporciones "
                                "IMPRESAS reales · Arrastre para rotar"),
                 bg="white", fg=self.COLOR_TEXTO_SEC, font=("Segoe UI", 8)
                 ).pack(side=tk.LEFT, padx=8)
        self.fig3d = plt.Figure(figsize=(7, 7))
        self.ax3d = self.fig3d.add_subplot(111, projection='3d')
        self.canvas3d = FigureCanvasTkAgg(self.fig3d, master=tab3d)
        self.canvas3d.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.ax3d.set_title("Recorte un área y pulse «Actualizar Vista 3D»")
        self.canvas3d.draw()

        # --- barra de estadísticas del recorte ---
        self.lbl_stats = tk.Label(frame_der, text="Sin datos cargados.",
                                  bg="#0f172a", fg="#e2e8f0",
                                  font=("Consolas", 9), anchor=tk.W, padx=10, pady=4)
        self.lbl_stats.pack(side=tk.BOTTOM, fill=tk.X)

    # ==================================================================
    #  UTILIDADES DE ESTADO
    # ==================================================================
    def _set_status(self, texto, color="#333"):
        self.lbl_status.config(text=texto, fg=color)

    def _set_busy(self, ocupado, mensaje="", tiempo_estimado=None):
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        estado = tk.DISABLED if ocupado else tk.NORMAL
        for btn in (self.btn_procesar, self.btn_suavizado, self.btn_exportar):
            btn.config(state=estado)
        if ocupado:
            self._set_status(mensaje or "Procesando...", "#1565c0")
            self.config(cursor="watch")
            self.progreso.pack(fill=tk.X, pady=(6, 2))
            self.progreso.start(12)
            self._tiempo_inicio = time.time()
            self._tiempo_estimado_actual = tiempo_estimado
            self._actualizar_cronometro()
        else:
            self.config(cursor="")
            self.progreso.stop()
            self.progreso.pack_forget()
            self.lbl_tiempo.config(text="")
            self._tiempo_inicio = None

    def _actualizar_cronometro(self):
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        if getattr(self, "_tiempo_inicio", None) is None:
            return
        transcurrido = time.time() - self._tiempo_inicio
        est = self._tiempo_estimado_actual

        def fmt(s):
            return f"{s:.1f}s" if s < 10 else f"{s:.0f}s"
        if est is not None and est > 0:
            texto = f"⏱ {fmt(transcurrido)} / ~{fmt(est)} estimados"
            if transcurrido > max(est * 1.5, est + 2):
                texto += "  (tomando más de lo esperado, siga esperando)"
        else:
            texto = f"⏱ {fmt(transcurrido)} transcurridos"
        self.lbl_tiempo.config(text=texto)
        self.after(200, self._actualizar_cronometro)

    def _on_sigma_slide(self, valor):
        sigma = float(valor)
        texto = f"Sigma (σ): {sigma:.1f}"
        if self.transform_actual is not None:
            res_x, res_y = resoluciones_metros_por_pixel(
                self.transform_actual,
                self.elevacion_actual.shape[0] if self.elevacion_actual is not None else None)
            res_m = (res_x + res_y) / 2.0
            texto += f"   ≈ {sigma * res_m:.0f} m de radio de suavizado real"
        self.lbl_sigma_val.config(text=texto)

    def preset_coords(self, lat_min, lat_max, lon_min, lon_max):
        for ent, val in zip(self.entradas_coord,
                            (lat_min, lat_max, lon_min, lon_max)):
            ent.delete(0, tk.END)
            ent.insert(0, str(val))
        self.tabs.select(0)

    def preset_todo_ecuador(self):
        """Rellena el bbox con la intersección DEM ∩ Ecuador continental."""
        lat_min, lat_max = EC_LAT_MIN, EC_LAT_MAX
        lon_min, lon_max = EC_LON_MIN, EC_LON_MAX
        if self.dem_bounds is not None:
            lon_min = max(lon_min, self.dem_bounds[0])
            lat_min = max(lat_min, self.dem_bounds[1])
            lon_max = min(lon_max, self.dem_bounds[2])
            lat_max = min(lat_max, self.dem_bounds[3])
        self.preset_coords(round(lat_min, 3), round(lat_max, 3),
                           round(lon_min, 3), round(lon_max, 3))

    # ==================================================================
    #  CARGA DE ARCHIVOS
    # ==================================================================
    def cargar_dem(self):
        filepath = filedialog.askopenfilename(
            title="Seleccionar DEM (GeoTIFF .tif o SRTM .hgt)",
            filetypes=[("Raster DEM", "*.tif *.tiff *.hgt"),
                       ("GeoTIFF", "*.tif *.tiff"),
                       ("SRTM HGT", "*.hgt"),
                       ("Todos los archivos", "*.*")])
        if not filepath:
            return
        try:
            with rasterio.open(filepath) as src:
                bounds = src.bounds
                if src.crs is not None and src.crs.to_epsg() != 4326:
                    bounds = transform_bounds(src.crs, "EPSG:4326", *bounds)
                res_x, res_y = resoluciones_metros_por_pixel(src.transform,
                                                             src.height)
            self.ruta_dem = filepath
            self.dem_bounds = bounds
            self.lbl_dem.config(text=f"DEM: {os.path.basename(filepath)}", fg="green")
            self.lbl_dem_extent.config(
                text=(f"Extensión (WGS84): Lon [{bounds[0]:.3f}, {bounds[2]:.3f}]  "
                      f"Lat [{bounds[1]:.3f}, {bounds[3]:.3f}]\n"
                      f"Resolución aproximada: {res_x:.0f} × {res_y:.0f} m/píxel"))
            self._set_status("DEM cargado correctamente.", self.COLOR_OK)
        except Exception as e:
            self.ruta_dem = None
            messagebox.showerror("Error al cargar DEM",
                                 f"No se pudo abrir el archivo raster:\n{e}")
            self._set_status("Error al cargar el DEM.", "red")

    def cargar_shp(self):
        filepath = filedialog.askopenfilename(
            title="Seleccionar Shapefile o GeoPackage de provincias",
            filetypes=[("Shapefile / GeoPackage", "*.shp *.gpkg"),
                       ("Shapefile", "*.shp"), ("GeoPackage", "*.gpkg"),
                       ("Todos los archivos", "*.*")])
        if not filepath:
            return
        try:
            self.ruta_shp = filepath
            columnas_posibles = ['DPA_DESPRO', 'PROVINCIA', 'NAM', 'NAME',
                                 'dpa_despro', 'PROVINCIA_', 'ADM1_ES',
                                 'shapeName', 'NAME_1', 'nombre', 'NOMBRE', 'name', 'Name']

            if filepath.lower().endswith(".gpkg"):
                # Un GeoPackage puede traer VARIAS capas (país, provincias,
                # cantones, parroquias...), como en los archivos de GADM
                # (capas típicas: ADM_ADM_0, ADM_ADM_1, ADM_ADM_2...). Se
                # escanean TODAS las capas legibles y, entre las que tengan
                # una columna de nombres reconocible, se elige la más
                # plausible como nivel provincial: cantidad de nombres
                # únicos entre 2 y 60 (Ecuador tiene 24) y, en empate, la
                # capa con un polígono por nombre (nivel 1 puro) antes que
                # una con muchos polígonos por nombre (cantones/parroquias).
                try:
                    capas = gpd.list_layers(filepath)
                    nombres_capas = capas["name"].tolist() if len(capas) > 0 else []
                except AttributeError:
                    nombres_capas = [None]  # geopandas viejo: una sola capa
                if not nombres_capas:
                    raise ValueError("El GeoPackage no contiene ninguna capa.")

                candidatas = []      # (capa_gdf, col, n_nombres, n_filas)
                primera_legible = None
                capas_ilegibles = []
                for nombre_capa in nombres_capas:
                    try:
                        if nombre_capa is None:
                            gdf_intento = gpd.read_file(filepath)
                        else:
                            gdf_intento = gpd.read_file(filepath,
                                                        layer=nombre_capa)
                    except Exception:
                        capas_ilegibles.append(str(nombre_capa))
                        continue
                    if primera_legible is None:
                        primera_legible = gdf_intento
                    col_intento = next(
                        (c for c in columnas_posibles
                         if c in gdf_intento.columns), None)
                    if col_intento:
                        n_nombres = int(
                            gdf_intento[col_intento].dropna().nunique())
                        candidatas.append((gdf_intento, col_intento,
                                           n_nombres, len(gdf_intento)))
                if primera_legible is None:
                    raise ValueError(
                        "Ninguna capa del GeoPackage pudo leerse "
                        f"(capas: {', '.join(capas_ilegibles)}).")

                self.geodf = None
                col = None
                if candidatas:
                    # Menor puntaje = mejor: primero plausibilidad del
                    # conteo de provincias, luego 1 polígono por nombre.
                    def puntaje(c):
                        _, _, n_nombres, n_filas = c
                        plausible = 0 if 2 <= n_nombres <= 60 else 1
                        return (plausible, n_filas - n_nombres, n_filas)
                    mejor = min(candidatas, key=puntaje)
                    self.geodf, col = mejor[0], mejor[1]
                else:
                    # Ninguna capa trajo nombres: se conserva la primera
                    # legible para que el aviso muestre sus columnas.
                    self.geodf = primera_legible
            else:
                self.geodf = gpd.read_file(filepath)
                col = next((c for c in columnas_posibles if c in self.geodf.columns), None)

            if col:
                provincias = sorted(self.geodf[col].dropna().unique().tolist())
                self.combo_provincia.config(values=provincias, state="readonly")
                self.combo_provincia.set(provincias[0])
                self.columna_nombre_provincia = col
                self.lbl_shp.config(
                    text=f"Vectorial: {len(provincias)} provincias (columna «{col}»)",
                    fg="blue")
                self._set_status("División política cargada.", self.COLOR_OK)
            else:
                cols_reales = ", ".join(map(str, self.geodf.columns.tolist()))
                detalle_capas = ""
                if filepath.lower().endswith(".gpkg") and len(nombres_capas) > 1:
                    detalle_capas = (
                        f"\n\nEl archivo tiene {len(nombres_capas)} capas "
                        f"({', '.join(map(str, nombres_capas))}); se revisaron "
                        f"todas y ninguna trajo una columna reconocible.")
                messagebox.showwarning(
                    "Aviso",
                    "Archivo vectorial cargado, pero no se detectó una columna "
                    "de nombres de provincia reconocible (se buscó: DPA_DESPRO, "
                    "PROVINCIA, NAM, NAME, ADM1_ES, NAME_1...).\n\n"
                    f"Columnas encontradas en el archivo: {cols_reales}"
                    f"{detalle_capas}")
                self.lbl_shp.config(text="Vectorial: cargado (sin nombres detectados)",
                                    fg="orange")
                self.columna_nombre_provincia = None
        except Exception as e:
            self.geodf = None
            messagebox.showerror("Error", f"No se pudo leer el archivo vectorial:\n{e}")
            self._set_status("Error al cargar el archivo vectorial.", "red")

    # ==================================================================
    #  RECORTE / SEGMENTACIÓN
    # ==================================================================
    def procesar_y_graficar(self):
        if not self.ruta_dem:
            messagebox.showerror("Error", "Debe cargar el archivo DEM (.tif o .hgt) primero.")
            return

        tab_activa = self.tabs.index("current")
        if tab_activa == 0:  # por coordenadas
            ok, msg, valores = validar_coordenadas(
                self.ent_lat_min.get(), self.ent_lat_max.get(),
                self.ent_lon_min.get(), self.ent_lon_max.get())
            if not ok:
                messagebox.showerror("Coordenadas inválidas", msg)
                self._set_status("Corrija las coordenadas ingresadas.", "red")
                return
            lat_min, lat_max, lon_min, lon_max = valores
            if self.dem_bounds is not None:
                if (lon_max < self.dem_bounds[0] or lon_min > self.dem_bounds[2]
                        or lat_max < self.dem_bounds[1] or lat_min > self.dem_bounds[3]):
                    messagebox.showerror(
                        "Fuera de cobertura",
                        "El área solicitada no intersecta con la extensión del "
                        "DEM cargado. Revise las coordenadas o cargue otro DEM.")
                    return
            args = ("bbox", valores)
        else:  # por división política
            if self.geodf is None:
                messagebox.showerror("Error", "No se ha cargado un Shapefile/GeoPackage de provincias.")
                return
            if self.columna_nombre_provincia is None:
                messagebox.showerror("Error", "El archivo no tiene una columna de nombres reconocida.")
                return
            provincia_sel = self.combo_provincia.get()
            if not provincia_sel:
                messagebox.showerror("Error", "Seleccione una provincia de la lista desplegable.")
                return
            filas_sel = self.geodf[self.geodf[self.columna_nombre_provincia] == provincia_sel]
            if filas_sel.empty:
                messagebox.showerror("Error", f"No se encontró la provincia '{provincia_sel}'.")
                return
            geometria = filas_sel.geometry.union_all() if hasattr(
                filas_sel.geometry, "union_all") else filas_sel.geometry.unary_union
            crs_shp = self.geodf.crs.to_string() if self.geodf.crs else "EPSG:4326"
            args = ("poligono", (geometria, crs_shp, provincia_sel))

        self._set_busy(True, "Leyendo y recortando el DEM (puede tardar con archivos grandes)...")
        reparar = self.var_reparar_vacios.get()

        def worker():
            try:
                procesador = ProcesadorGeoespacial(self.ruta_dem)
                modo, datos = args
                mascara_fuera = None
                if modo == "bbox":
                    lat_min, lat_max, lon_min, lon_max = datos
                    elev_nat, tr_nat = procesador.leer_y_recortar_bbox(
                        lat_min, lat_max, lon_min, lon_max, reparar_vacios=reparar)
                    titulo = (f"Recorte por Coordenadas — "
                              f"Lat [{lat_min}, {lat_max}]  Lon [{lon_min}, {lon_max}]")
                else:
                    geometria, crs_shp, provincia_sel = datos
                    elev_nat, tr_nat, mascara_fuera = \
                        procesador.segmentar_por_poligono(geometria, crs_shp)
                    titulo = f"Provincia: {provincia_sel}"

                # La copia NATIVA se conserva íntegra para el STL; la copia
                # de vista previa se reduce solo si hace falta interactividad.
                elev_prev, tr_prev, factor = \
                    ProcesadorGeoespacial.reducir_para_procesamiento_interactivo(
                        elev_nat, tr_nat)
                masc_prev = None
                if mascara_fuera is not None:
                    # Misma reducción por bloques que la elevación (para que
                    # las formas coincidan): una celda se considera "fuera"
                    # si más de la mitad de sus píxeles lo estaban.
                    masc_prev = (reducir_por_bloques(
                        mascara_fuera.astype(np.float32), factor) > 0.5)

                self.after(0, lambda: self._on_recorte_listo(
                    elev_nat, tr_nat, elev_prev, tr_prev, masc_prev,
                    mascara_fuera, titulo, factor))
            except Exception as e:
                self.after(0, lambda err=e: self._on_recorte_error(str(err)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_recorte_listo(self, elev_nat, tr_nat, elev_prev, tr_prev,
                          masc_prev, masc_nat, titulo, factor):
        self.elevacion_nativa = elev_nat
        self.transform_nativo = tr_nat
        self.elevacion_actual = elev_prev
        self.transform_actual = tr_prev
        self.mascara_fuera_actual = masc_prev
        self.mascara_fuera_nativa = masc_nat
        self.elevacion_suavizada = None
        self.ultimo_sigma_aplicado = None
        self.titulo_actual = titulo

        self.graficar_matriz(elev_prev, titulo)
        self._actualizar_stats(elev_nat, tr_nat)
        self._on_sigma_slide(self.var_sigma.get())
        self._actualizar_info_escala()

        f_nat, c_nat = elev_nat.shape
        f_pre, c_pre = elev_prev.shape
        self._set_busy(False)
        if factor > 1:
            self._set_status(
                f"Recorte: {f_nat}×{c_nat} px nativos. Vista previa reducida "
                f"×{factor} a {f_pre}×{c_pre} px para fluidez (el STL usa la "
                f"resolución nativa completa).", "#b45309")
        else:
            self._set_status(
                f"Área recortada y graficada correctamente ({f_pre}×{c_pre} px).",
                self.COLOR_OK)

    def _on_recorte_error(self, msg):
        self._set_busy(False)
        messagebox.showerror("Error", f"Fallo al procesar el área:\n{msg}")
        self._set_status("Error al procesar el área.", "red")

    def _actualizar_stats(self, elevacion, transform):
        filas, columnas = elevacion.shape
        res_x, res_y = resoluciones_metros_por_pixel(transform, filas)
        ancho_km = columnas * res_x / 1000.0
        alto_km = filas * res_y / 1000.0
        e_min, e_max = float(np.min(elevacion)), float(np.max(elevacion))
        e_med = float(np.mean(elevacion))
        self.lbl_stats.config(text=(
            f" Área real: {ancho_km:,.1f} × {alto_km:,.1f} km   |   "
            f"Malla: {filas:,} × {columnas:,} px  (~{res_x:.0f} m/px)   |   "
            f"Elevación: {e_min:,.0f} – {e_max:,.0f} m  (media {e_med:,.0f} m)"))

    # ==================================================================
    #  SUAVIZADO
    # ==================================================================
    def aplicar_suavizado(self):
        if self.elevacion_actual is None:
            messagebox.showwarning("Atención", "Primero recorte y grafique un área.")
            return
        ok, msg, sigma = validar_numero_en_rango(self.var_sigma.get(), "Sigma",
                                                 minimo=0.01, maximo=100)
        if not ok:
            messagebox.showerror("Valor inválido", msg)
            return

        elevacion = self.elevacion_actual
        mascara = self.mascara_fuera_actual
        tamano_kernel = int(sigma * 4) | 1  # impar y proporcional a sigma
        filas, columnas = elevacion.shape
        estimado = MetodosNumericos.estimar_tiempo_convolucion(
            filas, columnas, tamano_kernel)
        if mascara is not None:
            estimado *= 2  # la convolución normalizada convoluciona 2 veces
        self._set_busy(True, f"Aplicando suavizado Gaussiano "
                             f"(σ={sigma:.1f}, kernel {tamano_kernel}×{tamano_kernel})...",
                       tiempo_estimado=estimado)
        t_inicio = time.time()

        def worker():
            try:
                kernel = MetodosNumericos.kernel_gaussiano_2d(tamano_kernel, sigma)
                if mascara is not None and mascara.shape == elevacion.shape:
                    # Modo provincia: convolución NORMALIZADA para que el
                    # borde del polígono no se hunda al promediarse con el
                    # exterior artificial en 0 m.
                    suavizada = MetodosNumericos.suavizado_enmascarado(
                        elevacion, kernel, mascara)
                else:
                    suavizada = MetodosNumericos.convolucion_2d(elevacion, kernel)
                t_real = time.time() - t_inicio
                self.after(0, lambda: self._on_suavizado_listo(
                    suavizada, sigma, tamano_kernel, t_real))
            except Exception as e:
                self.after(0, lambda err=e: self._on_suavizado_error(str(err)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_suavizado_listo(self, suavizada, sigma, tamano_kernel, t_real):
        self.elevacion_suavizada = suavizada
        self.ultimo_sigma_aplicado = sigma
        self.graficar_matriz(suavizada,
                             f"{self.titulo_actual}\nSuperficie suavizada (σ = {sigma:.1f})")
        self._set_busy(False)
        self._set_status(f"Suavizado aplicado con σ={sigma:.1f} "
                         f"(kernel {tamano_kernel}×{tamano_kernel}) en {t_real:.1f}s.",
                         self.COLOR_OK)

    def _on_suavizado_error(self, msg):
        self._set_busy(False)
        messagebox.showerror("Error", f"Fallo al aplicar el suavizado:\n{msg}")
        self._set_status("Error al aplicar el suavizado.", "red")

    def quitar_suavizado(self):
        if self.elevacion_actual is None:
            return
        self.elevacion_suavizada = None
        self.ultimo_sigma_aplicado = None
        self.graficar_matriz(self.elevacion_actual, self.titulo_actual)
        self._set_status("Suavizado descartado: mostrando datos originales.", "blue")

    def _regraficar_actual(self):
        if self.elevacion_actual is None:
            return
        if self.elevacion_suavizada is not None:
            self.graficar_matriz(
                self.elevacion_suavizada,
                f"{self.titulo_actual}\nSuperficie suavizada (σ = {self.ultimo_sigma_aplicado:.1f})")
        else:
            self.graficar_matriz(self.elevacion_actual, self.titulo_actual)

    # ==================================================================
    #  ESCALA FÍSICA DEL MODELO
    # ==================================================================
    def _parametros_impresion(self, silencioso=False):
        """
        Lee y valida los 3 campos físicos de la sección 4 y calcula la
        escala de impresión a partir de la geografía NATIVA del recorte.

        Devuelve None si algo es inválido, o un diccionario con:
        ancho_mm, exag, base_mm, escala_h (mm impresos por metro real
        horizontal), dx_mm, dy_mm, N (denominador de la escala 1:N).
        """
        ok, msg, ancho_mm = validar_numero_en_rango(
            self.ent_ancho_mm.get(), "Ancho del modelo (mm)", 20, 1000)
        if not ok:
            if not silencioso:
                messagebox.showerror("Valor inválido", msg)
            return None
        ok, msg, exag = validar_numero_en_rango(
            self.ent_exageracion.get(), "Exageración vertical", 0.1, 50)
        if not ok:
            if not silencioso:
                messagebox.showerror("Valor inválido", msg)
            return None
        ok, msg, base_mm = validar_numero_en_rango(
            self.ent_base_mm.get(), "Grosor de base (mm)", 0.5, 100)
        if not ok:
            if not silencioso:
                messagebox.showerror("Valor inválido", msg)
            return None
        if self.elevacion_nativa is None:
            return None

        filas, columnas = self.elevacion_nativa.shape
        res_x, res_y = resoluciones_metros_por_pixel(self.transform_nativo, filas)
        ancho_real_m = columnas * res_x
        escala_h = ancho_mm / ancho_real_m           # mm por metro real
        return {
            "ancho_mm": ancho_mm, "exag": exag, "base_mm": base_mm,
            "escala_h": escala_h,
            "dx_mm": res_x * escala_h, "dy_mm": res_y * escala_h,
            "alto_mm": filas * res_y * escala_h,
            "N": ancho_real_m * 1000.0 / ancho_mm,
        }

    def _actualizar_info_escala(self):
        p = self._parametros_impresion(silencioso=True)
        if p is None or self.elevacion_nativa is None:
            self.lbl_info_escala.config(text="")
            return
        rango = float(np.max(self.elevacion_nativa) - np.min(self.elevacion_nativa))
        alto_relieve_mm = rango * p["escala_h"] * p["exag"]
        self.lbl_info_escala.config(text=(
            f"Escala de impresión ≈ 1 : {p['N']:,.0f}   ·   "
            f"Huella: {p['ancho_mm']:.0f} × {p['alto_mm']:.0f} mm   ·   "
            f"Relieve: {alto_relieve_mm:.1f} mm + base {p['base_mm']:.0f} mm"))

    def fijar_escala_1_1(self):
        """Exageración 1.0 = proporciones verticales reales del terreno."""
        if self.elevacion_nativa is None:
            messagebox.showwarning("Atención", "Primero recorte y grafique un área.")
            return
        self.ent_exageracion.delete(0, tk.END)
        self.ent_exageracion.insert(0, "1.0")
        self._actualizar_info_escala()
        self._set_status("Exageración fijada en 1.0: proporción vertical REAL 1:1 "
                         "(matemáticamente exacta a la escala de impresión).", "blue")

    def sugerir_exageracion(self):
        """
        El relieve real 1:1 casi siempre se percibe demasiado plano al
        imprimir (los terrenos son mucho más anchos que altos). Estándar
        cartográfico para maquetas físicas: el relieve debe medir entre el
        5 % y el 15 % del ancho del modelo. Se apunta al 10 % (con mínimo
        1.0: nunca se aplana por debajo de la realidad).
        """
        if self.elevacion_nativa is None:
            messagebox.showwarning("Atención", "Primero recorte y grafique un área.")
            return
        p = self._parametros_impresion()
        if p is None:
            return
        rango = float(np.max(self.elevacion_nativa) - np.min(self.elevacion_nativa))
        if rango <= 1e-6:
            messagebox.showwarning("Atención",
                                   "El área es prácticamente plana; no se puede "
                                   "calcular una exageración útil.")
            return
        objetivo_mm = 0.10 * p["ancho_mm"]
        exag = max(1.0, objetivo_mm / (rango * p["escala_h"]))
        self.ent_exageracion.delete(0, tk.END)
        self.ent_exageracion.insert(0, f"{exag:.2f}")
        self._actualizar_info_escala()
        self._set_status(f"Exageración sugerida: ×{exag:.2f} "
                         f"(relieve ≈ 10 % del ancho del modelo).", "blue")

    # ==================================================================
    #  EXPORTACIÓN STL
    # ==================================================================
    def exportar_stl(self):
        if self.elevacion_nativa is None:
            messagebox.showwarning("Atención", "No hay datos para exportar. Recorte un área primero.")
            return
        p = self._parametros_impresion()
        if p is None:
            return

        # PROTECCIÓN DE REALISMO PERCIBIDO: a escala de país el relieve
        # real 1:1 es físicamente casi plano (el Ecuador mide ~700 km de
        # ancho y solo ~6 km de alto: proporción 0.9 %). Si el relieve
        # resultante va a medir menos del 4 % del ancho, se avisa ANTES de
        # exportar, con el número exacto, para que nadie imprima una
        # plancha lisa con un puntito (el Chimborazo) por accidente.
        rango_m = float(np.max(self.elevacion_nativa)
                        - np.min(self.elevacion_nativa))
        relieve_mm = rango_m * p["escala_h"] * p["exag"]
        if relieve_mm < 0.04 * p["ancho_mm"] and rango_m > 1:
            exag_sug = max(1.0, (0.10 * p["ancho_mm"]) / (rango_m * p["escala_h"]))
            continuar = messagebox.askyesno(
                "Relieve casi imperceptible",
                f"Con la exageración actual (×{p['exag']:.2f}) el relieve "
                f"completo medirá solo {relieve_mm:.1f} mm sobre un ancho de "
                f"{p['ancho_mm']:.0f} mm: el punto más alto apenas se notará "
                f"al imprimir.\n\n"
                f"Sugerencia: use «Sugerir exageración» (≈ ×{exag_sug:.1f}) "
                f"para que la cordillera se aprecie con volumen.\n\n"
                f"¿Desea exportar de todos modos con ×{p['exag']:.2f}?")
            if not continuar:
                return

        ruta = filedialog.asksaveasfilename(defaultextension=".stl",
                                            filetypes=[("STL", "*.stl")])
        if not ruta:
            return
        # Garantizar la extensión (algunas configuraciones de Windows la
        # omiten) y comprobar AHORA que la carpeta permite escribir, antes
        # de lanzar minutos de cálculo. El "Acceso controlado a carpetas"
        # del antivirus de Windows bloquea silenciosamente a Python en
        # Documentos/Escritorio/OneDrive: mejor fallar aquí con un mensaje
        # claro que al final sin archivo.
        if not ruta.lower().endswith(".stl"):
            ruta += ".stl"
        try:
            with open(ruta, "wb") as _f:
                _f.write(b"\0")
            os.remove(ruta)
        except OSError as e:
            messagebox.showerror(
                "No se puede escribir en esa carpeta",
                "Windows/macOS impidió crear el archivo en la carpeta "
                "elegida.\n\nCausas típicas en Windows:\n"
                "• 'Acceso controlado a carpetas' del antivirus bloqueando "
                "a Python en Documentos/Escritorio/OneDrive.\n"
                "• Carpeta sincronizada (OneDrive) o sin permisos.\n\n"
                "Solución: elija otra carpeta (por ejemplo, Descargas o "
                "C:\\mapas), o agregue Python a las apps permitidas del "
                f"antivirus.\n\nDetalle técnico: {e}")
            return

        filas0, columnas0 = self.elevacion_nativa.shape
        reduccion = GeneradorSTL.calcular_reduccion_automatica(filas0, columnas0)
        f_fin = max(2, (filas0 + reduccion - 1) // reduccion)
        c_fin = max(2, (columnas0 + reduccion - 1) // reduccion)
        estimado_malla = GeneradorSTL.estimar_tiempo_malla(f_fin, c_fin)

        # Si hubo suavizado en la vista previa (posiblemente reducida), se
        # reescala sigma a metros reales y se REAPLICA sobre la elevación
        # NATIVA completa: mismo suavizado físico, máximo detalle.
        reprocesar = (self.elevacion_suavizada is not None
                      and self.ultimo_sigma_aplicado is not None)
        estimado_suav, sigma_nat, kernel_nat = 0.0, None, None
        if reprocesar:
            rxp, ryp = resoluciones_metros_por_pixel(
                self.transform_actual, self.elevacion_actual.shape[0])
            rxn, ryn = resoluciones_metros_por_pixel(self.transform_nativo, filas0)
            sigma_metros = self.ultimo_sigma_aplicado * (rxp + ryp) / 2.0
            sigma_nat = max(sigma_metros / ((rxn + ryn) / 2.0), 0.05)
            kernel_nat = int(sigma_nat * 4) | 1
            estimado_suav = MetodosNumericos.estimar_tiempo_convolucion(
                filas0, columnas0, kernel_nat)

        mensaje = (f"Generando STL a resolución nativa ({filas0}×{columnas0} px"
                   + (f", reaplicando suavizado σ≈{sigma_nat:.1f}px nativo"
                      if reprocesar else "") + ")...")
        self._set_busy(True, mensaje, tiempo_estimado=estimado_malla + estimado_suav)
        t_inicio = time.time()

        def worker():
            try:
                if reprocesar:
                    kernel = MetodosNumericos.kernel_gaussiano_2d(kernel_nat, sigma_nat)
                    masc_nat = self.mascara_fuera_nativa
                    if (masc_nat is not None
                            and masc_nat.shape == self.elevacion_nativa.shape):
                        # Modo provincia: mismo suavizado enmascarado que la
                        # vista previa, sobre la resolución nativa.
                        matriz = MetodosNumericos.suavizado_enmascarado(
                            self.elevacion_nativa, kernel, masc_nat)
                    else:
                        matriz = MetodosNumericos.convolucion_2d(
                            self.elevacion_nativa, kernel)
                    matriz = np.where(matriz < 0, 0.0, matriz)
                else:
                    matriz = self.elevacion_nativa

                n_tri, dims = GeneradorSTL.matriz_a_solido_stl(
                    matriz,
                    dx_mm=p["dx_mm"], dy_mm=p["dy_mm"],
                    mm_por_metro_z=p["escala_h"] * p["exag"],
                    base_mm=p["base_mm"], reduccion=reduccion,
                    nombre_archivo=ruta)
                t_real = time.time() - t_inicio
                self.after(0, lambda: self._on_stl_listo(
                    ruta, n_tri, dims, reduccion, filas0, columnas0,
                    t_real, reprocesar, p))
            except MemoryError:
                self.after(0, lambda: self._on_stl_error(
                    "Memoria insuficiente para esta resolución. Cierre otras "
                    "aplicaciones o recorte un área más pequeña."))
            except (PermissionError, OSError) as e:
                self.after(0, lambda err=e: self._on_stl_error(
                    "No se pudo escribir el archivo STL.\n\nEn Windows esto "
                    "suele deberse al 'Acceso controlado a carpetas' del "
                    "antivirus (bloquea a Python en Documentos/Escritorio/"
                    "OneDrive) o a una carpeta sin permisos. Pruebe guardar "
                    "en Descargas o en C:\\mapas, o agregue Python a las "
                    f"apps permitidas.\n\nDetalle: {err}"))
            except Exception as e:
                self.after(0, lambda err=e: self._on_stl_error(str(err)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_stl_listo(self, ruta, n_tri, dims, reduccion, filas0, columnas0,
                      t_real, reprocesar, p):
        self._set_busy(False)
        if reduccion == 1:
            det = "resolución NATIVA completa del DEM (máximo detalle posible)."
        else:
            det = (f"reducción ×{reduccion} sobre {filas0}×{columnas0} px nativos "
                   f"(presupuesto de triángulos del slicer); la escala física "
                   f"se conserva exacta.")
        nota = ("\n• Suavizado reaplicado a resolución nativa (fidelidad máxima)."
                if reprocesar else "")
        messagebox.showinfo(
            "STL generado",
            "¡Sólido STL hermético generado exitosamente!\n\n"
            f"• Dimensiones reales: {dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm\n"
            f"• Escala de impresión: 1 : {p['N']:,.0f}  "
            f"(exageración vertical ×{p['exag']:.2f})\n"
            f"• Triángulos: {n_tri:,}\n"
            f"• Tiempo: {t_real:.1f}s — malla a {det}{nota}\n\n"
            "Al abrirlo en Bambu Studio las medidas aparecerán directamente "
            "en milímetros, sin necesidad de reescalar.")
        self._set_status(f"STL exportado: {os.path.basename(ruta)} "
                         f"({n_tri:,} triángulos, {dims[0]:.0f}×{dims[1]:.0f}×"
                         f"{dims[2]:.0f} mm, {t_real:.1f}s).", self.COLOR_OK)

    def _on_stl_error(self, msg):
        self._set_busy(False)
        messagebox.showerror("Error STL", f"Fallo al generar el archivo:\n{msg}")
        self._set_status("Error al exportar STL.", "red")

    # ==================================================================
    #  VISUALIZACIÓN
    # ==================================================================
    def _extent_geo(self, matriz, transform):
        """(oeste, este, sur, norte) en grados para imshow."""
        filas, columnas = matriz.shape
        oeste = transform.c
        norte = transform.f
        este = oeste + transform.a * columnas
        sur = norte + transform.e * filas
        return (oeste, este, sur, norte)

    def graficar_matriz(self, matriz, titulo):
        """
        Mapa 2D con: sombreado de relieve (hillshade, sol NO 315°/45°,
        convención cartográfica), paleta hipsométrica, curvas de nivel
        opcionales, coordenadas geográficas reales en los ejes y colorbar
        en metros. La fila 0 del raster es el norte, por lo que se usa
        origin='upper': el mapa se muestra con la orientación geográfica
        correcta (norte arriba), no espejado.
        """
        self.ax.clear()

        # RENDIMIENTO: el hillshade y las curvas de nivel se calculan sobre
        # una copia submuestreada a ≤ ~1200 px por lado — más resolución de
        # la que el lienzo puede mostrar físicamente, así que no se pierde
        # ningún detalle visible, pero el redibujado pasa de segundos a
        # instantáneo en equipos modestos. Los DATOS (suavizado, STL) nunca
        # usan esta copia: es exclusivamente para pintar.
        paso_vis = max(1, math.ceil(max(matriz.shape) / 1200))
        matriz_vis = matriz[::paso_vis, ::paso_vis]
        mascara_vis = None
        if (self.mascara_fuera_actual is not None
                and self.mascara_fuera_actual.shape == matriz.shape):
            mascara_vis = self.mascara_fuera_actual[::paso_vis, ::paso_vis]

        extent = None
        if self.transform_actual is not None:
            extent = self._extent_geo(matriz, self.transform_actual)

        ls = LightSource(azdeg=315, altdeg=45)
        rango = float(np.nanmax(matriz_vis) - np.nanmin(matriz_vis))
        vert_exag = 2.0 if rango > 1 else 1.0
        rgb = ls.shade(matriz_vis, cmap=CMAP_RELIEVE, vert_exag=vert_exag,
                       blend_mode='soft')

        # En modo provincia, el exterior del polígono se pinta gris claro
        # para que la silueta de la provincia resalte.
        if mascara_vis is not None:
            rgb[mascara_vis] = (0.93, 0.94, 0.96, 1.0)

        # aspect='equal': un grado de lon y de lat ocupan lo mismo en
        # pantalla (en el Ecuador son casi idénticos en metros), así el
        # mapa conserva sus proporciones geográficas reales sin estirarse.
        self.ax.imshow(rgb, origin='upper', extent=extent, aspect='equal')

        if self.var_curvas_nivel.get() and rango > 1:
            try:
                niveles = np.linspace(np.nanmin(matriz_vis),
                                      np.nanmax(matriz_vis), 12)[1:-1]
                if extent is not None:
                    f_v, c_v = matriz_vis.shape
                    xs = np.linspace(extent[0], extent[1], c_v)
                    ys = np.linspace(extent[3], extent[2], f_v)
                    self.ax.contour(xs, ys, matriz_vis, levels=niveles,
                                    colors='black', alpha=0.25, linewidths=0.4)
                else:
                    self.ax.contour(matriz_vis, levels=niveles, colors='black',
                                    alpha=0.25, linewidths=0.4)
            except Exception:
                pass  # curvas de nivel son decorativas: nunca deben romper el flujo

        self.ax.set_title(titulo, fontsize=10)
        self.ax.set_xlabel("Longitud (°)")
        self.ax.set_ylabel("Latitud (°)")

        norm = plt.Normalize(vmin=np.nanmin(matriz_vis),
                             vmax=np.nanmax(matriz_vis))
        sm = plt.cm.ScalarMappable(cmap=CMAP_RELIEVE, norm=norm)
        sm.set_array([])
        if hasattr(self, 'cbar'):
            try:
                self.cbar.remove()
            except Exception:
                pass
        self.cbar = self.fig.colorbar(sm, ax=self.ax, orientation='vertical',
                                      fraction=0.046, pad=0.04)
        self.cbar.set_label("Elevación (m)")
        self.fig.tight_layout()
        self.canvas.draw()

    def actualizar_vista_3d(self):
        """
        Vista previa 3D con las PROPORCIONES EXACTAS DEL MODELO IMPRESO.

        CORRECCIÓN IMPORTANTE: antes el box_aspect usaba kilómetros reales
        en el plano y kilómetros exagerados en Z; como el Ecuador mide
        ~700 km de ancho y ~6 km de alto, incluso con exageración ×10 el
        relieve ocupaba ~1 % del ancho en pantalla: se veía plano SIEMPRE,
        sin importar la exageración. Ahora el aspecto usa los milímetros
        impresos (ancho, alto, relieve+base de la sección 4), de modo que
        la vista previa es un ensayo fiel de la pieza física: si aquí se
        ve plano, saldrá plano; si aquí se ven los Andes, se imprimirán.

        Rendimiento: la superficie usa como máximo la resolución elegida
        en «Calidad 3D» (100/140/200 px por lado). Cada cuadrilátero es un
        polígono que matplotlib redibuja al rotar, así que menos puntos =
        rotación fluida en cualquier hardware, y a estos tamaños la
        diferencia visual es mínima.
        """
        if self.elevacion_actual is None:
            messagebox.showwarning("Atención", "Primero recorte y grafique un área.")
            return
        matriz = (self.elevacion_suavizada
                  if self.elevacion_suavizada is not None
                  else self.elevacion_actual)

        try:
            lado_max = int(self.combo_calidad_3d.get().split()[0])
        except Exception:
            lado_max = 140
        paso = max(1, math.ceil(max(matriz.shape) / lado_max))
        z_m = np.flipud(matriz[::paso, ::paso])  # +Y = norte, como el STL
        filas, columnas = z_m.shape

        p = self._parametros_impresion(silencioso=True)
        if p is None:
            messagebox.showwarning(
                "Atención",
                "Revise los campos de la sección 4 (ancho, exageración, base): "
                "la vista 3D usa esos valores para mostrar el modelo tal como "
                "se imprimirá.")
            return
        exag = p["exag"]

        # Coordenadas en MILÍMETROS IMPRESOS (idénticas al STL exportado)
        res_x, res_y = resoluciones_metros_por_pixel(
            self.transform_actual, self.elevacion_actual.shape[0])
        dx = res_x * paso * p["escala_h"]
        dy = res_y * paso * p["escala_h"]
        z_mm = z_m * p["escala_h"] * exag
        x = np.arange(columnas, dtype=np.float64) * dx
        y = np.arange(filas, dtype=np.float64) * dy
        X, Y = np.meshgrid(x, y)

        # Colores por cara: paleta hipsométrica + sombreado de relieve
        # (mismo sol NO 315°/45° que la vista 2D). El sombreado es lo que
        # hace que el ojo perciba volumen real, no solo un degradado.
        ls = LightSource(azdeg=315, altdeg=45)
        rango_m = float(np.max(z_m) - np.min(z_m))
        try:
            colores = ls.shade(z_m, cmap=CMAP_RELIEVE,
                               vert_exag=2.0 if rango_m > 1 else 1.0,
                               blend_mode='soft')
        except Exception:
            colores = None

        self.ax3d.clear()
        surf_kwargs = dict(rstride=1, cstride=1, linewidth=0,
                           antialiased=False)
        if colores is not None:
            self.ax3d.plot_surface(X, Y, z_mm, facecolors=colores,
                                   shade=False, **surf_kwargs)
        else:
            self.ax3d.plot_surface(X, Y, z_mm, cmap=CMAP_RELIEVE,
                                   shade=True, **surf_kwargs)

        relieve_mm = float(z_mm.max() - z_mm.min())
        self.ax3d.set_title(
            f"Así se imprimirá — {p['ancho_mm']:.0f} × {p['alto_mm']:.0f} mm, "
            f"relieve {relieve_mm:.1f} mm (exageración ×{exag:.2f})",
            fontsize=10)
        self.ax3d.set_xlabel("Este (mm)")
        self.ax3d.set_ylabel("Norte (mm)")
        self.ax3d.set_zlabel("Z (mm)")
        # Proporciones EXACTAS de la pieza física (incluida la base):
        self.ax3d.set_box_aspect((float(x.max()), float(y.max()),
                                  max(relieve_mm + p["base_mm"], 1e-3)))
        self.canvas3d.draw()
        self.tabs_vista.select(1)
        aviso = ""
        if relieve_mm < 0.05 * p["ancho_mm"]:
            aviso = ("  ⚠ Relieve < 5 % del ancho: pulse «Sugerir exageración» "
                     "para que la cordillera se aprecie al imprimir.")
        self._set_status("Vista 3D actualizada con las proporciones reales de "
                         "impresión (arrastre para rotar)." + aviso,
                         self.COLOR_OK if not aviso else "#b45309")


if __name__ == "__main__":
    app = InterfazMapa3D()
    app.mainloop()

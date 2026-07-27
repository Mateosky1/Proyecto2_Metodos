# Generador de Mapas Topográficos 3D del Ecuador

**Proyecto de Métodos Numéricos — Segundo Parcial · Proyecto [B] Mapa 3D**

Aplicación de escritorio con interfaz gráfica que convierte modelos digitales de
elevación (DEM) del Ecuador continental en **sólidos STL herméticos con escala
física real en milímetros**, listos para imprimir en 3D (verificado en Bambu
Studio). El núcleo numérico es el **suavizado por convolución discreta 2D con un
kernel Gaussiano programado desde cero**, con frontera de reflexión simétrica.

> Consigna original del curso:
> [ztjona/MN-proyecto-2do — \[B\] mapa3D](https://github.com/ztjona/MN-proyecto-2do/tree/main/%5BB%5D%20mapa3D)

---

## Características

| Requerimiento | Implementación |
|---|---|
| **Backend de datos** | Lee `.hgt` (SRTM) y `.tif` (GeoTIFF unificado); recorte por *bounding box* validado y limpieza de `nodata`/NaN/negativos → 0 m, con reparación opcional de vacíos SRTM por interpolación de vecino más cercano |
| **Método numérico** | Kernel Gaussiano 2D calculado desde la fórmula, con σ del usuario; convolución discreta con `boundary='symm'` (y vía FFT matemáticamente idéntica —error 10⁻¹⁵— para recortes a escala de país). En modo provincia, **convolución normalizada** (enmascarada): el borde del polígono no se hunde contra el exterior en 0 m |
| **GUI interactiva** | 100 % gráfica: validación exhaustiva de entradas, *hillshade* con paleta hipsométrica, curvas de nivel, coordenadas geográficas reales, *colorbar* en metros, vista 3D rotable con las **proporciones exactas de la pieza impresa**, presets (🇪🇨 Todo el Ecuador, Cotopaxi, Chimborazo) |
| **División política** | Shapefile/GeoPackage con `geopandas`; lista desplegable de provincias (detecta `DPA_DESPRO`, `PROVINCIA`, `NAME_1`, `name`, …). Los `.gpkg` multi-capa de GADM se cargan tal cual: la app escanea las capas y elige sola la de provincias. Recorte por el polígono exacto |
| **Sólido 3D** | Malla *watertight* verificada (cada arista compartida por exactamente 2 triángulos), 4 paredes + piso plano, exportada **directamente en milímetros** con escala 1:N calculada, corrección de anisotropía lat/lon, orientación geográfica correcta y exageración vertical configurable (×1.0 = proporción real) |

## Resultado

El Ecuador continental a escala 1:2 546 000 (260 × 284 mm, 2.48 millones de
triángulos) cargado en Bambu Studio sin ninguna reparación: se distinguen la
costa, las dos cordilleras andinas con el callejón interandino y la llanura
amazónica.

## Instalación

Requisitos: **Python ≥ 3.10** con Tkinter (incluido en el instalador oficial de
[python.org](https://python.org); en Linux: `sudo apt install python3-tk`).

```bash
git clone <URL-de-este-repositorio>
cd <carpeta>
pip install -r requirements.txt
python app.py
```

## Uso rápido

1. **Carga de datos** — cargar el DEM (`.tif`/`.hgt`) y, opcionalmente, el
   Shapefile de provincias.
2. **Segmentación** — coordenadas manuales, un preset, o una provincia del
   desplegable → *Recortar y Graficar*.
3. **Suavizado** — mover el deslizador σ (muestra el radio real en metros) y
   soltar. *Quitar suavizado* restaura el original.
4. **Sólido 3D** — ancho en mm, exageración (*Sugerir exageración* = estándar
   cartográfico del 10 %; *Proporción real 1:1* = ×1.0), base → revisar la
   *Vista previa 3D* → *Generar Sólido STL* → abrir en Bambu Studio (las
   medidas ya están en mm, no hay que reescalar).

### Parámetros recomendados

| Parámetro | Todo el Ecuador | Provincia | Volcán |
|---|---|---|---|
| Ancho del modelo | **260 mm** | 220 mm | 200 mm |
| σ (radio mostrado) | ≈ 500 m (σ≈1.4–1.5) | 80–150 m | 0–40 m |
| Exageración | **Sugerida** (≈×10) | ×1.5–2 | **×1.0 real** |
| Base | 5 mm | 4 mm | 3–4 mm |
| Altura de capa (slicer) | 0.12 mm | 0.12 mm | 0.08 mm |

> A escala de país el relieve real 1:1 mide < 2.5 mm (los Andes son el 0.9 % del
> ancho del Ecuador): la exageración no es un truco sino el estándar
> cartográfico para maquetas físicas. La app lo advierte antes de exportar.

## Datos

* **DEM**: [Viewfinder Panoramas](https://viewfinderpanoramas.org) (SRTM 3″,
  ~90 m — suficiente para el país completo) o **Copernicus GLO-30** (30 m, vía
  [OpenTopography](https://opentopography.org), recomendado para provincias y
  volcanes). Unificar los mosaicos en un solo `.tif` EPSG:4326 con QGIS.
* **Provincias**: Geoportal del IGM Ecuador / INEC (columna `DPA_DESPRO`) o
  [GADM](https://gadm.org) nivel 1 (columna `NAME_1`). Ambas se detectan
  automáticamente.

## Estructura del repositorio

```
├── app.py                  # Aplicación completa (GUI + métodos numéricos)
├── requirements.txt        # Dependencias con versiones probadas
├── informe/
│   ├── informe.pdf         # Informe técnico (14 págs.)
│   ├── informe.tex         # Fuente LaTeX
│   └── figs/               # Figuras (benchmarks, GUI, Bambu Studio)
├── EXPLICACION_CODIGO.md   # Explicación del código línea por línea
└── README.md
```

## Validación numérica (resumen del informe)

* **Estabilidad**: el kernel normalizado y no negativo hace de la convolución
  una combinación convexa → principio del máximo, incondicionalmente estable
  (0 violaciones en 30 ensayos aleatorios).
* **Convergencia**: el error frente a la solución analítica
  (Gaussiana ∗ Gaussiana) sigue la cota de truncamiento `2·erfc(r/√2)` a lo
  largo de **siete órdenes de magnitud** (10⁻² → 10⁻⁹); con el radio 4σ de la
  app, el error es 6×10⁻⁵ (0.006 %).
* **Complejidad medida**: directa O(N·k²) (pendiente 0.95 en N, crecimiento k²),
  FFT O(N·log N) independiente de k; mallado STL lineal en triángulos
  (país completo: 2.6 s).
* **Suite de pruebas**: 10 casos de backend + integración de GUI + estrés a
  escala país + provincia real (Pichincha, 24 provincias de un GeoPackage
  estilo GADM), todos verificados (hermeticidad por recuento de aristas,
  orientación por pico conocido, volumen firmado positivo, borde provincial
  conservado por convolución normalizada).

## Autores

* Christopher Pulupa · Joel Velez · Joseph Cruz · Jair Lezcano · Kevin Azaña


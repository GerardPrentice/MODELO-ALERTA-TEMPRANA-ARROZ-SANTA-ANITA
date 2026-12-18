# Alerta temprana de alzas semanales en los precios mayoristas del arroz mediante aprendizaje automático: caso del Mercado de Productores de Santa Anita, Lima

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn)](https://scikit-learn.org/)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Tesis-En%20desarrollo-orange)](#citación)

Repositorio del código del proyecto de tesis:

> G. Prentice, **"Alerta temprana de alzas semanales en los precios mayoristas del arroz mediante aprendizaje automático: caso del Mercado de Productores de Santa Anita, Lima"**, Tesis de Maestría en Inteligencia Artificial, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú, 2026. Asesor: Dr. Luis Antonio Bravo Roldán.

> ⚠️ **Alcance.** La alerta orienta la revisión de un boletín de precios. No es una recomendación de compra o venta, y el estudio es retrospectivo: no emite alertas en tiempo real.

---

## Tabla de contenidos

- [Resumen](#resumen)
- [Arquitectura del experimento](#arquitectura-del-experimento)
- [Datos](#datos)
- [Hipótesis y contraste estadístico](#hipótesis-y-contraste-estadístico)
- [Configuración experimental](#configuración-experimental)
- [Instalación](#instalación)
- [Uso](#uso)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Ética y gobernanza de datos](#ética-y-gobernanza-de-datos)
- [Licencia](#licencia)
- [Citación](#citación)

---

## Resumen

¿Qué variedad de arroz conviene vigilar si solo se puede revisar una por semana? El estudio compara, en las mismas semanas de prueba, dos regresiones logísticas que emiten **una alerta semanal** entre cuatro variedades (corriente, superior, despuntado y extra):

| Condición | Entradas | Rol |
|---|---|---|
| **A** — historial individual | 4 variaciones semanales propias (t … t−3) | Nivel 1 del factor |
| **B** — historial conjunto | 16 variaciones (4 por cada variedad) | Nivel 2 del factor |
| **REF** — regla de referencia | Mayor variación de la semana recién cerrada | Control |

Se mantienen fijos el algoritmo, la regularización, el horizonte, el presupuesto de una alerta, la definición del alza y las particiones. Cualquier diferencia se atribuye solo al conjunto de entradas.

---

## Arquitectura del experimento

```
 Boletines PDF ──► F1 Extracción ──► F2 Serie semanal ──► F3 Entrenamiento ──► F4 Contraste
 (MIDAGRI/APAMSA)  cotizaciones       deduplicación,        A y B por variedad,   H1 razón de verosimilitudes
                   + fecha de         martes–lunes,         grid C (L2),          H2 Cochran + McNemar exacta
                   publicación        rezagos, q_v (P90),   Brier en validación,  H3 Wilcoxon + Diebold–Mariano
                                      partición 60/20/20    alerta = máx. prob.   Holm · IC bootstrap por bloques
```

**Definición del alza:** `Y(v,t+1) = 1` si `r(v,t+1) > 0` y `r(v,t+1) > q_v`, donde `q_v` es el percentil 90 de las variaciones de la variedad en entrenamiento y `r(v,t) = 100 × [P(v,t)/P(v,t−1) − 1]`.

---

## Datos

| Paso | Resultado |
|---|---|
| Piloto de extracción | 2 boletines (4 nov. 2019 y 2 nov. 2026) |
| Cotizaciones recuperadas | 4 variedades × 14 días × 2 boletines = **112** |
| Presentación | Sacos de 49 kg (corriente, superior, despuntado) y 50 kg (extra) |
| Periodo analítico | Pendiente de auditoría de cobertura (proyección: ≈ 365 semanas) |

Campos por cotización: fecha del precio, variedad, peso del saco, precio en soles, boletín de origen, página y **fecha de publicación** (para el control de fuga de información). Ver [`data/README.md`](data/README.md).

---

## Hipótesis y contraste estadístico

| Hipótesis | Prueba principal | Tamaño del efecto | Robustez |
|---|---|---|---|
| **H1** Los rezagos cruzados se relacionan con el alza | Razón de verosimilitudes, logísticas anidadas (gl = 4) | ΔR² de McFadden | Especificación de 12 rezagos (exploratoria) |
| **H2** Precisión de B > A (y > REF) | Q de Cochran · McNemar exacta unilateral | Razón de odds pareada b/c | IC 95 % bootstrap de bloques (4 semanas) |
| **H3** Eficiencia de B > A | Wilcoxon de rangos con signo (Brier semanal) | r = Z/√N | Diebold–Mariano; t pareada si hay normalidad |

α = 0,05 con corrección de Holm. Umbral de relevancia práctica: diferencia de precisión ≥ 5 puntos porcentuales.

---

## Configuración experimental

| Componente | Valor |
|---|---|
| Plataforma | CPU (no requiere GPU) |
| Software | Python 3.10+, scikit-learn, statsmodels, SciPy, pandas, pdfplumber |
| Modelo | Regresión logística L2, `C ∈ {0,01; 0,1; 1; 10}` elegido por Brier en validación |
| Partición | Cronológica 60 / 20 / 20, con purga en las fronteras |
| Bootstrap | B = 1 000, bloques móviles de 4 semanas, semilla 2026 |

Todos los parámetros están en [`config.json`](config.json).

---

## Instalación

```bash
git clone https://github.com/GerardPrentice/MODELO-ALERTA-TEMPRANA-ARROZ-SANTA-ANITA.git
cd MODELO-ALERTA-TEMPRANA-ARROZ-SANTA-ANITA

chmod +x librerias.sh
bash librerias.sh            # o: pip install -r requirements.txt
```

---

## Uso

Copiar los boletines PDF en `data/raw/` y ejecutar las fases en orden:

```bash
python phase1_extraccion_boletines.py          # → data/processed/cotizaciones_diarias.csv
python phase2_construccion_series.py           # → data/processed/dataset_semanal.csv
python phase3_entrenamiento_logistico_GRID.py  # → results/predicciones_test.csv
python phase4_contraste_estadistico.py          # → results/contraste_hipotesis.json
```

Inspeccionar columnas de los resultados:

```bash
bash csvreporte.sh results/predicciones_test.csv alerta acierto
```

---

## Estructura del repositorio

```
.
├── phase1_extraccion_boletines.py        # F1: PDF → cotizaciones diarias
├── phase2_construccion_series.py         # F2: serie semanal, rezagos, etiquetas, partición
├── phase3_entrenamiento_logistico_GRID.py# F3: modelos A y B + regla de referencia
├── phase4_contraste_estadistico.py       # F4: H1–H3, Holm, bootstrap
├── config.json                           # Parámetros del experimento
├── csvreporte.sh                         # Visor de columnas CSV
├── librerias.sh                          # Instalador de dependencias
├── requirements.txt
├── data/                                 # raw/ (PDF) y processed/ (CSV)
├── results/                              # umbrales, hiperparámetros, predicciones, contraste
├── LICENSE                               # MIT (código)
└── README.md
```

---

## Ética y gobernanza de datos

- Los datos provienen de boletines públicos del Estado peruano y no contienen información personal; no se requiere consentimiento informado.
- Cada cotización conserva su boletín de origen para garantizar trazabilidad.
- Riesgo de uso indebido (acaparamiento o especulación): el estudio es retrospectivo y no publica alertas en tiempo real.
- Se declara el uso de herramientas de IA generativa en la redacción del informe.

---

## Licencia

- **Código:** MIT (ver [LICENSE](LICENSE)).
- **Datos:** boletines públicos del MIDAGRI; se citan con su fuente original.

---

## Citación

```bibtex
@mastersthesis{prentice2026arroz,
  title  = {Alerta temprana de alzas semanales en los precios mayoristas del arroz mediante
            aprendizaje autom{\'a}tico: caso del Mercado de Productores de Santa Anita, Lima},
  author = {Prentice, Gerard},
  school = {Universidad Nacional Mayor de San Marcos},
  year   = {2026},
  type   = {Tesis de Maestr{\'i}a en Inteligencia Artificial}
}
```

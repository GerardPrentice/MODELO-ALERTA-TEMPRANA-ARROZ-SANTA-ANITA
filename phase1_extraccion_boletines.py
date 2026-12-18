"""
FASE 1: Extracción de cotizaciones desde los boletines PDF
==========================================================
Fuente : Boletines MIDAGRI / APAMSA — Mercado de Productores de Santa Anita
Entrada: data/raw/*.pdf   (un PDF por boletín; nombre = AAAA-MM-DD_publicacion.pdf)
Salida : data/processed/cotizaciones_diarias.csv

Cada fila conserva: fecha_precio, variedad, presentacion_kg, precio_saco,
boletin_id, pagina y fecha_publicacion (necesaria para el corte de emisión).

USO:
    python phase1_extraccion_boletines.py --raw data/raw --out data/processed
"""

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pdfplumber

CONFIG = json.load(open("config.json", encoding="utf-8"))
VARIEDADES = CONFIG["variedades"]
PATRON_FECHA = re.compile(r"(\d{2})/(\d{2})/(\d{4})")


def setup_logging():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(f"results/phase1_{ts}.log", encoding="utf-8"),
                  logging.StreamHandler()],
    )
    return logging.getLogger("Fase1")


def fecha_publicacion_desde_nombre(pdf_path: Path) -> str:
    """El nombre del archivo guarda la fecha de publicación (AAAA-MM-DD_...)."""
    return pdf_path.name[:10]


def extraer_tabla_arroz(pdf_path: Path, pagina: int = 2) -> list[dict]:
    """Lee la tabla de precios diarios del arroz (página 2 del boletín).

    Se asume que la tabla tiene una columna 'Fecha' y una columna por variedad.
    Ajustar los nombres de columna si el formato del boletín cambia.
    """
    filas = []
    with pdfplumber.open(pdf_path) as pdf:
        tabla = pdf.pages[pagina - 1].extract_table()
    encabezado = [c.strip().lower() for c in tabla[0]]
    for fila in tabla[1:]:
        m = PATRON_FECHA.search(fila[0] or "")
        if not m:
            continue
        fecha = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
        for var in VARIEDADES:
            if var not in encabezado:
                continue
            valor = fila[encabezado.index(var)]
            if valor in (None, "", "-"):
                continue  # no se imputa: la ausencia se conserva
            filas.append({
                "fecha_precio": fecha,
                "variedad": var,
                "presentacion_kg": CONFIG["presentacion_kg"][var],
                "precio_saco": float(valor.replace(",", ".")),
                "boletin_id": pdf_path.stem,
                "pagina": pagina,
                "fecha_publicacion": fecha_publicacion_desde_nombre(pdf_path),
            })
    return filas


def verificar_muestra_manual(df: pd.DataFrame, ruta_manual: Path, log):
    """Compara la extracción con una transcripción manual (10 % de páginas).
    Se exige concordancia exacta al céntimo."""
    if not ruta_manual.exists():
        log.warning("No se encontró transcripción manual; se omite la verificación.")
        return
    manual = pd.read_csv(ruta_manual)
    clave = ["fecha_precio", "variedad", "boletin_id"]
    cmp = manual.merge(df, on=clave, suffixes=("_manual", "_auto"))
    discrepancias = cmp[(cmp.precio_saco_manual - cmp.precio_saco_auto).abs() > 0.005]
    log.info(f"Verificación manual: {len(cmp)} valores comparados, {len(discrepancias)} discrepancias")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    log = setup_logging()

    registros = []
    for pdf_path in sorted(Path(args.raw).glob("*.pdf")):
        filas = extraer_tabla_arroz(pdf_path)
        log.info(f"{pdf_path.name}: {len(filas)} cotizaciones")
        registros += filas

    df = pd.DataFrame(registros)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "cotizaciones_diarias.csv", index=False)
    log.info(f"Total extraído: {len(df)} cotizaciones (el piloto obtuvo 112 con 2 boletines)")
    verificar_muestra_manual(df, Path(args.raw) / "transcripcion_manual.csv", log)


if __name__ == "__main__":
    main()

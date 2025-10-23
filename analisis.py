# ============================================================
# ANÁLISIS DE DATOS - PROYECTO SALUDCONECTA
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

# ------------------------------------------------------------
# CONFIGURACIÓN GLOBAL
# ------------------------------------------------------------
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

CATEGORIAS = ['Educación', 'Salud', 'Medio Ambiente', 'Seguridad']

# ------------------------------------------------------------
# FUNCIÓN: Cargar datos
# ------------------------------------------------------------
def cargar_datos(ruta="resultados/dataset_comunidades_limpio.csv"):
    """Carga el dataset limpio y muestra información general."""
    df = pd.read_csv(ruta)
    print(f"\n📊 Dataset cargado correctamente: {len(df)} registros")
    print(f"Columnas disponibles: {list(df.columns)}")
    return df

# ------------------------------------------------------------
# FUNCIÓN: Análisis Exploratorio
# ------------------------------------------------------------
def analisis_exploratorio(df):
    print("\n" + "=" * 70)
    print("ANÁLISIS EXPLORATORIO DE DATOS")
    print("=" * 70)

    print(f"Total de registros: {len(df)}")
    print(f"Valores nulos: {df.isnull().sum().sum()}")

    # Distribución por categoría
    print("\n📊 Distribución por categoría:")
    for i, categoria in enumerate(CATEGORIAS):
        count = (df['categoria_del_problema'] == i).sum()
        print(f"   {categoria:20s}: {count:5d} ({count/len(df)*100:.2f}%)")

    # Top ciudades
    if 'ciudad' in df.columns:
        print("\n🏙️  Top 5 ciudades con más reportes:")
        print(df['ciudad'].value_counts().head(5))

    # Nivel de urgencia
    if 'nivel_de_urgencia' in df.columns:
        urg = df['nivel_de_urgencia'].value_counts(normalize=True) * 100
        print("\n⚠️  Nivel de urgencia (%):")
        print(urg.to_string())

    # Variables de servicios
    cols = ['acceso_a_internet', 'atencion_previa_del_gobierno', 'zona_rural']
    if all(col in df.columns for col in cols):
        print("\n🌐 Indicadores de servicio (%):")
        for col in cols:
            pct = df[col].mean() * 100
            print(f"   {col.replace('_', ' ').title():35s}: {pct:.2f}%")

# ------------------------------------------------------------
# FUNCIÓN: Análisis de texto
# ------------------------------------------------------------
def analisis_texto(df):
    print("\n" + "=" * 70)
    print("ANÁLISIS DE COMENTARIOS")
    print("=" * 70)

    for i, categoria in enumerate(CATEGORIAS):
        subset = df[df['categoria_del_problema'] == i]['comentario'].dropna()
        palabras = " ".join(subset.astype(str)).lower().split()
        comunes = Counter(palabras).most_common(5)

        print(f"\n📝 {categoria}: Palabras más comunes → ", end="")
        print(", ".join([f"{p}({frec})" for p, frec in comunes]))

# ------------------------------------------------------------
# FUNCIÓN: Generar visualizaciones
# ------------------------------------------------------------
def generar_visualizaciones(df):
    print("\n" + "=" * 70)
    print("GENERANDO VISUALIZACIONES")
    print("=" * 70)

    os.makedirs("visualizaciones", exist_ok=True)

    # Distribución de categorías
    plt.figure(figsize=(8, 5))
    counts = df['categoria_del_problema'].value_counts().sort_index()
    plt.bar(CATEGORIAS, counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
    plt.title("Distribución de Problemas por Categoría")
    plt.xlabel("Categoría")
    plt.ylabel("Número de reportes")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("visualizaciones/distribucion_categorias.png", dpi=300)
    plt.close()
    print("✅ Guardado: visualizaciones/distribucion_categorias.png")

    # Nivel de urgencia
    if 'nivel_de_urgencia' in df.columns:
        urg = df.groupby(['categoria_del_problema', 'nivel_de_urgencia']).size().unstack(fill_value=0)
        urg.plot(kind='bar', stacked=True, figsize=(8, 5), color=['#95E1D3', '#F38181'])
        plt.title("Nivel de Urgencia por Categoría")
        plt.xlabel("Categoría")
        plt.ylabel("Cantidad")
        plt.xticks(range(4), CATEGORIAS, rotation=30)
        plt.tight_layout()
        plt.savefig("visualizaciones/urgencia_por_categoria.png", dpi=300)
        plt.close()
        print("✅ Guardado: visualizaciones/urgencia_por_categoria.png")

    # Top 10 ciudades
    if 'ciudad' in df.columns:
        top = df['ciudad'].value_counts().head(10)
        top.plot(kind='barh', color='#6C5CE7', figsize=(10, 6))
        plt.title("Top 10 Ciudades con Más Reportes")
        plt.xlabel("Número de reportes")
        plt.tight_layout()
        plt.savefig("visualizaciones/top_ciudades.png", dpi=300)
        plt.close()
        print("✅ Guardado: visualizaciones/top_ciudades.png")

    # Correlación
    cols = ['acceso_a_internet', 'atencion_previa_del_gobierno', 'zona_rural']
    if all(c in df.columns for c in cols):
        corr = df[cols + ['categoria_del_problema']].corr()
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
        plt.title("Correlación entre Variables")
        plt.tight_layout()
        plt.savefig("visualizaciones/correlacion.png", dpi=300)
        plt.close()
        print("✅ Guardado: visualizaciones/correlacion.png")

# ------------------------------------------------------------
# FUNCIÓN: Generar reporte
# ------------------------------------------------------------
def generar_reporte(df):
    print("\n" + "=" * 70)
    print("GENERANDO REPORTE EJECUTIVO")
    print("=" * 70)

    os.makedirs("reportes", exist_ok=True)

    reporte = []
    reporte.append("REPORTE EJECUTIVO - ANÁLISIS DE PROBLEMAS COMUNITARIOS")
    reporte.append("=" * 70)
    reporte.append(f"Total de reportes analizados: {len(df)}\n")

    # Distribución
    reporte.append("DISTRIBUCIÓN POR CATEGORÍA:")
    for i, cat in enumerate(CATEGORIAS):
        count = (df['categoria_del_problema'] == i).sum()
        reporte.append(f"  • {cat}: {count} ({count/len(df)*100:.1f}%)")
    reporte.append("")

    # Hallazgos
    reporte.append("HALLAZGOS PRINCIPALES:")
    cat_max = df['categoria_del_problema'].value_counts().idxmax()
    reporte.append(f"  • Categoría más frecuente: {CATEGORIAS[cat_max]}")

    if 'nivel_de_urgencia' in df.columns:
        pct_urg = df['nivel_de_urgencia'].mean() * 100
        reporte.append(f"  • Reportes urgentes: {pct_urg:.1f}%")
    if 'zona_rural' in df.columns:
        pct_rural = df['zona_rural'].mean() * 100
        reporte.append(f"  • Reportes rurales: {pct_rural:.1f}%")
    if 'acceso_a_internet' in df.columns:
        pct_net = df['acceso_a_internet'].mean() * 100
        reporte.append(f"  • Comunidades con internet: {pct_net:.1f}%")

    with open("reportes/reporte_ejecutivo.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(reporte))

    print("\n".join(reporte))
    print("\n✅ Guardado en: reportes/reporte_ejecutivo.txt")

# ------------------------------------------------------------
# FUNCIÓN PRINCIPAL
# ------------------------------------------------------------
def main():
    df = cargar_datos()
    analisis_exploratorio(df)
    analisis_texto(df)
    generar_visualizaciones(df)
    generar_reporte(df)

    print("\n" + "=" * 70)
    print("✅ ANÁLISIS COMPLETADO")
    print("=" * 70)
    print("\nArchivos generados:")
    print("  📊 visualizaciones/ - Gráficos")
    print("  📄 reportes/ - Reporte ejecutivo")

if __name__ == "__main__":
    main()

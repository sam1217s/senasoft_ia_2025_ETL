# ============================================================
# LIMPIEZA COMPLETA DEL DATASET (PARA CHATBOT Y MODELO IA)
# ============================================================

import pandas as pd
import re
import unicodedata
import os

# ------------------------------------------------------------
# Funciones de utilidad
# ------------------------------------------------------------
def sin_acentos(s):
    """Elimina acentos de un texto."""
    return ''.join(
        c for c in unicodedata.normalize('NFD', str(s))
        if unicodedata.category(c) != 'Mn'
    )

def limpiar_texto(texto):
    """Normaliza texto sin eliminar contenido contextual."""
    if pd.isna(texto):
        return ""
    texto = sin_acentos(str(texto).lower())
    texto = re.sub(r'[^a-zñáéíóúü\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# ------------------------------------------------------------
# Proceso principal
# ------------------------------------------------------------
def limpiar_dataset():
    ruta = "resultados/dataset_comunidades_limpio.csv"
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")

    df = pd.read_csv(ruta, encoding="utf-8")
    print(f"📊 Dataset cargado: {len(df)} registros")

    # 1️⃣ Normalizar texto y municipios
    if "comentario" in df.columns:
        df["comentario"] = df["comentario"].apply(limpiar_texto)
    if "ciudad" in df.columns:
        df["ciudad"] = df["ciudad"].apply(lambda x: sin_acentos(str(x)).lower().strip())

    print("✅ Comentarios y municipios normalizados")

    # 2️⃣ Eliminar filas con valores nulos en columnas clave
    columnas_importantes = [
        "comentario",
        "edad",
        "genero",
        "ciudad",
        "categoria_del_problema",
        "nivel_de_urgencia",
        "acceso_a_internet",
        "atencion_previa_del_gobierno",
        "zona_rural",
        "fecha_del_reporte"
    ]

    antes = len(df)
    df = df.dropna(subset=columnas_importantes)
    despues = len(df)
    print(f"🧹 Filas eliminadas por valores nulos: {antes - despues}")
    print(f"✅ Filas restantes: {despues}")

    # 3️⃣ Eliminar duplicados
    df = df.drop_duplicates(subset=["comentario"]).reset_index(drop=True)
    print(f"✅ Registros únicos: {len(df)}")

    # 4️⃣ Guardar dataset limpio
    salida = "resultados_final/dataset_comunidades_completo.csv"
    os.makedirs("resultados_final", exist_ok=True)
    df.to_csv(salida, index=False, encoding="utf-8")

    # ------------------------------------------------------------
    # 🔍 5️⃣ Estadísticas para dashboard de métricas
    # ------------------------------------------------------------
    print("\n📈 GENERANDO ESTADÍSTICAS DEL DATASET LIMPIO...")
    resumen = {}

    # Cantidad por categoría
    if "categoria_del_problema" in df.columns:
        categorias = {
            0: "Educación",
            1: "Salud",
            2: "Medio Ambiente",
            3: "Seguridad"
        }
        conteo_cat = df["categoria_del_problema"].value_counts().sort_index()
        resumen["Distribución por Categoría"] = {
            categorias.get(k, k): int(v) for k, v in conteo_cat.items()
        }

    # Promedio de edad por ciudad
    if "edad" in df.columns and "ciudad" in df.columns:
        edad_ciudad = (
            df.groupby("ciudad")["edad"]
            .mean()
            .round(1)
            .sort_values(ascending=False)
            .head(10)
        )
        resumen["Edad Promedio por Ciudad (Top 10)"] = edad_ciudad.to_dict()

    # Porcentaje rural vs urbano
    if "zona_rural" in df.columns:
        rurales = df["zona_rural"].sum()
        total = len(df)
        resumen["Distribución Geográfica"] = {
            "Rural (%)": round((rurales / total) * 100, 1),
            "Urbana (%)": round(((total - rurales) / total) * 100, 1)
        }

    # Porcentaje con acceso a internet
    if "acceso_a_internet" in df.columns:
        con_internet = df["acceso_a_internet"].sum()
        resumen["Acceso a Internet (%)"] = round((con_internet / len(df)) * 100, 1)

    # Nivel de urgencia
    if "nivel_de_urgencia" in df.columns:
        urgentes = df["nivel_de_urgencia"].sum()
        resumen["Reportes Urgentes (%)"] = round((urgentes / len(df)) * 100, 1)

    # Guardar estadísticas
    resumen_df = pd.DataFrame({k: [v] for k, v in resumen.items()})
    resumen_df.to_csv("resultados_final/resumen_estadistico.csv", index=False, encoding="utf-8")

    print("✅ Resumen estadístico generado en: resultados_final/resumen_estadistico.csv")

    # Mostrar resumen limpio en consola
    print("\n📊 RESUMEN DEL DATASET:")
    for k, v in resumen.items():
        print(f"\n➡️ {k}:")
        print(v)

    print(f"\n💾 Dataset final guardado en: {salida}")
    print("\n✅ LIMPIEZA Y ANÁLISIS COMPLETADOS CON ÉXITO ✅")

# ------------------------------------------------------------
if __name__ == "__main__":
    limpiar_dataset()

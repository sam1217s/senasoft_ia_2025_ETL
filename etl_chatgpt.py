# ============================================================
# ETL + REESCRITURA DE COMENTARIOS SEGÚN CATEGORÍA (Optimizado)
# ============================================================
# Autor: Samuel Gómez
# Proyecto: ETL SENASoft 2025
# Descripción:
#   - Reescribe comentarios ciudadanos por lotes usando GPT-4o.
#   - Guarda resultados en 'comentario_reescrito'.
#   - Soporta reanudación automática y guardado incremental.
# ============================================================

import pandas as pd
import re
import unicodedata
import os
import time
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=API_KEY)

MODEL = "gpt-4o"         # Modelo más potente que gpt-4o-mini
TEMPERATURE = 0.8         # Más creatividad controlada
MAX_TOKENS = 60
BATCH_SIZE = 40           # Comentarios por lote
GUARDAR_CADA = 100        # Guardar progreso cada N registros

# Mapa de categorías
CATEGORIAS = {
    0: "Educación",
    1: "Salud",
    2: "Medio Ambiente",
    3: "Seguridad",
    "educacion": "Educación",
    "salud": "Salud",
    "medio ambiente": "Medio Ambiente",
    "seguridad": "Seguridad"
}

# ============================================================
# FUNCIONES DE LIMPIEZA
# ============================================================
def sin_acentos_y_comillas(s):
    if not isinstance(s, str):
        s = str(s)
    s = unicodedata.normalize('NFD', s)
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    s = s.replace('"', '').replace("'", '')
    s = re.sub(r'[^a-zA-ZñÑáéíóúÁÉÍÓÚüÜ0-9\s,.;:()-]', '', s)
    return s.strip().lower()

def limpiar_texto_basico(s):
    s = str(s).strip()
    s = re.sub(r'\s+', ' ', s)
    return sin_acentos_y_comillas(s)

def normalizar_columna(nombre):
    """Convierte nombres de columnas a formato limpio (sin tildes, minúsculas, con guiones bajos)."""
    nombre = str(nombre)
    nombre = unicodedata.normalize("NFD", nombre)
    nombre = "".join(c for c in nombre if unicodedata.category(c) != "Mn")
    nombre = nombre.strip().lower().replace(" ", "_")
    return nombre

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def obtener_tema(categoria):
    try:
        if isinstance(categoria, str):
            categoria = categoria.strip().lower()
        return CATEGORIAS.get(categoria, CATEGORIAS.get(int(categoria), "General"))
    except Exception:
        return "General"

# ============================================================
# FUNCIÓN DE REESCRITURA POR LOTES (versión mejorada)
# ============================================================
def reescribir_en_lote(textos, categorias):
    prompts = []
    for texto, cat in zip(textos, categorias):
        tema = obtener_tema(cat)
        if not isinstance(texto, str) or len(texto.strip()) < 3:
            prompts.append(" (vacío)")
        else:
            prompts.append(f"- {texto.strip()} ({tema})")

    prompt = f"""
Eres un ciudadano colombiano que comenta sobre distintos temas de interés social.
Reescribe los siguientes comentarios con un lenguaje más natural, fluido y humano.
Puedes cambiar el orden de las ideas, usar sinónimos o simplificar frases,
pero sin alterar el significado ni el tema indicado entre paréntesis.
Evita repetir literalmente el texto original y no agregues información nueva.
Devuelve únicamente los comentarios reescritos, uno por línea, en el mismo orden:

{chr(10).join(prompts)}
"""

    try:
        response = client.responses.create(
            model=MODEL,
            input=prompt,
            temperature=TEMPERATURE,
            max_output_tokens=MAX_TOKENS * len(textos)
        )
        salida = response.output_text.strip().split("\n")
        salida = [limpiar_texto_basico(s) for s in salida if s.strip()]
        while len(salida) < len(textos):
            salida.append("")
        return salida[:len(textos)]
    except Exception as e:
        print(f"⚠️ Error en lote: {e}")
        return [limpiar_texto_basico(t) for t in textos]

# ============================================================
# ETL PRINCIPAL
# ============================================================
def ejecutar_etl():
    print("=" * 70)
    print("ETL + REESCRITURA DE COMENTARIOS SEGÚN CATEGORÍA (Optimizado)")
    print("=" * 70)

    # --- Cargar dataset original ---
    ruta = "resultados_final/dataset_comunidades_limpio_extendido.csv"
    df = pd.read_csv(ruta, encoding="utf-8")
    print(f"📊 Registros iniciales: {len(df)}")

    # Normalizar nombres de columnas
    df.columns = [normalizar_columna(c) for c in df.columns]

    # Validar columnas esenciales
    if "categoria_del_problema" not in df.columns:
        raise ValueError("❌ El dataset debe contener la columna 'categoria_del_problema'.")
    if "comentario" not in df.columns:
        raise ValueError("❌ El dataset debe contener la columna 'comentario' con los textos originales.")

    # Crear columna de salida si no existe
    if "comentario_reescrito" not in df.columns:
        df["comentario_reescrito"] = None
        print("ℹ️ Columna 'comentario_reescrito' creada para almacenar los textos parafraseados.")

    # Limpiar comentarios vacíos
    df = df[df["comentario"].notna() & (df["comentario"].astype(str).str.strip() != "")]
    df.reset_index(drop=True, inplace=True)
    print(f"✅ Registros válidos tras limpieza: {len(df)}")

    # --- Reanudar si ya hay progreso ---
    os.makedirs("resultados_final", exist_ok=True)
    salida_temp = "resultados_final/progreso_temp.csv"
    if os.path.exists(salida_temp):
        df_temp = pd.read_csv(salida_temp)
        if "comentario_reescrito" in df_temp.columns:
            df = df_temp
            print("🔁 Reanudando desde el último progreso guardado...\n")
    start = df[df["comentario_reescrito"].notna()].shape[0]

    # --- Procesamiento por lotes ---
    print(f"▶️ Iniciando desde el registro {start}...\n")
    for i in tqdm(range(start, len(df), BATCH_SIZE)):
        subset = df.iloc[i:i + BATCH_SIZE]
        nuevos = reescribir_en_lote(
            subset["comentario"].tolist(),
            subset["categoria_del_problema"].tolist()
        )
        df.loc[i:i + len(nuevos) - 1, "comentario_reescrito"] = nuevos

        # Guardado parcial
        if i % GUARDAR_CADA == 0 or i + BATCH_SIZE >= len(df):
            df.to_csv(salida_temp, index=False, encoding="utf-8")
            print(f"💾 Progreso guardado en {salida_temp}")
        time.sleep(1)  # pausa ligera para evitar límite de API

    # --- Guardar dataset final ---
    salida_final = "resultados_final/dataset_comunidades_reescritos.csv"
    df.to_csv(salida_final, index=False, encoding="utf-8")
    print("\n✅ Reescritura completada con éxito.")
    print(f"📁 Archivo final guardado en: {salida_final}")
    print(f"📊 Total de comentarios procesados: {len(df)}")

# ============================================================
if __name__ == "__main__":
    ejecutar_etl()

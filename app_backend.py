# ============================================================
# 🧠 BACKEND IA - SALUDCONECTA
# Clasificación de comentarios ciudadanos y resumen inteligente
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# CONFIGURACIÓN INICIAL
# ============================================================
app = FastAPI(
    title="API de IA Comunitaria - SaludConecta",
    description="Clasifica comentarios ciudadanos y genera explicaciones con GPT-4o mini",
    version="2.0"
)

# Cargar variables de entorno
load_dotenv()

# Inicializar cliente OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Definir rutas de modelos
MODELO_PATH = "modelos/clasificador_random_forest_debug.pkl"
VECTORIZER_PATH = "modelos/vectorizer_debug.pkl"


# Cargar modelo y vectorizador
try:
    modelo = joblib.load(MODELO_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("✅ Modelo y vectorizador cargados correctamente.")
except Exception as e:
    raise RuntimeError(f"Error al cargar modelo o vectorizador: {e}")

# Mapeo de categorías
CATEGORIAS = {
    0: "Educación",
    1: "Salud",
    2: "Medio Ambiente",
    3: "Seguridad"
}

# ============================================================
# ESQUEMA DE ENTRADA
# ============================================================
class Reporte(BaseModel):
    comentario: str

# ============================================================
# ENDPOINT PRINCIPAL
# ============================================================
@app.get("/")
def raiz():
    return {"mensaje": "Bienvenido a la API de IA Comunitaria - SaludConecta"}

# ============================================================
# ENDPOINT /predict
# ============================================================
@app.post("/predict")
def predecir_categoria(data: Reporte):
    """
    Clasifica un comentario ciudadano usando el modelo entrenado localmente.
    """
    try:
        texto = data.comentario
        if not texto.strip():
            raise HTTPException(status_code=400, detail="El comentario no puede estar vacío.")

        # Vectorizar texto
        texto_vectorizado = vectorizer.transform([texto])

        # Predicción
        prediccion = modelo.predict(texto_vectorizado)[0]
        categoria = CATEGORIAS.get(int(prediccion), "Desconocida")

        return {
            "comentario": texto,
            "categoria_predicha": categoria,
            "codigo_categoria": int(prediccion)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al procesar la predicción: {e}")

# ============================================================
# ENDPOINT /summary
# ============================================================
@app.post("/summary")
def generar_resumen(data: Reporte):
    """
    Combina el modelo local con GPT-4o mini para validar la categoría
    y generar una explicación natural del resultado.
    """
    try:
        texto = data.comentario
        if not texto.strip():
            raise HTTPException(status_code=400, detail="El comentario no puede estar vacío.")

        # --- Predicción base ---
        texto_vectorizado = vectorizer.transform([texto])
        prediccion = modelo.predict(texto_vectorizado)[0]
        categoria_local = CATEGORIAS.get(int(prediccion), "Desconocida")

        # --- Validación semántica con GPT-4o mini ---
        prompt = f"""
        Eres un asistente de IA para un proyecto llamado SaludConecta.
        El modelo local clasificó el siguiente comentario como '{categoria_local}'.
        Analiza el texto y determina si la categoría es correcta o debe corregirse.

        Comentario: "{texto}"

        Devuelve la respuesta en formato JSON con:
        - categoria_final: (Educación, Salud, Medio Ambiente o Seguridad)
        - explicacion: breve justificación basada en palabras o contexto.
        """

        respuesta = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        salida = respuesta.choices[0].message.content.strip()

        return {
            "comentario": texto,
            "categoria_predicha_modelo": categoria_local,
            "resultado_ia": salida
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al generar resumen: {e}")

# ============================================================
# EJECUCIÓN LOCAL
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

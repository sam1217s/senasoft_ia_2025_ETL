# ============================================================
# ENTRENAMIENTO DE MODELO - CLASIFICACIÓN DE COMENTARIOS (v4)
# ============================================================
# Autor: Samuel Gómez
# Proyecto: SENASoft 2025 - Reto IA
# Descripción:
# Entrena modelos de ML para clasificar comentarios ciudadanos
# en categorías: Educación, Salud, Medio Ambiente, Seguridad.
# Optimizado para aumentar vocabulario (tokens) y mejorar aprendizaje.
# ============================================================

import pandas as pd
import numpy as np
import re
import unicodedata
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
os.makedirs("modelos", exist_ok=True)
os.makedirs("resultados_final", exist_ok=True)

# ============================================================
# FUNCIÓN: LIMPIEZA DE TEXTO (ajustada)
# ============================================================
def limpiar_texto(texto):
    """Normaliza texto, conserva tildes y palabras compuestas."""
    texto = str(texto).lower()
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode('utf-8')
    texto = re.sub(r'[^a-zñáéíóúü\s-]', '', texto)  # conserva tildes y guiones
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# ============================================================
# CARGAR DATOS
# ============================================================
def cargar_datos():
    print("=" * 70)
    print("ENTRENAMIENTO DE MODELO - CLASIFICACIÓN DE COMENTARIOS (v4)")
    print("=" * 70)
    
    df = pd.read_csv("resultados_final/dataset_comunidades_limpio_extendido.csv")
    print(f"\n📊 Dataset cargado: {len(df)} registros")
    print(f"Columnas: {df.columns.tolist()}")

    # Limpieza del texto
    df['comentario'] = df['comentario'].astype(str).apply(limpiar_texto)
    print("\n🧹 Ejemplo de comentario limpio:")
    print(df['comentario'].iloc[0][:200])
    return df

# ============================================================
# PREPARAR FEATURES
# ============================================================
def preparar_features(df):
    print("\n🔧 Preparando features...")
    X_text = df['comentario'].values
    y = df['categoria_del_problema'].values

    print(f"✅ Features preparadas: {len(X_text)} comentarios")
    categorias = ['Educación', 'Salud', 'Medio Ambiente', 'Seguridad']
    for i in range(4):
        count = np.sum(y == i)
        print(f"   {i} ({categorias[i]}): {count} ({(count/len(y))*100:.1f}%)")

    return X_text, y

# ============================================================
# VECTORIZAR TEXTO (expandido)
# ============================================================
def vectorizar_texto(X_train_text, X_test_text):
    print("\n📝 Vectorizando texto con TF-IDF expandido...")

    spanish_stopwords = [
        "de", "la", "que", "el", "en", "y", "a", "los", "se", "del", "las",
        "por", "un", "para", "con", "no", "una", "su", "al", "lo", "como",
        "más", "pero", "sus", "le", "ya", "o", "este", "sí", "porque", "esta",
        "entre", "cuando", "muy", "sin", "sobre", "también", "me", "hasta",
        "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos",
        "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos",
        "e", "esto", "mí", "antes", "algunos", "qué", "unos", "yo", "otro",
        "otras", "otra", "él", "tanto", "esa", "estos", "mucho", "quienes",
        "nada", "muchos", "cual", "poco", "ella", "estar", "estas", "algunas",
        "algo", "nosotros", "mi", "mis", "tú", "te", "ti", "tu", "tus",
        "ellas", "nosotras", "vosotros", "vosotras", "os", "mío", "mía",
        "míos", "mías", "tuyo", "tuya", "tuyos", "tuyas", "suyo", "suya",
        "suyos", "suyas", "nuestro", "nuestra", "nuestros", "nuestras",
        "vuestro", "vuestra", "vuestros", "vuestras", "esos", "esas",
        "estoy", "estás", "está", "estamos", "estáis", "están"
    ]

    vectorizer = TfidfVectorizer(
        max_features=15000,       # más vocabulario
        ngram_range=(1, 3),       # unigrams + bigrams + trigrams
        min_df=1,                 # conserva términos raros
        max_df=0.98,              # elimina solo los ultra comunes
        sublinear_tf=True,        # pondera frecuencias logarítmicamente
        stop_words=spanish_stopwords
    )

    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    print(f"✅ Vectorización completada")
    print(f"   Vocabulario total: {len(vectorizer.vocabulary_)} palabras")
    print(f"   Ejemplo de tokens: {list(vectorizer.vocabulary_.keys())[:30]}")
    return X_train_tfidf, X_test_tfidf, vectorizer

# ============================================================
# ENTRENAR MODELOS
# ============================================================
def entrenar_modelos(X_train, y_train, X_test, y_test):
    print("\n🤖 Entrenando modelos con mayor vocabulario...")

    modelos = {
        'Random Forest': RandomForestClassifier(
            n_estimators=150,
            max_depth=25,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'Logistic Regression': LogisticRegression(
            max_iter=1200,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'Naive Bayes': MultinomialNB(),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=RANDOM_STATE
        )
    }

    resultados = {}

    for nombre, modelo in modelos.items():
        print(f"\n🔹 Entrenando {nombre}...")
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        resultados[nombre] = {'modelo': modelo, 'accuracy': accuracy, 'predicciones': y_pred}

        print(f"   ✅ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   Predicciones únicas: {np.unique(y_pred)}")
        print("   📊 Reporte resumido:")
        print(classification_report(
            y_test, y_pred,
            target_names=['Educación', 'Salud', 'Medio Ambiente', 'Seguridad'],
            zero_division=0
        ))

    return resultados

# ============================================================
# EVALUAR Y GUARDAR RESULTADOS
# ============================================================
def evaluar_y_guardar(resultados, y_test, vectorizer):
    print("\n" + "=" * 70)
    print("📊 EVALUACIÓN FINAL Y GUARDADO")
    print("=" * 70)

    mejor_nombre = max(resultados, key=lambda k: resultados[k]['accuracy'])
    mejor_modelo = resultados[mejor_nombre]['modelo']
    mejor_acc = resultados[mejor_nombre]['accuracy']

    print(f"\n🏆 Mejor modelo: {mejor_nombre}")
    print(f"   Accuracy final: {mejor_acc:.4f} ({mejor_acc*100:.2f}%)")

    # Guardar modelo y vectorizador
    modelo_path = f"modelos/clasificador_{mejor_nombre.lower().replace(' ', '_')}_v4.pkl"
    vectorizer_path = "modelos/vectorizer_v4.pkl"
    joblib.dump(mejor_modelo, modelo_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"\n💾 Modelo guardado: {modelo_path}")
    print(f"💾 Vectorizer guardado: {vectorizer_path}")

    # Comparación entre modelos
    print("\n🔍 Comparación de predicciones únicas entre modelos:")
    for n, r in resultados.items():
        print(f" - {n}: {np.unique(r['predicciones'])}")

    # Matriz de confusión
    y_pred = resultados[mejor_nombre]['predicciones']
    cm = confusion_matrix(y_test, y_pred)
    print("\n📊 Matriz de confusión del mejor modelo:")
    print(cm)

# ============================================================
# MAIN
# ============================================================
def main():
    df = cargar_datos()
    X_text, y = preparar_features(df)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train_tfidf, X_test_tfidf, vectorizer = vectorizar_texto(X_train_text, X_test_text)
    resultados = entrenar_modelos(X_train_tfidf, y_train, X_test_tfidf, y_test)
    evaluar_y_guardar(resultados, y_test, vectorizer)

    print("\n" + "=" * 70)
    print("✅ ENTRENAMIENTO COMPLETO (v4 OPTIMIZADO)")
    print("=" * 70)

if __name__ == "__main__":
    main()

"""
Treina o modelo de classificação de sentimento (TF-IDF + Regressão Logística)
e salva o modelo treinado + vetorizador em disco (pasta models/).
"""

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from preprocess import carregar_dados, preprocessar


def treinar(caminho_csv: str, pasta_modelos: str = "models"):
    print("Carregando dados...")
    df = carregar_dados(caminho_csv)
    df = preprocessar(df)

    X = df["review_completo"]
    y = df["target"]

    print(f"Total de exemplos: {len(df)}")

    # split treino/teste (80/20), estratificado para manter proporção das classes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Vetorizando texto com TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Treinando modelo (Regressão Logística)...")
    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X_train_vec, y_train)

    print("Salvando modelo e vetorizador...")
    joblib.dump(modelo, f"{pasta_modelos}/modelo.pkl")
    joblib.dump(vectorizer, f"{pasta_modelos}/vectorizer.pkl")

    # guarda também o split de teste, para o evaluate.py usar depois
    joblib.dump((X_test, y_test), f"{pasta_modelos}/dados_teste.pkl")

    print("Treino concluído! Modelo salvo em models/modelo.pkl")


if __name__ == "__main__":
    import sys
    caminho = sys.argv[1] if len(sys.argv) > 1 else "data/sample_reviews.csv"
    treinar(caminho)

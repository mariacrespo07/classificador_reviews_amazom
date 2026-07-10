"""
Módulo de pré-processamento dos reviews.

Responsável por:
- Carregar o CSV
- Juntar título + texto
- Colocar em minúsculas
- Remover pontuação e símbolos estranhos (mantendo negações como "não")
- Remapear os labels (1 -> 0 negativo, 2 -> 1 positivo)
"""

import re
import pandas as pd


def carregar_dados(caminho_csv: str) -> pd.DataFrame:
    """Carrega o CSV do dataset Amazon Reviews.

    Espera colunas: label, title, text
    label: 1 = negativo, 2 = positivo (padrão do dataset original)
    """
    df = pd.read_csv(caminho_csv)
    df = df.dropna(subset=["text"])  # remove linhas sem texto
    return df


def limpar_texto(texto: str) -> str:
    """Limpa um texto: minúsculas + remove pontuação/símbolos, mantém letras e espaços."""
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    # mantém letras (com acentos) e espaços; remove números, pontuação e símbolos
    texto = re.sub(r"[^a-zà-úâ-ûã-õ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def preprocessar(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica todo o pipeline de pré-processamento e devolve um DataFrame pronto para treino."""
    df = df.copy()

    # título pode não existir em alguns datasets, então tratamos isso
    if "title" in df.columns:
        df["title"] = df["title"].fillna("")
        df["review_completo"] = df["title"] + " " + df["text"]
    else:
        df["review_completo"] = df["text"]

    df["review_completo"] = df["review_completo"].apply(limpar_texto)

    # remapeia label: 1 (negativo) -> 0 | 2 (positivo) -> 1
    df["target"] = df["label"].map({1: 0, 2: 1})

    # remove linhas onde o texto ficou vazio depois da limpeza
    df = df[df["review_completo"].str.len() > 0]

    return df[["review_completo", "target"]]


if __name__ == "__main__":
    df = carregar_dados("data/sample_reviews.csv")
    df_limpo = preprocessar(df)
    print(df_limpo.head())
    print(f"\nTotal de linhas após pré-processamento: {len(df_limpo)}")
    print(f"Distribuição das classes:\n{df_limpo['target'].value_counts()}")

"""
API interna para classificação de sentimento de reviews.

Como rodar:
    uvicorn app.main:app --reload

Depois acesse http://127.0.0.1:8000/docs para testar pelo navegador.
"""

import sys
import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# permite importar a função de limpeza de texto do módulo src/preprocess.py
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import limpar_texto

app = FastAPI(
    title="API de Classificação de Reviews",
    description="Classifica reviews de produtos como positivo ou negativo",
    version="1.0.0",
)

# carrega o modelo e o vetorizador uma única vez, quando a API sobe
MODELO_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "modelo.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "vectorizer.pkl")

modelo = joblib.load(MODELO_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


class ReviewInput(BaseModel):
    texto: str


class ReviewOutput(BaseModel):
    sentimento: str
    confianca: float


@app.get("/")
def raiz():
    return {"status": "API no ar", "uso": "POST /predict com {'texto': 'seu review aqui'}"}


@app.post("/predict", response_model=ReviewOutput)
def prever(review: ReviewInput):
    texto_limpo = limpar_texto(review.texto)
    texto_vetorizado = vectorizer.transform([texto_limpo])

    predicao = modelo.predict(texto_vetorizado)[0]
    probabilidades = modelo.predict_proba(texto_vetorizado)[0]

    sentimento = "positivo" if predicao == 1 else "negativo"
    confianca = float(max(probabilidades))

    return ReviewOutput(sentimento=sentimento, confianca=round(confianca, 3))

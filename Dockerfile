# Imagem base leve com Python
FROM python:3.11-slim

WORKDIR /app

# Copia e instala dependências primeiro (aproveita cache do Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o resto do projeto (código + modelo já treinado)
COPY . .

# Treina o modelo na hora do build (garante que sempre existe um modelo.pkl na imagem)
RUN python src/train.py data/sample_reviews.csv

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

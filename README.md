# Classificador de Sentimento de Reviews (Amazon Reviews)

Projeto de Machine Learning que classifica reviews de produtos como **positivo** ou **negativo**,
disponibilizado como uma API interna via FastAPI.

Desenvolvido como parte de um desafio de arquitetura de ML.

## Dataset

[Amazon Reviews Polarity](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews) — reviews de produtos
já rotulados como 1 (negativo) ou 2 (positivo).

> Este repositório inclui um `data/sample_reviews.csv` pequeno, só para você conseguir rodar o pipeline
> localmente sem baixar o dataset completo. Para treinar com o dataset real, baixe o CSV no Kaggle
> (`train.csv`) e coloque na pasta `data/`.

## Estrutura do projeto

```
amazon-review-classifier/
├── data/
│   └── sample_reviews.csv      # amostra pequena para testes
├── src/
│   ├── preprocess.py           # limpeza e preparação do texto
│   ├── train.py                # treino do modelo (TF-IDF + Regressão Logística)
│   └── evaluate.py             # avaliação com métricas
├── app/
│   └── main.py                 # API FastAPI que serve o modelo
├── models/                     # modelo treinado é salvo aqui (.pkl)
├── requirements.txt
└── README.md
```

## Como rodar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Treinar o modelo

```bash
python src/train.py data/sample_reviews.csv
```

Isso gera `models/modelo.pkl` e `models/vectorizer.pkl`.

Para treinar com o dataset completo do Kaggle, baixe o `train.csv` e rode:

```bash
python src/train.py data/train.csv
```

### 3. Avaliar o modelo

```bash
python src/evaluate.py
```

Mostra acurácia, precisão, recall, F1-score e matriz de confusão.

### 4. Subir a API

```bash
uvicorn app.main:app --reload
```

Acesse `http://127.0.0.1:8000/docs` para testar pela interface interativa do Swagger.

### 5. Exemplo de uso da API

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"texto": "Produto excelente, super recomendo!"}'
```

Resposta:

```json
{"sentimento": "positivo", "confianca": 0.91}
```

## Rodando com Docker (deploy "produtivo")

Pra deixar o modelo pronto pra rodar em qualquer ambiente (seu PC, servidor, nuvem), o projeto inclui um `Dockerfile`.

```bash
# 1. Build da imagem (já treina o modelo automaticamente durante o build)
docker build -t amazon-review-api .

# 2. Rodar o container
docker run -p 8000:8000 amazon-review-api
```

Acesse `http://localhost:8000/docs` pra testar.

Essa é a mesma imagem Docker que, em um cenário real de empresa, seria enviada para um serviço como
**Amazon ECR** (repositório de imagens) e rodada via **Amazon ECS/Fargate** ou dentro de um
**SageMaker Endpoint**, conforme a arquitetura conceitual descrita abaixo.

### Deploy público gratuito (opcional)

Se quiser deixar a API acessível publicamente (não só localmente) pra colocar o link no currículo/LinkedIn,
dá pra subir essa mesma imagem Docker gratuitamente em serviços como:

- [Render](https://render.com) (mais simples, plano free)
- [Railway](https://railway.app)

Ambos detectam o `Dockerfile` automaticamente e fazem o deploy só conectando o repositório do GitHub.

## Modelo utilizado

- **TF-IDF** para transformar texto em vetores numéricos
- **Regressão Logística** como classificador — simples, rápido de treinar e fácil de interpretar,
  bom ponto de partida antes de evoluir para modelos mais complexos (ex: Transformers)

## Métricas de avaliação

- Acurácia
- Precisão
- Recall
- F1-score
- Matriz de confusão

## Arquitetura conceitual em nuvem (AWS)

- **Amazon S3**: armazenamento do dataset e do modelo treinado (`.pkl`)
- **Amazon SageMaker**: treinamento do modelo
- **API Gateway + Lambda / SageMaker Endpoint**: inferência em tempo real
- **AWS Batch / SageMaker Batch Transform**: inferência em lote

## Próximos passos (evolução do projeto)

- Treinar com o dataset completo (3.6M de reviews)
- Testar modelos baseados em Transformers (ex: DistilBERT) e comparar métricas
- Adicionar testes automatizados (pytest)
- Conteinerizar a API com Docker
- Adicionar monitoramento de drift em produção

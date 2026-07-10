"""
Avalia o modelo treinado usando os dados de teste guardados no train.py.
Mostra: acurácia, precisão, recall, F1-score e matriz de confusão.
"""

import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def avaliar(pasta_modelos: str = "models"):
    print("Carregando modelo e dados de teste...")
    modelo = joblib.load(f"{pasta_modelos}/modelo.pkl")
    vectorizer = joblib.load(f"{pasta_modelos}/vectorizer.pkl")
    X_test, y_test = joblib.load(f"{pasta_modelos}/dados_teste.pkl")

    X_test_vec = vectorizer.transform(X_test)
    y_pred = modelo.predict(X_test_vec)

    print("\n===== MÉTRICAS =====")
    print(f"Acurácia:  {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precisão:  {precision_score(y_test, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"F1-score:  {f1_score(y_test, y_pred):.3f}")

    print("\n===== MATRIZ DE CONFUSÃO =====")
    print("            Previsto Neg | Previsto Pos")
    matriz = confusion_matrix(y_test, y_pred)
    print(f"Real Neg:        {matriz[0][0]:>5}     |    {matriz[0][1]:>5}")
    print(f"Real Pos:        {matriz[1][0]:>5}     |    {matriz[1][1]:>5}")

    print("\n===== RELATÓRIO COMPLETO =====")
    print(classification_report(y_test, y_pred, target_names=["Negativo", "Positivo"]))


if __name__ == "__main__":
    avaliar()

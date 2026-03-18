import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

vinos=load_wine(as_frame=True)
X=vinos.data
y=vinos.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

modelo_vino=DecisionTreeClassifier(max_depth=3,random_state=42)
modelo_vino.fit(X_train,y_train)

predicciones=modelo_vino.predict(X_test)
precision=accuracy_score(y_test,predicciones)

print(f"Precision del modelo: {precision:.2f}")
print("Reporte de clasificación:")
print(classification_report(y_test, predicciones, target_names=vinos.target_names))

print("\nGenerando el gráfico del árbol...")
plt.figure(figsize=(16, 8))
plot_tree(modelo_vino, 
          feature_names=X.columns, 
          class_names=vinos.target_names, 
          filled=True, 
          rounded=True, 
          fontsize=10)

plt.title("Árbol de Decisión - Clasificador de Vinos")
plt.savefig("arbol_vinos.png", dpi=300)
plt.show()


importancia = modelo_vino.feature_importances_
df_importancia = pd.DataFrame({'Característica': X.columns, 'Importancia': importancia})
df_importancia = df_importancia.sort_values(by='Importancia', ascending=False)

print("\n--- IMPORTANCIA DE LAS CARACTERÍSTICAS ---")
print(df_importancia)
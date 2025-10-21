# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1️⃣ Wczytanie danych
data = np.loadtxt('dane2.txt')
X = data[:, 0].reshape(-1, 1)   # kolumna wejściowa
y = data[:, 1]                  # kolumna wyjściowa

# 2️⃣ Podział danych na treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3️⃣ Model 1: y = a*x + b
A = np.vstack([X_train.T, np.ones(len(X_train))]).T
a, b = np.linalg.lstsq(A, y_train, rcond=None)[0]

y_pred1 = a * X_test + b
mse1 = mean_squared_error(y_test, y_pred1)

print("Model 1: y = %.3f*x + %.3f" % (a, b))
print("Błąd MSE (Model 1):", mse1)

# 4️⃣ Model 2: y = a*x^2 + b*x + c
X2_train = np.vstack([
    X_train[:, 0]**2,
    X_train[:, 0],
    np.ones(len(X_train))
]).T

a2, b2, c2 = np.linalg.lstsq(X2_train, y_train, rcond=None)[0]

X2_test = np.vstack([
    X_test[:, 0]**2,
    X_test[:, 0],
    np.ones(len(X_test))
]).T

y_pred2 = a2 * X_test[:, 0]**2 + b2 * X_test[:, 0] + c2
mse2 = mean_squared_error(y_test, y_pred2)

print("Model 2: y = %.3f*x^2 + %.3f*x + %.3f" % (a2, b2, c2))
print("Błąd MSE (Model 2):", mse2)

# 5️⃣ Porównanie błędów
print("\nPorównanie:")
print(f"MSE Model 1 = {mse1:.4f}")
print(f"MSE Model 2 = {mse2:.4f}")
if mse1 < mse2:
    print("→ Model 1 lepiej dopasowany (mniejszy błąd).")
else:
    print("→ Model 2 lepiej dopasowany (mniejszy błąd).")

# 6️⃣ Wykres
plt.figure(figsize=(8, 5))
plt.scatter(X, y, label="Dane oryginalne", color='gray')
plt.plot(X_test, y_pred1, 'r-', label="Model 1 (liniowy)")
plt.plot(X_test, y_pred2, 'b--', label="Model 2 (kwadratowy)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Porównanie modeli regresji")
plt.legend()
plt.show()



import numpy as np

np.random.seed(0) # псевдослучайные числа образуют одну и ту же последовательность (при каждом запуске)
x = np.arange(-1.0, 1.0, 0.1) # аргумент [-1; 1] с шагом 0,1


model_a = lambda xx, ww: (ww[0] + ww[1] * xx) # модель
Y = -5.2 + 0.7 * x + np.random.normal(0, 0.1, len(x)) # вектор целевых значений

ones = np.ones((len(x), 1))
xT = x.reshape((1,len(x))).T
X = np.hstack((ones, xT))
# w = np.dot(np.dot((np.dot(X.T, X) ** -1), X.T),  Y)
w = (np.linalg.inv((X.T @ X))) @ X.T @ Y
print(w)
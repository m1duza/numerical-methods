import time
import math
import numpy as np

np.random.seed(42)


print("Задача 1")
for n in [100000, 1000000, 10000000]:
    a = np.random.randn(n)

    start = time.perf_counter()
    s = 0
    for x in a:
        s += x
    t_loop = time.perf_counter() - start

    start = time.perf_counter()
    s2 = a.sum()
    t_np = time.perf_counter() - start

    print(n, t_loop, t_np, t_loop / t_np, np.isclose(s, s2))
print("Ответ: NumPy быстрее уже при n = 100000, разница больше 10 раз сразу. С ростом n ускорение остаётся очень большим, потому что цикл Python медленный на каждом элементе, а NumPy считает всё сразу в C.")


print("Задача 2")
a = np.random.randn(1000000)

start = time.perf_counter()
s = 0
s2 = 0
for x in a:
    s += x
    s2 += x * x
mean1 = s / len(a)
std1 = math.sqrt(s2 / len(a) - mean1 * mean1)
t_loop = time.perf_counter() - start

start = time.perf_counter()
mean2 = a.mean()
std2 = a.std()
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np)
print(abs(mean1 - mean2) < 1e-12, abs(std1 - std2) < 1e-12)
print("Ответ: результаты совпадают. NumPy считает std устойчивее, потому что сначала находит среднее, а потом суммирует (x - среднее)^2, и суммирует частями, поэтому ошибка округления получается меньше, чем у формулы через сумму квадратов.")


print("Задача 3")
a = np.random.randn(1000000)

start = time.perf_counter()
y1 = []
for x in a:
    y1.append(math.sin(x) + x * x)
t_loop = time.perf_counter() - start

start = time.perf_counter()
y2 = np.sin(a) + a ** 2
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(y1, y2))
print("память списка примерно (МБ):", len(y1) * (8 + 24) / 1024 / 1024)
print("память массива (МБ):", y2.nbytes / 1024 / 1024)
print("Ответ: код NumPy короче и быстрее, а память меньше, потому что массив хранит просто числа, а список хранит отдельный объект на каждое число. В np.sin(a) + a**2 создаётся 3 массива: np.sin(a), a**2 и их сумма, то есть 2 временных и 1 итоговый.")


print("Задача 4")
a = np.random.randn(1000000)

start = time.perf_counter()
r1 = []
for x in a:
    if x < 0:
        r1.append(0)
    elif x > 1:
        r1.append(1)
    else:
        r1.append(x)
t_loop = time.perf_counter() - start

start = time.perf_counter()
r2 = np.clip(a, 0, 1)
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(r1, r2))
print("изменено элементов:", np.sum((a < 0) | (a > 1)))
print("Ответ: у цикла 1 for и 2 if, у NumPy одна строка без циклов и if. NumPy и быстрее, и понятнее читается.")


print("Задача 5")
m = np.random.randn(100000, 10)

start = time.perf_counter()
res1 = []
for i in range(100000):
    s = 0
    for j in range(10):
        s += m[i, j]
    res1.append(s)
t_loop = time.perf_counter() - start

start = time.perf_counter()
res2 = m.sum(axis=1)
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(res1, res2))
print("Ответ: в цикле 7 строк кода, в NumPy 1 строка. NumPy читается как сумма по строкам, а цикл как набор индексов и счётчиков, поэтому NumPy-вариант проще поддерживать.")


print("Задача 6")
m = np.random.randn(100000, 10) + 5

start = time.perf_counter()
res1 = np.zeros((100000, 10))
for j in range(10):
    s = 0
    for i in range(100000):
        s += m[i, j]
    mean = s / 100000
    for i in range(100000):
        res1[i, j] = m[i, j] - mean
t_loop = time.perf_counter() - start

start = time.perf_counter()
res2 = m - m.mean(axis=0)
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(res1, res2))
print("средние после нормировки:", res2.mean(axis=0))
print("Ответ: после вычитания средние почти равны 0. Цикл занимает около 10 строк и 3 цикла с индексами, NumPy одну строку (broadcasting), поэтому NumPy проще и быстрее.")


print("Задача 7")
a = np.random.randn(1000000)

start = time.perf_counter()
max_val = a[0]
max_idx = 0
for i in range(len(a)):
    if a[i] > max_val:
        max_val = a[i]
        max_idx = i
t_loop = time.perf_counter() - start

start = time.perf_counter()
mv = a.max()
mi = a.argmax()
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, max_val == mv, max_idx == mi)

b = a.copy()
b[0] = np.nan
max_val = b[0]
max_idx = 0
for i in range(len(b)):
    if b[i] > max_val:
        max_val = b[i]
        max_idx = i
print("цикл с NaN:", max_val, max_idx)
print("np.nanmax:", np.nanmax(b), np.nanargmax(b))
print("Ответ: на обычных данных всё совпадает, NumPy быстрее. Если в данных есть NaN, цикл даёт неправильный ответ (nan), потому что сравнение с NaN всегда False. Функции nanmax и nanargmax пропускают NaN, так что они нужны для реальных данных, где бывают пропуски.")


print("Задача 8")
a = np.random.randn(1000000)

start = time.perf_counter()
r1 = [x for x in a if x > 0]
t_loop = time.perf_counter() - start

start = time.perf_counter()
r2 = a[a > 0]
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(r1, r2))
mem_list = len(r1) * (8 + 24) / 1024 / 1024
mem_arr = r2.nbytes / 1024 / 1024
print("память списка примерно (МБ):", mem_list)
print("память массива (МБ):", mem_arr)
print("массив компактнее в", mem_list / mem_arr, "раз")
print("Ответ: результат цикла это список Python, результат NumPy это массив. Массив занимает в несколько раз меньше памяти, потому что в нём по 8 байт на число, а в списке ещё указатель и отдельный объект на каждое число. Плюс NumPy быстрее.")


print("Задача 9")
a = np.random.randn(1000000)
a1 = a.copy()
a2 = a.copy()
a3 = a.copy()
id1 = a1.ctypes.data
id2 = a2.ctypes.data
id3 = a3.ctypes.data

start = time.perf_counter()
for i in range(len(a1)):
    if a1[i] < 0:
        a1[i] = -a1[i]
t_loop = time.perf_counter() - start

start = time.perf_counter()
a2[a2 < 0] *= -1
t_np = time.perf_counter() - start

start = time.perf_counter()
np.abs(a3, out=a3)
t_np2 = time.perf_counter() - start

print(t_loop, t_np, t_np2)
print(t_loop / t_np, t_loop / t_np2)
print(np.array_equal(a1, a2), np.array_equal(a1, a3))
print("новый массив не создавался:", a1.ctypes.data == id1, a2.ctypes.data == id2, a3.ctypes.data == id3)
print("Ответ: во всех вариантах массив меняется на месте, новый не создаётся (адрес в памяти тот же). In-place важен для больших данных, потому что если массив очень большой, то на его копию может просто не хватить памяти.")


print("Задача 10")
a = np.random.randn(1000000)

start = time.perf_counter()
r1 = [x for x in a if -1 < x < 1]
t_loop = time.perf_counter() - start

start = time.perf_counter()
r2 = a[(a > -1) & (a < 1)]
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(r1, r2))
try:
    r3 = a[a > -1 & a < 1]
except Exception as e:
    print("ошибка без скобок:", e)
print("Ответ: в Python условие -1 < x < 1 читается проще, а в NumPy нужны скобки и знак &. Без скобок не работает, потому что & выполняется раньше, чем сравнения > и <, и получается неправильное выражение.")


print("Задача 11")
X = np.random.randn(1000, 3)
Y = np.random.randn(1000, 3)

start = time.perf_counter()
D1 = np.zeros((1000, 1000))
for i in range(1000):
    for j in range(1000):
        d = 0
        for k in range(3):
            d += (X[i, k] - Y[j, k]) ** 2
        D1[i, j] = math.sqrt(d)
t_loop = time.perf_counter() - start

start = time.perf_counter()
D2 = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2))
t_np = time.perf_counter() - start

print(t_loop, t_np, t_loop / t_np, np.allclose(D1, D2))
tmp = X[:, None, :] - Y[None, :, :]
print("временный массив (МБ):", tmp.nbytes / 1024 / 1024)

start = time.perf_counter()
D3 = np.sqrt(np.maximum((X ** 2).sum(axis=1)[:, None] + (Y ** 2).sum(axis=1)[None, :] - 2 * X @ Y.T, 0))
t_mat = time.perf_counter() - start

print("через X @ Y.T:", t_mat, np.allclose(D1, D3))
print("Ответ: временный массив (1000, 1000, 3) занимает около 23 МБ (1000*1000*3 чисел по 8 байт). Память можно уменьшить через формулу с X @ Y.T (можно ещё взять cdist из scipy), там временный массив только (1000, 1000), то есть около 8 МБ. Быстрая версия с broadcasting тратит больше памяти, а версия через умножение матриц экономит память и работает быстрее, но формула через X @ Y.T чуть менее точна. Итог: скорость и память нужно балансировать, на больших n версия с (n, m, 3) может просто не поместиться в память.")
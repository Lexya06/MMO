# Методы машинного обучения (ММО)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![LaTeX](https://img.shields.io/badge/LaTeX-008080?style=for-the-badge&logo=latex&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Учреждение образования «Белорусский государственный университет информатики и радиоэлектроники»**  
**Факультет компьютерных систем и сетей (ФКСиС)**  
**Кафедра программного обеспечения информационных технологий (ПОИТ)**  

</div>

---

## 📌 О репозитории

Данный репозиторий содержит полный цикл учебно-исследовательских материалов, лабораторных работ, программных реализаций и академических отчетов по дисциплине **«Методы машинного обучения» (ММО)** за **7 семестр (2026 год)**.

- **Студентка:** Алексейчик Яна Николаевна (гр. 351002)
- **GitHub:** [@Lexya06](https://github.com/Lexya06)
- **Преподаватель курса:** Лебедевич А. В.
- **Стандарт оформления отчетов:** СТП 01-2017 (БГУИР), верстка в LaTeX / Overleaf.

---

## 🗺️ Программа лабораторных работ курса

В ходе освоения курса изучаются и реализуются 9 масштабных лабораторных работ, охватывающих классические и современные методы анализа данных и машинного обучения:

```mermaid
flowchart TD
    subgraph Fundamentals["Базовый инструментарий"]
        LR1["📘 ЛР01: Основы Python"]
        LR2["📊 ЛР02: Разведочный и предиктивный анализ данных (EDA)"]
    end

    subgraph ClassicalML["Классическое машинное обучение"]
        LR3["📈 ЛР03: Алгоритм градиентного спуска"]
        LR4["🎯 ЛР04: Классификация"]
        LR5["🌲 ЛР05: Деревья решений"]
        LR6["🌲🌲🌲 ЛР06: Ансамблевые модели"]
        LR7["🧩 ЛР07: Кластеризация и понижение размерности"]
    end

    subgraph DeepLearning["Глубокое обучение (Deep Learning)"]
        LR8["👁️ ЛР08: Сверточные нейронные сети"]
        LR9["🎨 ЛР09: Генеративно-состязательные нейронные сети"]
    end

    LR1 --> LR2 --> LR3 --> LR4 --> LR5 --> LR6 --> LR7 --> LR8 --> LR9
```

### 📋 Подробная дорожная карта и статус выполнения:

| № | Название лабораторной работы | Ключевые изучаемые темы и методы | Директория | Статус |
|:---:|:---|:---|:---:|:---:|
| **ЛР01** | **Основы Python** | Синтаксис Python 3.12, структуры данных (`list`, `tuple`, `dict`, `set`), посимвольный парсинг строк, математические алгоритмы ($6k \pm 1$), интерактивный консольный интерфейс, обработка исключений `try/except/else/finally`, матричные операции, ООП (инкапсуляция, наследование, полиморфизм, `@classmethod`, `@staticmethod`). | [ЛР/ЛР1](ЛР/ЛР1) | <kbd>Выполнено</kbd> |
| **ЛР02** | **Разведочный и предиктивный анализ данных (EDA)** | Пайплайн первичной обработки данных: загрузка датасета `StudentPerformanceFactors`, импутация категориальных пропусков модой, детектирование выбросов по правилу Тьюки ($1.5 \times IQR$), винсоризация (clipping), синтез 5 новых признаков (Feature Engineering), кодирование категорий (Binary, Ordinal, One-Hot), нормализация `MinMaxScaler` и стандартизация `StandardScaler`, визуализация 300 DPI (`matplotlib`, `seaborn`). | [ЛР/ЛР2](ЛР/ЛР2) | <kbd>Выполнено</kbd> |
| **ЛР03** | **Алгоритм градиентного спуска** | Линейная регрессия с нуля: пакетный градиентный спуск (BGD), стохастический градиентный спуск (SGD) с адаптивным затуханием шага $\eta_k = \frac{\eta_0}{1 + \alpha k}$, исследование гиперпараметра скорости обучения $\eta \in [0.0005, 0.25]$, реализация L1-регуляризации Lasso через оператор мягкого порога (Soft-Thresholding, четный вариант 2), L2-регуляризация Ridge (Weight Decay), эталонное сопоставление со `scikit-learn`. | [ЛР/ЛР3](ЛР/ЛР3) | <kbd>Выполнено</kbd> |
| **ЛР04** | **Классификация** | Бинарная классификация на `Healthy Meal Plan Dataset` (500 объектов, дисбаланс 90.6% / 9.4%): стратифицированное разбиение 80/20 и `StandardScaler` строго на `Train`, обучение `LogisticRegression`, `SVC` (Linear и RBF ядро, `ROC-AUC = 0.9292`, `PR-AUC = 0.6523`) и `DecisionTreeClassifier` (`CART`), анализ метрик Accuracy, Precision, Recall, $F_1$, ROC/PR-кривых и матриц ошибок. | [ЛР/ЛР4](ЛР/ЛР4) | <kbd>Выполнено</kbd> |
| **ЛР05** | **Деревья решений** | Реализация алгоритма CART с нуля на NumPy (`DecisionTreeClassifierCustom`): критерий Джини ($Gini$), прирост информации ($Information\ Gain$), критерии останова (`max_depth`, `min_samples_leaf`, `min_samples_split`), исследование переобучения и 100.0% совпадение предсказаний с `sklearn.tree.DecisionTreeClassifier` на `make_classification` и `Healthy Meal Plan Dataset`, визуализация дерева и 2D-границ. | [ЛР/ЛР5](ЛР/ЛР5) | <kbd>Выполнено</kbd> |
| **ЛР06** | **Ансамблевые модели** | Вариант № 2 (четный — Случайный лес / `RandomForestRegressor`) на `StudentPerformanceFactors.csv` (6607 строк): очистка `Exam_Score = 101 -> 100`, защита от утечки данных, контраст дисперсии с `DecisionTreeRegressor` (`Test R² = 0.1881` → `0.6674`), проверка инвариантности к `StandardScaler`, кривые `n_estimators`/`max_depth`/`max_features`, подбор через 5-фолдный `GridSearchCV` (`Test R² = 0.7015`, `MAE = 0.9933`, `OOB R² = 0.6425`), интерпретация важности признаков (`MDI` и `Permutation Importance`). | [ЛР/ЛР6](ЛР/ЛР6) | <kbd>Выполнено</kbd> |
| **ЛР07** | **Кластеризация и понижение размерности** | Обучение без учителя на `penguins.csv` (344 наблюдения без метки вида; 332 после очистки скрытого пропуска `'.'` и выбросов): `StandardScaler`, `PCA` (`84.97%` дисперсии на 2 ГК, `94.61%` на 3 ГК) и `t-SNE`, модели `K-Means`, собственная реализация `Fuzzy C-Means` на NumPy, иерархическая кластеризация (`ward`, `complete`, `average`, `single`) и `DBSCAN`, выбор $k=6$ (`Silhouette = 0.5267`, `DB = 0.7137`, `CH = 435.87`), межмодельный консенсус (`ARI`, $V$-мера) и интерпретация 6 кластеров (`3 вида × 2 пола`). | [ЛР/ЛР7](ЛР/ЛР7) | <kbd>Выполнено</kbd> |
| **ЛР08** | **Сверточные нейронные сети** | Часть 1: классификация `CIFAR-10` (60 000 изображений $32\times 32$) в `TensorFlow`/`Keras`, сравнение базовой CNN (`70.44%` Test Acc) и улучшенной 4-сверточной CNN с `BatchNormalization`, `Dropout` и `ReduceLROnPlateau` (`79.89%` Test Acc, `Macro F1 = 0.7951`), визуализация 32 фильтров `conv1` и карт активации, план переноса на `MNIST`/`CIFAR-100`/`ImageNet`. Часть 2: реализация с нуля на NumPy `AdamW` и `AMSGrad`, сверка с `Adam` и `Keras 3` (точность $\sim 10^{-7}$). | [ЛР/ЛР8](ЛР/ЛР8) | <kbd>Выполнено</kbd> |
| **ЛР09** | **Генеративно-состязательные нейронные сети** | Генерация рукописных цифр MNIST ($32\times 32$, нормировка $[-1, 1]$ под `tanh`) в `TensorFlow`/`Keras`: архитектура `DCGAN` (`Conv2DTranspose`, `BatchNormalization`, `LeakyReLU`, `Dropout`), обучение через два `tf.GradientTape` с `Adam(2e-4, beta_1=0.5)`, оценка `FID` (`345.94 -> 40.87`) и `Inception Score` (`1.18 -> 5.52`) на CNN-оценщике MNIST, эксперименты по архитектуре, 5 функциям потерь (`BCE`, `LSGAN`, `WGAN-clip`, `WGAN-GP` с `FID = 66.49`, `Hinge`), гиперпараметрам (`latent_dim`, `batch_size`, `TTUR`, `G:D`) и латентная интерполяция. | [ЛР/ЛР9](ЛР/ЛР9) | <kbd>Выполнено</kbd> |

---

## 📚 Лекционный материал и теоретическая база

В директории [Материал/](Материал/) собраны официальные лекционные презентации кафедры и интерактивные блокноты Jupyter Notebook с эталонными примерами:

```text
Материал/
├── 00 Введение
├── 01 Встроенные типы данных Python и операции с ними
├── 02 Функции Python
├── 03 ООП в Python
├── 04 Python Numpy, Pandas
├── 05 Matplotlib, EDA
├── 06 Обзор алгоритмов обработки данных
├── 07 Алгоритм линейной регрессии. Градиентный спуск
├── 08 Линейная регрессия. Классификация
├── 09 Деревья принятия решений
├── 10 Ансамблевые модели
├── 11 Методы кластеризации
├── 12 Pipeline
├── 13 Введение в нейросети
├── 14 Сверточные сети
├── 15 Рекуррентные нейронные сети
└── Примеры кода из лекций/
    ├── 1 Python/              # Практика по ООП, Numpy, Pandas, Seaborn
    ├── 2 EDA/                 # Блокноты анализа пропусков и датасеты
    ├── 3 Linear regression/   # Реализация линейной и логистической регрессии
    ├── 4 Деревья решений/     # Классификация деревом решений
    └── 6 Нейросети/           # Keras, функции активации, Backprop, Optimizers
```

---

## 🏗️ Структура репозитория

Каждая лабораторная работа организована по единому строгому академическому стандарту:

```text
ММО/
├── .gitignore                         # Глобальные правила игнорирования временных файлов
├── README.md                          # Главный обзорный документ курса
├── Материал/                          # Презентации лекций и учебные Jupyter-ноутбуки
└── ЛР/
    ├── ЛР1/                           # Основы Python (part1.py, part2.py, part3.py)
    ├── ЛР2/                           # Разведочный анализ данных (EDA)
    ├── ЛР3/                           # Алгоритм градиентного спуска (lab03_gradient_descent.ipynb)
    ├── ЛР4/                           # Классификация (lab04_classification.ipynb)
    ├── ЛР5/                           # Деревья решений (lab05_decision_trees.ipynb)
    ├── ЛР6/                           # Ансамблевые модели (lab06_random_forest.ipynb)
    ├── ЛР7/                           # Кластеризация и понижение размерности (lab07_clustering.ipynb)
    ├── ЛР8/                           # Сверточные нейронные сети (lab08_cnn.ipynb)
    └── ЛР9/                           # Генеративно-состязательные нейронные сети (lab09_gan.ipynb)
        ├── Задание/                   # Официальная методичка кафедры ПОИТ и исходные датасеты
        ├── Решение/                   # Выполненный Jupyter Notebook, README.md, images/ и results/
        └── Отчет/
            └── Отчет_Overleaf/        # LaTeX (СТП 01-2017), PDF, 2000px RGB графики и Отчет_Overleaf.zip
```

---

## 🛠️ Стек технологий

- **Язык программирования:** Python 3.12+
- **Математические вычисления и анализ данных:** NumPy, SciPy, Pandas
- **Машинное обучение:** Scikit-Learn
- **Графическая визуализация:** Matplotlib, Seaborn
- **Глубокое обучение:** PyTorch / TensorFlow / Keras
- **Верстка отчетов:** LaTeX (pdfLaTeX, `tempora`, `geometry`, `fvextra`), Overleaf
- **Контроль версий:** Git, GitHub

---

## 🚀 Инструкция по установке и локальному запуску

### 1. Клонирование репозитория:
```bash
git clone https://github.com/Lexya06/MMO.git
cd MMO
```

### 2. Создание и активация виртуального окружения Python:
```bash
python -m venv .venv

# Для Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Для Linux/macOS:
source .venv/bin/activate
```

### 3. Установка зависимостей:
```bash
pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter

# Для ЛР8 и ЛР9 (Deep Learning):
pip install tensorflow
```

### 4. Запуск лабораторных работ:

#### Лабораторная работа №1 (скрипты Python):
```bash
cd "ЛР/ЛР1/Решение"
python part1.py   # Базовые структуры
python part2.py   # Функции и исключения
python part3.py   # ООП
```

#### Лабораторная работа №2 (модульный пайплайн EDA):
```bash
cd "ЛР/ЛР2/Решение"
python solution.py
```

#### Лабораторные работы №3–№9 (интерактивные Jupyter Notebook):
Откройте соответствующий `.ipynb` в папке `ЛР/ЛР{N}/Решение/` в VS Code или JupyterLab и нажмите **Run All** («Выполнить все»):
```bash
jupyter lab "ЛР/ЛР6/Решение/lab06_random_forest.ipynb"
```

---

## 👤 Автор

- **Алексейчик Яна Николаевна**
- Студентка 4 курса ФКСиС БГУИР, гр. 351002
- GitHub: [@Lexya06](https://github.com/Lexya06)

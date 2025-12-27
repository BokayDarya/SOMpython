import numpy as np
from sklearn import datasets


def _normalize_01(X):
    """
    Нормализует данные линейно в диапазон [0, 1] по каждому признаку.

    Args:
        X (np.ndarray): Входной массив формы (N, D).

    Returns:
        np.ndarray: Нормализованный массив той же формы.
    """
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    spans = maxs - mins
    spans[spans == 0] = 1.0  # избегаем деления на ноль
    return (X - mins) / spans


def generate_data(n_samples=1000, kind='blobs', n_classes=4, noise=None, random_state=None):
    """
    Генерирует синтетические 2D-данные с гарантированным количеством образцов и классов.

    Поддерживаемые типы:
        - 'blobs': гауссовы кластеры
        - 'moons': два полумесяца (повёрнутые и масштабированные)
        - 'circles': концентрические окружности

    Args:
        n_samples (int): Общее количество точек.
        kind (str): Тип данных ('blobs', 'moons', 'circles').
        n_classes (int): Количество классов.
        noise (float, optional): Уровень шума. Если None - подбирается случайно.
        random_state (int, optional): Seed для воспроизводимости.

    Returns:
        tuple[np.ndarray, np.ndarray]: Нормализованные данные X и метки y.
    """
    if random_state is not None:
        rng = np.random.RandomState(random_state)
    else:
        rng = np.random.RandomState()

    X_parts = []
    y_parts = []
    samples_per_class = n_samples // n_classes
    extra = n_samples % n_classes

    for cl in range(n_classes):
        n = samples_per_class + (1 if cl < extra else 0)
        if n <= 0:
            continue

        center = rng.uniform(-4.0, 4.0, size=2)
        scale = rng.uniform(0.5, 2.5)
        angle = rng.uniform(0, 2 * np.pi)

        if kind == 'blobs':
            std = 0.08 + rng.uniform(0.0, 0.25) if noise is None else float(noise)
            X_cl = rng.normal(loc=center, scale=std, size=(n, 2))
        elif kind == 'moons':
            noise_val = 0.05 + rng.uniform(0.0, 0.12) if noise is None else float(noise)
            X_temp, _ = datasets.make_moons(n_samples=max(2 * n, 100), noise=noise_val)
            idx = rng.choice(len(X_temp), size=n, replace=False)
            X_cl = X_temp[idx]
            rot = np.array([[np.cos(angle), -np.sin(angle)],
                            [np.sin(angle), np.cos(angle)]])
            X_cl = (X_cl - X_cl.mean(axis=0)) * scale @ rot.T + center
        elif kind == 'circles':
            noise_val = 0.03 + rng.uniform(0.0, 0.08) if noise is None else float(noise)
            factor = rng.uniform(0.3, 0.9)
            X_temp, temp_labels = datasets.make_circles(n_samples=max(2 * n, 100), noise=noise_val, factor=factor)
            X_outer = X_temp[temp_labels == (cl % 2)]
            if len(X_outer) < n:
                X_outer = np.tile(X_outer, (n // len(X_outer) + 1, 1))[:n]
            idx = rng.choice(len(X_outer), size=n, replace=False)
            X_cl = X_outer[idx]
            rot = np.array([[np.cos(angle), -np.sin(angle)],
                            [np.sin(angle), np.cos(angle)]])
            X_cl = (X_cl - X_cl.mean(axis=0)) * scale @ rot.T + center
        else:
            raise ValueError(f"Неизвестный тип данных: {kind}")

        X_parts.append(X_cl)
        y_parts.append(np.full(n, cl))

    X = np.vstack(X_parts)
    y = np.hstack(y_parts)

    if len(X) < n_samples:
        missing = n_samples - len(X)
        X_extra = rng.uniform(0, 1, size=(missing, 2))
        y_extra = rng.integers(0, n_classes, size=missing)
        X = np.vstack([X, X_extra])
        y = np.hstack([y, y_extra])

    X = _normalize_01(X)
    return X, y.astype(int)


def generate_synthetic_data(n_samples=1000, dataset_type='blobs', n_classes=5):
    """
    Обёртка для генерации данных без указания random_state.

    Args:
        n_samples (int): Количество точек.
        dataset_type (str): Тип данных ('blobs', 'moons', 'circles').
        n_classes (int): Количество классов.

    Returns:
        tuple[np.ndarray, np.ndarray]: Нормализованные данные и метки.
    """
    return generate_data(n_samples=n_samples, kind=dataset_type, n_classes=n_classes, random_state=None)
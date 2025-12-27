import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# === Глобальные стили для классов ===
CLASS_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf"
]
CLASS_MARKERS = ["o", "s", "^", "*", "D", "P", "X", ">", "<", "v"]


def get_style_for_label(label):
    """
    Возвращает цвет и маркер для визуализации точек заданного класса.

    Args:
        label (int): Метка класса.

    Returns:
        tuple[str, str]: Цвет в HEX и маркер matplotlib.
    """
    return CLASS_COLORS[label % len(CLASS_COLORS)], CLASS_MARKERS[label % len(CLASS_MARKERS)]


def plot_kohonen(ax, som, X, labels, title="Сеть Кохонена"):
    """
    Отображает исходные данные и нейроны SOM в совместном пространстве.

    Args:
        ax (matplotlib.axes.Axes): Ось для рисования.
        som (SOM): Обучаемая SOM-сеть.
        X (np.ndarray): Исходные данные (N, D).
        labels (np.ndarray): Метки классов (N,).
        title (str): Заголовок графика.
    """
    ax.clear()
    Wflat = som.get_weights_flat()
    coords = Wflat[:, :2] if Wflat.shape[1] >= 2 else np.hstack([Wflat, np.zeros((Wflat.shape[0], 2 - Wflat.shape[1]))])

    # Отображение исходных данных
    if labels is not None:
        for lab in np.unique(labels):
            mask = labels == lab
            c, m = get_style_for_label(int(lab))
            ax.scatter(X[mask, 0], X[mask, 1], s=26, alpha=0.75, color=c, marker=m, label=f"class {lab}", zorder=1)
    else:
        ax.scatter(X[:, 0], X[:, 1], s=18, alpha=0.6, color="gray", label="data", zorder=1)

    # Сетка связей между нейронами
    try:
        grid_coords = coords.reshape(som.rows, som.cols, -1)
        for i in range(som.rows):
            ax.plot(grid_coords[i, :, 0], grid_coords[i, :, 1], '-', color='black', linewidth=0.8, zorder=2)
        for j in range(som.cols):
            ax.plot(grid_coords[:, j, 0], grid_coords[:, j, 1], '-', color='black', linewidth=0.8, zorder=2)
    except Exception:
        pass

    # Нейроны SOM
    ax.scatter(coords[:, 0], coords[:, 1], s=70, facecolor='red', edgecolors='none', zorder=3, label='neurons')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.grid(True, alpha=0.2)
    ax.legend(loc='upper right', fontsize='small')


def create_color_map_from_weights(weights_flat, rows, cols, X, labels):
    """
    Создаёт цветовую карту для нейронов SOM на основе близости их весов к центрам классов.
    Используется softmax-взвешивание с температурой T=0.1 для резких, но плавных переходов.

    Args:
        weights_flat (np.ndarray): Веса нейронов (rows*cols, dim).
        rows (int): Количество строк в SOM.
        cols (int): Количество столбцов в SOM.
        X (np.ndarray): Исходные данные.
        labels (np.ndarray): Метки классов.

    Returns:
        np.ndarray: Массив цветов (rows, cols, 3) в RGB.
    """
    W = weights_flat.reshape(rows, cols, -1)
    colors = np.zeros((rows, cols, 3))
    unique_classes = np.unique(labels)
    class_centers = {cls: np.mean(X[labels == cls], axis=0) for cls in unique_classes}

    T = 0.1
    for i in range(rows):
        for j in range(cols):
            neuron_weights = W[i, j]
            dists = np.array([np.linalg.norm(neuron_weights - class_centers[cls]) for cls in unique_classes])
            weights_softmax = np.exp(-dists / T)
            weights_softmax /= np.sum(weights_softmax)

            color_mix = np.zeros(3)
            for w, cls in zip(weights_softmax, unique_classes):
                color_rgb = mcolors.to_rgb(CLASS_COLORS[cls % len(CLASS_COLORS)])
                color_mix += w * np.array(color_rgb)
            colors[i, j] = color_mix

    return colors


def plot_color_map(ax, som, X=None, labels=None, title="Карта цветов весов"):
    """
    Отображает цветовую карту нейронов SOM, где цвет отражает доминирующий класс.

    Args:
        ax (matplotlib.axes.Axes): Ось для рисования.
        som (SOM): Обучаемая SOM-сеть.
        X (np.ndarray, optional): Исходные данные.
        labels (np.ndarray, optional): Метки классов.
        title (str): Заголовок графика.
    """
    ax.clear()
    if X is None or labels is None:
        colors = np.full((som.rows, som.cols, 3), [0.9, 0.9, 0.9])
    else:
        W = som.get_weights_flat()
        colors = create_color_map_from_weights(W, som.rows, som.cols, X, labels)

    ax.imshow(colors, origin='lower', aspect='equal')
    ax.set_title(title)
    ax.set_xlabel("Столбец →")
    ax.set_ylabel("Строка →")


def plot_class_map(ax, som, X, labels, title="Кластеризация нейронов"):
    """
    Отображает, какой класс чаще всего попадает в каждый нейрон (BMU).
    Нейроны без активации окрашиваются серым.

    Args:
        ax (matplotlib.axes.Axes): Ось для рисования.
        som (SOM): Обученная SOM-сеть.
        X (np.ndarray): Исходные данные.
        labels (np.ndarray): Метки классов.
        title (str): Заголовок графика.
    """
    ax.clear()
    if som is None or X is None or labels is None:
        ax.text(0.5, 0.5, "Ожидание инициализации...", ha='center', va='center',
                fontsize=14, color='gray', transform=ax.transAxes)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        return

    rows, cols = som.rows, som.cols
    class_hits = np.full((rows, cols), -1, dtype=int)
    hit_counts = np.zeros((rows, cols), dtype=int)

    for x, label in zip(X, labels):
        bmu = som.find_bmu(x)
        r, c = bmu.row, bmu.col
        hit_counts[r, c] += 1
        class_hits[r, c] = int(label)

    color_grid = np.zeros((rows, cols, 3))
    for i in range(rows):
        for j in range(cols):
            if hit_counts[i, j] == 0:
                color_grid[i, j] = [0.93, 0.93, 0.93]  # неактивный нейрон
            else:
                label = class_hits[i, j]
                color = mcolors.to_rgb(CLASS_COLORS[label % len(CLASS_COLORS)])
                intensity = min(1.0, np.log1p(hit_counts[i, j]) / np.log1p(100))
                color_grid[i, j] = [c * intensity + 0.9 * (1 - intensity) for c in color]

    ax.imshow(color_grid, origin='lower', aspect='equal', interpolation='nearest')

    # Чёткая сетка
    for i in range(rows + 1):
        ax.axhline(i - 0.5, color='white', linewidth=0.8, alpha=0.8)
    for j in range(cols + 1):
        ax.axvline(j - 0.5, color='white', linewidth=0.8, alpha=0.8)

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_qe(ax, som, title="Ошибка квантования (QE)"):
    """
    Отображает график ошибки квантования по эпохам обучения.

    Args:
        ax (matplotlib.axes.Axes): Ось для рисования.
        som (SOM): Обучаемая SOM-сеть.
        title (str): Заголовок графика.
    """
    ax.clear()
    qe_history = getattr(som, 'qe_history_epoch', [])
    if len(qe_history) == 0:
        ax.text(0.5, 0.5, "QE будет доступен после первой эпохи", ha='center', va='center')
    else:
        ax.plot(range(1, len(qe_history) + 1), qe_history, '-o', linewidth=2)
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("QE")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0.0)


def plot_u_matrix(ax, som, title="U-Matrix"):
    """
    Визуализирует U-Matrix - среднее расстояние от каждого нейрона до его соседей.
    Чем светлее область - тем больше различие между нейронами (граница кластера).

    Args:
        ax (matplotlib.axes.Axes): Ось для рисования.
        som (SOM): Обучаемая SOM-сеть.
        title (str): Заголовок графика.
    """
    ax.clear()
    W = som.get_weights_flat().reshape(som.rows, som.cols, -1)
    u_matrix = np.zeros((som.rows, som.cols))

    for i in range(som.rows):
        for j in range(som.cols):
            neighbors = []
            if i > 0: neighbors.append(W[i-1, j])
            if i < som.rows-1: neighbors.append(W[i+1, j])
            if j > 0: neighbors.append(W[i, j-1])
            if j < som.cols-1: neighbors.append(W[i, j+1])
            if neighbors:
                dists = [np.linalg.norm(W[i, j] - n) for n in neighbors]
                u_matrix[i, j] = np.mean(dists)

    im = ax.imshow(u_matrix, cmap='bone_r', origin='lower', aspect='equal')
    plt.colorbar(im, ax=ax, label='Среднее расстояние до соседей')
    ax.set_title(title)
    ax.set_xlabel("Колонка")
    ax.set_ylabel("Строка")

    # Сетка по границам нейронов
    for i in range(som.rows + 1):
        ax.axhline(i - 0.5, color='white', alpha=0.3, linewidth=0.5)
    for j in range(som.cols + 1):
        ax.axvline(j - 0.5, color='white', alpha=0.3, linewidth=0.5)
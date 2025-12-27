import numpy as np
from sklearn.decomposition import PCA


class Neuron:
    """Нейрон SOM с фиксированными координатами и обучаемыми весами."""

    def __init__(self, row, col, dim, rng):
        """
        Инициализирует нейрон.

        Args:
            row (int): Номер строки в сетке SOM.
            col (int): Номер столбца в сетке SOM.
            dim (int): Размерность входного пространства.
            rng (np.random.Generator): Генератор случайных чисел.
        """
        self.row = row
        self.col = col
        self.weights = rng.uniform(0.0, 1.0, size=(dim,))


class SOM:
    """
    Self-Organizing Map (Карта Кохонена) - нелинейная методика снижения размерности
    с сохранением топологической структуры данных.
    """

    def __init__(self, rows, cols, dim, learning_rate=0.5, rng_seed=None):
        """
        Инициализирует SOM заданного размера.

        Args:
            rows (int): Количество строк в сетке нейронов.
            cols (int): Количество столбцов в сетке нейронов.
            dim (int): Размерность входных векторов.
            learning_rate (float): Начальный коэффициент обучения.
            rng_seed (int, optional): Seed для инициализации генератора весов.
        """
        if rows <= 0 or cols <= 0 or dim <= 0:
            raise ValueError("Размеры SOM должны быть положительными")
        self.rows = int(rows)
        self.cols = int(cols)
        self.dim = int(dim)
        self.learning_rate = float(learning_rate)
        self.rng = np.random.default_rng(rng_seed)

        self.grid = np.empty((self.rows, self.cols), dtype=object)
        for r in range(self.rows):
            for c in range(self.cols):
                self.grid[r, c] = Neuron(r, c, self.dim, self.rng)

        self.activation_counts = np.zeros((self.rows, self.cols), dtype=float)
        self.qe_history_epoch = []

    def set_weights_from_pca(self, X):
        """
        Инициализирует веса нейронов по результатам PCA над данными X.

        Args:
            X (np.ndarray): Данные формы (N, dim).
        """
        pca = PCA(n_components=2)
        pca.fit(X)
        mean = pca.mean_
        components = pca.components_  # (2, dim)
        explained_var = pca.explained_variance_
        scale = np.sqrt(explained_var) * 3

        pos_x = np.linspace(0, 1, self.cols)
        pos_y = np.linspace(0, 1, self.rows)
        xx, yy = np.meshgrid(pos_x, pos_y)
        grid_pos = np.stack([xx.flatten(), yy.flatten()], axis=1)
        grid_pos_centered = grid_pos - 0.5
        scale_mat = np.diag(scale)
        offsets = grid_pos_centered @ scale_mat
        weights = mean + offsets @ components
        self.set_weights_flat(weights)

    def get_weights_flat(self):
        """
        Возвращает веса всех нейронов в виде массива (rows*cols, dim).

        Returns:
            np.ndarray: Плоский массив весов.
        """
        W = np.zeros((self.rows * self.cols, self.dim), dtype=float)
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                W[idx] = self.grid[r, c].weights
                idx += 1
        return W

    def set_weights_flat(self, flat):
        """
        Устанавливает веса из плоского массива.

        Args:
            flat (np.ndarray): Массив формы (rows*cols, dim).
        """
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                self.grid[r, c].weights[:] = flat[idx]
                idx += 1

    def find_bmu(self, x):
        """
        Находит BMU - нейрон с минимальным расстоянием до вектора x.

        Args:
            x (np.ndarray): Входной вектор.

        Returns:
            Neuron: Наиболее близкий нейрон.
        """
        W = self.get_weights_flat()
        diff = W - x
        dists = np.sum(diff * diff, axis=1)
        idx = np.argmin(dists)
        r = idx // self.cols
        c = idx % self.cols
        return self.grid[r, c]

    def find_two_bmus(self, x):
        """
        Находит два ближайших нейрона к вектору x.

        Args:
            x (np.ndarray): Входной вектор.

        Returns:
            tuple[Neuron, Neuron]: Ближайший и второй по близости нейрон.
        """
        best1 = best2 = None
        d1 = d2 = np.inf
        for r in range(self.rows):
            for c in range(self.cols):
                w = self.grid[r, c].weights
                d = np.sum((w - x) ** 2)
                if d < d1:
                    d2, best2 = d1, best1
                    d1, best1 = d, self.grid[r, c]
                elif d < d2:
                    d2, best2 = d, self.grid[r, c]
        return best1, best2

    def compute_quantization_error(self, data):
        """
        Вычисляет среднюю ошибку квантования (QE) для набора данных.

        Args:
            data (np.ndarray): Данные формы (N, dim).

        Returns:
            float: Средняя евклидова ошибка квантования.
        """
        W = self.get_weights_flat()
        diff = data[:, None, :] - W[None, :, :]
        dist = np.sum(diff * diff, axis=2)
        min_dist = np.min(dist, axis=1)
        return float(np.mean(np.sqrt(min_dist)))
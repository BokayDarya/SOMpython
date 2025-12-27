import numpy as np
from collections import defaultdict
import math


def calculate_topographic_error(som, data):
    """
    Вычисляет топографическую ошибку (TE) - долю точек,
    для которых два ближайших нейрона **не являются соседями** на сетке SOM.

    Нейроны считаются соседями, если евклидово расстояние между их позициями <= 1.5.

    Args:
        som (SOM): Обученная SOM-сеть.
        data (np.ndarray): Данные формы (N, D).

    Returns:
        float: Значение TE в диапазоне [0, 1].
    """
    if len(data) == 0:
        return 0.0
    errors = 0
    for x in data:
        b1, b2 = som.find_two_bmus(x)
        d = math.sqrt((b1.row - b2.row) ** 2 + (b1.col - b2.col) ** 2)
        if d > 1.5:
            errors += 1
    return errors / len(data)


def calculate_average_neuron_distance(som):
    """
    Вычисляет среднее евклидово расстояние между весами соседних нейронов
    (по вертикали и горизонтали в сетке).

    Args:
        som (SOM): SOM-сеть.

    Returns:
        float: Среднее расстояние. 0.0, если нет соседних пар.
    """
    rows, cols = som.rows, som.cols
    W = som.get_weights_flat()
    total = 0.0
    count = 0

    def weight_at(i, j):
        return W[i * cols + j]

    for i in range(rows):
        for j in range(cols):
            if i + 1 < rows:
                total += np.linalg.norm(weight_at(i, j) - weight_at(i + 1, j))
                count += 1
            if j + 1 < cols:
                total += np.linalg.norm(weight_at(i, j) - weight_at(i, j + 1))
                count += 1
    return total / count if count > 0 else 0.0


def calculate_neuron_weight_variance(som):
    """
    Вычисляет дисперсию всех весов всех нейронов (мера разброса весов).

    Args:
        som (SOM): SOM-сеть.

    Returns:
        float: Дисперсия весов.
    """
    flat_weights = som.get_weights_flat().ravel()
    if flat_weights.size == 0:
        return 0.0
    return float(np.var(flat_weights))


def calculate_average_neuron_activation(som):
    """
    Вычисляет среднюю активацию нейронов за всё обучение.

    Args:
        som (SOM): SOM-сеть с заполненным полем activation_counts.

    Returns:
        float: Среднее значение счётчиков активации.
    """
    return float(np.mean(som.activation_counts))


def calculate_silhouette_coefficient(som, data):
    """
    Вычисляет средний коэффициент силуэта на основе кластеров,
    определяемых BMU (каждый нейрон - потенциальный кластер).

    Если кластеров < 2 или кластеры вырождены - возвращает 0.0.

    Args:
        som (SOM): Обученная SOM.
        data (np.ndarray): Исходные данные.

    Returns:
        float: Silhouette Score в диапазоне [-1, 1].
    """
    clusters = defaultdict(list)
    bmu_ids = []

    for x in data:
        bmu = som.find_bmu(x)
        key = id(bmu)
        clusters[key].append(x)
        bmu_ids.append(key)

    unique_clusters = list(clusters.values())
    if len(unique_clusters) < 2:
        return 0.0

    total_score = 0.0
    valid_count = 0

    for i, x in enumerate(data):
        own_key = bmu_ids[i]
        own_cluster = clusters[own_key]
        if len(own_cluster) <= 1:
            continue

        # Внутрикластерное расстояние a(i)
        a_i = np.mean([np.linalg.norm(x - y) for y in own_cluster if not np.array_equal(x, y)])

        # Ближайшее межкластерное расстояние b(i)
        b_i = float('inf')
        for other_cluster in unique_clusters:
            if other_cluster is own_cluster or len(other_cluster) == 0:
                continue
            dist_to_other = np.mean([np.linalg.norm(x - y) for y in other_cluster])
            if dist_to_other < b_i:
                b_i = dist_to_other

        if b_i == float('inf'):
            continue

        silhouette = (b_i - a_i) / max(a_i, b_i)
        total_score += silhouette
        valid_count += 1

    return total_score / valid_count if valid_count > 0 else 0.0


def calculate_quality_metrics(som, data):
    """
    Вычисляет комплекс метрик качества обучения SOM.

    Args:
        som (SOM): Обученная сеть.
        data (np.ndarray): Исходные данные.

    Returns:
        dict: Словарь с ключами:
            - 'qe': ошибка квантования
            - 'te': топографическая ошибка
            - 'avg_dist': среднее расстояние между соседними нейронами
            - 'var': дисперсия весов
            - 'avg_act': средняя активация
            - 'sil': silhouette score
            - 'assessment': текстовая оценка ("ОТЛИЧНО", "ХОРОШО", "ПРИЕМЛЕМО")
    """
    qe = som.compute_quantization_error(data)
    te = calculate_topographic_error(som, data)
    avg_dist = calculate_average_neuron_distance(som)
    var = calculate_neuron_weight_variance(som)
    avg_act = calculate_average_neuron_activation(som)
    sil = calculate_silhouette_coefficient(som, data)

    if qe < 0.01 and te < 0.1:
        assessment = "ОТЛИЧНО"
    elif qe < 0.02 and te < 0.2:
        assessment = "ХОРОШО"
    else:
        assessment = "ПРИЕМЛЕМО"

    return {
        "qe": qe,
        "te": te,
        "avg_dist": avg_dist,
        "var": var,
        "avg_act": avg_act,
        "sil": sil,
        "assessment": assessment
    }
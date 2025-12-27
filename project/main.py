import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from som_model import SOM
from data_generator import generate_data
from visualization import plot_kohonen, plot_color_map, plot_qe, plot_u_matrix
from metrics import calculate_quality_metrics


class MainApp:
    """Главное окно приложения для визуализации и анализа обучения SOM."""

    def __init__(self, root):
        """Инициализирует главное окно и все компоненты GUI."""
        self.root = root
        root.title("SOM Visualizer")
        root.geometry("1400x900")
        root.minsize(1150, 700)
        root.protocol("WM_DELETE_WINDOW", self.on_window_close)

        # Состояние данных и модели
        self.som = None
        self.X = None
        self.labels = None

        # Управление обучением
        self.thread = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.training_running = False

        # Текущий прогресс
        self.current_epoch = 0
        self.current_step = 0
        self.total_epochs = 0

        # Режим визуализации
        self.animation_mode = tk.StringVar(value="moderate")

        self._build_ui()
        self._layout_ui()

    def _build_ui(self):
        """Создаёт и компонует все элементы пользовательского интерфейса."""
        main_container = ttk.Frame(self.root)
        main_container.pack(fill="both", expand=True)

        # Левая панель с прокруткой
        canvas = tk.Canvas(main_container, width=400)
        scrollbar = ttk.Scrollbar(main_container, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        self.scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        self.left = ttk.Frame(self.scrollable_frame, padding=15)
        self.left.pack(fill="y")

        # Выбор типа данных
        ttk.Label(self.left, text="Данные", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        frm_mode = ttk.Frame(self.left)
        frm_mode.pack(fill="x", pady=4)
        self.mode_var = tk.StringVar(value="generate")
        ttk.Radiobutton(frm_mode, text="Генерация", variable=self.mode_var, value="generate",
                        command=self._toggle_data_fields).pack(side="left", padx=8)
        ttk.Radiobutton(frm_mode, text="Готовые", variable=self.mode_var, value="real",
                        command=self._toggle_data_fields).pack(side="left")

        self.data_fields_frame = ttk.Frame(self.left)
        self.data_fields_frame.pack(fill="x", pady=6)

        # Параметры генерации
        self.frm_gen = ttk.Frame(self.data_fields_frame)
        row = ttk.Frame(self.frm_gen)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Тип:").pack(side="left")
        self.kind_cb = ttk.Combobox(row, values=["blobs", "moons", "circles"], state="readonly", width=10)
        self.kind_cb.set("moons")
        self.kind_cb.pack(side="left", padx=6)

        row = ttk.Frame(self.frm_gen)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Образцов:").pack(side="left")
        self.samples_var = tk.IntVar(value=1200)
        ttk.Entry(row, textvariable=self.samples_var, width=10).pack(side="left", padx=6)

        row = ttk.Frame(self.frm_gen)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Классов:").pack(side="left")
        self.classes_var = tk.IntVar(value=5)
        ttk.Entry(row, textvariable=self.classes_var, width=10).pack(side="left", padx=6)

        # Готовые датасеты
        self.frm_real = ttk.Frame(self.data_fields_frame)
        row = ttk.Frame(self.frm_real)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Датасет:").pack(side="left")
        self.real_cb = ttk.Combobox(row, values=["iris", "wine", "breast_cancer"], state="readonly", width=15)
        self.real_cb.set("iris")
        self.real_cb.pack(side="left", padx=6)

        self._toggle_data_fields()

        ttk.Button(self.left, text="Загрузить данные", command=self.on_generate).pack(fill="x", pady=12)
        ttk.Separator(self.left, orient="horizontal").pack(fill="x", pady=12)

        # Параметры SOM
        ttk.Label(self.left, text="Параметры SOM", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        frm = ttk.Frame(self.left)
        frm.pack(fill="x")
        self.rows_var = tk.IntVar(value=16)
        self.cols_var = tk.IntVar(value=16)
        self.lr_var = tk.DoubleVar(value=0.5)
        self.epochs_var = tk.IntVar(value=30)

        for i, (txt, var) in enumerate([
            ("Rows:", self.rows_var),
            ("Cols:", self.cols_var),
            ("LR:", self.lr_var),
            ("Эпохи:", self.epochs_var)
        ]):
            ttk.Label(frm, text=txt).grid(row=i, column=0, sticky="w", pady=4, padx=(0, 10))
            ttk.Entry(frm, textvariable=var, width=10).grid(row=i, column=1, pady=4)

        ttk.Label(frm, text="Init:").grid(row=4, column=0, sticky="w", pady=4, padx=(0, 10))
        self.init_cb = ttk.Combobox(frm, values=["random", "pca"], state="readonly", width=10)
        self.init_cb.set("pca")
        self.init_cb.grid(row=4, column=1, pady=4)

        ttk.Button(self.left, text="Инициализировать SOM", command=self.on_init).pack(fill="x", pady=12)
        ttk.Separator(self.left, orient="horizontal").pack(fill="x", pady=12)

        # Режим анимации
        ttk.Label(self.left, text="Режим анимации", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        anim_frame = ttk.LabelFrame(self.left, text=" Обновление графиков ")
        anim_frame.pack(fill="x", pady=10)
        ttk.Radiobutton(anim_frame, text="По каждому образцу (плавно)", variable=self.animation_mode,
                        value="per_sample").pack(anchor="w", padx=15, pady=4)
        ttk.Radiobutton(anim_frame, text="Редко (~30 раз за эпоху)", variable=self.animation_mode,
                        value="moderate").pack(anchor="w", padx=15, pady=4)
        ttk.Radiobutton(anim_frame, text="Только по эпохам (быстро)", variable=self.animation_mode,
                        value="per_epoch").pack(anchor="w", padx=15, pady=4)

        ttk.Separator(self.left, orient="horizontal").pack(fill="x", pady=12)

        # Управление обучением
        ttk.Label(self.left, text="Обучение", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Button(self.left, text="СТАРТ", style="Accent.TButton", command=self.on_start).pack(fill="x", pady=8)
        self.pause_btn = ttk.Button(self.left, text="Пауза", command=self.on_pause_resume)
        self.pause_btn.pack(fill="x", pady=5)
        ttk.Button(self.left, text="Стоп", command=self.on_stop).pack(fill="x", pady=5)

        self.status_lbl = ttk.Label(self.left, text="Готов к работе", foreground="gray", font=("Consolas", 10))
        self.status_lbl.pack(pady=15)

        ttk.Separator(self.left, orient="horizontal").pack(fill="x", pady=15)

        # Дополнительные функции
        for text, cmd in [
            ("Сохранить финальные результаты (PNG)", self.on_save_final),
            ("Метрики качества", self.on_metrics),
            ("Сравнить с PCA/t-SNE/UMAP", self.on_compare),
            ("U-Matrix", self.on_u_matrix),
        ]:
            ttk.Button(self.left, text=text, command=cmd).pack(fill="x", pady=6)

        # Графики справа
        self.right = ttk.Frame(main_container)
        self.right.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.fig = Figure(figsize=(10, 7), dpi=100)
        self.ax_koh = self.fig.add_subplot(2, 2, 1)
        self.ax_color = self.fig.add_subplot(2, 2, 2)
        self.ax_qe = self.fig.add_subplot(2, 1, 2)
        self.fig.tight_layout(pad=4.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Прокрутка
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

    def _layout_ui(self):
        """Заглушка для будущей компоновки (реализована в _build_ui)."""
        pass

    def _toggle_data_fields(self):
        """Переключает интерфейс между режимами генерации и выбора готового датасета."""
        for widget in self.data_fields_frame.winfo_children():
            widget.pack_forget()
        if self.mode_var.get() == "generate":
            self.frm_gen.pack(fill="x", pady=4)
        else:
            frm_real = ttk.Frame(self.data_fields_frame)
            frm_real.pack(fill="x", pady=4)
            ttk.Label(frm_real, text="Датасет:").pack(side="left", padx=(0, 5))
            self.real_dataset_cb = ttk.Combobox(
                frm_real,
                values=["iris", "wine", "breast_cancer"],
                state="readonly",
                width=18
            )
            self.real_dataset_cb.set("iris")
            self.real_dataset_cb.pack(side="left")

    def on_generate(self):
        """Загружает или генерирует данные в зависимости от выбранного режима."""
        if self.mode_var.get() == "generate":
            try:
                n_samples = int(self.samples_var.get())
                n_classes = int(self.classes_var.get())
                kind = self.kind_cb.get().lower()
            except ValueError:
                messagebox.showerror("Ошибка", "Проверьте числовые параметры")
                return
            if n_samples <= 0 or n_classes <= 0:
                messagebox.showerror("Ошибка", "Количество образцов и классов должно быть > 0")
                return
            self.X, self.labels = generate_data(n_samples=n_samples, kind=kind, n_classes=n_classes)
        else:
            if not hasattr(self, "real_dataset_cb"):
                messagebox.showwarning("Выберите датасет", "Сначала переключитесь на режим «Готовые»")
                return
            name = self.real_dataset_cb.get()
            if name == "iris":
                from sklearn.datasets import load_iris
                data = load_iris()
            elif name == "wine":
                from sklearn.datasets import load_wine
                data = load_wine()
            elif name == "breast_cancer":
                from sklearn.datasets import load_breast_cancer
                data = load_breast_cancer()
            else:
                messagebox.showerror("Ошибка", f"Неизвестный датасет: {name}")
                return
            X_full = data.data[:, :2] if data.data.shape[1] >= 2 else data.data
            X_min = X_full.min(axis=0, keepdims=True)
            X_max = X_full.max(axis=0, keepdims=True)
            X_range = X_max - X_min
            X_range[X_range == 0] = 1
            self.X = (X_full - X_min) / X_range
            self.labels = data.target.astype(int)

        self.current_epoch = 0
        self.current_step = 0
        if self.som is not None:
            self.som.qe_history_epoch = []
            self.som.activation_counts.fill(0)
        self._show_data_only()
        self.status_lbl.config(
            text=f"Данные загружены: {len(self.X)} образцов, {len(np.unique(self.labels))} класс(а/ов)",
            foreground="dark green"
        )

    def _show_data_only(self):
        """Отображает только исходные данные без SOM."""
        self.ax_koh.clear()
        self.ax_color.clear()
        self.ax_qe.clear()
        if self.labels is not None:
            for lab in np.unique(self.labels):
                mask = self.labels == lab
                c, m = self._get_style(lab)
                self.ax_koh.scatter(self.X[mask, 0], self.X[mask, 1], s=26, alpha=0.75, color=c, marker=m,
                                    label=f"class {lab}")
            self.ax_koh.legend(fontsize="small")
        self.ax_koh.set_xlim(-0.05, 1.05)
        self.ax_koh.set_ylim(-0.05, 1.05)
        self.ax_koh.set_title("Данные")
        self.ax_color.text(0.5, 0.5, "Ожидание инициализации...", ha="center", va="center")
        self.ax_qe.text(0.5, 0.5, "QE после обучения", ha="center", va="center")
        self.canvas.draw()

    def _get_style(self, label):
        """Возвращает цвет и маркер для отображения точек класса."""
        from visualization import CLASS_COLORS, CLASS_MARKERS
        return CLASS_COLORS[label % len(CLASS_COLORS)], CLASS_MARKERS[label % len(CLASS_MARKERS)]

    def on_init(self):
        """Инициализирует SOM с заданными параметрами."""
        if self.X is None:
            messagebox.showwarning("Нет данных", "Сначала загрузите данные")
            return
        try:
            rows = int(self.rows_var.get())
            cols = int(self.cols_var.get())
            lr = float(self.lr_var.get())
            epochs = int(self.epochs_var.get())
            init_method = self.init_cb.get()
        except ValueError:
            messagebox.showerror("Ошибка", "Проверьте числовые параметры")
            return
        if rows <= 0 or cols <= 0 or epochs <= 0:
            messagebox.showerror("Ошибка", "Размеры и эпохи должны быть > 0")
            return
        self.som = SOM(rows, cols, dim=self.X.shape[1], learning_rate=lr)
        if init_method == "pca" and self.X.shape[1] >= 2:
            self.som.set_weights_from_pca(self.X)
        self.som.qe_history_epoch = []
        self.som.activation_counts.fill(0)
        self.current_epoch = 0
        self.current_step = 0
        self._update_plots()
        self.status_lbl.config(text=f"SOM инициализирована: {rows}×{cols}, Init: {init_method}", foreground="dark blue")

    def on_start(self):
        """Запускает обучение SOM в отдельном потоке."""
        if not self.som or self.X is None:
            messagebox.showwarning("Ошибка", "Инициализируйте SOM")
            return
        if self.training_running:
            return
        self.stop_event.clear()
        self.pause_event.clear()
        self.training_running = True
        self.total_epochs = max(1, self.epochs_var.get())
        self.thread = threading.Thread(target=self._train_loop, daemon=True)
        self.thread.start()

    def on_pause_resume(self):
        """Переключает паузу/возобновление обучения."""
        if not self.training_running:
            return
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_btn.config(text="Пауза")
        else:
            self.pause_event.set()
            self.pause_btn.config(text="Возобновить")

    def on_stop(self):
        """Останавливает обучение и сбрасывает состояние."""
        self.stop_event.set()
        self.pause_event.clear()
        self.training_running = False

    def on_window_close(self):
        """Корректно завершает приложение."""
        self.on_stop()
        plt.close("all")
        self.root.destroy()

    def on_save_final(self):
        """Сохраняет финальную визуализацию в PNG."""
        if not self.som:
            messagebox.showwarning("Нет SOM", "Обучите сеть")
            return
        try:
            fig = plt.figure(figsize=(16, 10))
            plot_kohonen(fig.add_subplot(221), self.som, self.X, self.labels, "Финальная SOM")
            plot_color_map(fig.add_subplot(222), self.som)
            plot_qe(fig.add_subplot(212), self.som)
            fig.savefig("SOM_финальный_результат.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
            messagebox.showinfo("Готово", "Сохранено: SOM_финальный_результат.png")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def on_metrics(self):
        """Отображает метрики качества обучения SOM."""
        if not self.som:
            messagebox.showwarning("Нет SOM", "Сначала обучите сеть")
            return
        m = calculate_quality_metrics(self.som, self.X)
        win = tk.Toplevel(self.root)
        win.title("Метрики качества SOM")
        win.geometry("520x460")
        text = scrolledtext.ScrolledText(win, font=("Consolas", 11), padx=15, pady=15)
        text.pack(fill="both", expand=True)
        result = f"""{'='*50}
     КАЧЕСТВО ОБУЧЕНИЯ SOM
{'='*50}
Ошибка квантования (QE)          : {m['qe']:.6f}
Топографическая ошибка (TE)      : {m['te']:.4f}
Среднее расстояние между нейронами: {m['avg_dist']:.4f}
Дисперсия весов                  : {m['var']:.6f}
Средняя активация нейронов      : {m['avg_act']:.2f}
Силуэт (Silhouette)              : {m['sil']:.4f}
ОЦЕНКА КАЧЕСТВА: {m['assessment']}
{'='*50}"""
        text.insert("1.0", result)
        text.config(state="disabled")

    def on_compare(self):
        """Сравнивает SOM с PCA, t-SNE и UMAP по метрикам качества понижения размерности."""
        if self.X is None:
            messagebox.showwarning("Нет данных", "Сначала загрузите данные")
            return
        try:
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
            from sklearn.metrics import silhouette_score, pairwise_distances
            from sklearn.manifold import trustworthiness
            from scipy.stats import spearmanr

            X_for_pca_tsne_umap = self.X.copy()
            if self.X.shape[1] == 2:
                np.random.seed(42)
                noise_features = np.random.normal(0, 0.1, (self.X.shape[0], 3))
                X_for_pca_tsne_umap = np.hstack([self.X, noise_features])

            fig = Figure(figsize=(22, 10))
            gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.8], hspace=0.5, wspace=0.4)

            methods = ["PCA", "t-SNE", "UMAP", "SOM"]
            embeddings = []
            available = []

            # PCA
            pca_model = PCA(n_components=2)
            X_pca = pca_model.fit_transform(X_for_pca_tsne_umap)
            embeddings.append(X_pca)
            available.append(True)

            # t-SNE
            tsne_model = TSNE(n_components=2, random_state=42, perplexity=min(30, len(self.X) - 1))
            X_tsne = tsne_model.fit_transform(X_for_pca_tsne_umap)
            embeddings.append(X_tsne)
            available.append(True)

            # UMAP
            try:
                import umap
                umap_model = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, len(self.X) - 1))
                X_umap = umap_model.fit_transform(X_for_pca_tsne_umap)
                embeddings.append(X_umap)
                available.append(True)
            except ImportError:
                embeddings.append(None)
                available.append(False)

            # SOM
            if self.som is not None:
                def get_som_projection(som, data):
                    projections = []
                    for x in data:
                        bmu = som.find_bmu(x)
                        col_norm = bmu.col / (som.cols - 1) if som.cols > 1 else 0.5
                        row_norm = bmu.row / (som.rows - 1) if som.rows > 1 else 0.5
                        projections.append([col_norm, row_norm])
                    return np.array(projections)
                X_som = get_som_projection(self.som, self.X)
                embeddings.append(X_som)
                available.append(True)
            else:
                embeddings.append(None)
                available.append(False)

            # Визуализация проекций
            for i, (name, X_low, avail) in enumerate(zip(methods, embeddings, available)):
                ax = fig.add_subplot(gs[0, i])
                if not avail or X_low is None:
                    ax.text(0.5, 0.5, "Не доступно", ha="center", va="center", transform=ax.transAxes, color="gray")
                else:
                    for lab in np.unique(self.labels):
                        mask = self.labels == lab
                        c, m = self._get_style(lab)
                        ax.scatter(X_low[mask, 0], X_low[mask, 1], s=20, color=c, marker=m, alpha=0.8)
                ax.set_title(name)
                ax.set_xticks([])
                ax.set_yticks([])

            def safe_score(func, *args, **kwargs):
                try:
                    return func(*args, **kwargs)
                except:
                    return None

            sil = [safe_score(silhouette_score, emb, self.labels) for emb in embeddings]
            trust = [safe_score(trustworthiness, X_for_pca_tsne_umap, emb, n_neighbors=10) for emb in embeddings]
            spear = [safe_score(lambda a,b: spearmanr(pairwise_distances(a).ravel(), pairwise_distances(b).ravel())[0],
                                X_for_pca_tsne_umap, emb) for emb in embeddings]

            def plot_metric(ax, values, title):
                x = np.arange(len(methods))
                bars = ax.bar(x, [v if v is not None else 0 for v in values],
                              color=['#1f77b4','#ff7f0e','#2ca02c','#d62728'])
                ax.set_title(title)
                ax.set_xticks(x)
                ax.set_xticklabels(methods, rotation=30, ha='right')
                ax.set_ylim(0, 1)
                ax.grid(axis='y', linestyle='--', alpha=0.5)
                for bar, val in zip(bars, values):
                    if val is not None:
                        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.05,
                                f"{val:.3f}", ha='center', va='top', fontsize=9)
                    else:
                        ax.text(bar.get_x() + bar.get_width()/2, 0.02, "N/A", ha='center', va='bottom', fontsize=9, color='red')

            plot_metric(fig.add_subplot(gs[1, 0]), sil, "Silhouette Score")
            plot_metric(fig.add_subplot(gs[1, 1]), trust, "Trustworthiness")
            plot_metric(fig.add_subplot(gs[1, 2]), spear, "Spearman corr")
            fig.add_subplot(gs[1, 3]).axis('off')

            ax_table = fig.add_subplot(gs[2, :])
            ax_table.axis('off')
            table_data = [["Метод", "Silhouette", "Trustworthiness", "Spearman corr"]] + [
                [m, f"{s:.4f}" if s is not None else "N/A",
                 f"{t:.4f}" if t is not None else "N/A",
                 f"{p:.4f}" if p is not None else "N/A"]
                for m, s, t, p in zip(methods, sil, trust, spear)
            ]
            ax_table.table(cellText=table_data, cellLoc='center', loc='center', colWidths=[0.2, 0.25, 0.25, 0.25])
            ax_table.set_title("Таблица метрик", fontweight='bold')

            win = tk.Toplevel(self.root)
            win.title("Сравнение методов понижения размерности")
            FigureCanvasTkAgg(fig, win).get_tk_widget().pack(fill="both", expand=True)
        except Exception as e:
            messagebox.showerror("Ошибка при сравнении", str(e))

    def on_u_matrix(self):
        """Отображает U-Matrix в отдельном окне."""
        if not self.som:
            return
        fig, ax = plt.subplots(figsize=(8, 7))
        plot_u_matrix(ax, self.som)
        plt.show()

    def _train_loop(self):
        """Основной цикл обучения SOM с экспоненциальным затуханием параметров."""
        N = len(self.X)
        initial_radius = max(self.som.rows, self.som.cols) / 2.0
        initial_lr = self.som.learning_rate
        final_lr = initial_lr * 0.01

        for epoch in range(1, self.total_epochs + 1):
            if self.stop_event.is_set():
                break
            self.current_epoch = epoch
            perm = np.random.permutation(N)
            for step, idx in enumerate(perm):
                if self.stop_event.is_set():
                    break
                while self.pause_event.is_set():
                    time.sleep(0.1)
                    if self.stop_event.is_set():
                        break
                x = self.X[idx]
                bmu = self.som.find_bmu(x)
                t = (epoch - 1 + step / N) / self.total_epochs
                lr = initial_lr * np.exp(-t * np.log(initial_lr / final_lr))
                time_constant = self.total_epochs / np.log(initial_radius + 1e-8)
                sigma = initial_radius * np.exp(- (epoch - 1) / time_constant)

                row_indices = np.arange(self.som.rows).reshape(-1, 1)
                col_indices = np.arange(self.som.cols).reshape(1, -1)
                dist_grid = np.hypot(row_indices - bmu.row, col_indices - bmu.col)
                infl_grid = np.exp(-dist_grid ** 2 / (2 * (sigma ** 2 + 1e-12)))

                W = self.som.get_weights_flat().reshape(self.som.rows, self.som.cols, -1)
                delta = infl_grid[:, :, None] * lr * (x - W)
                W += delta
                self.som.set_weights_flat(W.reshape(-1, self.som.dim))

                self.current_step = step + 1
                mode = self.animation_mode.get()
                if mode == "per_sample" or (mode == "moderate" and (step % max(1, N // 30) == 0 or step == N - 1)):
                    self.root.after(0, self._update_plots)
                    self.root.after(0, self._update_status)

            qe = self.som.compute_quantization_error(self.X)
            self.som.qe_history_epoch.append(qe)
            self.root.after(0, self._update_plots)
            self.root.after(0, self._update_status_final)

        self.training_running = False
        self.root.after(0, lambda: self.status_lbl.config(text="Обучение завершено!", foreground="dark green"))

    def _update_status(self):
        """Обновляет текст статуса во время обучения."""
        qe = self.som.qe_history_epoch[-1] if self.som.qe_history_epoch else 0
        self.status_lbl.config(
            text=f"Эпоха {self.current_epoch}/{self.total_epochs} | Шаг {self.current_step}/{len(self.X)} | QE: {qe:.5f}",
            foreground="blue"
        )

    def _update_status_final(self):
        """Обновляет статус после завершения эпохи."""
        qe = self.som.qe_history_epoch[-1]
        self.status_lbl.config(text=f"Эпоха {self.current_epoch} завершена | QE: {qe:.5f}", foreground="dark green")

    def _update_plots(self):
        """Обновляет графики в основном потоке."""
        if not self.som:
            return
        plot_kohonen(self.ax_koh, self.som, self.X, self.labels,
                     title=f"SOM — эпоха {len(self.som.qe_history_epoch)}")
        plot_color_map(self.ax_color, self.som, self.X, self.labels, title="Карта цветов весов")
        plot_qe(self.ax_qe, self.som)
        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = MainApp(root)
    root.mainloop()
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from hydra.utils import instantiate
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Полносвязная сеть для регрессии в стиле sklearn-оценщика.

    Обучается в лог-пространстве (принимает уже лог-таргет) и предсказывает
    вещественное число. Компоненты задаются через конфиг как _target_.

    Аргументы конструктора:
        hidden_sizes: размеры скрытых слоёв (число нейронов по слоям).
        activation: _target_ функции активации (torch.nn.*).
        batchnorm: добавить ли BatchNorm1d после каждого скрытого слоя.
        dropout: вероятность dropout (0 — выключен).
        optimizer: _target_ оптимизатора (torch.optim.*).
        loss: _target_ функции потерь (например torch.nn.MSELoss).
        scheduler: _target_ lr-планировщика или None.
        scheduler_interval: шаг планировщика — "epoch" или "step".
        epochs: число эпох обучения.
        batch_size: размер батча.
        random_state: seed для torch/numpy и генератора DataLoader.
        device: устройство вычислений ("cpu" или "cuda").
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (64, 32),
        activation=None,
        batchnorm: bool = False,
        dropout: float = 0.0,
        optimizer=None,
        loss=None,
        scheduler=None,
        scheduler_interval: str = "epoch",
        epochs: int = 100,
        batch_size: int = 64,
        random_state: int = 42,
        device: str = "cpu",
    ):
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.batchnorm = batchnorm
        self.dropout = dropout
        self.optimizer = optimizer
        self.loss = loss
        self.scheduler = scheduler
        self.scheduler_interval = scheduler_interval
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.device = device

    def _build_network(self, n_features: int) -> nn.Module:
        """Собирает Sequential: вход -> скрытые слои -> один выход.

        Аргументы:
            n_features: число входных признаков.

        Возвращает:
            nn.Module, отображающий (n_features) -> (1,) (лог-цена).
        """
        layers: list[nn.Module] = []
        prev = n_features
        for size in self.hidden_sizes:
            layers.append(nn.Linear(prev, size))
            if self.batchnorm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(instantiate(self.activation))
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev = size
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    @staticmethod
    def _to_dense(X) -> np.ndarray:
        """Приводит вход к плотному float32 ndarray.

        Аргументы:
            X: разреженная матрица или array-подобное.

        Возвращает:
            Плотный np.ndarray[float32].
        """
        if issparse(X):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

    def fit(self, X, y) -> "TorchMLPRegressor":
        """Обучает сеть на признаках X и лог-таргете y.

        Аргументы:
            X: признаки (разреженные или плотные), строк — объектов.
            y: целевые значения (log1p SalePrice), той же длины.

        Возвращает:
            self с обученными атрибутами net_ и n_features_in_.
        """
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.loss_fn_ = instantiate(self.loss)

        X = self._to_dense(X)
        y = np.asarray(y, dtype=np.float32)

        self.n_features_in_ = X.shape[1]

        self.net_ = self._build_network(X.shape[1]).to(self.device)

        optimizer = instantiate(self.optimizer, params=self.net_.parameters())

        batch_size = min(self.batch_size, len(X))
        generator = torch.Generator().manual_seed(self.random_state)
        drop_last = self.batchnorm and len(X) % batch_size == 1
        loader = DataLoader(
            TensorDataset(
                torch.as_tensor(X, dtype=torch.float32),
                torch.as_tensor(y, dtype=torch.float32),
            ),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            drop_last=drop_last,
        )

        scheduler = (
            instantiate(self.scheduler, optimizer=optimizer)
            if self.scheduler is not None
            else None
        )

        self.net_.train()
        for _ in range(self.epochs):
            for features, target in loader:
                features = features.to(self.device)
                target = target.to(self.device)

                optimizer.zero_grad()
                predictions = self.net_(features).squeeze(1)
                batch_loss = self.loss_fn_(predictions, target)
                batch_loss.backward()
                optimizer.step()

                if scheduler is not None and self.scheduler_interval == "step":
                    scheduler.step()
            if scheduler is not None and self.scheduler_interval == "epoch":
                scheduler.step()

        return self

    def predict(self, X) -> np.ndarray:
        """Считает предсказания сети (лог-цена) в режиме eval.

        Аргументы:
            X: признаки (разреженные или плотные), строк — объектов.

        Возвращает:
            np.ndarray[float32] длины len(X) с предсказаниями в лог-пространстве.
        """
        check_is_fitted(self, "net_")
        X = self._to_dense(X)

        self.net_.eval()
        with torch.no_grad():
            predictions = self.net_(
                torch.as_tensor(X, dtype=torch.float32, device=self.device)
            ).squeeze(1)
        return predictions.cpu().numpy()

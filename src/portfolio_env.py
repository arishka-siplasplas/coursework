"""Среда обучения с подкреплением для управления портфелем фьючерсов.

Реализована на интерфейсе Gymnasium. Поддерживает два режима действий:
  * "continuous" — агент задаёт непрерывные веса портфеля (для PPO);
  * "discrete"   — агент выбирает одну из заранее заданных аллокаций (для DQN,
                   постановка «переключение режимов»).

Награда — приращение дифференциального коэффициента Шарпа (differential Sharpe
ratio, Moody & Saffell, 2001) за вычетом транзакционных издержек на оборот.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

TRADING_DAYS = 252


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def make_discrete_allocations(returns_window: pd.DataFrame, n_assets: int,
                              asset_is_equity: np.ndarray) -> np.ndarray:
    """Набор предопределённых аллокаций для дискретного агента (DQN).

    Возвращает матрицу (K, n_assets) фиксированных «режимных» портфелей:
    равновзвешенный, паритет риска, «risk-on» (акции), «risk-off» (валюты),
    концентрация в наименее волатильном активе.
    """
    eq = np.ones(n_assets) / n_assets

    # risk-on: только индексные (equity) контракты
    risk_on = asset_is_equity.astype(float)
    risk_on = risk_on / risk_on.sum() if risk_on.sum() > 0 else eq

    # risk-off: только валютные контракты
    risk_off = (~asset_is_equity).astype(float)
    risk_off = risk_off / risk_off.sum() if risk_off.sum() > 0 else eq

    return np.vstack([eq, risk_on, risk_off])


class PortfolioEnv(gym.Env):
    """Среда: на каждом шаге агент перераспределяет капитал между контрактами."""

    metadata = {"render_modes": []}

    def __init__(self, returns: pd.DataFrame, asset_is_equity: np.ndarray,
                 window: int = 20, cost: float = 0.0005,
                 action_mode: str = "continuous", dsr_eta: float = 0.01,
                 reward_scale: float = 100.0):
        super().__init__()
        self.returns = returns.values.astype(np.float32)
        self.dates = returns.index
        self.columns = list(returns.columns)
        self.n_assets = returns.shape[1]
        self.asset_is_equity = np.asarray(asset_is_equity, dtype=bool)
        self.window = window
        self.cost = cost
        self.action_mode = action_mode
        self.dsr_eta = dsr_eta
        self.reward_scale = reward_scale

        # признаки: для каждого актива [моментум-5, моментум-20, волатильность-20]
        # + текущие веса портфеля
        self.n_features = 3 * self.n_assets + self.n_assets

        if action_mode == "continuous":
            self.action_space = spaces.Box(low=-1.0, high=1.0,
                                           shape=(self.n_assets,), dtype=np.float32)
        elif action_mode == "discrete":
            # аллокации строятся на полном периоде (фиксированные «режимы»)
            self._allocations = make_discrete_allocations(
                returns, self.n_assets, self.asset_is_equity)
            self.action_space = spaces.Discrete(len(self._allocations))
        else:
            raise ValueError("action_mode must be 'continuous' or 'discrete'")

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(self.n_features,), dtype=np.float32)
        self._start = self.window
        self._end = len(self.returns) - 1

    # --- внутренние ---
    def _get_obs(self) -> np.ndarray:
        t = self._t
        win = self.returns[t - self.window:t]
        mom5 = self.returns[t - 5:t].sum(axis=0)
        mom20 = win.sum(axis=0)
        vol20 = win.std(axis=0)
        feats = np.concatenate([mom5 * 10, mom20 * 5, vol20 * 20, self._weights])
        return feats.astype(np.float32)

    def _action_to_weights(self, action) -> np.ndarray:
        if self.action_mode == "continuous":
            return _softmax(np.asarray(action, dtype=np.float64))
        return self._allocations[int(action)].copy()

    # --- Gymnasium API ---
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = self._start
        self._weights = np.ones(self.n_assets) / self.n_assets
        # состояние дифференциального Шарпа
        self._A = 0.0
        self._B = 0.0
        self.history = {"ret": [], "weights": [], "dates": []}
        return self._get_obs(), {}

    def step(self, action):
        new_w = self._action_to_weights(action)
        turnover = np.abs(new_w - self._weights).sum()

        # доходность следующего дня
        r_next = float(self.returns[self._t] @ new_w) - self.cost * turnover

        # приращение дифференциального коэффициента Шарпа
        dA = r_next - self._A
        dB = r_next ** 2 - self._B
        denom = (self._B - self._A ** 2)
        if denom > 1e-12:
            dsr = (self._B * dA - 0.5 * self._A * dB) / (denom ** 1.5)
        else:
            dsr = 0.0
        self._A += self.dsr_eta * dA
        self._B += self.dsr_eta * dB

        reward = float(np.clip(dsr * self.reward_scale, -10, 10))

        # лог
        self.history["ret"].append(r_next)
        self.history["weights"].append(new_w)
        self.history["dates"].append(self.dates[self._t])

        self._weights = new_w
        self._t += 1
        terminated = self._t >= self._end
        truncated = False
        obs = self._get_obs() if not terminated else np.zeros(self.n_features, np.float32)
        return obs, reward, terminated, truncated, {"ret": r_next, "turnover": turnover}

    def get_returns(self) -> pd.Series:
        """Ряд дневных доходностей портфеля за эпизод (для бэктеста)."""
        return pd.Series(self.history["ret"], index=pd.Index(self.history["dates"], name="Date"))

    def get_weights(self) -> pd.DataFrame:
        return pd.DataFrame(self.history["weights"], index=self.history["dates"],
                            columns=self.columns)

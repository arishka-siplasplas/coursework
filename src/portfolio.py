"""Вспомогательные функции для практической части курсовой работы:
загрузка данных, метрики эффективности портфеля и единый стиль графиков.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TRADING_DAYS = 252

# Человекочитаемые имена контрактов
TICKER_NAMES = {
    "ES=F": "S&P 500", "NQ=F": "Nasdaq 100", "YM=F": "Dow",
    "RTY=F": "Russell 2000",
    "6E=F": "EUR", "6J=F": "JPY", "6B=F": "GBP", "6A=F": "AUD",
}


# ---------- данные ----------

def load_prices(path: str = "../data/prices.csv") -> pd.DataFrame:
    """Загрузить цены закрытия (индекс — дата)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Дневные простые доходности."""
    return prices.pct_change().dropna()


def pretty(cols) -> list[str]:
    """Перевести тикеры в читаемые имена."""
    return [TICKER_NAMES.get(c, c) for c in cols]


# ---------- метрики эффективности ----------

def ann_return(returns: pd.Series) -> float:
    """Годовая доходность (среднегеометрическая)."""
    n = len(returns)
    if n == 0:
        return np.nan
    return (1 + returns).prod() ** (TRADING_DAYS / n) - 1


def ann_vol(returns: pd.Series) -> float:
    """Годовая волатильность."""
    return returns.std(ddof=0) * np.sqrt(TRADING_DAYS)


def sharpe(returns: pd.Series, rf: float = 0.0) -> float:
    """Коэффициент Шарпа (годовой)."""
    excess = returns - rf / TRADING_DAYS
    sd = excess.std(ddof=0)
    if sd == 0:
        return np.nan
    return np.sqrt(TRADING_DAYS) * excess.mean() / sd


def sortino(returns: pd.Series, rf: float = 0.0) -> float:
    """Коэффициент Сортино (учитывает только нисходящий риск)."""
    excess = returns - rf / TRADING_DAYS
    downside = excess[excess < 0].std(ddof=0)
    if downside == 0 or np.isnan(downside):
        return np.nan
    return np.sqrt(TRADING_DAYS) * excess.mean() / downside


def equity_curve(returns: pd.Series) -> pd.Series:
    """Накопленная стоимость портфеля (старт = 1)."""
    return (1 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Просадка относительно текущего максимума."""
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    """Максимальная просадка (отрицательное число)."""
    return drawdown(returns).min()


def calmar(returns: pd.Series) -> float:
    """Коэффициент Кальмара = годовая доходность / |макс. просадка|."""
    mdd = max_drawdown(returns)
    if mdd == 0 or np.isnan(mdd):
        return np.nan
    return ann_return(returns) / abs(mdd)


def metrics_table(strategies: dict[str, pd.Series], rf: float = 0.0) -> pd.DataFrame:
    """Свести метрики по словарю {название: ряд доходностей} в таблицу."""
    rows = {}
    for name, r in strategies.items():
        rows[name] = {
            "Годовая доходность": ann_return(r),
            "Годовая волатильность": ann_vol(r),
            "Шарп": sharpe(r, rf),
            "Сортино": sortino(r, rf),
            "Кальмар": calmar(r),
            "Макс. просадка": max_drawdown(r),
        }
    return pd.DataFrame(rows).T


# ---------- веса классических портфелей ----------
# Все функции принимают матрицу доходностей окна (window) и возвращают
# веса (long-only, сумма = 1).

def w_equal(window: pd.DataFrame) -> np.ndarray:
    n = window.shape[1]
    return np.ones(n) / n


def w_inverse_vol(window: pd.DataFrame) -> np.ndarray:
    """Паритет риска в приближении обратной волатильности."""
    vol = window.std(ddof=0).values
    inv = 1.0 / np.where(vol > 0, vol, np.nan)
    inv = np.nan_to_num(inv)
    return inv / inv.sum()


def _solve(objective, n: int) -> np.ndarray:
    """Минимизация objective при ограничениях: w>=0, sum(w)=1."""
    from scipy.optimize import minimize
    x0 = np.ones(n) / n
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bounds = [(0.0, 1.0)] * n
    res = minimize(objective, x0, method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-9})
    return res.x


def w_min_variance(window: pd.DataFrame) -> np.ndarray:
    """Портфель минимальной дисперсии."""
    cov = window.cov().values
    return _solve(lambda w: w @ cov @ w, window.shape[1])


def w_max_sharpe(window: pd.DataFrame) -> np.ndarray:
    """Касательный портфель (максимум коэффициента Шарпа)."""
    cov = window.cov().values
    mu = window.mean().values * TRADING_DAYS
    cov_a = cov * TRADING_DAYS

    def neg_sharpe(w):
        ret = w @ mu
        vol = np.sqrt(w @ cov_a @ w)
        return -ret / vol if vol > 0 else 0.0

    return _solve(neg_sharpe, window.shape[1])


def rolling_backtest(returns: pd.DataFrame, weight_func, lookback: int = 252,
                     rebalance: int = 21, cost: float = 0.0005):
    """Walk-forward бэктест с периодической ребалансировкой.

    На каждую дату ребаланса веса оцениваются по предшествующему окну `lookback`
    и удерживаются `rebalance` торговых дней. `cost` — издержки на единицу оборота.
    Возвращает (доходности портфеля, история весов).
    """
    dates = returns.index
    port_ret = pd.Series(0.0, index=dates)
    weights_hist = {}
    prev_w = np.zeros(returns.shape[1])

    start = lookback
    for t in range(start, len(dates), rebalance):
        window = returns.iloc[t - lookback:t]
        w = weight_func(window)
        weights_hist[dates[t]] = w
        # издержки на оборот при ребалансировке
        turnover = np.abs(w - prev_w).sum()
        prev_w = w
        end = min(t + rebalance, len(dates))
        block = returns.iloc[t:end].values @ w
        if len(block) > 0:
            block = block.copy()
            block[0] -= cost * turnover
        port_ret.iloc[t:end] = block

    port_ret = port_ret.iloc[start:]
    weights_df = pd.DataFrame(weights_hist, index=returns.columns).T
    return port_ret, weights_df


# ---------- стиль графиков ----------

def set_style() -> None:
    """Единый аккуратный стиль для всех графиков работы."""
    plt.rcParams.update({
        "figure.figsize": (9, 4.5),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=[
            "#2b6cb0", "#e53e3e", "#38a169", "#d69e2e",
            "#805ad5", "#dd6b20", "#319795", "#718096",
        ]),
    })


def save_fig(fig, name: str, graphics_dir: str = "../graphics") -> str:
    """Сохранить рисунок в папку graphics для вставки в LaTeX."""
    path = f"{graphics_dir}/{name}.png"
    fig.savefig(path)
    return path

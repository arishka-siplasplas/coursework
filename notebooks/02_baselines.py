# %% [markdown]
# # 02 — Классические (базовые) портфели
#
# Базовая линия для сравнения с обучением с подкреплением. Реализуются четыре
# классических подхода с **walk-forward** ребалансировкой (веса оцениваются на
# скользящем окне прошлого, применяются вне выборки), с учётом транзакционных
# издержек на оборот:
# равновзвешенный (Equal Weight), минимальной дисперсии (Min Variance),
# касательный портфель Марковица (Max Sharpe), паритет риска (обратная волатильность).

# %%
import sys
sys.path.append("../src")
import numpy as np
import pandas as pd
import portfolio as pf

pf.set_style()
import matplotlib.pyplot as plt

prices = pf.load_prices("../data/prices.csv")
rets = pf.to_returns(prices)
rets.columns = pf.pretty(rets.columns)

LOOKBACK, REBALANCE, COST = 252, 21, 0.0005  # окно 1 год, ребаланс ~раз в месяц, 5 б.п.

strategies_fn = {
    "Equal Weight": pf.w_equal,
    "Min Variance": pf.w_min_variance,
    "Max Sharpe": pf.w_max_sharpe,
    "Risk Parity": pf.w_inverse_vol,
}

results, weights = {}, {}
for name, fn in strategies_fn.items():
    r, w = pf.rolling_backtest(rets, fn, LOOKBACK, REBALANCE, COST)
    results[name], weights[name] = r, w

# выровнять по общему периоду out-of-sample
common = results["Equal Weight"].index
results = {k: v.reindex(common) for k, v in results.items()}
print("Тестовый период:", common.min().date(), "—", common.max().date(), "| дней:", len(common))

# %% [markdown]
# ## Метрики эффективности стратегий
# Сводка по выбранным в Главе 1 метрикам.

# %%
table = pf.metrics_table(results)
fmt = table.copy()
for c in ["Годовая доходность", "Годовая волатильность", "Макс. просадка"]:
    fmt[c] = (fmt[c] * 100).round(1).astype(str) + "%"
for c in ["Шарп", "Сортино", "Кальмар"]:
    fmt[c] = fmt[c].round(2)
fmt

# %% [markdown]
# ## Рис. 5. Кривые накопленной доходности
# Сопоставление роста 1 у.е., вложенной в каждую стратегию (out-of-sample).

# %%
fig, ax = plt.subplots()
for name, r in results.items():
    pf.equity_curve(r).plot(ax=ax, linewidth=1.5, label=name)
ax.set_title("Накопленная доходность классических стратегий")
ax.set_xlabel("")
ax.set_ylabel("Стоимость портфеля (старт = 1)")
ax.legend()
pf.save_fig(fig, "base_equity_curves")
plt.show()

# %% [markdown]
# ## Рис. 6. Просадки
# Глубина и длительность просадок — основа коэффициента Кальмара и оценки риска капитала.

# %%
fig, ax = plt.subplots()
for name, r in results.items():
    (pf.drawdown(r) * 100).plot(ax=ax, linewidth=1.2, label=name)
ax.set_title("Просадки стратегий")
ax.set_xlabel("")
ax.set_ylabel("Просадка, %")
ax.legend()
pf.save_fig(fig, "base_drawdowns")
plt.show()

# %% [markdown]
# ## Рис. 7. Сравнение по коэффициентам Шарпа и Кальмара
# Основные риск-скорректированные метрики в виде столбчатой диаграммы.

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
names = list(results.keys())
x = np.arange(len(names))
sh = [pf.sharpe(results[n]) for n in names]
ca = [pf.calmar(results[n]) for n in names]
ax.bar(x - 0.2, sh, width=0.4, label="Шарп")
ax.bar(x + 0.2, ca, width=0.4, label="Кальмар")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_title("Риск-скорректированные метрики стратегий")
ax.set_ylabel("Значение коэффициента")
for i, (s, c) in enumerate(zip(sh, ca)):
    ax.text(i - 0.2, s, f"{s:.2f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + 0.2, c, f"{c:.2f}", ha="center", va="bottom", fontsize=9)
ax.legend()
pf.save_fig(fig, "base_metrics_bar")
plt.show()

# %% [markdown]
# ## Рис. 8. Динамика весов портфеля минимальной дисперсии
# Как меняется структура портфеля при ребалансировке. Min Variance закономерно
# смещается в сторону менее волатильных валютных контрактов.

# %%
w = weights["Min Variance"].copy()
w.columns = w.columns  # уже читаемые? нет — это тикеры
w.columns = pf.pretty(w.columns)
fig, ax = plt.subplots()
ax.stackplot(w.index, w.T.values, labels=w.columns, alpha=0.85)
ax.set_title("Динамика весов: портфель минимальной дисперсии")
ax.set_xlabel("")
ax.set_ylabel("Вес")
ax.set_ylim(0, 1)
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
pf.save_fig(fig, "base_weights_minvar")
plt.show()

# %% [markdown]
# **Выводы по разделу.** Классические стратегии формируют базовую линию
# сравнения. Подходы, ориентированные на риск (Min Variance, Risk Parity),
# обычно дают более высокий коэффициент Кальмара за счёт меньших просадок,
# тогда как Max Sharpe чувствителен к ошибкам оценки ожидаемой доходности.
# Именно эти метрики (Шарп, Кальмар, просадка) далее используются для оценки
# RL-агента.

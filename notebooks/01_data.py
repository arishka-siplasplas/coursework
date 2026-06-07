# %% [markdown]
# # 01 — Исходные данные и разведочный анализ
#
# Портфель валютных и индексных фьючерсов. Данные — дневные цены закрытия (2015–2024),
# источник: Yahoo Finance (yfinance), сохранены в `data/prices.csv`.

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
prices.columns = pf.pretty(prices.columns)
rets.columns = pf.pretty(rets.columns)

print("Период:", prices.index.min().date(), "—", prices.index.max().date())
print("Наблюдений:", len(prices), "| инструментов:", prices.shape[1])
prices.tail()

# %% [markdown]
# ## Сводная характеристика инструментов
# Годовая доходность, волатильность и коэффициент Шарпа по каждому контракту
# (как самостоятельному активу).

# %%
summary = pd.DataFrame({
    "Год. доходность": rets.apply(pf.ann_return),
    "Год. волатильность": rets.apply(pf.ann_vol),
    "Шарп": rets.apply(pf.sharpe),
    "Макс. просадка": rets.apply(pf.max_drawdown),
})
summary.round(3)

# %% [markdown]
# ## Рис. 1. Динамика инструментов (нормировано, старт = 100)
# Накопленная динамика цен, приведённая к общей базе, позволяет сравнить
# поведение инструментов независимо от номинального масштаба.

# %%
norm = prices / prices.iloc[0] * 100
fig, ax = plt.subplots()
norm.plot(ax=ax, linewidth=1.3)
ax.set_title("Динамика инструментов портфеля (нормировано, старт = 100)")
ax.set_xlabel("")
ax.set_ylabel("Индекс цены (база 100)")
ax.axhline(100, color="gray", lw=0.8, ls="--", alpha=0.5)
ax.legend(ncol=2, fontsize=9)
pf.save_fig(fig, "eda_prices_normalized")
plt.show()

# %% [markdown]
# ## Рис. 2. Корреляция дневных доходностей
# Корреляционная структура — ключевой вход портфельной оптимизации: чем ниже
# корреляции, тем больше эффект диверсификации. Видно блок сильно
# коррелированных индексов акций США и слабо связанный с ними валютный блок.

# %%
corr = rets.corr()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if abs(corr.iloc[i, j]) > 0.5 else "black", fontsize=9)
ax.set_title("Корреляция дневных доходностей")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.grid(False)
pf.save_fig(fig, "eda_correlation")
plt.show()

# %% [markdown]
# ## Рис. 3. Карта «риск–доходность»
# Положение каждого инструмента в координатах годовой волатильности и доходности.
# Иллюстрирует разный профиль индексов акций и валютных контрактов.

# %%
fig, ax = plt.subplots()
x = summary["Год. волатильность"]
y = summary["Год. доходность"]
ax.scatter(x, y, s=90, zorder=3)
for name in summary.index:
    ax.annotate(name, (x[name], y[name]), xytext=(6, 4),
                textcoords="offset points", fontsize=9)
ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
ax.set_xlabel("Годовая волатильность")
ax.set_ylabel("Годовая доходность")
ax.set_title("Карта «риск–доходность» по инструментам")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
pf.save_fig(fig, "eda_risk_return")
plt.show()

# %% [markdown]
# ## Рис. 4. Скользящая волатильность (60 дней)
# Аннуализированная волатильность в скользящем окне выявляет рыночные режимы:
# отчётливо виден всплеск в кризис COVID-19 (2020) и в 2022 году.

# %%
roll_vol = rets.rolling(60).std() * np.sqrt(pf.TRADING_DAYS)
fig, ax = plt.subplots()
roll_vol[["S&P 500", "Nasdaq 100", "EUR"]].plot(ax=ax, linewidth=1.1)
ax.set_title("Скользящая годовая волатильность (окно 60 дней)")
ax.set_xlabel("")
ax.set_ylabel("Волатильность (год.)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
pf.save_fig(fig, "eda_rolling_vol")
plt.show()

# %% [markdown]
# **Выводы по разделу.** Индексы акций США сильно коррелированы между собой,
# тогда как валютные контракты слабо связаны с акциями — это создаёт потенциал
# диверсификации. Волатильность нестационарна и имеет выраженные режимы, что
# мотивирует применение адаптивных методов управления портфелем.

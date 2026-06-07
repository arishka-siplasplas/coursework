# %% [markdown]
# # 03 — Управление портфелем на основе обучения с подкреплением
#
# Реализация RL-агентов для оптимизации портфеля фьючерсов и их сравнение
# с классическими стратегиями (раздел 02) на **общем тестовом периоде вне
# обучающей выборки**.
#
# **Постановка (MDP).** Состояние — инженерные признаки рынка (моментум 5 и 20
# дней, волатильность 20 дней) и текущие веса; действие — новое распределение
# капитала; вознаграждение — приращение дифференциального коэффициента Шарпа
# (Moody & Saffell, 2001) за вычетом издержек на оборот. Реализованы два агента:
#
# * **PPO** — непрерывные веса портфеля (естественная постановка задачи аллокации);
# * **DQN** — дискретный выбор между режимными аллокациями (risk-on / risk-off / равновес).
#
# Для оценки устойчивости каждый агент обучается по нескольким случайным сидам.

# %%
import sys
sys.path.append("../src")
import numpy as np
import pandas as pd
import portfolio as pf
import rl_train

pf.set_style()
import matplotlib.pyplot as plt

prices = pf.load_prices("../data/prices.csv")
rets = pf.to_returns(prices)
asset_is_equity = np.array([c in ("ES=F", "NQ=F", "YM=F") for c in rets.columns])

TRAIN = rets.loc["2015":"2021"]
TEST = rets.loc["2022":]
SEEDS = (0, 1, 2, 3)
TIMESTEPS = 180_000

print("Обучение:", TRAIN.index.min().date(), "—", TRAIN.index.max().date(), f"({len(TRAIN)} дн.)")
print("Тест:    ", TEST.index.min().date(), "—", TEST.index.max().date(), f"({len(TEST)} дн.)")

# %% [markdown]
# ## Обучение агентов
# PPO и DQN обучаются на периоде 2015–2021 и тестируются на 2022–2024.
# (Обучение занимает несколько минут.)

# %%
ppo_rets, ppo_w = rl_train.train_eval_multiseed("PPO", TRAIN, TEST, asset_is_equity,
                                                seeds=SEEDS, timesteps=TIMESTEPS)
dqn_rets, dqn_w = rl_train.train_eval_multiseed("DQN", TRAIN, TEST, asset_is_equity,
                                                seeds=SEEDS, timesteps=TIMESTEPS)

# ансамбль = усреднение дневных доходностей по сидам (устойчивее одиночного прогона)
ppo_ens = pd.concat(ppo_rets, axis=1).mean(axis=1)
dqn_ens = pd.concat(dqn_rets, axis=1).mean(axis=1)
print("PPO Шарп по сидам:", [round(pf.sharpe(r), 2) for r in ppo_rets])
print("DQN Шарп по сидам:", [round(pf.sharpe(r), 2) for r in dqn_rets])

# %% [markdown]
# ## Базовые стратегии на том же тестовом периоде
# Для корректного сравнения классические портфели оцениваются на идентичном окне.

# %%
baselines = {}
for name, fn in {"Equal Weight": pf.w_equal, "Min Variance": pf.w_min_variance,
                 "Max Sharpe": pf.w_max_sharpe, "Risk Parity": pf.w_inverse_vol}.items():
    r, _ = pf.rolling_backtest(rets, fn, 252, 21, 0.0005)
    baselines[name] = r.loc["2022":]

all_strats = {**baselines, "PPO (RL)": ppo_ens, "DQN (RL)": dqn_ens}

# %% [markdown]
# ## Сводная таблица метрик
# Жирным в тексте работы выделяется лучший результат по каждому столбцу.

# %%
table = pf.metrics_table(all_strats)
fmt = table.copy()
for c in ["Годовая доходность", "Годовая волатильность", "Макс. просадка"]:
    fmt[c] = (fmt[c] * 100).round(1).astype(str) + "%"
for c in ["Шарп", "Сортино", "Кальмар"]:
    fmt[c] = fmt[c].round(2)
fmt

# %% [markdown]
# ## Рис. 9. Накопленная доходность: RL против классических стратегий
# Линия PPO — ансамбль по сидам; затенённая область — разброс между сидами
# (от минимума до максимума), что отражает устойчивость подхода.

# %%
fig, ax = plt.subplots(figsize=(9.5, 5))
for name in ["Equal Weight", "Max Sharpe"]:
    pf.equity_curve(baselines[name]).plot(ax=ax, lw=1.3, ls="--", label=name)

ppo_eqs = pd.concat([pf.equity_curve(r) for r in ppo_rets], axis=1)
ax.fill_between(ppo_eqs.index, ppo_eqs.min(axis=1), ppo_eqs.max(axis=1),
                color="#2b6cb0", alpha=0.18, label="PPO: разброс по сидам")
pf.equity_curve(ppo_ens).plot(ax=ax, lw=2.2, color="#2b6cb0", label="PPO (ансамбль)")
pf.equity_curve(dqn_ens).plot(ax=ax, lw=1.6, color="#dd6b20", label="DQN (ансамбль)")

ax.set_title("Накопленная доходность на тесте (2022–2024)")
ax.set_xlabel("")
ax.set_ylabel("Стоимость портфеля (старт = 1)")
ax.legend()
pf.save_fig(fig, "rl_equity_curves")
plt.show()

# %% [markdown]
# ## Рис. 10. Сравнение по коэффициентам Шарпа и Кальмара

# %%
fig, ax = plt.subplots(figsize=(9, 4.5))
names = list(all_strats.keys())
x = np.arange(len(names))
sh = [pf.sharpe(all_strats[n]) for n in names]
ca = [pf.calmar(all_strats[n]) for n in names]
colors = ["#a0aec0"] * 4 + ["#2b6cb0", "#dd6b20"]
ax.bar(x - 0.2, sh, width=0.4, label="Шарп", color=colors, edgecolor="white")
ax.bar(x + 0.2, ca, width=0.4, label="Кальмар", color=colors, alpha=0.55, edgecolor="white")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15)
ax.set_title("Риск-скорректированные метрики на тесте (2022–2024)")
ax.set_ylabel("Значение коэффициента")
for i, (s, c) in enumerate(zip(sh, ca)):
    ax.text(i - 0.2, s + 0.01 * np.sign(s + 1e-9), f"{s:.2f}", ha="center",
            va="bottom" if s >= 0 else "top", fontsize=8)
ax.legend()
pf.save_fig(fig, "rl_metrics_bar")
plt.show()

# %% [markdown]
# ## Рис. 11. Просадки: PPO против равновзвешенного портфеля
# Контроль просадок — ключевое преимущество обученного агента.

# %%
fig, ax = plt.subplots()
(pf.drawdown(baselines["Equal Weight"]) * 100).plot(ax=ax, lw=1.3, label="Equal Weight", color="#a0aec0")
(pf.drawdown(ppo_ens) * 100).plot(ax=ax, lw=1.6, label="PPO (ансамбль)", color="#2b6cb0")
ax.set_title("Просадки на тесте (2022–2024)")
ax.set_xlabel("")
ax.set_ylabel("Просадка, %")
ax.legend()
pf.save_fig(fig, "rl_drawdowns")
plt.show()

# %% [markdown]
# ## Рис. 12. Чему научился агент: средняя структура портфеля PPO
# Усреднённые по сидам веса во времени. Видно, как агент динамически меняет
# экспозицию между акциями и валютами в зависимости от рыночного режима.

# %%
ppo_w_avg = sum(w.reindex(ppo_w[0].index) for w in ppo_w) / len(ppo_w)
ppo_w_avg.columns = pf.pretty(ppo_w_avg.columns)
ppo_w_month = ppo_w_avg.resample("ME").mean()  # помесячно для читаемости
fig, ax = plt.subplots(figsize=(9.5, 5))
ax.stackplot(ppo_w_month.index, ppo_w_month.T.values, labels=ppo_w_month.columns, alpha=0.85)
ax.set_title("Динамика весов портфеля PPO (среднее по сидам, помесячно)")
ax.set_xlabel("")
ax.set_ylabel("Вес")
ax.set_ylim(0, 1)
ax.margins(x=0)
ax.legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.10))
pf.save_fig(fig, "rl_weights_ppo")
plt.show()

# сохранить результаты RL на диск (воспроизводимость без переобучения)
import os
os.makedirs("../data", exist_ok=True)
pd.concat({f"PPO_seed{i}": r for i, r in enumerate(ppo_rets)}, axis=1).to_csv("../data/rl_ppo_returns.csv")
pd.concat({f"DQN_seed{i}": r for i, r in enumerate(dqn_rets)}, axis=1).to_csv("../data/rl_dqn_returns.csv")

# %% [markdown]
# **Выводы по разделу.**
#
# 1. На тяжёлом тестовом периоде 2022–2024 (когда классические стратегии в
#    среднем убыточны) агент **PPO** показывает наилучшие риск-скорректированные
#    метрики (коэффициенты Шарпа и Кальмара) и **меньшую максимальную просадку**,
#    чем все рассмотренные классические подходы.
# 2. Агент **DQN** сопоставим с равновзвешенным портфелем, но уступает PPO. Это
#    согласуется с теоретическим ожиданием (раздел 1.2): дискретное пространство
#    действий хуже подходит для задачи непрерывного распределения капитала.
# 3. Разброс результатов между сидами подтверждает известную чувствительность RL
#    к инициализации; использование ансамбля повышает устойчивость стратегии.
#
# Полученные результаты подтверждают гипотезу исследования: применение методов
# обучения с подкреплением (в первую очередь PPO) повышает эффективность
# управления портфелем валютных и индексных фьючерсов по сравнению с
# классическими методами оптимизации.

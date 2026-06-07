"""Обучение и оценка RL-агентов (PPO, DQN) для управления портфелем.

Используется Stable-Baselines3. Наблюдения нормализуются (VecNormalize),
оценка проводится строго вне обучающей выборки (out-of-sample). Для устойчивости
результата поддерживается обучение по нескольким случайным сидам.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from portfolio_env import PortfolioEnv


def _make_vecenv(returns, asset_is_equity, action_mode, cost, seed, training=True,
                 norm_stats: VecNormalize | None = None):
    def _factory():
        env = PortfolioEnv(returns, asset_is_equity, cost=cost, action_mode=action_mode)
        return Monitor(env)
    venv = DummyVecEnv([_factory])
    venv.seed(seed)
    if norm_stats is None:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=training, clip_obs=10.0)
        venv.training = training
    else:
        venv = norm_stats
        venv.set_venv(DummyVecEnv([_factory]))
        venv.training = False
        venv.norm_reward = False
    return venv


def train_agent(algo: str, train_returns: pd.DataFrame, asset_is_equity,
                timesteps: int = 150_000, seed: int = 0, cost: float = 0.0005):
    """Обучить агента (algo = 'PPO' или 'DQN'). Возвращает (model, vecnormalize)."""
    action_mode = "continuous" if algo == "PPO" else "discrete"
    venv = _make_vecenv(train_returns, asset_is_equity, action_mode, cost, seed, training=True)

    if algo == "PPO":
        model = PPO("MlpPolicy", venv, seed=seed, verbose=0,
                    n_steps=1024, batch_size=256, gae_lambda=0.95, gamma=0.99,
                    ent_coef=0.01, learning_rate=3e-4,
                    policy_kwargs=dict(net_arch=[64, 64]))
    elif algo == "DQN":
        model = DQN("MlpPolicy", venv, seed=seed, verbose=0,
                    learning_rate=1e-3, buffer_size=50_000, learning_starts=2_000,
                    batch_size=128, gamma=0.99, train_freq=4, target_update_interval=1_000,
                    exploration_fraction=0.3, exploration_final_eps=0.05,
                    policy_kwargs=dict(net_arch=[64, 64]))
    else:
        raise ValueError("algo must be 'PPO' or 'DQN'")

    model.learn(total_timesteps=timesteps, progress_bar=False)
    return model, venv


def evaluate_agent(model, vecnorm, test_returns: pd.DataFrame, asset_is_equity,
                   algo: str, cost: float = 0.0005) -> tuple[pd.Series, pd.DataFrame]:
    """Прогнать обученную политику на тестовом периоде. Возвращает (доходности, веса)."""
    action_mode = "continuous" if algo == "PPO" else "discrete"
    raw_env = PortfolioEnv(test_returns, asset_is_equity, cost=cost, action_mode=action_mode)

    # нормализация наблюдений статистиками обучающей выборки
    obs_rms = vecnorm.obs_rms
    eps, clip = vecnorm.epsilon, vecnorm.clip_obs

    def norm_obs(o):
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip)

    obs, _ = raw_env.reset()
    done = False
    while not done:
        a, _ = model.predict(norm_obs(obs).astype(np.float32), deterministic=True)
        obs, _, done, _, _ = raw_env.step(a)
    return raw_env.get_returns(), raw_env.get_weights()


def train_eval_multiseed(algo, train_returns, test_returns, asset_is_equity,
                         seeds=(0, 1, 2), timesteps=150_000, cost=0.0005):
    """Обучить по нескольким сидам. Возвращает (список доходностей, список весов)."""
    rets_list, weights_list = [], []
    for s in seeds:
        model, vn = train_agent(algo, train_returns, asset_is_equity,
                                timesteps=timesteps, seed=s, cost=cost)
        r, w = evaluate_agent(model, vn, test_returns, asset_is_equity, algo, cost=cost)
        rets_list.append(r)
        weights_list.append(w)
    return rets_list, weights_list

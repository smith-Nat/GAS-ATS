# -*- coding: utf-8 -*-
"""
gas_ats.py —— GAS-ATS 稳定化自适应阈值框架（参考伪代码 / reference pseudocode）

对应章节：第 3 节 Method，subsections "Stabilized Adaptive Mechanism"（eq.23-33）与
          "Integration with the SAC Algorithm"（eq.17-22）。

GAS-ATS = Layer-Shared ATS + 三个针对性稳定组件（正文第 871-923 行）：
  1) AdaClip（自适应裁剪）     eq.(23)-(24) [eq:adaclip_bound, eq:adaclip_gradient]
  2) EA-MS（指数平均+动量平滑） eq.(25)     [eq:alpha_ema]
  3) sigmoid 有界斜率参数化     eq.(16)     [eq:slope_bounded_parameterization]，a_min=0.5, a_max=20.0, a_init=4.0
阈值参数 θ^(l) 用标准 Adam 更新（正文第 923 行）。整体与 SAC 迭代（eq.22）交织。

说明：本文件给出 numpy 参考伪代码，忠实呈现论文数学与逻辑，便于审阅与
      代码可用性声明。接入真实训练需结合 PyTorch 训练循环（见项目 experience/）。
      运行自检：python gas_ats.py
"""

import numpy as np
from common import (
    sigmoid, threshold_parameterization, threshold_param_init,
    slope_parameterization, slope_param_init,
    lif_ats_forward, surrogate_gradient,
    sac_critic_loss, sac_target, sac_actor_loss, sample_action,
    V_TH_MIN, V_TH_MAX, A_MIN, A_MAX, A_INIT,
)

# ----------------------------------------------------------------------------
# GAS-ATS 超参数（来自论文正文）
# ----------------------------------------------------------------------------
TAU = 0.5          # AdaClip 倍数 (eq.23)
K = 10             # AdaClip 回溯窗口 (eq.23)
EPS = 1e-8         # 数值稳定项 (eq.24 分母)
BETA_EMA = 0.01    # EA-MS 指数平均系数 (eq.25)
ETA_ALPHA = 3e-5   # 斜率参数 theta_a 的 Adam 学习率 (正文第 913 行，默认学习率的 1/10)
ETA_THRESH = 3e-4  # 阈值参数 θ^(l) 的 Adam 学习率（正文第 923 行“标准 Adam”）
GRAD_CLIP_NORM = 1.0  # 全局梯度范数裁剪 (正文第 771 行)


# ----------------------------------------------------------------------------
# 组件 1：AdaClip —— 自适应梯度裁剪
# ----------------------------------------------------------------------------
def adaclip_bound(grad_norm_history, tau=TAU, K=K):
    """计算 AdaClip 裁剪界 c_t = τ · median{ ||g_{t-k}||_2 : k=1..min(K,t) }（eq.23）。

    grad_norm_history: 近期斜率梯度范数列表（按时间顺序）。
    """
    window = grad_norm_history[-K:] if len(grad_norm_history) >= K else grad_norm_history
    return tau * float(np.median(window))


def adaclip(grad, grad_norm_history, tau=TAU, K=K, eps=EPS):
    """按 AdaClip 界裁剪当前 α-梯度（eq.24）：g~ = g · min(1, c_t / (||g||_2 + ε))。"""
    c_t = adaclip_bound(grad_norm_history, tau=tau, K=K)
    g_norm = np.linalg.norm(grad) + eps
    coef = min(1.0, c_t / g_norm)
    return grad * coef, c_t


# ----------------------------------------------------------------------------
# 组件 2：EA-MS —— 指数平均 + 动量平滑
# ----------------------------------------------------------------------------
def ea_ms(alpha_current, ema_state, beta_ema=BETA_EMA):
    """更新平滑斜率 bar_α_t = (1-β_EMA)·bar_α_{t-1} + β_EMA·α_t（eq.25）。

    bar_α_t 用于前向传播；EMA 状态从计算图中“脱离”（detach），不参与反向。
    返回：(前向使用的平滑斜率, 更新后的 ema_state)。
    """
    ema_state = (1.0 - beta_ema) * ema_state + beta_ema * alpha_current
    return ema_state, ema_state  # 前向用 bar_α；ema_state 即 dettached 的历史平均


# ----------------------------------------------------------------------------
# 组件 3：sigmoid 有界斜率参数化（见 common.slope_parameterization）
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# GAS-ATS 单次训练步（与 SAC 迭代交织）
# ----------------------------------------------------------------------------
def gas_ats_train_step(
    # --- 网络与优化器状态（伪代码：用 dict 表示可学习参数与 Adam m/v） ---
    params,            # dict: 含 'theta_a'(斜率无约束参数), 'theta_th'(各层阈值参数 list)
    adam,              # dict: 含 'm_a','v_a','m_th','v_th' 以及 step 计数 t
    grad_alpha_t,      # 本步 α-梯度 g_t = ∇_α L_t（来自 SAC 反向，经代理梯度）
    grad_th_list,      # 各层阈值梯度 list（∇_θ^(l) L）
    grad_norm_history, # 近期 α-梯度范数（用于 AdaClip），会被原地更新
    ema_alpha,         # EA-MS 的 bar_α 历史状态（标量）
    lr=ETA_ALPHA, th_lr=ETA_THRESH, beta1=0.9, beta2=0.995, eps=1e-8,
):
    """执行一次 GAS-ATS 稳定化 + 参数更新（正文第 871-923 行）。

    步骤：
      (a) AdaClip 裁剪 α-梯度；
      (b) 用裁剪后梯度经 Adam 更新 θ_a（低学习率 η_α=3e-5）；得到新 α_t；
      (c) EA-MS 用 β_EMA=0.01 平滑得到前向用 bar_α_t（detached）；
      (d) 阈值参数 θ^(l) 用标准 Adam（η=3e-4）更新；
      (e) 与 SAC 的 critic/actor 更新交织（见 train_loop 注释）。
    返回更新后的 (params, adam, ema_alpha, grad_norm_history)。
    """
    adam['t'] += 1
    t = adam['t']

    # (a) AdaClip
    g_tilde, c_t = adaclip(grad_alpha_t, grad_norm_history)
    grad_norm_history.append(float(np.linalg.norm(grad_alpha_t)))

    # (b) Adam 更新 θ_a（低学习率）
    adam['m_a'] = beta1 * adam['m_a'] + (1 - beta1) * g_tilde
    adam['v_a'] = beta2 * adam['v_a'] + (1 - beta2) * (g_tilde ** 2)
    m_hat = adam['m_a'] / (1 - beta1 ** t)
    v_hat = adam['v_a'] / (1 - beta2 ** t)
    params['theta_a'] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # 由更新后的 θ_a 得到新 α_t（sigmoid 有界）
    alpha_t = slope_parameterization(params['theta_a'])

    # (c) EA-MS 平滑（前向用 bar_α_t，detached）
    bar_alpha, ema_alpha = ea_ms(alpha_t, ema_alpha)

    # (d) 阈值参数 θ^(l) 标准 Adam 更新
    for l, g_th in enumerate(grad_th_list):
        adam['m_th'][l] = beta1 * adam['m_th'][l] + (1 - beta1) * g_th
        adam['v_th'][l] = beta2 * adam['v_th'][l] + (1 - beta2) * (g_th ** 2)
        m_hat_th = adam['m_th'][l] / (1 - beta1 ** t)
        v_hat_th = adam['v_th'][l] / (1 - beta2 ** t)
        params['theta_th'][l] -= th_lr * m_hat_th / (np.sqrt(v_hat_th) + eps)

    return params, adam, ema_alpha, grad_norm_history, bar_alpha


def init_gas_ats_state(n_layers, v_th_init=1.0, a_init=A_INIT):
    """初始化 GAS-ATS 的可学习参数与优化器状态。"""
    params = {
        'theta_a': slope_param_init(a_init),                       # 全局共享斜率参数
        'theta_th': [threshold_param_init(v_th_init) for _ in range(n_layers)],  # 每层一个阈值
    }
    adam = {
        't': 0,
        'm_a': 0.0, 'v_a': 0.0,
        'm_th': [0.0] * n_layers, 'v_th': [0.0] * n_layers,
    }
    ema_alpha = slope_parameterization(params['theta_a'])  # 初始 bar_α = α_init
    grad_norm_history = []
    return params, adam, ema_alpha, grad_norm_history


# ----------------------------------------------------------------------------
# 训练循环骨架（展示 GAS-ATS 与 SAC 交织；伪代码，省略环境交互细节）
# ----------------------------------------------------------------------------
def train_loop_sketch(n_layers=2, n_steps=50_000):
    """GAS-ATS 总体训练流程骨架（对应正文第 923 行描述）。

    真实实现中：
      - 前向：用 bar_α_t 作为代理梯度斜率、用 f(θ^(l)) 作为每层阈值跑 SNN 演员；
      - 反向：SAC 损失（eq.22）经 sigmoid 代理梯度（common.surrogate_gradient）
              得到权重梯度与 α-梯度 g_t = ∇_α L_t；
      - 阈值梯度 ∇_θ^(l) L 由链式法则得到；
      - 调用 gas_ats_train_step 做稳定化更新。
    """
    params, adam, ema_alpha, grad_norm_history = init_gas_ats_state(n_layers)
    for step in range(n_steps):
        # --- 这里省略环境采样与 SNN 前向/反向，给出占位梯度 ---
        grad_alpha_t = np.random.randn() * 0.1          # 占位：∇_α L_t
        grad_th_list = [np.random.randn() * 0.05 for _ in range(n_layers)]  # 占位：∇_θ^(l) L
        params, adam, ema_alpha, grad_norm_history, bar_alpha = gas_ats_train_step(
            params, adam, grad_alpha_t, grad_th_list, grad_norm_history, ema_alpha)
        # 阈值与斜率（供前向使用）
        alpha_fwd = bar_alpha
        v_th_list = [threshold_parameterization(params['theta_th'][l]) for l in range(n_layers)]
        _ = (alpha_fwd, v_th_list)
    return params


# ----------------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("== gas_ats.py 自检 ==")
    params, adam, ema_alpha, hist = init_gas_ats_state(n_layers=2)
    print(f"init: alpha={float(slope_parameterization(params['theta_a'])):.3f}, "
          f"v_th[0]={float(threshold_parameterization(params['theta_th'][0])):.3f}, ema={float(ema_alpha):.3f}")
    # 模拟 5 步 AdaClip（此处用向量展示裁剪，真实 GAS-ATS 斜率为标量）
    for i in range(5):
        g = np.array([0.7, -0.3, 0.9]) * (1.0 + 0.2 * i)
        hist.append(float(np.linalg.norm(g)))
    g_tilde, c = adaclip(np.array([0.7, -0.3, 0.9]), hist)
    print(f"AdaClip: c_t={c:.4f}, ||g||={np.linalg.norm([0.7,-0.3,0.9]):.4f}, "
          f"||g~||={np.linalg.norm(g_tilde):.4f}")
    # 单步训练（GAS-ATS 为 layer-shared，斜率为标量；阈值每层一个标量）
    params, adam, ema_alpha, hist, bar = gas_ats_train_step(
        params, adam, 0.5, [0.1, 0.1], hist, ema_alpha)
    print(f"after 1 step: alpha={float(slope_parameterization(params['theta_a'])):.4f}, "
          f"bar_alpha={float(bar):.4f}, v_th[0]={float(threshold_parameterization(params['theta_th'][0])):.4f}")
    print("OK")

# -*- coding: utf-8 -*-
"""
common.py —— 论文算法公共基础模块（参考伪代码 / reference pseudocode）

对应章节：第 3 节 Method
  - 有界阈值参数化        eq.(12)-(14)  [eq:bounded_threshold, eq:threshold_parameterization, eq:threshold_initialization]，Vmin=0.3, Vmax=3.0
  - 有界斜率参数化        eq.(16)       [eq:slope_bounded_parameterization]，用于 S-ATS / GAS-ATS
  - LIF/ATS 膜电位与脉冲   eq.(17)-(18)  [eq:snn_membrane_update, eq:snn_spike_reset]
  - sigmoid 代理梯度      第 3.2 节中心-斜率分解（surrogate gradient）
  - SAC 损失与目标         eq.(19)-(22)  [eq:sac_action_sampling, eq:sac_target, eq:sac_losses]

说明：
  本文件用 numpy 给出“可运行参考伪代码”，目的是忠实呈现论文中的数学与逻辑，
  便于审阅与代码可用性（Code Availability）声明。它不是完整训练脚本；
  接入真实训练需结合 PyTorch 训练循环（见项目 experience/ 下 networks.py、sac.py）。
  运行自检：python common.py
"""

import numpy as np

# ----------------------------------------------------------------------------
# 全局常量（来自论文正文）
# ----------------------------------------------------------------------------
V_TH_MIN = 0.3          # 阈值有界参数化下界  (正文第 537 行)
V_TH_MAX = 3.0          # 阈值有界参数化上界  (正文第 537 行)

A_MIN = 0.5             # GAS-ATS 斜率有界参数化下界 (正文第 917-920 行)
A_MAX = 20.0            # GAS-ATS 斜率有界参数化上界
A_INIT = 4.0            # 默认代理梯度斜率 (正文第 863 行, 与 zheng2021going 一致)

BETA_LEAK = 0.5         # LIF 膜电位泄漏系数 (正文 eq.17; 论文默认 beta=0.5)
V_RESET = 0.0           # 复位电势 (正文 eq.18 取 V_reset * 1, 默认 0)


# ----------------------------------------------------------------------------
# 1. sigmoid 有界参数化（阈值与斜率）
# ----------------------------------------------------------------------------
def sigmoid(x):
    """logistic sigmoid，数值稳定实现。"""
    return 1.0 / (1.0 + np.exp(-x))


def threshold_parameterization(theta, v_min=V_TH_MIN, v_max=V_TH_MAX):
    """有界阈值映射 f(theta) = V_min + σ(theta)·(V_max - V_min)。

    对应 eq.(12) g(theta) 与 f(theta)，以及 eq.(13) V_th = f(theta)。
    保证阈值始终落在 (V_min, V_max) 内且对 theta 可微。
    """
    return v_min + sigmoid(theta) * (v_max - v_min)


def threshold_param_init(v_th_init, v_min=V_TH_MIN, v_max=V_TH_MAX):
    """由期望初始阈值反解无约束参数 theta_0（eq. 14 的逆映射）。

    theta_0 = log( (V_th,init - V_min) / (V_max - V_th,init) )
    要求 V_min < V_th,init < V_max（论文默认 V_th,init = 1.0）。
    """
    return np.log((v_th_init - v_min) / (v_max - v_th_init))


def slope_parameterization(theta_a, a_min=A_MIN, a_max=A_MAX):
    """有界斜率映射 α = a_min + σ(theta_a)·(a_max - a_min)。

    对应 eq.(16) [eq:slope_bounded_parameterization]（S-ATS / GAS-ATS 使用）。
    平滑映射，避免硬裁剪在边界处产生精确零梯度。
    """
    return a_min + sigmoid(theta_a) * (a_max - a_min)


def slope_param_init(a_init=A_INIT, a_min=A_MIN, a_max=A_MAX):
    """由期望初始斜率反解 theta_a0（对 sigmoid 参数化的 logit 反函数）。"""
    return np.log((a_init - a_min) / (a_max - a_init))


# ----------------------------------------------------------------------------
# 2. LIF / ATS 脉冲神经元前向（单步）
# ----------------------------------------------------------------------------
def lif_ats_forward(V_prev, s_prev, W, b, v_th, beta=BETA_LEAK, v_reset=V_RESET):
    """单层自适应阈值 LIF 神经元单步前向（eq. 17-18）。

    参数
    ----
    V_prev : (n,) 上一时刻膜电位
    s_prev : (n,) 上一时刻输出脉冲
    W      : (n, m) 权重矩阵
    b      : (n,)  偏置
    v_th   : 标量或 (n,) 自适应阈值（layer-shared 为标量广播，neuron-wise/homeo 为向量）
    beta   : 膜电位泄漏系数
    v_reset: 复位电势

    返回
    ----
    V_tilde : 复位前膜电位
    s       : 本时刻脉冲 (Heaviside 阶跃)
    V       : 本时刻（软复位后）膜电位
    """
    V_tilde = beta * V_prev + (1.0 - beta) * (W @ s_prev + b)   # eq.17
    s = (V_tilde - v_th >= 0).astype(float)                     # eq.18 上: Θ(·)
    V = V_tilde - s * (v_th - v_reset)                          # eq.18 下: 软复位
    return V_tilde, s, V


def surrogate_gradient(V, v_th, alpha):
    """sigmoid 代理梯度（中心-斜率分解，第 3.2 节）。

    g(V; V_th, α) = α · σ(α(V - V_th)) · (1 - σ(α(V - V_th)))
    即 sigmoid(α(V-V_th)) 对 V 的导数，在不可微的脉冲点处提供梯度。
    """
    z = alpha * (V - v_th)
    sg = sigmoid(z)
    return alpha * sg * (1.0 - sg)


# ----------------------------------------------------------------------------
# 3. SAC（Soft Actor-Critic）损失与目标（eq. 19-22）
# ----------------------------------------------------------------------------
def sac_critic_loss(Q_pred, y):
    """双 Q 网络之一的软 Bellman 残差（eq. 20 上）。"""
    return float(np.mean((Q_pred - y) ** 2))


def sac_target(r, gamma, done, Q1_next, Q2_next, a_next_logp, alpha_ent):
    """软目标值 y = r + γ(1-d)[ min_j Q'_j(o',a') - α_ent·logπ(a'|o') ]（eq. 19）。"""
    return r + gamma * (1.0 - done) * (np.minimum(Q1_next, Q2_next) - alpha_ent * a_next_logp)


def sac_actor_loss(alpha_ent, a_logp, Q1, Q2):
    """演员目标（eq. 20 下）：最大化熵加权 Q 值。"""
    return float(np.mean(alpha_ent * a_logp - np.minimum(Q1, Q2)))


def sample_action(mu, log_sigma, epsilon=None):
    """重参数化 + tanh 压缩采样动作（eq. 21）：a~ = tanh(μ + σ⊙ε)。"""
    if epsilon is None:
        epsilon = np.random.randn(*mu.shape)
    return np.tanh(mu + np.exp(log_sigma) * epsilon)


# ----------------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("== common.py 自检 ==")
    # 阈值参数化（默认 V_th,init = 1.0）
    th0 = threshold_param_init(1.0)
    print(f"threshold_param_init(1.0) -> theta0={th0:.4f}, f(theta0)={threshold_parameterization(th0):.4f}")
    # 斜率参数化（默认 α_init = 4.0）
    ta0 = slope_param_init(4.0)
    print(f"slope_param_init(4.0) -> theta_a0={ta0:.4f}, alpha={slope_parameterization(ta0):.4f}")
    # LIF 单步
    V_prev = np.zeros(3); s_prev = np.zeros(3)
    W = np.eye(3); b = np.array([0.8, 0.8, 0.8])
    Vt, s, V = lif_ats_forward(V_prev, s_prev, W, b, v_th=1.0)
    print(f"lif step: V_tilde={Vt}, spike={s}, V={V}")
    # 代理梯度
    g = surrogate_gradient(np.array([-1.0, 0.0, 1.0]), v_th=0.0, alpha=4.0)
    print(f"surrogate_gradient @ alpha=4.0: {np.round(g,4)}")
    print("OK")

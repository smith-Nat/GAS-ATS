============================================================================
algorithm_code/  ——  论文相关算法伪代码整理
============================================================================

----------------------------------------------------------------------------
一、文件清单与用途
----------------------------------------------------------------------------

1) common.py  ——  公共基础模块（被 gas_ats.py / vt_ats.py 引用）
   用途：实现稿件方法部分共用的基本运算原语。
   包含：
     - threshold_parameterization / threshold_param_init
           有界阈值映射 V_th = V_min + σ(θ)·(V_max−V_min)，及逆初始化
           （稿件 eq.12–14，V_min=0.3, V_max=3.0）
     - slope_parameterization / slope_param_init
           有界斜率映射 α = a_min + σ(θ_a)·(a_max−a_min)
           （稿件 eq.16，S-ATS/GAS-ATS 使用；a_min=0.5, a_max=20.0, a_init=4.0）
     - lif_ats_forward
           单层自适应阈值 LIF 神经元单步前向：膜电位更新 + 脉冲生成 + 软复位
           （稿件 eq.17–18）
     - surrogate_gradient
           sigmoid 代理梯度 g(V;V_th,α)=α·σ(α(V−V_th))·(1−σ(α(V−V_th)))
           （稿件第 3.2 节中心-斜率分解）
     - sac_critic_loss / sac_target / sac_actor_loss / sample_action
           SAC（Soft Actor-Critic）的软 Bellman 残差、软目标、演员目标、动作采样
           （稿件 eq.19–22）
   运行自检：python common.py

2) gas_ats.py  ——  GAS-ATS 稳定化自适应阈值框架（稿件核心方法）
   用途：实现稿件第 3 节“Stabilized Adaptive Mechanism”提出的 GAS-ATS，
         即在 Layer-Shared ATS 基础上叠加三个针对性稳定组件：
     (a) AdaClip（自适应裁剪）
         c_t = τ·median{ ||g_{t−k}||_2 : k=1..min(K,t) }，τ=0.5, K=10
         g~ = g·min(1, c_t/(||g||_2+ε))          （稿件 eq.23–24）
     (b) EA-MS（指数平均 + 动量平滑）
         bar_α_t = (1−β_EMA)·bar_α_{t−1} + β_EMA·α_t，β_EMA=0.01
         bar_α_t 用于前向；EMA 状态 detached；θ_a 用 Adam（η_α=3e-5）更新
                                                   （稿件 eq.25）
     (c) sigmoid 有界斜率参数化（见 common.slope_parameterization，a_min=0.5,
         a_max=20.0, a_init=4.0）
         阈值参数 θ^(l) 用标准 Adam（η=3e-4）更新；整体与 SAC 迭代交织
                                                   （稿件 eq.22，正文第 923 行）
   关键函数：
     - adaclip_bound / adaclip        AdaClip 裁剪界与裁剪
     - ea_ms                          指数平均平滑
     - gas_ats_train_step             单次 GAS-ATS 稳定化 + 参数更新
     - init_gas_ats_state / train_loop_sketch  初始化与训练骨架
   运行自检：python gas_ats.py


----------------------------------------------------------------------------
二、使用方法
----------------------------------------------------------------------------
- 这些是 numpy 参考伪代码，不依赖 PyTorch，可直接运行自检测：
      python common.py
      python gas_ats.py
      python vt_ats.py
- 它们忠实呈现论文中的数学与逻辑，但“不是”完整训练脚本。
- 接入真实训练需结合 PyTorch 训练循环，可参考项目 experience/ 下的：
      networks.py（创建自适应阈值 LIF 节点，含 VT-ATS 的 vt_err_mode / vt_sg_scale）
      sac.py（SpikingActor，SAC 损失与动作采样）
      run_vt_ablation_experiments.py（VT-ATS 消融实验调度）
      models/adaptive_lif.py（VTSAdaptiveLIFNode，vt_update 控制律实现）

----------------------------------------------------------------------------
三、重要说明（来源与保真度）
----------------------------------------------------------------------------
- GAS-ATS（gas_ats.py + common.py 相关部分）：
      完整、逐式地抽取自本稿件 main_eng_neurocomputing.tex 第 3 节的公式，
      可直接对照稿件 eq.12–25 与正文阅读。

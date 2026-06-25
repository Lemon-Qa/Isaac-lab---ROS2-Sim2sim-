# RL Training (基于 unitree_rl_lab / Isaac Lab)

本目录是叠加在宇树官方 [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) 框架之上的**自定义训练代码**，并非完整框架副本。它包含 Go2 速度运动策略训练所需的修改，以及一个抗扰动研究实验（MOB，Momentum-based Observer）。

## 目录说明

```
rl_training/
├── scripts/                                  # 放到 unitree_rl_lab/scripts/rsl_rl/ 下
│   ├── eval_mob.py                           # 抗扰评测：不同外力下的存活率扫描
│   ├── play_push.py                          # 带外力推动的可视化回放
│   └── play.py                               # 策略回放 + 导出 ONNX（含关节顺序打印）
├── source/                                   # 镜像 unitree_rl_lab 的相对路径
│   └── unitree_rl_lab/unitree_rl_lab/
│       ├── assets/robots/unitree.py          # (修改) 机器人资产配置
│       ├── tasks/locomotion/mdp/observations.py   # (修改) 新增 mob_external_force 观测
│       └── tasks/locomotion/robots/
│           ├── go2/velocity_env_cfg.py       # (修改) 原始 Go2 环境配置
│           └── go2_mob/                       # (新增) MOB 抗扰实验环境
│               ├── __init__.py               # 注册 Baseline / Proposed 两个任务
│               ├── velocity_env_cfg_baseline.py   # 基线：45 维观测 + 课程化推力
│               ├── velocity_env_cfg_mob.py        # 提出方法：48 维观测 (+3 维力估计)
│               ├── events.py                 # 课程化外力施加
│               └── mob_ppo_cfg.py            # PPO 训练超参
├── results/                                  # 评测结果 CSV
└── changes_against_unitree_rl_lab.patch      # 对官方已有文件修改的完整 diff
```

## 如何复现

1. 克隆官方框架并按其文档完成 Isaac Lab 环境安装：

```bash
git clone https://github.com/unitreerobotics/unitree_rl_lab.git
```

2. 将本目录的自定义代码叠加进去：

```bash
# 新增文件直接复制（go2_mob/、脚本）
cp -r rl_training/source/unitree_rl_lab/* <path>/unitree_rl_lab/source/unitree_rl_lab/
cp rl_training/scripts/*.py <path>/unitree_rl_lab/scripts/rsl_rl/

# 对官方已有文件的修改可改用 patch 应用，便于查看改动
cd <path>/unitree_rl_lab && git apply /abs/path/changes_against_unitree_rl_lab.patch
```

3. 训练：

```bash
# 基线（无力估计）
python scripts/rsl_rl/train.py --task Unitree-Go2-MOB-Baseline --headless
# 提出方法（带 MOB 力估计观测）
python scripts/rsl_rl/train.py --task Unitree-Go2-MOB-Proposed --headless
```

4. 评测（不同外力档位下的存活率扫描）：

```bash
python scripts/rsl_rl/eval_mob.py \
    --task Unitree-Go2-MOB-Baseline \
    --ckpt_path logs/.../model_XXXX.pt \
    --eval_forces 0,20,40,50,60,70,80,90,100,120,150 \
    --episodes_per_force 200 --num_envs 64 --headless
```

## MOB 实验简介

- **动机**：让策略显式感知所受外力，提升抗扰鲁棒性，尤其是对训练分布外（>50N）大力的泛化。
- **方法**：通过有限差分线性加速度、足端接触力之和与标称质量估计机身外力（3 维），作为额外观测输入策略网络。
- **对照**：Baseline（45 维观测）vs Proposed（48 维观测），其余训练条件完全一致，唯一变量为 MOB 观测。

> 注：`results/` 中为 3500 轮 checkpoint 的初步评测结果，两模型差异尚未充分体现，分析见结果 CSV。完整结论需训练至收敛（计划 10000 轮）后重新评测。

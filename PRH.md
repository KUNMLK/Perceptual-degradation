# G1 感知退化与双策略交接实验

基线来自 [bilnd_depth_lab 的 e2de551](https://github.com/KUNMLK/bilnd_depth_lab/tree/e2de551b0cd3117d4d6f0b1ee535f7bc9055083b)。新仓库保留原 Python 包名和任务名。实验代码面向仿真。阈值、损失权重和故障强度都是待验证的起始值，仓库不包含训练好的权重或性能结论。

## 1. 准备两份策略

按 [README](README.md) 安装环境、准备 G1 资产。已有服务器上两个项目使用相同的 Python 包名，以下命令在新仓库根目录执行。每次切换 conda 环境后，优先从当前仓库导入包。

```bash
cd /root/gpufree-data/Perceptual-degradation
export PYTHONPATH="$PWD/source/bilnd_depth_lab${PYTHONPATH:+:$PYTHONPATH}"
export UNITREE_ROS_DIR=/root/gpufree-data/unitree_ros
export UNITREE_MUJOCO_DIR=/root/gpufree-data/unitree_mujoco
find /root/gpufree-data -type f \( -path '*/g1_blind/*/model_*.pt' -o -path '*/g1_student/*/student_*.pt' \) | sort -V
read -rp 'Blind PPO .pt: ' BLIND
read -rp 'Depth Student .pt: ' STUDENT
export BLIND STUDENT
```

Blind 接受 480 维本体历史，Student 额外使用三帧 38×64 深度。只有 Teacher 权重时，先运行 README 的 Depth Student 蒸馏。两份文件应来自可信来源，保留各自目录中的 joint_names.json 和 deployment.json。缺失元数据时沿用原项目默认值，请先核对关节顺序与增益。PRH 要访问 CNN，因此使用 PyTorch 文件。训练后会校验这两份文件的 SHA-256。

## 2. 在 Isaac Lab 训练 PRH

```bash
conda activate isaaclab
export PYTHONPATH="$PWD/source/bilnd_depth_lab${PYTHONPATH:+:$PYTHONPATH}"
python scripts/rsl_rl/train_prh.py --task G1-Depth-Student-Velocity-v0 \
  --blind "$BLIND" --student "$STUDENT" --headless --num_envs 64 --max_iterations 500 --seed 42
tensorboard --logdir logs/prh
```

先用 8 个环境、2 次迭代检查安装。每次迭代包含 24 次交互和更新。每 100 次及末次保存 logs/prh/时间戳/prh_N.pt。这里冻结两个基策略，只训练可靠性网络和交接适配器，不更新 PPO。训练中用仿真标签控制路由，让初始阶段就有切换样本。评测与交互模式只使用预测分数。训练中的 label_switch_rate 不能作为推理检测率。

- 最新深度帧按每环境独立的相位受到 40 步故障，随后恢复，周期 100 步。三帧历史随时间滚动，环境重置时清空。缺失像素和深度误差达到 0.18 m 的像素标为不可靠。局部标签池化到 5×8，以 BCE 监督预测图。冻结的静态画面可能仍有用，这套标签评估深度偏差，无法保证检测所有冻结。
- Q 为局部可靠性均值。初始从 Blind 判断，Q ≥ 0.75 进入 Student，Q ≤ 0.45 退回 Blind，中间保持原策略。干净参考和标签不会传入推理控制器。
- 保留预测权重 ≥ 0.5 的 Student 特征，空间加权池化得到 32 维向量。高置信 Student 帧更新缓存，超过 15 步失效。向 Blind 切换时执行 a_blind + β·adapter，β 在 15 步内衰减到零。只向交接模块传入缓存。适配器用上一步动作和干净 Student 参考构造有界残差目标，采用均方误差。恢复 Student 时直接硬切换，需单独检查恢复方向的跳变。

## 3. 在 MuJoCo 交互和评测

```bash
conda activate mujoco
export PYTHONPATH="$PWD/source/bilnd_depth_lab${PYTHONPATH:+:$PYTHONPATH}"
read -rp 'PRH .pt: ' PRH
python drive.py --role prh --blind "$BLIND" --student "$STUDENT" --checkpoint "$PRH"
```

也可以直接运行 python drive.py 选 4。默认匹配最新修改的 PRH 权重和各自的最终策略文件，匹配失败时显式指定三份路径。终端按 W 前进、B 看深度、G 切换有效深度像素 75% 丢失、R 重置。查看 Student/Blind、Q 和 β。G 只注入故障，不强制切换。交互测试的丢失只作用于有效射线，离线评测的丢失作用于全图。

无桌面服务器可运行固定速度评测。默认同场景、相同随机种子下每种模式运行一次，故障时间按 50 Hz 的控制步计数。

```bash
python scripts/rsl_rl/eval_prh.py --blind "$BLIND" --student "$STUDENT" --prh "$PRH" \
  --terrain course --level 5 --seed 42 --vx 0.5 --fault blackout --start 100 --duration 75
```

| 模式 | 动作来源 |
| --- | --- |
| blind / student | 单独执行对应策略 |
| hard | Q 单阈值 0.6 |
| hysteresis | 双阈值，无交接修正 |
| no_token | 完整模型推理时置零缓存，用于检查依赖性 |
| prh | 双阈值、可靠特征与衰减残差 |

故障可选 clean、dropout（75%）、occlusion（中间 48 列）、noise（标准差 0.36 m）、freeze、blackout。每次运行输出 logs/prh_eval/时间戳 目录，保存配置、逐步 CSV 和 summary.csv。jump 是 29 维策略动作差的 L2 范数，非关节角度。vx_rmse 使用机身航向下的前进速度。检测指标用 0.6 划分标签与预测，单策略行也记录同一检测器在各自轨迹上的诊断值。分母为零则留空。limit 表示步数耗尽，只有 finish 算完成赛道。

以上对照共用同一 PRH 权重，计算两个策略，不能用于比较单个 Actor 的推理延迟。单次结果不足以报告成功率。正式实验需用多种地形、种子和故障时刻，并对无缓存模型单独重训。当前未包含论文对手方法、硬件部署或其性能复现。

## 4. 自检

```bash
python -m unittest discover -s tests -p test_prh.py -v
python -m unittest discover -s tests -v
```

第一个命令使用随机策略和模拟批量环境检查训练及权重回读。第二个命令还需要 README 列出的导出依赖和两套机器人资产才能运行全部测试。

## 直行训练实验

激活 isaaclab 后运行 `bash scripts/train_straight.sh smoke` 检查四阶段、蒸馏和回放能否串通。用 `bash scripts/train_straight.sh train` 从头训练 Blind 和 Teacher 各 5000 轮，再用新 Teacher 蒸馏 Student 3000 轮。可用 SEED、PPO_ENVS、DEPTH_ENVS 指定种子和并行数。每次单独创建 logs/straight 下的目录，三个 txt 文件指向真实权重，drift.txt 保存平地结果。原 checkpoints 链接不变。

单独执行 train.py 或 train_staged.py 时传入 `--straight_training` 启用。每个 10 秒指令段有 30% 概率固定零横移和零转速，20% 概率零横移并用段首朝向作为目标，转速为 0.5 倍包裹后的角误差，限幅 ±0.3 rad/s。两类均在 0.3–0.8 m/s 采样。另有 48% 常规速度指令和 2% 站立。PPO 偏航速度奖励权重为 2，两个直行分组额外奖励 0.5 exp(−(航向误差/15°)²)。Student 仅模仿 Teacher，沿用同样的指令采样。保留原有镜像机制和观测尺寸，未添加绝对航向输入。

平地 play.py 传入 --vx 后始终使用零转速、零横移，不加航向反馈。Drift 只记录环境 0 首回合重置前的位移、累计偏航及最大绝对偏差。正式脚本用 999 步避开 20 秒超时重置。用相同种子和指令对照旧权重，同时检查时间、前进距离、偏航和横移，避免把停步当成改善。训练种子和评估种子应分别记录，正式比较还需独立种子和转向测试。

确认基策略效果后，设置 RUN 为脚本打印的正式结果目录，在已配置 Isaac Lab 的终端执行：

```bash
export BLIND="$(cat "$RUN/Blind.txt")"
export STUDENT="$(cat "$RUN/Student.txt")"
python scripts/rsl_rl/train_prh.py --task G1-Depth-Student-Velocity-v0 \
    --blind "$BLIND" --student "$STUDENT" --headless --num_envs 64 --max_iterations 500 --seed 42
```

新基策略需要配套训练 PRH。旧 PRH 仅用于原有权重组合。

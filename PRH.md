## PRH v3 实验

原始 train_prh.py 仍默认 v1，v2 脚本继续可用。仓库根目录下运行，冻结 Blind 和 Student，不读 Teacher。RUN 可显式指定同一轮直行训练的记录目录，未设置时选择最新写入 Student.txt 的正式批次。先核对终端打印的两个文件。

```bash
conda activate isaaclab
bash scripts/prh_v3.sh smoke && bash scripts/prh_v3.sh train
# 另一个终端
tensorboard --logdir logs/prh_v3 --port 6006
```

短测 8 个环境 5 轮，正式默认 NUM_ENVS=64、ITERS=500、SEED=42、HORIZON=25、ACTION_SCALE=10。每轮 24 步。每次独立保存到 logs/prh_v3，RUN 下的 prh_v3_smoke.txt 和 prh_v3_train.txt 分别记录最新短测和正式文件。相同配置重跑会更新对应记录，可用 PRH_V3 指定历史文件。旧 PRH 权重不用于初始化 v3。

### 训练和部署

- 随机分组后，一半环境一直执行退化 Student，提供延迟监督，另一半实际切换。前约三分之一迭代用单步动作标签引导路由，并在部分切换环境中强制故障期交接来收集训练样本。之后和推理时只使用网络估计。训练结束时未满窗口的尾部样本不生成未来标签。
- 令 E = 2 倍平面速度平方误差 + 0.5 倍偏航角速度平方误差 + 4 倍机体坐标系重力投影水平分量平方和。用最近干净段的 E 指数移动平均作基线（更新率 0.1）。每步代价是 ACTION_SCALE × 同状态动作 MSE，加上故障期间高于基线的跟踪误差（截断到 0–4）。结束帧排除重置后的跟踪误差。默认窗口 25 步（0.5 秒），按 0.97 折扣取加权均值，另加故障期间非超时终止的 4 倍折扣惩罚。可靠性目标为 exp(−总代价)。窗口在回合或故障类型边界截断。该代理不能消除地形、外力和指令变化的影响，也未直接衡量 Blind 的优势。
- 只使用当前和历史观测做决策。v2 输入之外，增加最近重复帧计数、重复标记、持续时间与机体运动的乘积、缺失率移动平均和四块缺失率。局部质量图监督和单步动作监督仍参与训练。高分时缓存冻结的 32×5×8 网格及可靠性权重，最多保留 15 步。每步重新计算注意力和投影，形成 2×2×8 的空间 Token，允许交接损失更新筛选器。长时间退化后恢复时缓存已过期。
- 保留 0.45 / 0.75 滞回和硬选择。共享适配器额外输入方向标志，在两个方向上都对选中动作作有限残差修正，15 步内衰减。反向切换重启窗口，重置清空对应环境状态。TensorBoard 看 PRH3/future_mae、future_target、future_pred、to_blind_rate、to_student_rate、handover_fraction、adapter_loss、teacher_gate。第一轮 24 步不足默认窗口，future MAE 显示 pending/off。训练统计不代表通关率。

### 配对评估与消融

```bash
conda activate mujoco
# 优先验证上次的失败场景与双向交接
FAULTS="dropout freeze blackout occlusion" MODES="student no_future no_temporal no_spatial no_token one_way prh" bash scripts/prh_v3.sh eval
# 全部六种感知条件和十一种模式
bash scripts/prh_v3.sh eval
```

默认沿用 v2 的 Level 5、seed 42、0.5 m/s、最多 2200 步，START=100、DURATION=75、DROPOUT=0.05、NOISE_M=0.2。更改 START、LEVEL、SEED 和退化持续时间进行重复实验。每批 logs/prh_v3_eval/seed-*/comparison.csv 汇总结果。To_B、To_S 是各方向切换当步平均 L2 跳变，jump15 使用包含切换帧的完整 15 步且排除窗口内反向切换，空白表示无样本。逐帧 score 为当前模式评分，future_score 是未来可靠性预测，action_target 和 action_mae 仅指单步动作监督。切换后的轨迹没有持续执行 Student 的反事实标签，故未来风险不报告 bad_frame_recall。

| 训练开关 | 单权重评估模式 | 作用 |
|---|---|---|
| NO_FUTURE=1 | no_future | 用单步动作评分，关闭未来风险路由 |
| NO_TEMPORAL=1 | no_temporal | 去掉新增统计，保留 v2 的三帧及帧差 |
| NO_SPATIAL=1 | no_spatial | 用全局池化重复填充四格 |
| ONE_WAY=1 | one_way | 恢复 Student 时关闭残差 |

直接评估是同一权重的推理消融。正式训练消融可组合开关，训练与评估均传入相同开关以定位记录文件，例如：

```bash
conda activate isaaclab
NO_TEMPORAL=1 bash scripts/prh_v3.sh train
conda activate mujoco
NO_TEMPORAL=1 MODES=prh bash scripts/prh_v3.sh eval
```

关闭的模块不会因切换评估模式重新启用。建议固定训练预算和评估种子，对照原版 v2，分开统计两个方向的跳变。drive.py 可通过 --role prh 和显式 --checkpoint、--blind、--student 加载配套权重。

## PRH v2 实验

v1 仍是 train_prh.py 的默认版本。使用下列脚本显式选择 v2。它优先读环境变量 RUN，否则选择最近生成 Student.txt 的 logs/straight/train-* 目录。先核对打印的两个文件。若需指定批次，设置 RUN 为该目录。训练冻结 Blind 和 Student，Teacher 不参与。每次训练单独保存权重，指向最新短测和正式权重的文件分别是 RUN 下的 prh_v2_smoke.txt 和 prh_v2_train.txt。

```bash
conda activate isaaclab
bash scripts/prh_v2.sh smoke && bash scripts/prh_v2.sh train
# 另一个终端可查看训练指标
tensorboard --logdir logs/prh_v2 --port 6006
```

短测 8 环境 2 轮。正式默认 NUM_ENVS=64、ITERS=500、SEED=42、ACTION_SCALE=10。每轮 24 步。日志在 logs/prh_v2。检查 PRH/action_mae、pixel_mae、switch_rate、handover_fraction、adapter_loss 以及 teacher_gate。若一直没有交接样本，adapter_loss=0 无法说明已经学好。先在验证集标定 scale 和阈值，再固定参数进行多种子测试。

### 模型与监督

- 局部 5×8 可靠性图输入三帧深度及相邻帧绝对差。局部标签统计未缺失且绝对误差小于 0.18 m 的像素比例。
- 全局分支输入本体历史、Student CNN 池化特征、局部可靠性、零值比例和两次帧差。训练目标为 exp(−ACTION_SCALE × MSE)，MSE 在同一状态下对比干净和退化三帧对应的 29 维 Student 原始动作。该目标衡量动作敏感性，不能直接解释为成功概率或 Blind 的相对优势。推理仅使用退化观测和本体状态。
- 前约三分之一迭代用动作标签控制路由，此后用预测分数。滞回阈值 0.45 / 0.75。切换到 Blind 时，可靠区域的 32 维视觉摘要最多保留 15 步。1×1 卷积学习空间权重，用干净特征的可靠区域摘要监督。缓存跨步截断梯度。适配器拟合有界残差并惩罚动作跳变，15 步内衰减。恢复 Student 时直接切换。
- 每个环境随机交替 15–100 步正常观测与 5–150 步退化。五类故障等概率采样。像素丢失率一半在 0.5%–10%，一半在 10%–100%。高斯噪声标准差 0.01–0.5 m。随机位置的竖直遮挡条宽度为图宽的 5%–90%（取整）。冻结复用上一次观测，全黑将整帧清零。只有最新帧被修改。Isaac Lab 以深度小于 3 m 近似有效射线，MuJoCo 使用真实命中掩码。

### MuJoCo 配对评估

```bash
conda activate mujoco
bash scripts/prh_v2.sh eval
# 从第一帧起持续退化，便于与旧的持续退化实验比较
LEVEL=3 START=0 DURATION=2200 DROPOUT=0.05 NOISE_M=0.2 bash scripts/prh_v2.sh eval
```

默认读取同批次正式权重，可设置 PRH_V2 指定 .pt。默认 Level 5、0.5 m/s、2200 步上限、100 步后退化 75 步。测试 clean、dropout、occlusion、noise、freeze、blackout，每组运行七种模式。blind 和 student 为固定策略，hard 为 0.6 单阈值，hysteresis 为无适配器的双阈值，pixel 用局部均值驱动完整交接，no_token 将缓存输入置零，prh 为完整 v2。no_token 是推理时消融。相同 seed 只保证初始设置及随机序列匹配，不保证不同动作产生相同后续观测。

输出 logs/prh_v2_eval/时间戳/{run.json,summary.csv,各模式.csv}。逐帧 score 是实际路由分数，pixel_score 是局部平均，action_score 是全局预测，action_target 在决策后用仿真干净图计算，仅用于评价。bad_frame_recall 按各自目标小于 0.6 统计，跨分数类型不要直接比较。重点比较通关、摔倒位置、切换次数、跳变和恢复轨迹。评估同一故障下的 v1 和 v2 时，用相同基础权重分别训练，并在 eval_prh.py 显式传 --profile varied 和相同故障参数。v1 默认仍使用 legacy 退化。两版本均校验基础权重哈希。

交互测试可在 mujoco 环境显式指定同一批次的三个文件：

```bash
python drive.py --role prh --blind "$(cat "$RUN/Blind.txt")" --student "$(cat "$RUN/Student.txt")" --checkpoint "$(cat "$RUN/prh_v2_train.txt")"
```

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

也可以直接运行 python drive.py 选 4。默认匹配最新修改的 PRH 权重和各自的最终策略文件，匹配失败时显式指定三份路径。聚焦终端按 W 前进，B 显示深度图，M 切换运动信息，R 重置。重置会清空感知历史、Token 和切换计数，保留故障选择及强度。

| 按键 | 效果 | 默认值 |
|---|---|---|
| 0 | 恢复正常输入 | 启动时正常 |
| 1 | 随机丢失有效深度像素 | 75% |
| 2 | 遮挡中间连续列 | 75% 图宽 |
| 3 | 向有效深度加入高斯噪声 | 标准差 20 cm |
| 4 | 冻结上一次输入帧 | 持续至关闭或切换 |
| 5 | 全黑 | 持续至关闭或切换 |
| G | 开关上次选中的故障 | 首次为随机丢失 |
| + / - | 分别调节 1、2、3 的强度 | 每次 5 个百分点或 5 cm |

Student 和 PRH 使用与离线评估 varied 模式相同的三帧故障生成逻辑。运行时深度小窗显示网络输入的最新帧。按 0 后前两帧历史会随控制步逐步更新。暂停期间只预览，Blind 和 Teacher 的故障仅影响预览。故障按键不强制路由。界面显示当前分支、Q、β、Token 年龄及本轮切换次数。

PRH v3 可选择仅在切入 Blind 时补偿，恢复 Student 时直接切换。以下命令复用已训练的权重，按预测分数自主切换。

```bash
python drive.py --role prh --blind "$BLIND" --student "$STUDENT" --checkpoint "$PRH" \
    --handover one_way --handover_steps 30
```

完整 v3 权重默认双向补偿 15 步。可用 `--handover two_way` 选择双向模式。交接时长独立于 Token 的 15 步有效期。仅支持 v3 的自定义交接参数。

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

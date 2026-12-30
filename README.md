# Panda 第一关节 RSI 最小闭环实验

本项目以 Franka Panda 第一关节为对象，通过 GP、EI 和 PyBullet 实现 PID 参数的逐次实验优化。其他六个关节保持预设姿态。控制参数在一次实验中固定，外层优化在实验之间更新参数。

## 1. 运行环境

已记录环境为 Windows 11、Python 3.12.10。依赖版本见 requirements.txt。该实验不需要 PyTorch 或 GPU。仿真程序采用 PyBullet GUI，完整控制实验需要可用的桌面图形环境。

在解压后的项目根目录打开 PowerShell，创建环境并安装依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

以下命令中的 python 均可替换为 `.\.venv\Scripts\python.exe`，无需修改系统脚本执行策略。

## 2. 先检查已有成果

```powershell
python verify_submission.py
python verify_submission.py --load-model
```

第一个命令核验原始快照文件摘要、模型相对路径和回溯8条记录的采样数量。第二个命令额外在 DIRECT 模式加载机械臂，检查七个旋转关节，不执行运动或生成新实验。安装依赖的干净环境尚未单独测试。

## 3. 重新分析已有数据

```powershell
python analyze_all_experiments.py
python rsi_optimizer.py
```

分析程序重新生成 analysis_results 中的指标和图片。优化程序重新计算历史排名并写出 next_pid_candidate.json。这两步不执行新的机械臂轨迹，但会覆盖当前工作副本中的派生结果。提交时保存的输出仍保留在 evidence/original_outputs。

## 4. 执行新的自动闭环

```powershell
python run_rsi_loop.py | Tee-Object -FilePath run_log.txt
```

此命令会打开仿真窗口、自动启动实验并生成新CSV，最多运行8轮，也可能按连续3轮改善小于0.001的规则提前停止。当前包带有全部18条历史记录，因此直接运行时从现有最优值附近继续搜索，不是在重演报告中的最初8轮。GUI运行期间不要关闭仿真窗口。

若希望从报告中的8轮之前的历史状态发起一次新尝试，先运行下面的准备程序。

```powershell
python prepare_replay.py
```

它在项目旁创建独立的新目录，保留此前10条 RSI 记录与 kp/ki/kd 数据，不改动提交快照。进入程序打印的新目录，再执行 run_rsi_loop.py 并保存日志。该起点依据文件时间和历史排名重建，软件版本及数值环境变化可能影响后续推荐，不能保证每次产生完全相同的候选序列。

## 5. 重复性验证与平滑基准

```powershell
python validate_rsi_repeatability.py
python test_pid_smooth_baseline.py
```

第一项固定历史最优参数进行5次新验证，会打开GUI并保存新结果。第二项用于平滑轨迹基准实验，窗口操作提示以程序输出为准。这些是可选的新实验步骤，整理提交包时没有运行。报告使用的五次数据为时间戳104340至104427的CSV，另一个101404至101454批次也按原样保留，勿把两批统计结果混合。

## 6. 方法与结果口径

- 控制频率240 Hz，7 s五次多项式轨迹及2 s保持，完整实验2160个采样点。
- 优化对象为 Kp、Ki、Kd，范围分别为20～120、0.01～2、2～25。
- 优化器归一化基准为70、0.1、8。平滑轨迹性能对照组为50、0.5、8，两组用途不同。
- 权重依次为IAE 0.40、超调0.18、力矩平方积分0.12、最终误差0.18、稳定延迟0.12，具体参考尺度以 rsi_optimizer.py 为准。
- 历史最优参数约为119.98778591、0.02412550、2.20114563，已存目标函数0.41213698489470774。
- 18条历史记录不等同于18轮自动闭环。8轮候选对应表的证据边界见 evidence/README.md。
- 已存下一组推荐参数尚未经过验证，不应当作最终最优参数。
- rsi_objective.py 是旧四项评价脚本，未被总控程序调用，本提交包不将其作为评分入口。
- 本实验验证控制参数层面的反馈优化，尚无神经网络训练、代码自主重写或抗扰动鲁棒性结论。

## 7. 主要文件

| 文件或目录 | 用途 |
|---|---|
| run_rsi_loop.py | 自动调用分析、优化和实验程序 |
| rsi_optimizer.py | 五项评分、GP建模、EI参数搜索 |
| analyze_all_experiments.py | 根据已有CSV重新计算指标 |
| test_pid_smooth.py | 从JSON读取参数并运行单次平滑轨迹 |
| validate_rsi_repeatability.py | 固定最优参数的5次验证 |
| panda_pybullet.urdf、assets | 可移植模型与网格资源 |
| experiments | 原始实验数据及已有重复性统计 |
| evidence | 迭代回溯表、环境与来源记录、原始输出快照 |

## 8. 模型来源与整理改动

模型网格来自 [Gepetto/example-robot-data](https://github.com/Gepetto/example-robot-data) 的 panda_description，所用本地提交见 evidence/model_provenance.json。该目录README标注上游为 [franka_ros/franka_description](https://github.com/frankaemika/franka_ros/tree/noetic-devel/franka_description)。随包保留模型许可证和第三方说明。

提交整理仅将URDF网格的个人电脑绝对路径改成包内相对路径，未修改质量、惯量、关节限制或网格字节。原控制、分析、优化和重复性程序均原样复制。新增的校验与工作目录准备程序用于复现材料整理。模型来源不能用来证明整个课程项目代码均来自同一上游仓库。

## 9. 代码仓库提交

将本目录的内容解压后上传至你自己的GitHub仓库，不要只上传ZIP。README应出现在仓库首页，experiments、assets和evidence应保持目录结构。无需上传.venv、.idea或电脑缓存目录。上传后确认仓库页面能打开、文件完整，再把实际仓库网址填入纸质报告。若仓库为私有，需确保教师能够访问。

本包只包含最小闭环实验，第一部分RSI综述报告需单独提交。此处不自动创建或发布远程仓库。

## 10. 本次整理验证

已在独立副本中执行数据分析与GP优化，两者退出码均为0，重新计算的最优目标函数为0.41213698489470774，与已存排名一致。已完成文件摘要、2160采样点和DIRECT模型加载检查。未执行新轨迹实验，未测试全新电脑上的依赖安装。详细结果见 evidence/offline_verification.json。

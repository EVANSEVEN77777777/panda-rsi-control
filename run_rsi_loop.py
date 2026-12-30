
# -*- coding: utf-8 -*-

"""
Franka Panda 单关节 RSI 全自动闭环系统

控制对象：
    Panda 第一个旋转关节

其他关节：
    保持原始初始角度

自动流程：
    1. 运行实验数据分析程序
    2. 运行 RSI 贝叶斯优化程序
    3. 自动读取推荐 PID 参数
    4. 自动启动 Panda 仿真实验
    5. 自动保存实验数据
    6. 重新分析实验数据
    7. 重新优化 PID 参数
    8. 根据收敛条件决定是否继续

注意：
    不修改原来的三个 Python 文件。
    仅在 PyBullet 仿真环境中运行。
"""

import csv
import json
import math
import subprocess
import sys
import importlib.util

from pathlib import Path


# ============================================================
# 1. 项目路径
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

ANALYZER_FILE = (
    PROJECT_DIR / "analyze_all_experiments.py"
)

OPTIMIZER_FILE = (
    PROJECT_DIR / "rsi_optimizer.py"
)

TEST_FILE = (
    PROJECT_DIR / "test_pid_smooth.py"
)

CANDIDATE_FILE = (
    PROJECT_DIR
    / "rsi_results"
    / "next_pid_candidate.json"
)

RANKING_FILE = (
    PROJECT_DIR
    / "rsi_results"
    / "rsi_training_ranking.csv"
)

RSI_EXPERIMENT_DIR = (
    PROJECT_DIR
    / "experiments"
    / "rsi"
)


# ============================================================
# 2. 自动优化停止条件
# ============================================================

# 最多自动进行8轮新实验
MAX_ITERATIONS = 8

# 连续3轮没有明显改善则停止
PATIENCE = 3

# RSI Objective 至少改善0.001才算有效改善
MIN_OBJECTIVE_IMPROVEMENT = 0.001

# 当前实验应有2160个采样点
EXPECTED_SAMPLES = 2160


# ============================================================
# 3. 检查原有文件
# ============================================================

def check_project_files():

    required_files = [
        ANALYZER_FILE,
        OPTIMIZER_FILE,
        TEST_FILE,
        PROJECT_DIR / "panda_pybullet.urdf"
    ]

    print("\n========== 检查项目文件 ==========")

    for file in required_files:

        if not file.exists():

            raise FileNotFoundError(
                f"找不到必要文件：{file}"
            )

        print("检查通过：", file.name)

    RSI_EXPERIMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n项目文件检查完成！")


# ============================================================
# 4. 自动运行原有 Python 程序
# ============================================================

def run_python_program(file_path, description):

    print("\n" + "=" * 60)

    print(description)

    print("=" * 60)

    result = subprocess.run(
        [
            sys.executable,
            str(file_path)
        ],
        cwd=str(PROJECT_DIR),
        check=False
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"{file_path.name} 运行失败！"
            f"退出代码：{result.returncode}"
        )

    print(f"\n{file_path.name} 执行成功！")


# ============================================================
# 5. 运行数据分析和 RSI 优化
# ============================================================

def update_rsi_model():

    # 第一步：重新分析全部实验
    run_python_program(
        ANALYZER_FILE,
        "第一步：自动分析全部实验数据"
    )

    # 第二步：重新训练 GP 并推荐参数
    run_python_program(
        OPTIMIZER_FILE,
        "第二步：自动执行 RSI 贝叶斯优化"
    )

    print("\nRSI 模型更新完成！")


# ============================================================
# 6. 读取下一轮 PID 参数
# ============================================================

def read_candidate():

    if not CANDIDATE_FILE.exists():

        raise FileNotFoundError(
            "找不到 RSI 推荐参数文件！"
        )

    with open(
        CANDIDATE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    params = data.get(
        "recommended_parameters",
        data
    )

    candidate = {
        "Kp": float(params["Kp"]),
        "Ki": float(params["Ki"]),
        "Kd": float(params["Kd"])
    }

    for name, value in candidate.items():

        if not math.isfinite(value):

            raise ValueError(
                f"{name} 参数不是有效数值"
            )

        if value < 0:

            raise ValueError(
                f"{name} 参数不能小于0"
            )

    if candidate["Ki"] <= 0:

        raise ValueError(
            "Ki 必须大于0"
        )

    print("\n========== 下一轮 PID 参数 ==========")

    print(f"Kp = {candidate['Kp']:.10f}")

    print(f"Ki = {candidate['Ki']:.10f}")

    print(f"Kd = {candidate['Kd']:.10f}")

    return candidate


# ============================================================
# 7. 导入原有实验程序
# ============================================================

def load_experiment_module():

    spec = importlib.util.spec_from_file_location(
        "panda_test_pid_smooth_auto",
        TEST_FILE
    )

    if spec is None or spec.loader is None:

        raise RuntimeError(
            "无法加载 test_pid_smooth.py"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    if not hasattr(module, "main"):

        raise RuntimeError(
            "实验程序中找不到 main() 函数"
        )

    return module


# ============================================================
# 8. 自动启动实验
# ============================================================

def run_auto_experiment(module, iteration):

    print("\n" + "=" * 60)

    print(f"开始第 {iteration} 轮 RSI 自动实验")

    print("=" * 60)

    # 记录实验前已有的CSV
    before_files = set(
        RSI_EXPERIMENT_DIR.glob("*.csv")
    )

    # 获取 PyBullet 模块
    p = module.p

    # 保存原始键盘函数
    original_keyboard_function = (
        p.getKeyboardEvents
    )

    # 自动模拟：
    # 第一次调用：按下 SPACE
    # 第二次调用：按下 ESC

    automatic_events = [

        {
            ord(" "): p.KEY_WAS_TRIGGERED
        },

        {
            27: p.KEY_WAS_TRIGGERED
        }

    ]

    def automatic_keyboard():

        if automatic_events:

            return automatic_events.pop(0)

        return {
            27: p.KEY_WAS_TRIGGERED
        }

    try:

        # 临时替换键盘输入函数
        p.getKeyboardEvents = automatic_keyboard

        print("\n自动发送 SPACE 启动指令")

        # 调用原有实验程序
        # 原有代码不需要修改
        module.main()

    finally:

        # 恢复原始键盘函数
        p.getKeyboardEvents = (
            original_keyboard_function
        )

    # 检查是否生成新的实验数据
    after_files = set(
        RSI_EXPERIMENT_DIR.glob("*.csv")
    )

    new_files = after_files - before_files

    if not new_files:

        raise RuntimeError(
            "本轮实验没有生成新的CSV文件！"
        )

    latest_file = max(
        new_files,
        key=lambda f: f.stat().st_mtime
    )

    # 检查采样点数量
    with open(
        latest_file,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        sample_count = sum(
            1 for _ in reader
        )

    print("\n========== 自动实验完整性检查 ==========")

    print("实验文件：", latest_file.name)

    print("实际采样点：", sample_count)

    print("理论采样点：", EXPECTED_SAMPLES)

    if sample_count != EXPECTED_SAMPLES:

        raise RuntimeError(
            "实验数据不完整！"
            "停止 RSI 闭环，避免错误数据进入优化器。"
        )

    print("\n本轮实验完整完成！")

    return latest_file


# ============================================================
# 9. 读取当前历史最优结果
# ============================================================

def read_best_ranking():

    if not RANKING_FILE.exists():

        raise FileNotFoundError(
            "找不到 RSI 历史排名文件！"
        )

    with open(
        RANKING_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        records = list(reader)

    if not records:

        raise RuntimeError(
            "历史排名文件没有有效数据！"
        )

    best = min(
        records,
        key=lambda x: float(x["Objective"])
    )

    return {

        "Objective": float(
            best["Objective"]
        ),

        "Kp": float(
            best["Kp"]
        ),

        "Ki": float(
            best["Ki"]
        ),

        "Kd": float(
            best["Kd"]
        )

    }


# ============================================================
# 10. 输出当前最佳参数
# ============================================================

def print_best_result(best):

    print("\n" + "=" * 60)

    print("当前 RSI 历史最优结果")

    print("=" * 60)

    print(
        f"Kp = {best['Kp']:.10f}"
    )

    print(
        f"Ki = {best['Ki']:.10f}"
    )

    print(
        f"Kd = {best['Kd']:.10f}"
    )

    print(
        f"RSI Objective = {best['Objective']:.8f}"
    )


# ============================================================
# 11. RSI 全自动闭环主程序
# ============================================================

def main():

    print("\n")

    print("=" * 60)

    print("       Panda 单关节 RSI 全自动闭环系统")

    print("=" * 60)

    print("\n控制关节：Panda Joint 1")

    print("其他六个关节：保持初始角度")

    print("优化算法：Gaussian Process + Bayesian Optimization")

    print("采集函数：Expected Improvement")

    print("\n自动实验最大轮数：", MAX_ITERATIONS)

    print("连续无明显改善停止轮数：", PATIENCE)

    # 第一步：检查项目
    check_project_files()

    # 第二步：加载原有实验模块
    experiment_module = load_experiment_module()

    # 第三步：利用已有数据训练优化器
    print("\n========== 初始化 RSI ==========")

    update_rsi_model()

    initial_best = read_best_ranking()

    best_objective = initial_best["Objective"]

    print_best_result(initial_best)

    no_improvement_count = 0

    completed_iterations = 0

    # ========================================================
    # 开始自动迭代
    # ========================================================

    for iteration in range(
        1,
        MAX_ITERATIONS + 1
    ):

        print("\n\n")

        print("#" * 60)

        print(f"       RSI 自动迭代：{iteration}/{MAX_ITERATIONS}")

        print("#" * 60)

        # 1. 读取最新推荐参数
        candidate = read_candidate()

        # 2. 自动执行 Panda 仿真实验
        experiment_file = run_auto_experiment(
            experiment_module,
            iteration
        )

        completed_iterations += 1

        # 3. 重新分析全部实验
        # 4. 重新训练贝叶斯优化器
        update_rsi_model()

        # 5. 获取更新后的历史最优结果
        current_best = read_best_ranking()

        current_objective = (
            current_best["Objective"]
        )

        improvement = (
            best_objective - current_objective
        )

        print("\n========== 本轮 RSI 优化效果 ==========")

        print(
            f"上一轮最佳 Objective：{best_objective:.8f}"
        )

        print(
            f"当前最佳 Objective：{current_objective:.8f}"
        )

        print(
            f"Objective 改善量：{improvement:.8f}"
        )

        if improvement >= MIN_OBJECTIVE_IMPROVEMENT:

            print("\n发现有效优化！")

            no_improvement_count = 0

        else:

            print("\n本轮没有达到预设改善阈值。")

            no_improvement_count += 1

        # 历史最佳值只允许保持或下降
        best_objective = min(
            best_objective,
            current_objective
        )

        print(
            "\n连续未明显改善次数：",
            no_improvement_count
        )

        print_best_result(current_best)

        # 6. 收敛判断
        if no_improvement_count >= PATIENCE:

            print("\n" + "=" * 60)

            print("RSI 达到预设停止条件！")

            print("连续多轮没有明显改善。")

            print("自动优化停止。")

            print("=" * 60)

            break

    # ========================================================
    # 最终结果
    # ========================================================

    final_best = read_best_ranking()

    print("\n\n")

    print("=" * 60)

    print("       RSI 全自动优化结束")

    print("=" * 60)

    print(
        f"实际完成实验轮数：{completed_iterations}"
    )

    print_best_result(final_best)

    print("\n全部实验数据保存在：")

    print(RSI_EXPERIMENT_DIR)

    print("\n历史优化排名保存在：")

    print(RANKING_FILE)

    print("\n最终推荐参数保存在：")

    print(CANDIDATE_FILE)

    print("\nRSI 自动闭环程序结束！")


# ============================================================
# 12. 程序入口
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\n用户手动中断 RSI 自动优化。")

    except Exception as error:

        print("\n" + "!" * 60)

        print("RSI 自动闭环发生错误！")

        print("错误信息：", error)

        print("!" * 60)

        raise

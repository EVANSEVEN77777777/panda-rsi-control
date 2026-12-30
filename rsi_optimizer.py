
# -*- coding: utf-8 -*-

"""
Panda Robot Recursive Self-Improvement (RSI)

半自动 PID 贝叶斯优化系统

改进内容：
1. PID 参数归一化
2. Ki 使用对数归一化
3. Final_Error 使用工程误差尺度
4. 五项 RSI 综合评价
5. 稳定时间正式纳入优化目标
6. Gaussian Process 建模
7. Expected Improvement 采集函数
8. 增加局部搜索信赖域
9. 保存兼容 test_pid_smooth.py 的 JSON
10. 不自动启动机械臂
"""

import csv
import json
import math
import warnings

from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np

from scipy.stats import norm

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern
)

from sklearn.exceptions import ConvergenceWarning


# =====================================================
# 1. 路径设置
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent

ANALYSIS_FILE = (
    PROJECT_DIR
    / "analysis_results"
    / "all_experiment_results.csv"
)

EXPERIMENT_DIR = PROJECT_DIR / "experiments"

RESULT_DIR = PROJECT_DIR / "rsi_results"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# 2. 基准 PID 参数
# =====================================================

BASELINE = {
    "Kp": 70.0,
    "Ki": 0.1,
    "Kd": 8.0
}


# =====================================================
# 3. PID 参数搜索范围
# =====================================================

SEARCH_BOUNDS = {
    "Kp": (20.0, 120.0),
    "Ki": (0.01, 2.0),
    "Kd": (2.0, 25.0)
}

PARAM_NAMES = ["Kp", "Ki", "Kd"]


# =====================================================
# 4. 稳定时间设置
# =====================================================

MAX_SETTLING_DELAY = 2.0

UNSTABLE_PENALTY = 2.0

# 运动幅度为1 rad，2%误差带为0.02 rad
FINAL_ERROR_REFERENCE = 0.02


# =====================================================
# 5. 五项综合评价函数权重
# =====================================================

WEIGHTS = {
    "IAE": 0.40,
    "Overshoot_percent": 0.18,
    "Control_Energy": 0.12,
    "Final_Error": 0.18,
    "Settling_Delay": 0.12
}


# =====================================================
# 6. 局部搜索设置
# =====================================================

# 归一化参数空间内的局部搜索半径
TRUST_RADIUS = 0.15

# 候选参数采样数量
CANDIDATE_COUNT = 25000

# 与历史实验参数的最小归一化距离
MIN_HISTORY_DISTANCE = 0.015

# Expected Improvement 探索系数
EI_XI = 0.01

RANDOM_SEED = 42


# =====================================================
# 7. 检查实验汇总文件是否最新
# =====================================================

def check_data_freshness():

    if not ANALYSIS_FILE.exists():

        raise FileNotFoundError(
            "找不到实验汇总文件！\n"
            "请先运行 analyze_all_experiments.py"
        )

    latest_experiment = None

    for group in ["kp", "ki", "kd", "rsi"]:

        folder = EXPERIMENT_DIR / group

        if not folder.exists():
            continue

        for file in folder.glob("*.csv"):

            if (
                latest_experiment is None
                or file.stat().st_mtime
                > latest_experiment.stat().st_mtime
            ):

                latest_experiment = file

    if latest_experiment is not None:

        analysis_time = ANALYSIS_FILE.stat().st_mtime

        experiment_time = (
            latest_experiment.stat().st_mtime
        )

        if analysis_time < experiment_time:

            raise RuntimeError(
                "\n实验汇总文件不是最新的！\n"
                "发现新的实验 CSV 尚未进入汇总数据。\n"
                "请先运行 analyze_all_experiments.py，"
                "再运行 rsi_optimizer.py。"
            )

    print("实验汇总文件检查通过！")


# =====================================================
# 8. 读取稳定延迟
# =====================================================

def read_settling_delay(row):

    """
    读取分析程序生成的稳定延迟。

    成功状态：
        稳定：...
        保持阶段稳定：...

    失败状态：
        未稳定
        实验数据不足
        保持阶段结束时仍未满足稳定条件

    失败实验给予2秒惩罚。
    """

    status = str(
        row.get("Settling_Status", "")
    ).strip()

    if status:

        success = (
            status.startswith("稳定")
            or status.startswith("保持阶段稳定")
        )

        if not success:

            return UNSTABLE_PENALTY

    raw_value = row.get(
        "Settling_Delay",
        ""
    )

    try:

        delay = float(raw_value)

    except (ValueError, TypeError):

        return UNSTABLE_PENALTY

    if not math.isfinite(delay) or delay < 0:

        return UNSTABLE_PENALTY

    return min(
        delay,
        MAX_SETTLING_DELAY
    )


# =====================================================
# 9. 读取历史实验数据
# =====================================================

def read_experiment_data():

    records = []

    required_columns = [
        "Kp",
        "Ki",
        "Kd",
        "IAE",
        "Overshoot_percent",
        "Control_Energy",
        "Final_Error",
        "Settling_Delay"
    ]

    with open(
        ANALYSIS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:

            raise ValueError(
                "实验汇总 CSV 没有表头"
            )

        missing = [
            col
            for col in required_columns
            if col not in reader.fieldnames
        ]

        if missing:

            raise ValueError(
                f"实验汇总文件缺少字段：{missing}\n"
                "请检查 analyze_all_experiments.py"
            )

        for row in reader:

            try:

                params = {
                    "Kp": float(row["Kp"]),
                    "Ki": float(row["Ki"]),
                    "Kd": float(row["Kd"])
                }

                metrics = {

                    "IAE": float(row["IAE"]),

                    "Overshoot_percent": max(
                        0.0,
                        float(row["Overshoot_percent"])
                    ),

                    "Control_Energy": float(
                        row["Control_Energy"]
                    ),

                    "Final_Error": abs(
                        float(row["Final_Error"])
                    ),

                    "Settling_Delay": read_settling_delay(
                        row
                    )

                }

                values = (
                    list(params.values())
                    + list(metrics.values())
                )

                if not all(
                    math.isfinite(v)
                    for v in values
                ):

                    continue

                if any(
                    v < 0
                    for v in metrics.values()
                ):

                    continue

                if params["Ki"] <= 0:

                    continue

                records.append({
                    "params": params,
                    "metrics": metrics
                })

            except (
                ValueError,
                TypeError,
                KeyError
            ):

                continue

    if not records:

        raise RuntimeError(
            "没有读取到有效实验数据"
        )

    print("\n历史实验数据读取成功")

    print(
        "有效实验数量：",
        len(records)
    )

    return records


# =====================================================
# 10. 相同 PID 参数组合取平均
# =====================================================

def aggregate_experiments(records):

    grouped = defaultdict(list)

    for record in records:

        params = record["params"]

        key = (
            round(params["Kp"], 8),
            round(params["Ki"], 8),
            round(params["Kd"], 8)
        )

        grouped[key].append(
            record["metrics"]
        )

    aggregated = []

    for key, samples in grouped.items():

        average_metrics = {}

        for metric in WEIGHTS:

            average_metrics[metric] = sum(
                sample[metric]
                for sample in samples
            ) / len(samples)

        aggregated.append({

            "Kp": key[0],
            "Ki": key[1],
            "Kd": key[2],

            "metrics": average_metrics,

            "sample_count": len(samples)

        })

    print("\n训练数据整理完成")

    print(
        "不同 PID 参数组合：",
        len(aggregated)
    )

    print(
        "重复实验数量：",
        len(records) - len(aggregated)
    )

    return aggregated


# =====================================================
# 11. 获取基准实验指标
# =====================================================

def get_baseline_metrics(aggregated):

    baseline = None

    for record in aggregated:

        if all(

            abs(
                record[name] - BASELINE[name]
            ) < 1e-7

            for name in PARAM_NAMES

        ):

            baseline = record["metrics"]

            break

    if baseline is None:

        raise RuntimeError(
            "没有找到基准 PID 参数组合："
            "Kp=70, Ki=0.1, Kd=8"
        )

    print("\n基准实验指标：")

    for metric, value in baseline.items():

        print(
            f"{metric}: {value:.10f}"
        )

    return baseline


# =====================================================
# 12. 五项评价函数归一化参考尺度
# =====================================================

def get_metric_reference(
    metric,
    baseline_metrics
):

    baseline_value = baseline_metrics[metric]

    # Final Error 使用工程允许误差作为参考
    if metric == "Final_Error":

        return max(
            FINAL_ERROR_REFERENCE,
            baseline_value
        )

    # 稳定延迟
    if metric == "Settling_Delay":

        if baseline_value <= 1e-12:

            return MAX_SETTLING_DELAY

        return baseline_value

    # 其他指标使用基准实验值
    return max(
        baseline_value,
        1e-12
    )


# =====================================================
# 13. 计算 RSI 综合评价函数
# =====================================================

def calculate_objective(
    metrics,
    baseline_metrics
):

    objective = 0.0

    for metric, weight in WEIGHTS.items():

        reference = get_metric_reference(
            metric,
            baseline_metrics
        )

        normalized_value = (
            metrics[metric] / reference
        )

        objective += (
            weight * normalized_value
        )

    return float(objective)


# =====================================================
# 14. 历史实验排名
# =====================================================

def create_ranking(
    aggregated,
    baseline_metrics
):

    ranking = []

    for record in aggregated:

        metrics = record["metrics"]

        objective = calculate_objective(
            metrics,
            baseline_metrics
        )

        ranking.append({

            "Kp": record["Kp"],
            "Ki": record["Ki"],
            "Kd": record["Kd"],

            "IAE": metrics["IAE"],

            "Overshoot_percent":
                metrics["Overshoot_percent"],

            "Control_Energy":
                metrics["Control_Energy"],

            "Final_Error":
                metrics["Final_Error"],

            "Settling_Delay":
                metrics["Settling_Delay"],

            "Objective": objective,

            "Sample_Count":
                record["sample_count"]

        })

    ranking.sort(
        key=lambda x: x["Objective"]
    )

    output_file = (
        RESULT_DIR
        / "rsi_training_ranking.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(ranking[0].keys())
        )

        writer.writeheader()
        writer.writerows(ranking)

    print("\n========== 历史实验排名 ==========")

    for index, record in enumerate(
        ranking,
        start=1
    ):

        print(f"\n第 {index} 名：")

        print(
            f"Kp={record['Kp']:.8f}, "
            f"Ki={record['Ki']:.8f}, "
            f"Kd={record['Kd']:.8f}"
        )

        print(
            f"IAE={record['IAE']:.8f}"
        )

        print(
            f"稳定延迟="
            f"{record['Settling_Delay']:.6f}s"
        )

        print(
            f"最终误差="
            f"{record['Final_Error']:.10f} rad"
        )

        print(
            f"RSI Objective="
            f"{record['Objective']:.6f}"
        )

    print("\n历史排名保存成功：")
    print(output_file)

    return ranking


# =====================================================
# 15. PID 参数归一化
# =====================================================

def normalize_parameters(params):

    kp, ki, kd = map(float, params)

    kp_low, kp_high = SEARCH_BOUNDS["Kp"]
    ki_low, ki_high = SEARCH_BOUNDS["Ki"]
    kd_low, kd_high = SEARCH_BOUNDS["Kd"]

    if ki <= 0:

        raise ValueError("Ki 必须大于0")

    # Kp 线性归一化
    kp_norm = (
        (kp - kp_low)
        / (kp_high - kp_low)
    )

    # Ki 对数归一化
    ki_norm = (
        (math.log(ki) - math.log(ki_low))
        /
        (math.log(ki_high) - math.log(ki_low))
    )

    # Kd 线性归一化
    kd_norm = (
        (kd - kd_low)
        / (kd_high - kd_low)
    )

    return np.array(
        [kp_norm, ki_norm, kd_norm],
        dtype=float
    )


# =====================================================
# 16. 归一化参数还原
# =====================================================

def denormalize_parameters(point):

    kp_norm, ki_norm, kd_norm = map(
        float,
        point
    )

    kp_low, kp_high = SEARCH_BOUNDS["Kp"]
    ki_low, ki_high = SEARCH_BOUNDS["Ki"]
    kd_low, kd_high = SEARCH_BOUNDS["Kd"]

    kp = (
        kp_low
        + kp_norm * (kp_high - kp_low)
    )

    ki = math.exp(
        math.log(ki_low)
        + ki_norm * (
            math.log(ki_high)
            - math.log(ki_low)
        )
    )

    kd = (
        kd_low
        + kd_norm * (kd_high - kd_low)
    )

    return [
        float(kp),
        float(ki),
        float(kd)
    ]


# =====================================================
# 17. 检查历史参数是否超出搜索范围
# =====================================================

def validate_history_bounds(X):

    for index, name in enumerate(PARAM_NAMES):

        low, high = SEARCH_BOUNDS[name]

        values = [
            point[index]
            for point in X
        ]

        if (
            min(values) < low - 1e-9
            or max(values) > high + 1e-9
        ):

            raise ValueError(
                f"{name} 历史实验数据超出搜索范围 "
                f"{low}～{high}"
            )


# =====================================================
# 18. 创建 Gaussian Process 模型
# =====================================================

def create_gp_model():

    kernel = (

        ConstantKernel(
            1.0,
            (1e-3, 1e3)
        )

        *

        Matern(

            length_scale=[
                0.25,
                0.25,
                0.25
            ],

            length_scale_bounds=(
                1e-2,
                10.0
            ),

            nu=2.5

        )

    )

    return GaussianProcessRegressor(

        kernel=kernel,

        alpha=1e-6,

        normalize_y=True,

        n_restarts_optimizer=3,

        random_state=RANDOM_SEED

    )


# =====================================================
# 19. Expected Improvement
# =====================================================

def calculate_expected_improvement(
    gp,
    candidates,
    best_y
):

    mean, std = gp.predict(
        candidates,
        return_std=True
    )

    std = np.maximum(
        std,
        1e-12
    )

    improvement = (
        best_y
        - mean
        - EI_XI
    )

    z = improvement / std

    ei = (
        improvement * norm.cdf(z)
        + std * norm.pdf(z)
    )

    return np.maximum(
        ei,
        0.0
    )


# =====================================================
# 20. 计算与历史参数的最近距离
# =====================================================

def calculate_nearest_distance(
    candidate,
    X
):

    candidate_norm = normalize_parameters(
        candidate
    )

    X_norm = np.vstack([
        normalize_parameters(point)
        for point in X
    ])

    distances = np.linalg.norm(
        X_norm - candidate_norm,
        axis=1
    )

    nearest_index = int(
        np.argmin(distances)
    )

    return (
        float(distances[nearest_index]),
        X[nearest_index]
    )


# =====================================================
# 21. 局部贝叶斯搜索
# =====================================================

def search_next_candidate(X, y):

    X_norm = np.vstack([
        normalize_parameters(point)
        for point in X
    ])

    y = np.asarray(
        y,
        dtype=float
    )

    # 找到历史最优参数
    best_index = int(
        np.argmin(y)
    )

    best_y = float(
        y[best_index]
    )

    center = X_norm[best_index]

    print(
        "\n========== 创建 Gaussian Process 模型 =========="
    )

    gp = create_gp_model()

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            ConvergenceWarning
        )

        gp.fit(
            X_norm,
            y
        )

    print(
        "Gaussian Process 模型训练成功"
    )

    print(
        "训练样本数量：",
        len(X_norm)
    )

    print(
        "采集函数：Expected Improvement"
    )

    print(
        "输入参数：已归一化"
    )

    # ---------------------------------------------
    # 构建局部搜索区域
    # ---------------------------------------------

    lower = np.maximum(
        0.0,
        center - TRUST_RADIUS
    )

    upper = np.minimum(
        1.0,
        center + TRUST_RADIUS
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    candidates = rng.uniform(

        low=lower,

        high=upper,

        size=(
            CANDIDATE_COUNT,
            3
        )

    )

    # ---------------------------------------------
    # 排除过于接近历史实验的候选点
    # ---------------------------------------------

    distances = np.linalg.norm(

        candidates[:, None, :]
        -
        X_norm[None, :, :],

        axis=2

    )

    min_distances = np.min(
        distances,
        axis=1
    )

    valid_mask = (
        min_distances
        >= MIN_HISTORY_DISTANCE
    )

    valid_candidates = candidates[
        valid_mask
    ]

    # 如果候选点不足，放宽去重距离
    if len(valid_candidates) < 100:

        valid_mask = (
            min_distances
            >= MIN_HISTORY_DISTANCE / 2
        )

        valid_candidates = candidates[
            valid_mask
        ]

    if len(valid_candidates) == 0:

        valid_candidates = candidates

    # ---------------------------------------------
    # 计算 Expected Improvement
    # ---------------------------------------------

    ei_values = calculate_expected_improvement(

        gp,

        valid_candidates,

        best_y

    )

    selected_index = int(
        np.argmax(ei_values)
    )

    candidate_norm = valid_candidates[
        selected_index
    ]

    candidate = denormalize_parameters(
        candidate_norm
    )

    predicted_mean, predicted_std = gp.predict(
        candidate_norm.reshape(1, -1),
        return_std=True
    )

    local_lower = denormalize_parameters(
        lower
    )

    local_upper = denormalize_parameters(
        upper
    )

    print(
        "\n========== 本轮局部搜索范围 =========="
    )

    print(
        f"Kp：{local_lower[0]:.4f}"
        f" ～ {local_upper[0]:.4f}"
    )

    print(
        f"Ki：{local_lower[1]:.6f}"
        f" ～ {local_upper[1]:.6f}"
    )

    print(
        f"Kd：{local_lower[2]:.4f}"
        f" ～ {local_upper[2]:.4f}"
    )

    return (
        candidate,
        denormalize_parameters(center),
        local_lower,
        local_upper,
        float(ei_values[selected_index]),
        float(predicted_mean[0]),
        float(predicted_std[0])
    )


# =====================================================
# 22. 保存下一轮参数
# =====================================================

def save_candidate(
    candidate,
    baseline_metrics,
    ranking,
    X,
    center,
    local_lower,
    local_upper,
    ei_value,
    predicted_mean,
    predicted_std
):

    Kp, Ki, Kd = candidate

    nearest_distance, nearest_point = (
        calculate_nearest_distance(
            candidate,
            X
        )
    )

    candidate_data = {

        # 保留原有顶层参数，兼容 test_pid_smooth.py
        "Kp": float(Kp),
        "Ki": float(Ki),
        "Kd": float(Kd),

        "recommended_parameters": {
            "Kp": float(Kp),
            "Ki": float(Ki),
            "Kd": float(Kd)
        },

        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),

        "method": (
            "Gaussian Process + Expected Improvement "
            "+ Local Trust Region"
        ),

        "acquisition_function": (
            "Expected Improvement"
        ),

        "baseline_parameters": BASELINE,

        "baseline_metrics": baseline_metrics,

        "best_historical_objective": float(
            ranking[0]["Objective"]
        ),

        "best_historical_parameters": {
            "Kp": float(ranking[0]["Kp"]),
            "Ki": float(ranking[0]["Ki"]),
            "Kd": float(ranking[0]["Kd"])
        },

        "local_search_center": {
            "Kp": float(center[0]),
            "Ki": float(center[1]),
            "Kd": float(center[2])
        },

        "local_search_bounds": {
            "Kp": [
                float(local_lower[0]),
                float(local_upper[0])
            ],

            "Ki": [
                float(local_lower[1]),
                float(local_upper[1])
            ],

            "Kd": [
                float(local_lower[2]),
                float(local_upper[2])
            ]
        },

        "trust_radius_normalized": TRUST_RADIUS,

        "expected_improvement": float(ei_value),

        "predicted_objective_mean": float(
            predicted_mean
        ),

        "predicted_objective_std": float(
            predicted_std
        ),

        "nearest_historical_distance_normalized":
            float(nearest_distance),

        "nearest_historical_parameters": {
            "Kp": float(nearest_point[0]),
            "Ki": float(nearest_point[1]),
            "Kd": float(nearest_point[2])
        },

        "training_samples": len(X),

        "objective_weights": WEIGHTS,

        "final_error_reference_rad":
            FINAL_ERROR_REFERENCE,

        "max_settling_delay_penalty":
            UNSTABLE_PENALTY,

        "search_bounds": SEARCH_BOUNDS,

        "status": "candidate_requires_validation"

    }

    output_file = (
        RESULT_DIR
        / "next_pid_candidate.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            candidate_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(
        "\n========== RSI 下一轮参数推荐 =========="
    )

    print(
        f"\n推荐 Kp = {Kp:.8f}"
    )

    print(
        f"推荐 Ki = {Ki:.8f}"
    )

    print(
        f"推荐 Kd = {Kd:.8f}"
    )

    print(
        "\n历史最优参数："
    )

    print(
        f"Kp={center[0]:.8f}, "
        f"Ki={center[1]:.8f}, "
        f"Kd={center[2]:.8f}"
    )

    print(
        "\n最接近的历史参数组合："
    )

    print(
        f"Kp={nearest_point[0]:.8f}, "
        f"Ki={nearest_point[1]:.8f}, "
        f"Kd={nearest_point[2]:.8f}"
    )

    print(
        f"归一化距离：{nearest_distance:.6f}"
    )

    print(
        f"Expected Improvement：{ei_value:.8f}"
    )

    print(
        f"预测 Objective：{predicted_mean:.8f}"
    )

    print(
        f"预测不确定性：{predicted_std:.8f}"
    )

    print(
        "\n最优历史 RSI Objective："
    )

    print(
        f"{ranking[0]['Objective']:.6f}"
    )

    print(
        "\n推荐参数已保存："
    )

    print(output_file)

    print("\n注意：")

    print(
        "本程序只负责推荐 PID 参数。"
    )

    print(
        "不会自动启动 Panda 机械臂。"
    )

    print(
        "需要人工审核后再执行下一轮实验。"
    )


# =====================================================
# 23. 主程序
# =====================================================

def main():

    print("\n" + "=" * 60)

    print(
        "       Panda 机械臂 RSI 半自动优化系统"
    )

    print("=" * 60)

    # 第一步：检查数据
    print(
        "\n========== 检查历史实验数据 =========="
    )

    check_data_freshness()

    # 第二步：读取数据
    records = read_experiment_data()

    # 第三步：相同参数取平均
    aggregated = aggregate_experiments(
        records
    )

    if len(aggregated) < 5:

        raise RuntimeError(
            "独立 PID 参数组合不足5组，"
            "暂时无法进行可靠的贝叶斯优化"
        )

    # 第四步：检查历史参数
    X = [

        [
            record["Kp"],
            record["Ki"],
            record["Kd"]
        ]

        for record in aggregated

    ]

    validate_history_bounds(X)

    # 第五步：读取基准指标
    baseline_metrics = get_baseline_metrics(
        aggregated
    )

    # 第六步：生成历史排名
    ranking = create_ranking(
        aggregated,
        baseline_metrics
    )

    print("\n基准 PID 参数：")
    print(BASELINE)

    print("\n五项评价函数权重：")

    for metric, weight in WEIGHTS.items():

        print(
            f"{metric}: {weight}"
        )

    print(
        "\nFinal_Error 归一化参考尺度："
    )

    print(
        f"{FINAL_ERROR_REFERENCE:.6f} rad"
    )

    print(
        "\n未稳定实验惩罚："
    )

    print(
        f"{UNSTABLE_PENALTY:.2f} 秒"
    )

    # 第七步：准备训练目标
    y = [

        calculate_objective(
            record["metrics"],
            baseline_metrics
        )

        for record in aggregated

    ]

    print("\n训练数据准备完成")

    print(
        f"X 数据维度：{len(X)} × 3"
    )

    print(
        f"y 数据维度：{len(y)}"
    )

    # 第八步：贝叶斯局部搜索
    (
        candidate,
        center,
        local_lower,
        local_upper,
        ei_value,
        predicted_mean,
        predicted_std
    ) = search_next_candidate(
        X,
        y
    )

    # 第九步：保存参数
    save_candidate(
        candidate,
        baseline_metrics,
        ranking,
        X,
        center,
        local_lower,
        local_upper,
        ei_value,
        predicted_mean,
        predicted_std
    )

    print("\n" + "=" * 60)

    print(
        "       RSI 参数推荐完成"
    )

    print("=" * 60)

    print(
        "历史实验数量：",
        len(records)
    )

    print(
        "独立参数组合数量：",
        len(aggregated)
    )

    print("\n程序运行结束。")


# =====================================================
# 24. 程序入口
# =====================================================

if __name__ == "__main__":

    main()


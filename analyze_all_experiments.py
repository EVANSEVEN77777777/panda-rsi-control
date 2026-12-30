import csv
import re
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt


# ==================================================
# 1. 路径与实验设置
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

EXPERIMENT_DIR = PROJECT_DIR / "experiments"

RESULT_DIR = PROJECT_DIR / "analysis_results"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MOVE_DURATION = 7.0

SETTLE_DURATION = 2.0

TOTAL_DURATION = MOVE_DURATION + SETTLE_DURATION

SIM_FREQUENCY = 240.0

# 位置误差阈值：运动幅度的2%
SETTLING_BAND_RATIO = 0.02

# 角速度阈值：理论最大参考速度的0.5%
SETTLING_VELOCITY_RATIO = 0.005


EXPERIMENT_GROUPS = {
    "kp": "Kp",
    "ki": "Ki",
    "kd": "Kd",
    "rsi": None,
}


REQUIRED_COLUMNS = [
    "Time(s)",
    "Desired_Angle(rad)",
    "Actual_Angle(rad)",
    "Error(rad)",
    "Applied_Torque(Nm)",
]


# ==================================================
# 2. CSV读取与PID参数提取
# ==================================================

def read_csv(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:

            raise ValueError(
                f"无法读取CSV表头：{file_path.name}"
            )

        missing = [
            c for c in REQUIRED_COLUMNS
            if c not in reader.fieldnames
        ]

        if missing:

            raise ValueError(
                f"{file_path.name}缺少字段：{missing}"
            )

        rows = list(reader)

    if len(rows) < 3:

        raise ValueError(
            f"{file_path.name}数据不足"
        )

    return rows


def extract_parameters(file_path):

    name = Path(file_path).stem

    params = {}

    for parameter in ("Kp", "Ki", "Kd"):

        match = re.search(
            rf"(?:^|_){parameter}([-+]?\d+(?:\.\d+)?)(?=_|$)",
            name,
            re.IGNORECASE,
        )

        if not match:

            raise ValueError(
                f"无法从文件名识别{parameter}：{Path(file_path).name}"
            )

        params[parameter] = float(
            match.group(1)
        )

    return params


# ==================================================
# 3. 数值积分
# ==================================================

def trapezoidal_integral(
    times,
    values,
    absolute=False,
    square=False
):

    total = 0.0

    for i in range(1, len(times)):

        dt = times[i] - times[i - 1]

        if dt <= 0:

            raise ValueError(
                "时间数据必须严格递增"
            )

        a = values[i - 1]
        b = values[i]

        if absolute:

            a = abs(a)
            b = abs(b)

        if square:

            a = a * a
            b = b * b

        total += (
            0.5 * (a + b) * dt
        )

    return total


def interpolate_crossing_time(
    times,
    values,
    index,
    threshold
):

    if index <= 0:

        return times[0]

    previous = values[index - 1]

    current = values[index]

    denominator = previous - current

    if denominator <= 0:

        return times[index]

    ratio = (
        previous - threshold
    ) / denominator

    ratio = max(
        0.0,
        min(1.0, ratio)
    )

    return (
        times[index - 1]
        + ratio * (
            times[index] - times[index - 1]
        )
    )


def calculate_first_entry_time(
    times,
    actual,
    target_angle,
    movement
):

    tolerance = (
        abs(movement) * SETTLING_BAND_RATIO
    )

    deviations = [
        abs(a - target_angle)
        for a in actual
    ]

    for i, deviation in enumerate(deviations):

        if deviation <= tolerance:

            return (
                interpolate_crossing_time(
                    times,
                    deviations,
                    i,
                    tolerance
                ),
                deviation,
                tolerance
            )

    return None, None, tolerance


# ==================================================
# 4. 稳定时间：位置误差 + 实际角速度
# ==================================================

def calculate_actual_velocity(
    times,
    actual
):

    """
    根据实际角度计算实际角速度。

    中间采样点采用中心差分。
    """

    if (
        len(times) != len(actual)
        or len(times) < 3
    ):

        raise ValueError(
            "角速度计算所需数据不足"
        )

    velocity = [0.0] * len(times)

    dt = times[1] - times[0]

    if dt <= 0:

        raise ValueError(
            "时间数据必须严格递增"
        )

    velocity[0] = (
        actual[1] - actual[0]
    ) / dt

    for i in range(1, len(times) - 1):

        dt = (
            times[i + 1] - times[i - 1]
        )

        if dt <= 0:

            raise ValueError(
                "时间数据必须严格递增"
            )

        velocity[i] = (
            actual[i + 1] - actual[i - 1]
        ) / dt

    dt = times[-1] - times[-2]

    if dt <= 0:

        raise ValueError(
            "时间数据必须严格递增"
        )

    velocity[-1] = (
        actual[-1] - actual[-2]
    ) / dt

    return velocity


def interpolate_at_time(
    times,
    values,
    query_time
):

    if (
        query_time < times[0] - 1e-9
        or query_time > times[-1] + 1e-9
    ):

        raise ValueError(
            "插值时刻超出实验数据范围"
        )

    if query_time <= times[0]:

        return values[0]

    for i in range(1, len(times)):

        if times[i] >= query_time:

            t0 = times[i - 1]
            t1 = times[i]

            if abs(t1 - query_time) <= 1e-12:

                return values[i]

            ratio = (
                query_time - t0
            ) / (t1 - t0)

            return (
                values[i - 1]
                + ratio * (
                    values[i] - values[i - 1]
                )
            )

    return values[-1]


def calculate_settling_time(
    times,
    actual,
    target_angle,
    movement,
    recorded_velocity=None
):

    """
    稳定时间定义：

    运动阶段：0~7秒
    保持阶段：7~9秒

    必须同时满足：

    1. 位置误差不超过运动幅度的2%；
    2. 实际角速度不超过理论最大参考速度的0.5%；
    3. 从稳定时刻起，持续满足条件直至实验结束。

    返回：

    settling_time：从实验开始计时的稳定时间；
    settling_delay：运动结束后的稳定延迟；
    position_tolerance：位置误差阈值；
    velocity_tolerance：角速度阈值；
    status：稳定状态。
    """

    position_tolerance = (
        abs(movement) * SETTLING_BAND_RATIO
    )

    # 五次多项式轨迹理论最大速度
    theoretical_max_velocity = (
        1.875 * abs(movement) / MOVE_DURATION
    )

    velocity_tolerance = (
        theoretical_max_velocity
        * SETTLING_VELOCITY_RATIO
    )

    if (
        len(times) != len(actual)
        or len(times) < 3
    ):

        return (
            None,
            None,
            position_tolerance,
            velocity_tolerance,
            "实验数据不足"
        )

    # 允许最后一个采样点与9秒相差一个采样周期
    if (
        times[0] > MOVE_DURATION
        or times[-1] < TOTAL_DURATION
        - (1.0 / SIM_FREQUENCY) - 1e-6
    ):

        return (
            None,
            None,
            position_tolerance,
            velocity_tolerance,
            "实验数据未覆盖完整保持阶段"
        )

    # 优先使用 test_pid_smooth.py 记录的实际角速度
    # 旧CSV没有该字段时，使用角度差分计算

    if (
        recorded_velocity is not None
        and len(recorded_velocity) == len(times)
    ):

        velocities = recorded_velocity

    else:

        velocities = calculate_actual_velocity(
            times,
            actual
        )

    # 插值得到7秒时的实际位置和速度

    hold_start_angle = interpolate_at_time(
        times,
        actual,
        MOVE_DURATION
    )

    hold_start_velocity = interpolate_at_time(
        times,
        velocities,
        MOVE_DURATION
    )

    hold_times = [MOVE_DURATION]

    hold_actual = [hold_start_angle]

    hold_velocities = [hold_start_velocity]

    # 只保留7秒之后的保持阶段数据

    for i, t in enumerate(times):

        if t > MOVE_DURATION + 1e-9:

            hold_times.append(t)

            hold_actual.append(actual[i])

            hold_velocities.append(velocities[i])

    # 同时判断位置误差与角速度

    stable_flags = []

    for angle, velocity in zip(
        hold_actual,
        hold_velocities
    ):

        position_ok = (
            abs(angle - target_angle)
            <= position_tolerance
        )

        velocity_ok = (
            abs(velocity)
            <= velocity_tolerance
        )

        stable_flags.append(
            position_ok and velocity_ok
        )

    # 实验结束时必须满足稳定条件

    if (
        not stable_flags
        or not stable_flags[-1]
    ):

        return (
            None,
            None,
            position_tolerance,
            velocity_tolerance,
            "保持阶段结束时仍未满足稳定条件"
        )

    # 找到最后一次不稳定的位置

    last_unstable = None

    for i, stable in enumerate(stable_flags):

        if not stable:

            last_unstable = i

    if last_unstable is None:

        settling_time = MOVE_DURATION

    else:

        settling_time = hold_times[
            last_unstable + 1
        ]

    settling_delay = (
        settling_time - MOVE_DURATION
    )

    return (
        settling_time,
        settling_delay,
        position_tolerance,
        velocity_tolerance,
        "稳定：位置误差和角速度持续满足条件至实验结束"
    )


# ==================================================
# 5. 单次实验评价
# ==================================================

def evaluate_experiment(
    rows,
    filename=""
):

    times = [
        float(r["Time(s)"])
        for r in rows
    ]

    desired = [
        float(r["Desired_Angle(rad)"])
        for r in rows
    ]

    actual = [
        float(r["Actual_Angle(rad)"])
        for r in rows
    ]

    errors = [
        float(r["Error(rad)"])
        for r in rows
    ]

    torques = [
        float(r["Applied_Torque(Nm)"])
        for r in rows
    ]

    # 读取实际角速度（如果存在）

    recorded_velocity = None

    if (
        rows
        and "Actual_Velocity(rad/s)" in rows[0]
    ):

        try:

            recorded_velocity = [
                float(r["Actual_Velocity(rad/s)"])
                for r in rows
            ]

        except (ValueError, TypeError):

            recorded_velocity = None

    if any(
        times[i] <= times[i - 1]
        for i in range(1, len(times))
    ):

        raise ValueError(
            "时间数据必须严格递增"
        )

    start_angle = desired[0]

    target_angle = desired[-1]

    movement = (
        target_angle - start_angle
    )

    if abs(movement) < 1e-12:

        raise ValueError(
            "目标运动幅度为零"
        )

    # 指标1：IAE

    iae = trapezoidal_integral(
        times,
        errors,
        absolute=True
    )

    # 指标2：最大超调量

    direction = (
        1.0 if movement > 0 else -1.0
    )

    max_overshoot = max(
        0.0,
        max(
            (a - target_angle) * direction
            for a in actual
        )
    )

    overshoot_percent = (
        max_overshoot / abs(movement) * 100.0
    )

    # 指标3：首次进入误差带时间

    (
        first_entry_time,
        first_entry_error,
        first_entry_band
    ) = calculate_first_entry_time(
        times,
        actual,
        target_angle,
        movement
    )

    # 指标4：稳定时间

    (
        settling_time,
        settling_delay,
        settling_band,
        settling_velocity_band,
        settling_status
    ) = calculate_settling_time(
        times,
        actual,
        target_angle,
        movement,
        recorded_velocity
    )

    # 指标5：控制能量

    control_energy = trapezoidal_integral(
        times,
        torques,
        square=True
    )

    # 指标6：最终误差

    final_error = abs(
        target_angle - actual[-1]
    )

    # 最大力矩

    max_torque = max(
        abs(t)
        for t in torques
    )

    print("\n========== 时间指标诊断 ==========")

    if filename:

        print("实验文件：", filename)

    print(
        f"目标角度：{target_angle:.8f} rad"
    )

    print(
        f"首次进入误差带时间：{first_entry_time}"
    )

    print(
        f"稳定时间（从实验开始计时）：{settling_time}"
    )

    print(
        f"稳定延迟（从7秒运动结束开始计时）：{settling_delay}"
    )

    print(
        f"位置误差阈值：±{settling_band:.8f} rad"
    )

    print(
        f"角速度阈值：±{settling_velocity_band:.8f} rad/s"
    )

    print(
        f"稳定状态：{settling_status}"
    )

    print("==================================")

    return {

        "IAE": iae,

        "Overshoot_percent": overshoot_percent,

        "First_Entry_Time": first_entry_time,

        "First_Entry_Error": first_entry_error,

        "Settling_Time": settling_time,

        "Settling_Delay": settling_delay,

        "Settling_Status": settling_status,

        "Settling_Band": settling_band,

        "Settling_Velocity_Band": settling_velocity_band,

        "Control_Energy": control_energy,

        "Final_Error": final_error,

        "Max_Torque": max_torque,

        "Data_Count": len(rows),

    }


# ==================================================
# 6. 批量分析所有实验
# ==================================================

all_results = []

failed_files = []

for group, parameter in EXPERIMENT_GROUPS.items():

    folder = EXPERIMENT_DIR / group

    print("\n" + "=" * 50)

    print(f"{group.upper()} 实验")

    print("=" * 50)

    if not folder.exists():

        print("文件夹不存在：", folder)

        continue

    csv_files = sorted(
        folder.glob("*.csv")
    )

    print(
        "发现CSV文件数量：",
        len(csv_files)
    )

    for file_path in csv_files:

        try:

            rows = read_csv(file_path)

            params = extract_parameters(
                file_path
            )

            metrics = evaluate_experiment(
                rows,
                file_path.name
            )

            result = {

                "Group": group,

                "File": file_path.name,

                **params,

                **metrics

            }

            all_results.append(result)

            print("\n文件：", file_path.name)

            print(
                f"Kp={params['Kp']}, "
                f"Ki={params['Ki']}, "
                f"Kd={params['Kd']}"
            )

            print(
                f"IAE = {metrics['IAE']:.10f}"
            )

            print(
                f"Overshoot = {metrics['Overshoot_percent']:.6f}%"
            )

            print(
                f"Settling Time = {metrics['Settling_Time']}"
            )

            print(
                f"Settling Delay = {metrics['Settling_Delay']}"
            )

            print(
                f"Settling Status = {metrics['Settling_Status']}"
            )

            print(
                f"Control Energy = {metrics['Control_Energy']:.10f}"
            )

            print(
                f"Final Error = {metrics['Final_Error']:.10f}"
            )

        except Exception as exc:

            failed_files.append(
                (file_path.name, str(exc))
            )

            print(
                "\n读取失败：",
                file_path.name
            )

            print(
                "原因：",
                exc
            )


if not all_results:

    raise RuntimeError(
        "没有成功读取任何实验数据"
    )


# ==================================================
# 7. 保存汇总CSV
# ==================================================

output_csv = (
    RESULT_DIR / "all_experiment_results.csv"
)

fieldnames = [

    "Group",
    "File",
    "Kp",
    "Ki",
    "Kd",

    "IAE",
    "Overshoot_percent",

    "First_Entry_Time",
    "First_Entry_Error",

    "Settling_Time",
    "Settling_Delay",
    "Settling_Status",

    "Settling_Band",
    "Settling_Velocity_Band",

    "Control_Energy",
    "Final_Error",

    "Max_Torque",
    "Data_Count",

]

with open(
    output_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(all_results)


print("\n汇总CSV已保存：")

print(output_csv.resolve())


# ==================================================
# 8. 绘制各类实验指标曲线
# ==================================================

plt.rcParams["axes.unicode_minus"] = False

METRICS = [

    ("IAE", "IAE (rad·s)"),

    ("Overshoot_percent", "Overshoot (%)"),

    ("First_Entry_Time", "First Entry Time (s)"),

    ("Settling_Time", "Settling Time from Start (s)"),

    ("Settling_Delay", "Settling Delay after Motion (s)"),

    ("Control_Energy", "Control Energy (N²·m²·s)"),

    ("Final_Error", "Final Error (rad)"),

]

generated_images = []

failed_images = []


def plot_group(group, parameter):

    results = [
        r for r in all_results
        if r["Group"] == group
    ]

    if not results:

        print(
            f"{group.upper()}没有可绘制的数据"
        )

        return

    if parameter is None:

        results.sort(
            key=lambda x: x["File"]
        )

        x = list(
            range(1, len(results) + 1)
        )

        x_label = "RSI Iteration"

        x_tick_labels = [
            f"RSI-{i}"
            for i in x
        ]

    else:

        results.sort(
            key=lambda x: x[parameter]
        )

        x = [
            r[parameter]
            for r in results
        ]

        x_label = parameter

        x_tick_labels = None

    for key, label in METRICS:

        y = [

            float("nan")
            if r[key] is None
            else float(r[key])

            for r in results

        ]

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        try:

            ax.plot(
                x,
                y,
                marker="o",
                linewidth=1.8
            )

            ax.set_xlabel(x_label)

            ax.set_ylabel(label)

            ax.set_title(
                f"{group.upper()} Experiment - {label}"
            )

            if x_tick_labels is not None:

                ax.set_xticks(x)

                ax.set_xticklabels(
                    x_tick_labels,
                    rotation=20
                )

            ax.grid(True)

            fig.tight_layout()

            save_path = (
                RESULT_DIR / f"{group}_{key}.png"
            )

            fig.savefig(
                save_path,
                dpi=300,
                format="png",
                bbox_inches="tight"
            )

            if (
                not save_path.exists()
                or save_path.stat().st_size == 0
            ):

                raise RuntimeError(
                    "图片文件不存在或为空"
                )

            generated_images.append(
                save_path
            )

            print(
                "图片生成成功：",
                save_path.name
            )

        except Exception as exc:

            failed_images.append(
                (key, str(exc))
            )

            print(
                "图片生成失败：",
                key,
                "原因：",
                exc
            )

        finally:

            plt.close(fig)


for group, parameter in EXPERIMENT_GROUPS.items():

    plot_group(
        group,
        parameter
    )


# ==================================================
# 9. 最终统计
# ==================================================

print("\n" + "=" * 50)

print("PID + RSI 实验统一分析完成")

print("=" * 50)

print(
    "成功读取实验数量：",
    len(all_results)
)

for group in EXPERIMENT_GROUPS:

    count = sum(
        1 for r in all_results
        if r["Group"] == group
    )

    print(
        f"{group.upper()}实验：{count}组"
    )


entry_count = sum(
    1 for r in all_results
    if r["First_Entry_Time"] is not None
)

stable_count = sum(
    1 for r in all_results
    if r["Settling_Time"] is not None
)

unstable_count = (
    len(all_results) - stable_count
)

print(
    "\n首次进入误差带成功数量：",
    entry_count
)

print(
    "稳定实验数量：",
    stable_count
)

print(
    "未能确认稳定实验数量：",
    unstable_count
)


valid_delays = [

    float(r["Settling_Delay"])

    for r in all_results

    if r["Settling_Delay"] is not None

]

if valid_delays:

    print("\n稳定延迟统计（秒）：")

    print(
        "最短：",
        f"{min(valid_delays):.6f}"
    )

    print(
        "最长：",
        f"{max(valid_delays):.6f}"
    )

    print(
        "平均：",
        f"{sum(valid_delays) / len(valid_delays):.6f}"
    )


expected_images = (

    sum(
        1 for g in EXPERIMENT_GROUPS
        if any(r["Group"] == g for r in all_results)
    )

    * len(METRICS)

)

print(
    "\n计划生成图片数量：",
    expected_images
)

print(
    "图片成功生成数量：",
    len(generated_images)
)

print(
    "图片生成失败数量：",
    len(failed_images)
)

print(
    "读取失败文件数量：",
    len(failed_files)
)

if failed_files:

    print("\n以下文件读取失败：")

    for filename, reason in failed_files:

        print(
            filename,
            ":",
            reason
        )

if failed_images:

    print("\n以下图片生成失败：")

    for metric, reason in failed_images:

        print(
            metric,
            ":",
            reason
        )


print("\n汇总CSV：")

print(output_csv.resolve())

print("\n分析图表目录：")

print(RESULT_DIR.resolve())

print("\n程序运行结束。")
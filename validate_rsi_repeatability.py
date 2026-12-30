
# -*- coding: utf-8 -*-
"""
Franka Panda 第一关节 RSI 最优 PID 重复性验证程序

功能：
1. 固定使用 RSI 历史最优 PID 参数。
2. 自动连续执行 5 次实验。
3. 每次重新加载 Panda，恢复相同初始关节角度。
4. 自动计算 IAE、超调量、稳定时间、控制能量、最终误差。
5. 自动统计均值、标准差、极差和变异系数。
6. 保存每次实验 CSV、统计 CSV 和文字报告。
7. 不修改原有 RSI 优化器和控制程序。

运行方法：
在 PyCharm 中运行本文件。
PyBullet 窗口出现后按一次 SPACE。
程序自动完成 5 次实验。
"""

import csv
import math
import statistics
import time

from datetime import datetime
from pathlib import Path

import pybullet as p
import pybullet_data


# ============================================================
# 1. 实验参数
# ============================================================

DT = 1.0 / 240.0

TARGET_ANGLE = 1.0

MOVE_DURATION = 7.0

HOLD_DURATION = 2.0

NUM_TRIALS = 5

INTER_TRIAL_PAUSE = 1.0


# ============================================================
# 2. RSI 历史最优 PID 参数
# ============================================================

BEST_PID = {
    "Kp": 119.98778590960316,
    "Ki": 0.024125495940200678,
    "Kd": 2.201145631746212,
}


# ============================================================
# 3. Panda 初始姿态
# ============================================================

INITIAL_ANGLES = [
    0.0,
    -0.3,
    0.0,
    -2.2,
    0.0,
    2.0,
    0.8,
]


# ============================================================
# 4. 稳定时间评价标准
# ============================================================

# 2% 误差带：1 rad × 2% = 0.02 rad
POSITION_TOLERANCE = 0.020

TOTAL_STEPS = int(
    round((MOVE_DURATION + HOLD_DURATION) / DT)
)


# ============================================================
# 5. 原始数据 CSV 字段
# ============================================================

RAW_CSV_HEADER = [
    "Time(s)",
    "Desired_Angle(rad)",
    "Actual_Angle(rad)",
    "Error(rad)",
    "Desired_Velocity(rad/s)",
    "Actual_Velocity(rad/s)",
    "Desired_Acceleration(rad/s2)",
    "Unclipped_Torque(Nm)",
    "Applied_Torque(Nm)",
]


# ============================================================
# 6. 梯形积分
# ============================================================

def integrate_trapezoid(values, times):

    if len(values) < 2 or len(times) != len(values):
        return 0.0

    total = 0.0

    for i in range(1, len(values)):

        dt = times[i] - times[i - 1]

        total += (
            0.5
            * (values[i] + values[i - 1])
            * dt
        )

    return total


# ============================================================
# 7. 初始化 Panda 机械臂
# ============================================================

def setup_panda(project_dir):

    p.resetSimulation()

    p.setAdditionalSearchPath(
        pybullet_data.getDataPath()
    )

    p.setGravity(0, 0, -9.81)

    p.setTimeStep(DT)

    p.setRealTimeSimulation(0)

    p.loadURDF("plane.urdf")

    urdf_path = project_dir / "panda_pybullet.urdf"

    if not urdf_path.exists():

        raise FileNotFoundError(
            f"找不到 Panda URDF 文件：{urdf_path}"
        )

    robot = p.loadURDF(
        str(urdf_path),
        basePosition=[0, 0, 0],
        useFixedBase=True,
    )

    revolute_joints = []

    for joint_index in range(
        p.getNumJoints(robot)
    ):

        info = p.getJointInfo(
            robot,
            joint_index
        )

        if info[2] == p.JOINT_REVOLUTE:

            revolute_joints.append({

                "index": joint_index,

                "name": info[1].decode("utf-8"),

                "lower": float(info[8]),

                "upper": float(info[9]),

                "max_force": float(info[10]),

                "max_velocity": float(info[11]),

            })

    if len(revolute_joints) < 7:

        raise RuntimeError(
            "没有找到完整的 Panda 七个旋转关节。"
        )

    active_joints = revolute_joints[:7]

    if active_joints[0]["name"] != "panda_joint1":

        raise RuntimeError(
            "第一个旋转关节不是 panda_joint1。"
        )

    if len(INITIAL_ANGLES) != 7:

        raise ValueError(
            "INITIAL_ANGLES 必须包含七个角度。"
        )

    # 恢复七个关节初始角度

    for i, joint in enumerate(active_joints):

        angle = INITIAL_ANGLES[i]

        if not (
            joint["lower"]
            <= angle
            <= joint["upper"]
        ):

            raise ValueError(
                f"{joint['name']} 初始角度超出范围。"
            )

        p.resetJointState(
            robot,
            joint["index"],
            targetValue=angle,
            targetVelocity=0.0,
        )

    first_joint = active_joints[0]

    if not (
        first_joint["lower"]
        <= TARGET_ANGLE
        <= first_joint["upper"]
    ):

        raise ValueError(
            "目标角度超出第一关节运动范围。"
        )

    # 其他六个关节保持初始位置

    for i in range(1, 7):

        joint = active_joints[i]

        p.setJointMotorControl2(
            robot,
            joint["index"],
            p.POSITION_CONTROL,
            targetPosition=INITIAL_ANGLES[i],
            force=joint["max_force"],
        )

    # 第一关节关闭位置电机，使用 PID 力矩控制

    p.setJointMotorControl2(
        robot,
        first_joint["index"],
        p.VELOCITY_CONTROL,
        force=0,
    )

    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-25,
        cameraTargetPosition=[0, 0, 0.4],
    )

    return robot, active_joints


# ============================================================
# 8. 等待启动
# ============================================================

def wait_for_start():

    print("\n========== RSI 重复性验证控制台 ==========")

    print(
        f"Kp = {BEST_PID['Kp']:.10f}"
    )

    print(
        f"Ki = {BEST_PID['Ki']:.10f}"
    )

    print(
        f"Kd = {BEST_PID['Kd']:.10f}"
    )

    print(
        f"计划实验次数：{NUM_TRIALS}"
    )

    print("\n按 SPACE：开始全部实验")

    print("按 ESC：取消实验")

    while p.isConnected():

        keys = p.getKeyboardEvents()

        if (
            ord(" ") in keys
            and keys[ord(" ")] & p.KEY_WAS_TRIGGERED
        ):

            print("\n收到启动指令！")

            return True

        if (
            27 in keys
            and keys[27] & p.KEY_WAS_TRIGGERED
        ):

            print("\n用户取消实验。")

            return False

        p.stepSimulation()

        time.sleep(DT)

    return False


# ============================================================
# 9. 执行单次实验
# ============================================================

def run_one_trial(
    trial_number,
    robot,
    active_joints
):

    kp = BEST_PID["Kp"]

    ki = BEST_PID["Ki"]

    kd = BEST_PID["Kd"]

    first_joint_index = active_joints[0]["index"]

    max_torque = active_joints[0]["max_force"]

    start_angle = p.getJointState(
        robot,
        first_joint_index
    )[0]

    delta_angle = TARGET_ANGLE - start_angle

    integral_error = 0.0

    saturated_samples = 0

    experiment_data = []

    interrupted = False

    print("\n" + "=" * 58)

    print(
        f"开始第 {trial_number}/{NUM_TRIALS} 次实验"
    )

    print("=" * 58)

    print(f"Kp = {kp:.10f}")

    print(f"Ki = {ki:.10f}")

    print(f"Kd = {kd:.10f}")

    print(f"初始角度 = {start_angle:.6f} rad")

    print(f"目标角度 = {TARGET_ANGLE:.6f} rad")

    print(f"仿真频率 = {1.0 / DT:.0f} Hz")

    print(f"计划采样点 = {TOTAL_STEPS}")

    for step in range(TOTAL_STEPS):

        if not p.isConnected():

            interrupted = True

            break

        keys = p.getKeyboardEvents()

        if (
            27 in keys
            and keys[27] & p.KEY_WAS_TRIGGERED
        ):

            print("\n检测到 ESC，停止实验。")

            interrupted = True

            break

        current_time = (step + 1) * DT

        joint_state = p.getJointState(
            robot,
            first_joint_index
        )

        actual_angle = joint_state[0]

        actual_velocity = joint_state[1]

        # 五次多项式轨迹

        if current_time <= MOVE_DURATION:

            u = current_time / MOVE_DURATION

            s = (
                10 * u**3
                - 15 * u**4
                + 6 * u**5
            )

            ds = (
                30 * u**2
                - 60 * u**3
                + 30 * u**4
            )

            d2s = (
                60 * u
                - 180 * u**2
                + 120 * u**3
            )

            desired_angle = (
                start_angle + delta_angle * s
            )

            desired_velocity = (
                delta_angle / MOVE_DURATION * ds
            )

            desired_acceleration = (
                delta_angle
                / (MOVE_DURATION ** 2)
                * d2s
            )

        else:

            desired_angle = TARGET_ANGLE

            desired_velocity = 0.0

            desired_acceleration = 0.0

        # PID 控制

        error = desired_angle - actual_angle

        integral_error += error * DT

        integral_error = max(
            -2.0,
            min(2.0, integral_error)
        )

        derivative_error = (
            desired_velocity - actual_velocity
        )

        torque_unlimited = (
            kp * error
            + ki * integral_error
            + kd * derivative_error
        )

        torque = max(
            -max_torque,
            min(max_torque, torque_unlimited)
        )

        if abs(torque_unlimited) > max_torque:

            saturated_samples += 1

        p.setJointMotorControl2(
            robot,
            first_joint_index,
            p.TORQUE_CONTROL,
            force=torque,
        )

        p.stepSimulation()

        experiment_data.append([

            current_time,

            desired_angle,

            actual_angle,

            error,

            desired_velocity,

            actual_velocity,

            desired_acceleration,

            torque_unlimited,

            torque,

        ])

        time.sleep(DT)

    # 获取最终角度

    if p.isConnected():

        final_angle = p.getJointState(
            robot,
            first_joint_index
        )[0]

    elif experiment_data:

        final_angle = experiment_data[-1][2]

    else:

        final_angle = start_angle

    # 实验结束后位置保持

    if p.isConnected():

        p.setJointMotorControl2(
            robot,
            first_joint_index,
            p.POSITION_CONTROL,
            targetPosition=final_angle,
            force=max_torque,
        )

    complete = (
        len(experiment_data) == TOTAL_STEPS
        and not interrupted
    )

    metrics = calculate_metrics(
        experiment_data,
        final_angle,
        start_angle,
        saturated_samples,
        complete,
    )

    metrics["Trial"] = trial_number

    metrics["Status"] = (
        "完整完成"
        if complete
        else "提前中断"
    )

    metrics["Samples"] = len(experiment_data)

    metrics["Expected_Samples"] = TOTAL_STEPS

    metrics["Final_Angle_rad"] = final_angle

    metrics["Saturated_Samples"] = saturated_samples

    return experiment_data, metrics, interrupted


# ============================================================
# 10. 计算实验指标
# ============================================================

def calculate_metrics(
    experiment_data,
    final_angle,
    start_angle,
    saturated_samples,
    complete,
):

    if not experiment_data:

        return {

            "IAE_rad_s": None,

            "Overshoot_percent": None,

            "First_Entry_Time_s": None,

            "Settling_Time_s": None,

            "Settling_Delay_s": None,

            "Settling_Status": "无有效数据",

            "Control_Energy_Nm2_s": None,

            "Final_Error_rad": abs(
                TARGET_ANGLE - final_angle
            ),

            "Max_Abs_Torque_Nm": None,

            "Max_Abs_Unclipped_Torque_Nm": None,

        }

    times = [
        row[0]
        for row in experiment_data
    ]

    actual_angles = [
        row[2]
        for row in experiment_data
    ]

    tracking_errors = [
        row[3]
        for row in experiment_data
    ]

    unclipped_torques = [
        row[7]
        for row in experiment_data
    ]

    applied_torques = [
        row[8]
        for row in experiment_data
    ]

    # IAE

    iae = integrate_trapezoid(
        [
            abs(value)
            for value in tracking_errors
        ],
        times,
    )

    # 超调量

    if TARGET_ANGLE >= start_angle:

        peak_overshoot = max(
            0.0,
            max(actual_angles) - TARGET_ANGLE
        )

    else:

        peak_overshoot = max(
            0.0,
            TARGET_ANGLE - min(actual_angles)
        )

    movement_range = abs(
        TARGET_ANGLE - start_angle
    )

    overshoot_percent = (
        peak_overshoot / movement_range * 100.0
        if movement_range > 1e-12
        else 0.0
    )

    # 目标位置偏差

    target_deviations = [

        abs(TARGET_ANGLE - angle)

        for angle in actual_angles

    ]

    # 首次进入误差带的时间

    first_entry_time = None

    for i, deviation in enumerate(target_deviations):

        if deviation <= POSITION_TOLERANCE:

            first_entry_time = times[i]

            break

    # 只在 7~9 秒保持阶段计算稳定时间

    hold_indices = [

        i for i, t in enumerate(times)

        if t >= MOVE_DURATION - 1e-9

    ]

    if not complete or not hold_indices:

        settling_time = None

        settling_delay = None

        settling_status = (
            "实验未完整完成，无法确认持续稳定"
        )

    else:

        last_outside_index = None

        for i in hold_indices:

            if (
                target_deviations[i]
                > POSITION_TOLERANCE
            ):

                last_outside_index = i

        if last_outside_index == hold_indices[-1]:

            settling_time = None

            settling_delay = None

            settling_status = (
                "保持阶段结束时仍在误差带外"
            )

        elif last_outside_index is None:

            settling_time = MOVE_DURATION

            settling_delay = 0.0

            settling_status = (
                "保持阶段全程在误差带内"
            )

        else:

            next_index = last_outside_index + 1

            t0 = times[last_outside_index]

            t1 = times[next_index]

            d0 = target_deviations[last_outside_index]

            d1 = target_deviations[next_index]

            if (
                d0 > POSITION_TOLERANCE
                and d1 <= POSITION_TOLERANCE
                and d0 != d1
            ):

                ratio = (
                    (d0 - POSITION_TOLERANCE)
                    / (d0 - d1)
                )

                settling_time = (
                    t0 + ratio * (t1 - t0)
                )

            else:

                settling_time = t1

            settling_delay = max(
                0.0,
                settling_time - MOVE_DURATION
            )

            settling_status = (
                "最后一次进入误差带后持续保持至实验结束"
            )

    # 控制能量

    control_energy = integrate_trapezoid(
        [
            torque ** 2
            for torque in applied_torques
        ],
        times,
    )

    return {

        "IAE_rad_s": iae,

        "Overshoot_percent": overshoot_percent,

        "First_Entry_Time_s": first_entry_time,

        "Settling_Time_s": settling_time,

        "Settling_Delay_s": settling_delay,

        "Settling_Status": settling_status,

        "Control_Energy_Nm2_s": control_energy,

        "Final_Error_rad": abs(
            TARGET_ANGLE - final_angle
        ),

        "Max_Abs_Torque_Nm": max(
            abs(value)
            for value in applied_torques
        ),

        "Max_Abs_Unclipped_Torque_Nm": max(
            abs(value)
            for value in unclipped_torques
        ),

    }


# ============================================================
# 11. 保存单次原始实验数据
# ============================================================

def save_raw_trial(
    output_dir,
    trial_number,
    experiment_data,
    timestamp,
):

    file_path = output_dir / (
        f"repeatability_trial_{trial_number:02d}_{timestamp}.csv"
    )

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(RAW_CSV_HEADER)

        writer.writerows(experiment_data)

    return file_path


# ============================================================
# 12. 保存字典 CSV
# ============================================================

def write_dict_csv(
    file_path,
    rows,
    fieldnames,
):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)


# ============================================================
# 13. 计算重复实验统计
# ============================================================

def calculate_statistics(trial_results):

    metric_keys = [

        "IAE_rad_s",

        "Overshoot_percent",

        "First_Entry_Time_s",

        "Settling_Time_s",

        "Settling_Delay_s",

        "Control_Energy_Nm2_s",

        "Final_Error_rad",

        "Max_Abs_Torque_Nm",

        "Max_Abs_Unclipped_Torque_Nm",

        "Saturated_Samples",

    ]

    completed = [

        row for row in trial_results

        if row.get("Status") == "完整完成"

    ]

    statistics_rows = []

    for key in metric_keys:

        values = []

        for row in completed:

            value = row.get(key)

            if value is None:

                continue

            try:

                number = float(value)

            except (TypeError, ValueError):

                continue

            if math.isfinite(number):

                values.append(number)

        if not values:

            continue

        mean_value = statistics.mean(values)

        std_value = (
            statistics.stdev(values)
            if len(values) >= 2
            else 0.0
        )

        cv = (

            std_value / abs(mean_value) * 100.0

            if abs(mean_value) > 1e-12

            else None

        )

        statistics_rows.append({

            "Metric": key,

            "N": len(values),

            "Mean": mean_value,

            "Sample_STD": std_value,

            "Min": min(values),

            "Max": max(values),

            "Range": max(values) - min(values),

            "CV_percent": cv,

        })

    return statistics_rows, len(completed)


# ============================================================
# 14. 保存统计报告
# ============================================================

def format_value(value):

    if value is None:

        return "N/A"

    return f"{value:.10g}"


def save_reports(
    output_dir,
    timestamp,
    trial_results,
):

    trial_fields = [

        "Trial",

        "Status",

        "Samples",

        "Expected_Samples",

        "Final_Angle_rad",

        "Final_Error_rad",

        "IAE_rad_s",

        "Overshoot_percent",

        "First_Entry_Time_s",

        "Settling_Time_s",

        "Settling_Delay_s",

        "Settling_Status",

        "Control_Energy_Nm2_s",

        "Max_Abs_Torque_Nm",

        "Max_Abs_Unclipped_Torque_Nm",

        "Saturated_Samples",

        "CSV_Path",

    ]

    trial_summary_path = (
        output_dir
        / f"repeatability_trials_{timestamp}.csv"
    )

    write_dict_csv(
        trial_summary_path,
        trial_results,
        trial_fields,
    )

    statistics_rows, completed_count = (
        calculate_statistics(trial_results)
    )

    statistics_path = (
        output_dir
        / f"repeatability_statistics_{timestamp}.csv"
    )

    write_dict_csv(
        statistics_path,
        statistics_rows,
        [

            "Metric",

            "N",

            "Mean",

            "Sample_STD",

            "Min",

            "Max",

            "Range",

            "CV_percent",

        ],
    )

    report_path = (
        output_dir
        / f"repeatability_report_{timestamp}.txt"
    )

    lines = [

        "Panda 第一关节 RSI 最优 PID 重复性验证报告",

        "=" * 62,

        f"实验时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",

        f"计划实验次数：{NUM_TRIALS}",

        f"完整完成次数：{completed_count}",

        f"Kp = {BEST_PID['Kp']:.12f}",

        f"Ki = {BEST_PID['Ki']:.12f}",

        f"Kd = {BEST_PID['Kd']:.12f}",

        f"目标角度：{TARGET_ANGLE:.6f} rad",

        f"运动时间：{MOVE_DURATION:.2f} s",

        f"保持时间：{HOLD_DURATION:.2f} s",

        f"仿真频率：{1.0 / DT:.0f} Hz",

        "",

        "一、各次实验结果",

        "-" * 62,

    ]

    for row in trial_results:

        lines.append(

            f"第 {row['Trial']} 次：{row['Status']}，"

            f"采样点 {row['Samples']}/{row['Expected_Samples']}，"

            f"IAE={format_value(row.get('IAE_rad_s'))}，"

            f"超调={format_value(row.get('Overshoot_percent'))}% ，"

            f"稳定时间={format_value(row.get('Settling_Time_s'))} s，"

            f"控制能量={format_value(row.get('Control_Energy_Nm2_s'))}，"

            f"最终误差={format_value(row.get('Final_Error_rad'))} rad，"

            f"饱和采样={row.get('Saturated_Samples', 0)}"

        )

    lines.extend([

        "",

        "二、重复实验统计（仅统计完整完成的实验）",

        "-" * 62,

    ])

    for row in statistics_rows:

        lines.append(

            f"{row['Metric']}: "

            f"均值={row['Mean']:.10g}, "

            f"样本标准差={row['Sample_STD']:.10g}, "

            f"最小值={row['Min']:.10g}, "

            f"最大值={row['Max']:.10g}, "

            f"极差={row['Range']:.10g}, "

            f"CV={format_value(row['CV_percent'])}%"

        )

    lines.extend([

        "",

        "说明：",

        "1. 每次实验都重新加载仿真环境，并恢复相同的七关节初始角度。",

        "2. 仅控制 Panda 第一关节，其余六个关节保持初始角度。",

        "3. IAE 使用跟踪误差绝对值的梯形积分。",

        "4. 控制能量使用施加力矩平方的梯形积分。",

        "5. 稳定时间只在 7~9 秒保持阶段内计算，位置误差阈值为 0.02 rad。",

        "6. 本实验是相同仿真条件下的重复性验证，不等同于抗扰动鲁棒性测试。",

        "",

        "输出文件：",

        str(trial_summary_path),

        str(statistics_path),

    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return (
        trial_summary_path,
        statistics_path,
        report_path,
    )


# ============================================================
# 15. 主程序
# ============================================================

def main():

    project_dir = Path(__file__).resolve().parent

    urdf_path = (
        project_dir / "panda_pybullet.urdf"
    )

    if not urdf_path.exists():

        raise FileNotFoundError(
            f"项目根目录中没有找到：{urdf_path}"
        )

    output_dir = (
        project_dir
        / "experiments"
        / "rsi_repeatability"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    trial_results = []

    print("=" * 62)

    print(
        "Panda 第一关节 RSI 最优 PID 重复性验证"
    )

    print("=" * 62)

    print(
        "本程序不会读取或修改 next_pid_candidate.json。"
    )

    print(
        "本程序不会修改原有 RSI 优化器或控制脚本。"
    )

    print(
        f"结果保存位置：{output_dir}"
    )

    physics_client = p.connect(p.GUI)

    if physics_client < 0:

        raise RuntimeError(
            "PyBullet GUI 连接失败。"
        )

    user_cancelled = False

    try:

        # 第一次加载仿真环境

        robot, active_joints = setup_panda(
            project_dir
        )

        if not wait_for_start():

            return

        # 自动连续进行五次实验

        for trial_number in range(
            1,
            NUM_TRIALS + 1
        ):

            if not p.isConnected():

                print(
                    "PyBullet 窗口已关闭，停止后续实验。"
                )

                break

            # 第二次开始，重新加载 Panda

            if trial_number > 1:

                time.sleep(
                    INTER_TRIAL_PAUSE
                )

                robot, active_joints = setup_panda(
                    project_dir
                )

            experiment_data, metrics, interrupted = (
                run_one_trial(
                    trial_number,
                    robot,
                    active_joints,
                )
            )

            # 保存每次原始数据

            if experiment_data:

                trial_timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                raw_csv_path = save_raw_trial(
                    output_dir,
                    trial_number,
                    experiment_data,
                    trial_timestamp,
                )

                metrics["CSV_Path"] = str(
                    raw_csv_path
                )

            else:

                metrics["CSV_Path"] = ""

            trial_results.append(metrics)

            print("\n本次实验结果：")

            print(
                f"状态：{metrics['Status']}"
            )

            print(
                f"采样点：{metrics['Samples']}/{TOTAL_STEPS}"
            )

            print(
                f"IAE：{format_value(metrics.get('IAE_rad_s'))}"
            )

            print(
                "超调量："
                f"{format_value(metrics.get('Overshoot_percent'))}%"
            )

            print(
                "稳定时间："
                f"{format_value(metrics.get('Settling_Time_s'))} s"
            )

            print(
                "控制能量："
                f"{format_value(metrics.get('Control_Energy_Nm2_s'))}"
            )

            print(
                "最终误差："
                f"{format_value(metrics.get('Final_Error_rad'))} rad"
            )

            print(
                f"力矩饱和采样：{metrics['Saturated_Samples']}"
            )

            if (
                interrupted
                or metrics["Status"] != "完整完成"
            ):

                user_cancelled = True

                break

        # 保存总报告

        if trial_results:

            trial_path, stats_path, report_path = (
                save_reports(
                    output_dir,
                    timestamp,
                    trial_results,
                )
            )

            print("\n" + "=" * 62)

            print("重复性验证结束")

            print("=" * 62)

            completed_count = sum(

                1

                for row in trial_results

                if row["Status"] == "完整完成"

            )

            print(
                f"完整完成：{completed_count}/{NUM_TRIALS}"
            )

            print(
                f"逐次结果：{trial_path}"
            )

            print(
                f"统计结果：{stats_path}"
            )

            print(
                f"文字报告：{report_path}"
            )

        if user_cancelled:

            print(
                "\n本次验证被中断，已保存中断前的有效数据。"
            )

        # 全部完成后等待 ESC 退出

        if p.isConnected() and not user_cancelled:

            print(
                "\n五次实验已经完成，按 ESC 退出仿真窗口。"
            )

            while p.isConnected():

                keys = p.getKeyboardEvents()

                if (
                    27 in keys
                    and keys[27] & p.KEY_WAS_TRIGGERED
                ):

                    break

                p.stepSimulation()

                time.sleep(DT)

    finally:

        if p.isConnected():

            p.disconnect()

        print(
            "\nPyBullet 已断开，程序结束。"
        )


if __name__ == "__main__":

    main()

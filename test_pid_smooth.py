
import pybullet as p
import pybullet_data
import time
import csv
import math
import json
from pathlib import Path
from datetime import datetime


# ============================================================
# Panda 机械臂 RSI 半自动实验程序
#
# 1. 自动读取 RSI 推荐 PID 参数
# 2. 运行 Panda 第一关节 PID 仿真实验
# 3. 保持原有参考轨迹和实验条件
# 4. 自动保存到 experiments/rsi/
# ============================================================


# ============================================================
# 1. 实验基本设置
# ============================================================

DT = 1.0 / 240.0

TARGET_ANGLE = 1.0
MOVE_DURATION = 7.0
HOLD_DURATION = 2.0

INITIAL_ANGLES = [
    0.0,
    -0.3,
    0.0,
    -2.2,
    0.0,
    2.0,
    0.8
]


# ============================================================
# 2. 读取 RSI 推荐参数
# ============================================================

def read_pid_from_object(obj):

    if isinstance(obj, dict):

        # 优先读取明确标记的推荐参数
        preferred_keys = [
            "recommended_parameters",
            "candidate_pid",
            "recommended_pid",
            "pid_parameters",
            "parameters",
            "candidate"
        ]

        for preferred_key in preferred_keys:

            for actual_key, value in obj.items():

                if str(actual_key).lower() == preferred_key:

                    result = read_pid_from_object(value)

                    if result is not None:
                        return result

        # 检查当前字典是否直接包含三个 PID 参数
        lower_keys = {
            str(key).lower(): key
            for key in obj.keys()
        }

        if all(key in lower_keys for key in ("kp", "ki", "kd")):

            try:

                return {
                    "Kp": float(obj[lower_keys["kp"]]),
                    "Ki": float(obj[lower_keys["ki"]]),
                    "Kd": float(obj[lower_keys["kd"]])
                }

            except (TypeError, ValueError):
                pass

        # 继续检查其他嵌套字段
        for value in obj.values():

            result = read_pid_from_object(value)

            if result is not None:
                return result

    elif isinstance(obj, list):

        if len(obj) == 3:

            try:

                return {
                    "Kp": float(obj[0]),
                    "Ki": float(obj[1]),
                    "Kd": float(obj[2])
                }

            except (TypeError, ValueError):
                pass

        for value in obj:

            result = read_pid_from_object(value)

            if result is not None:
                return result

    return None


def load_rsi_candidate(project_dir):

    candidate_path = (
        project_dir
        / "rsi_results"
        / "next_pid_candidate.json"
    )

    print("\n========== 读取 RSI 推荐参数 ==========")

    print("参数文件：", candidate_path)

    if not candidate_path.exists():

        raise FileNotFoundError(
            "\n找不到 RSI 推荐参数文件：\n"
            f"{candidate_path}\n"
            "请先运行 rsi_optimizer.py。"
        )

    with open(
        candidate_path,
        "r",
        encoding="utf-8"
    ) as file:

        candidate_data = json.load(file)

    params = read_pid_from_object(candidate_data)

    if params is None:

        raise ValueError(
            "无法从 JSON 文件中识别 Kp、Ki、Kd。"
        )

    for name, value in params.items():

        if not math.isfinite(value) or value < 0:

            raise ValueError(
                f"参数 {name}={value} 不合法。"
            )

    print("成功读取 RSI 推荐参数：")

    print(f"Kp = {params['Kp']:.10f}")
    print(f"Ki = {params['Ki']:.10f}")
    print(f"Kd = {params['Kd']:.10f}")

    return params


# ============================================================
# 3. 主程序
# ============================================================

def main():

    project_dir = Path(__file__).resolve().parent

    # 自动读取 RSI 推荐参数
    pid_params = load_rsi_candidate(project_dir)

    Kp = pid_params["Kp"]
    Ki = pid_params["Ki"]
    Kd = pid_params["Kd"]

    # 固定实验分类
    experiment_group = "rsi"

    total_steps = int(
        (MOVE_DURATION + HOLD_DURATION) / DT
    )

    # ========================================================
    # 4. 连接 PyBullet
    # ========================================================

    print("\n========== 连接 PyBullet ==========")

    physics_client = p.connect(p.GUI)

    if physics_client < 0:

        raise RuntimeError("PyBullet 连接失败。")

    try:

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )

        p.setGravity(0, 0, -9.81)

        p.setTimeStep(DT)

        p.setRealTimeSimulation(0)

        # ====================================================
        # 5. 加载地面和 Panda
        # ====================================================

        p.loadURDF("plane.urdf")

        urdf_path = project_dir / "panda_pybullet.urdf"

        if not urdf_path.exists():

            raise FileNotFoundError(
                f"找不到 Panda URDF 文件：{urdf_path}"
            )

        robot = p.loadURDF(
            str(urdf_path),
            basePosition=[0, 0, 0],
            useFixedBase=True
        )

        # ====================================================
        # 6. Panda 物理参数检查
        # ====================================================

        print("\n========== Panda 物理参数检查 ==========")

        joint_count = p.getNumJoints(robot)

        total_mass = 0.0

        base_dynamics = p.getDynamicsInfo(robot, -1)

        base_mass = base_dynamics[0]
        base_inertia = base_dynamics[2]
        base_com = base_dynamics[3]

        total_mass += base_mass

        print("\n========== 机器人底座 ==========")

        print(f"底座质量：{base_mass:.4f} kg")
        print(f"底座转动惯量：{base_inertia}")
        print(f"底座局部质心位置：{base_com}")

        panda_joint_limits = []

        for joint_index in range(joint_count):

            info = p.getJointInfo(robot, joint_index)

            joint_name = info[1].decode("utf-8")

            link_name = info[12].decode("utf-8")

            joint_type = info[2]

            dynamics = p.getDynamicsInfo(
                robot,
                joint_index
            )

            mass = dynamics[0]
            inertia = dynamics[2]
            local_com = dynamics[3]

            total_mass += mass

            print(f"\n---------- 关节编号 {joint_index} ----------")

            print(f"关节名称：{joint_name}")
            print(f"连杆名称：{link_name}")
            print(f"连杆质量：{mass:.4f} kg")
            print(f"转动惯量：{inertia}")
            print(f"局部质心位置：{local_com}")

            if joint_type == p.JOINT_REVOLUTE:

                lower_limit = info[8]
                upper_limit = info[9]

                max_force = info[10]
                max_velocity = info[11]

                panda_joint_limits.append({

                    "index": joint_index,
                    "name": joint_name,
                    "lower": lower_limit,
                    "upper": upper_limit,
                    "max_force": max_force,
                    "max_velocity": max_velocity

                })

                print(
                    f"关节运动范围："
                    f"{lower_limit:.4f} ~ "
                    f"{upper_limit:.4f} rad"
                )

                print(
                    f"URDF 最大力矩：{max_force:.4f} N·m"
                )

                print(
                    f"URDF 最大速度：{max_velocity:.4f} rad/s"
                )

        print("\n========== 机器人质量统计 ==========")

        print(
            f"底座及全部连杆质量合计：{total_mass:.4f} kg"
        )

        if len(panda_joint_limits) < 7:

            raise RuntimeError(
                "URDF 中没有找到完整的七个旋转关节。"
            )

        active_joints = panda_joint_limits[:7]

        print("\n========== Panda 七个旋转关节限制 ==========")

        for joint in active_joints:

            print(
                f"{joint['name']}: "
                f"力矩={joint['max_force']:.2f} N·m, "
                f"速度={joint['max_velocity']:.2f} rad/s"
            )

        # ====================================================
        # 7. 设置初始关节角度
        # ====================================================

        if len(INITIAL_ANGLES) != 7:

            raise ValueError(
                "INITIAL_ANGLES 必须包含七个关节角度。"
            )

        for i, joint in enumerate(active_joints):

            if not (
                joint["lower"]
                <= INITIAL_ANGLES[i]
                <= joint["upper"]
            ):

                raise ValueError(
                    f"{joint['name']} 初始角度超出关节范围。"
                )

            p.resetJointState(
                robot,
                joint["index"],
                INITIAL_ANGLES[i]
            )

        first_joint_index = active_joints[0]["index"]

        max_torque = active_joints[0]["max_force"]

        first_joint = active_joints[0]

        if not (
            first_joint["lower"]
            <= TARGET_ANGLE
            <= first_joint["upper"]
        ):

            raise ValueError(
                "目标角度超出第一个关节运动范围。"
            )

        # ====================================================
        # 8. 设置摄像机
        # ====================================================

        p.resetDebugVisualizerCamera(
            cameraDistance=1.5,
            cameraYaw=45,
            cameraPitch=-25,
            cameraTargetPosition=[0, 0, 0.4]
        )

        # ====================================================
        # 9. 输出 RSI 实验参数
        # ====================================================

        print("\n========== RSI 实验参数 ==========")

        print(f"Kp = {Kp}")
        print(f"Ki = {Ki}")
        print(f"Kd = {Kd}")

        print(f"实验分类：{experiment_group}")

        print(f"仿真频率：{1.0 / DT:.0f} Hz")

        print(
            f"第一个关节最大力矩：{max_torque:.2f} N·m"
        )

        # ====================================================
        # 10. 设置参考轨迹
        # ====================================================

        start_angle = p.getJointState(
            robot,
            first_joint_index
        )[0]

        delta_angle = TARGET_ANGLE - start_angle

        max_desired_velocity = (
            1.875
            * abs(delta_angle)
            / MOVE_DURATION
        )

        max_desired_acceleration = (
            10.0 / math.sqrt(3.0)
            * abs(delta_angle)
            / (MOVE_DURATION ** 2)
        )

        print("\n========== 参考轨迹参数 ==========")

        print(f"初始角度：{start_angle:.6f} rad")

        print(f"目标角度：{TARGET_ANGLE:.6f} rad")

        print(f"运动时间：{MOVE_DURATION:.2f} s")

        print(f"保持时间：{HOLD_DURATION:.2f} s")

        print(
            f"理论最大期望速度："
            f"{max_desired_velocity:.6f} rad/s"
        )

        print(
            f"理论最大期望加速度："
            f"{max_desired_acceleration:.6f} rad/s²"
        )

        # ====================================================
        # 11. 其他六个关节保持初始姿态
        # ====================================================

        for i in range(1, 7):

            joint = active_joints[i]

            p.setJointMotorControl2(
                robot,
                joint["index"],
                p.POSITION_CONTROL,
                targetPosition=INITIAL_ANGLES[i],
                force=joint["max_force"]
            )

        # 关闭第一个关节原有的位置电机
        p.setJointMotorControl2(
            robot,
            first_joint_index,
            p.VELOCITY_CONTROL,
            force=0
        )

        # ====================================================
        # 12. 等待用户启动
        # ====================================================

        print("\n========== RSI 实验控制台 ==========")

        print("Panda 机械臂已经准备就绪！")

        print("按 SPACE：开始 RSI 参数验证实验")

        print("按 ESC：退出程序")

        experiment_started = False
        user_exit = False

        while p.isConnected():

            keys = p.getKeyboardEvents()

            if (
                ord(" ") in keys
                and keys[ord(" ")] & p.KEY_WAS_TRIGGERED
            ):

                experiment_started = True

                print("\n收到启动指令！")

                break

            if (
                27 in keys
                and keys[27] & p.KEY_WAS_TRIGGERED
            ):

                user_exit = True

                break

            p.stepSimulation()

            time.sleep(DT)

        # ====================================================
        # 13. 执行 PID 控制实验
        # ====================================================

        experiment_data = []

        saturated_samples = 0

        if experiment_started and p.isConnected():

            print("\n开始 RSI 参数验证实验！")

            integral_error = 0.0

            for step in range(total_steps):

                if not p.isConnected():

                    break

                current_time = (step + 1) * DT

                joint_state = p.getJointState(
                    robot,
                    first_joint_index
                )

                actual_angle = joint_state[0]

                actual_velocity = joint_state[1]

                # 五次多项式平滑参考轨迹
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
                        start_angle
                        + delta_angle * s
                    )

                    desired_velocity = (
                        delta_angle
                        / MOVE_DURATION
                        * ds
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

                # PID 控制计算
                error = desired_angle - actual_angle

                integral_error += error * DT

                # 积分限幅
                integral_error = max(
                    -2.0,
                    min(2.0, integral_error)
                )

                # 微分项
                derivative_error = (
                    desired_velocity - actual_velocity
                )

                # PID 输出力矩
                torque_unlimited = (
                    Kp * error
                    + Ki * integral_error
                    + Kd * derivative_error
                )

                # 力矩限幅
                torque = max(
                    -max_torque,
                    min(max_torque, torque_unlimited)
                )

                if abs(torque_unlimited) > max_torque:

                    saturated_samples += 1

                # 施加控制力矩
                p.setJointMotorControl2(
                    robot,
                    first_joint_index,
                    p.TORQUE_CONTROL,
                    force=torque
                )

                p.stepSimulation()

                # 记录实验数据
                experiment_data.append([

                    current_time,
                    desired_angle,
                    actual_angle,
                    error,
                    desired_velocity,
                    actual_velocity,
                    desired_acceleration,
                    torque_unlimited,
                    torque

                ])

                time.sleep(DT)

        # ====================================================
        # 14. 保存实验数据
        # ====================================================

        if experiment_started and experiment_data:

            if p.isConnected():

                final_state = p.getJointState(
                    robot,
                    first_joint_index
                )

                final_angle = final_state[0]

            else:

                final_angle = experiment_data[-1][2]

            final_error = TARGET_ANGLE - final_angle

            print("\n========== RSI 实验结果 ==========")

            print(
                f"目标角度：{TARGET_ANGLE:.8f} rad"
            )

            print(
                f"实际角度：{final_angle:.8f} rad"
            )

            print(
                f"最终角度误差：{final_error:.8f} rad"
            )

            print(
                f"力矩饱和采样数："
                f"{saturated_samples}/{len(experiment_data)}"
            )

            if len(experiment_data) == total_steps:

                print("实验状态：完整完成")

            else:

                print("实验状态：提前中断，保存已有数据")

            # 保存目录固定为 experiments/rsi
            output_dir = (
                project_dir
                / "experiments"
                / experiment_group
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            csv_filename = (
                f"rsi_Kp{Kp}_Ki{Ki}_Kd{Kd}_"
                f"{timestamp}.csv"
            )

            csv_path = output_dir / csv_filename

            with open(
                csv_path,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                writer = csv.writer(file)

                writer.writerow([

                    "Time(s)",
                    "Desired_Angle(rad)",
                    "Actual_Angle(rad)",
                    "Error(rad)",
                    "Desired_Velocity(rad/s)",
                    "Actual_Velocity(rad/s)",
                    "Desired_Acceleration(rad/s2)",
                    "Unclipped_Torque(Nm)",
                    "Applied_Torque(Nm)"

                ])

                writer.writerows(experiment_data)

            print("\n实验数据保存成功！")

            print("保存路径：", csv_path)

            print(f"数据数量：{len(experiment_data)}")

            print("\nRSI 参数验证实验完成！")

        elif user_exit:

            print("\n用户取消实验，未生成新的实验 CSV。")

        # ====================================================
        # 15. 保持仿真窗口运行
        # ====================================================

        if p.isConnected() and not user_exit:

            print("\n仿真窗口仍然运行。")

            print("按 ESC 或关闭窗口结束程序。")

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

    print("\n程序结束。")


if __name__ == "__main__":

    main()

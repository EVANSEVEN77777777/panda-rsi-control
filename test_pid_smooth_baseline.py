
import pybullet as p
import pybullet_data
import time
import csv
import math
from pathlib import Path


# =====================================
# 1. 连接 PyBullet
# =====================================

physics_client = p.connect(p.GUI)

if physics_client < 0:
    raise RuntimeError("PyBullet 连接失败")

p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1.0 / 240.0)
p.setRealTimeSimulation(0)


# =====================================
# 2. 加载地面和 Panda
# =====================================

p.loadURDF("plane.urdf")

project_dir = Path(__file__).parent
urdf_path = project_dir / "panda_pybullet.urdf"

if not urdf_path.exists():
    raise FileNotFoundError("找不到 Panda URDF 文件")

robot = p.loadURDF(
    str(urdf_path),
    basePosition=[0, 0, 0],
    useFixedBase=True
)


# =====================================
# 3. Panda 机器人物理参数检查
# =====================================

print("\n========== Panda 物理参数检查 ==========")

joint_count = p.getNumJoints(robot)

total_mass = 0.0

# 检查底座
base_dynamics = p.getDynamicsInfo(robot, -1)

base_mass = base_dynamics[0]
base_inertia = base_dynamics[2]
base_com = base_dynamics[3]

total_mass += base_mass

print("\n========== 机器人底座 ==========")
print(f"底座质量：{base_mass:.4f} kg")
print(f"底座转动惯量：{base_inertia}")
print(f"底座局部质心位置：{base_com}")

# 保存七个主要关节的限制信息
panda_joint_limits = []

# 遍历所有关节
for i in range(joint_count):

    info = p.getJointInfo(robot, i)

    joint_name = info[1].decode("utf-8")
    link_name = info[12].decode("utf-8")

    joint_type = info[2]

    dynamics = p.getDynamicsInfo(robot, i)

    mass = dynamics[0]
    inertia = dynamics[2]
    local_com = dynamics[3]

    total_mass += mass

    print(f"\n---------- 关节编号 {i} ----------")
    print(f"关节名称：{joint_name}")
    print(f"连杆名称：{link_name}")
    print(f"连杆质量：{mass:.4f} kg")
    print(f"转动惯量：{inertia}")
    print(f"局部质心位置：{local_com}")

    # 只提取旋转关节的限制
    if joint_type == p.JOINT_REVOLUTE:

        lower_limit = info[8]
        upper_limit = info[9]

        max_force = info[10]
        max_velocity = info[11]

        panda_joint_limits.append({
            "index": i,
            "name": joint_name,
            "lower": lower_limit,
            "upper": upper_limit,
            "max_force": max_force,
            "max_velocity": max_velocity
        })

        print(f"关节运动范围：{lower_limit:.4f} ~ {upper_limit:.4f} rad")
        print(f"URDF 最大力矩：{max_force:.4f} N·m")
        print(f"URDF 最大速度：{max_velocity:.4f} rad/s")

print("\n========== 机器人质量统计 ==========")
print(f"底座及全部连杆质量合计：{total_mass:.4f} kg")

print("\n========== Panda 七个旋转关节限制 ==========")

for joint in panda_joint_limits:

    print(
        f"{joint['name']}: "
        f"力矩={joint['max_force']:.2f} N·m, "
        f"速度={joint['max_velocity']:.2f} rad/s"
    )


# =====================================
# 4. 设置初始关节角度
# =====================================

initial_angles = [
    0.0,
    -0.3,
    0.0,
    -2.2,
    0.0,
    2.0,
    0.8
]

if len(panda_joint_limits) < 7:
    raise RuntimeError("URDF 中没有找到完整的七个旋转关节")

for i in range(7):

    p.resetJointState(
        robot,
        i,
        initial_angles[i]
    )


# =====================================
# 5. 设置摄像机
# =====================================

p.resetDebugVisualizerCamera(
    cameraDistance=1.5,
    cameraYaw=45,
    cameraPitch=-25,
    cameraTargetPosition=[0, 0, 0.4]
)


# =====================================
# 6. PID 参数
# =====================================

Kp = 50.0
Ki = 0.5
Kd = 8.0

dt = 1.0 / 240.0

# 第一个关节最大力矩
max_torque = p.getJointInfo(robot, 0)[10]

print("\n========== PID 参数 ==========")
print(f"Kp = {Kp}")
print(f"Ki = {Ki}")
print(f"Kd = {Kd}")
print(f"仿真频率：{1.0 / dt:.0f} Hz")
print(f"第一个关节最大力矩：{max_torque} N·m")


# =====================================
# 7. 设置实验目标
# =====================================

target_angle = 1.0

move_duration = 7.0
settle_duration = 2.0

total_steps = int(
    (move_duration + settle_duration) / dt
)

start_angle = p.getJointState(robot, 0)[0]

delta_angle = target_angle - start_angle

# 五次多项式理论最大速度
max_desired_velocity = (
    1.875 * abs(delta_angle) / move_duration
)

# 五次多项式理论最大加速度
max_desired_acceleration = (
    10.0 / math.sqrt(3.0)
    * abs(delta_angle)
    / (move_duration ** 2)
)

print("\n========== 参考轨迹参数 ==========")
print(f"初始角度：{start_angle:.6f} rad")
print(f"目标角度：{target_angle:.6f} rad")
print(f"运动时间：{move_duration:.2f} s")
print(f"保持时间：{settle_duration:.2f} s")
print(f"理论最大期望速度：{max_desired_velocity:.6f} rad/s")
print(f"理论最大期望加速度：{max_desired_acceleration:.6f} rad/s²")


# =====================================
# 8. 初始化 PID
# =====================================

integral_error = 0.0

experiment_data = []


# =====================================
# 9. 其他六个关节保持初始姿态
# =====================================

for i in range(1, 7):

    force = p.getJointInfo(robot, i)[10]

    p.setJointMotorControl2(
        robot,
        i,
        p.POSITION_CONTROL,
        targetPosition=initial_angles[i],
        force=force
    )


# 关闭第一个关节原有的位置电机
p.setJointMotorControl2(
    robot,
    0,
    p.VELOCITY_CONTROL,
    force=0
)


# =====================================
# 10. 等待用户启动
# =====================================

print("\n========== Panda PID 实验控制台 ==========")
print("机械臂已经准备就绪！")
print("按 SPACE：开始 PID 实验")
print("按 ESC：退出程序")

experiment_started = False
user_exit = False

while p.isConnected():

    keys = p.getKeyboardEvents()

    if ord(' ') in keys and keys[ord(' ')] & p.KEY_WAS_TRIGGERED:

        experiment_started = True
        print("\n收到启动指令！")
        break

    if 27 in keys and keys[27] & p.KEY_WAS_TRIGGERED:

        user_exit = True
        break

    p.stepSimulation()
    time.sleep(dt)


# =====================================
# 11. 执行 PID 控制
# =====================================

if experiment_started and p.isConnected():

    print("\n开始五次多项式 PID 控制实验！")

    for step in range(total_steps):

        if not p.isConnected():
            break

        current_time = (step + 1) * dt

        # 读取实际关节状态
        joint_state = p.getJointState(robot, 0)

        actual_angle = joint_state[0]
        actual_velocity = joint_state[1]

        # =====================================
        # 五次多项式平滑参考轨迹
        # =====================================

        if current_time <= move_duration:

            u = current_time / move_duration

            # 位置函数
            s = (
                10 * u**3
                - 15 * u**4
                + 6 * u**5
            )

            # 一阶导数
            ds = (
                30 * u**2
                - 60 * u**3
                + 30 * u**4
            )

            # 二阶导数
            d2s = (
                60 * u
                - 180 * u**2
                + 120 * u**3
            )

            # 期望角度
            desired_angle = (
                start_angle
                + delta_angle * s
            )

            # 期望角速度
            desired_velocity = (
                delta_angle / move_duration * ds
            )

            # 期望角加速度
            desired_acceleration = (
                delta_angle / (move_duration ** 2) * d2s
            )

        else:

            desired_angle = target_angle
            desired_velocity = 0.0
            desired_acceleration = 0.0

        # =====================================
        # PID 控制计算
        # =====================================

        error = desired_angle - actual_angle

        # 积分项
        integral_error += error * dt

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

        # 使用力矩控制
        p.setJointMotorControl2(
            robot,
            0,
            p.TORQUE_CONTROL,
            force=torque
        )

        # 推进仿真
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

        time.sleep(dt)


    # =====================================
    # 12. 输出实验结果
    # =====================================

    if p.isConnected():

        final_state = p.getJointState(robot, 0)

        final_angle = final_state[0]

        final_error = target_angle - final_angle

        print("\n========== PID 实验结果 ==========")

        print(f"目标角度：{target_angle:.8f} rad")
        print(f"实际角度：{final_angle:.8f} rad")
        print(f"最终角度误差：{final_error:.8f} rad")

        # =====================================
        # 保存实验数据
        # =====================================

        csv_path = project_dir / "pid_smooth_baseline_clean.csv"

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

        print(f"实验数据保存位置：{csv_path}")
        print(f"实验数据数量：{len(experiment_data)} 组")

        print("\nPID 实验完成！")


# =====================================
# 13. 保持窗口运行
# =====================================

if p.isConnected() and not user_exit:

    print("\n仿真窗口仍然运行。")
    print("按 ESC 或关闭窗口结束程序。")

    while p.isConnected():

        keys = p.getKeyboardEvents()

        if 27 in keys and keys[27] & p.KEY_WAS_TRIGGERED:
            break

        p.stepSimulation()
        time.sleep(dt)


# =====================================
# 14. 断开连接
# =====================================

if p.isConnected():
    p.disconnect()

print("\n程序结束。")

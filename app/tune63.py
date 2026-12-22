"""R6.63 跟随/转弯速度调优。仅本版本生效，不改共享 core/limits6.py。

所有输出仍经过 sweep()/corridor56()/plan() 的整段机身扫掠与 42 cm 通行检查，
drive56.verified() 继续作为最后一道防线。实机必须在有人监护、随时急停下验证。
"""
import math

FORWARD_PROFILES = (0.30, 0.60, 0.90)
TARGET_CONF = 0.40
RECOVER_COS = 0.50  # Full-person ReID after loss, independent of detector confidence.
LOST_SCAN_W = 0.30  # rad/s, ordinary in-place search after losing the target
MOVE_INTERVAL_S = .049
YAW_ACCEL = .45
WIDE_DETOUR_YAW_ACCEL = .75


def detour_cap(width):
    """Centred swept corridor width in metres, including the body."""
    return .45 if width >= .55 else .36 if width >= .50 else .30


def forward_cap(goal, distance):
    """Reserve nine scan intervals, reaction and modeled braking before the goal."""
    if distance < 1.5:
        return NEAR_V_MPS
    room = max(0., distance - goal - 0.10)
    speed = math.sqrt(1.04 ** 2 + 1.6 * room) - 1.04
    return min(0.90, max(0.30, math.floor(speed * 1000) / 1000))


def follow_speed(goal, distance, maximum, departing=0.):
    """Continuous range demand inside the selected speed and braking bounds."""
    gap = max(0., distance - goal)
    near = min(NEAR_V_MPS, .4 * gap)
    ramp = max(0., distance - max(1.50, goal + .40))
    # At 3 m the default following gap permits the selected cruise speed.
    target = near + (maximum - NEAR_V_MPS) * min(1., ramp / 1.50)
    # Fade out speed matching near the gap. The braking envelope still wins.
    target += .60 * max(0., departing) * min(1., ramp / .50)
    return min(maximum, forward_cap(goal, distance), round(target, 6))


REVERSE_SPEED = 0.45
REVERSE_DISTANCE = 0.20
# Same straight stopping model as follow17.LIMIT, without importing numpy
# in the isolated SDK process. Round the map probe up to whole centimetres.
REVERSE_LATENCY = 0.40
REVERSE_DECEL = 0.80
REVERSE_PROBE = math.ceil(100 * (
    REVERSE_SPEED * REVERSE_LATENCY + REVERSE_SPEED ** 2 / (2 * REVERSE_DECEL)
)) / 100


def reverse_reach(remaining, checked):
    # Extra room is for braking only. Never move the original endpoint.
    reserve = max(.02, checked - REVERSE_DISTANCE)
    return round(max(.04, min(checked, remaining + reserve)), 9)


def reverse_vx(remaining, reach):
    # Invert v * latency + v² / (2 * decel) <= verified reach.
    offset = REVERSE_DECEL * REVERSE_LATENCY
    cap = math.sqrt(offset ** 2 + 2 * REVERSE_DECEL * reach) - offset
    # Taper over the last nominal 100 ms planning interval.
    approach = min(math.sqrt(2 * REVERSE_DECEL * remaining), remaining / .10)
    return -math.floor(min(REVERSE_SPEED, cap, approach) * 1e6) / 1e6


SIDE_SPEED = 0.05
SIDE_DISTANCE = 0.08
SIDE_PROBE = 0.12
BYPASS_SPEED = 0.12
BYPASS_LIMIT = 1.60
BYPASS_PROBE = 0.36
NEAR_V_MPS = 0.16     # 近距(<1.5 m)前向速度上限。原 CLOSE_SPEED=0.10
NEAR_W_RAD_S = 0.40   # 近距(<1.5 m)转弯角速度上限。原硬编码 0.07
DRIVE_W_RAD_S = 0.40  # 行进中转弯角速度上限。原 MOVING_W=0.20
PIVOT_W_RAD_S = 0.55  # 原地转身角速度上限。原 MAX_W=0.30
HEAD_CUT_RAD = 0.60   # 前向速度随航向误差线性衰减到 0 的角度。原 0.48

# ---------------------------------------------------------------------------
# Part4 (a) Specify robot
# ---------------------------------------------------------------------------
# Follow style in src/mjlab/asset_zoo/robots/unitree_go1/go1_constants.py
# Write a Go2 module
# The XML is provided in"""Unitree Go2 constants (Student Version filled)."""

from pathlib import Path
import math
import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

# ---------------------------------------------------------------------------
# Part3 (a) Specify robot
# ---------------------------------------------------------------------------

# NOTE: change the filename if your Go2 xml is named differently
GO2_XML: Path = (
    MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_go2" / "xmls" / "go2.xml"
)
assert GO2_XML.exists(), f"GO2 XML not found at {GO2_XML}"


def get_assets(meshdir: str) -> dict[str, bytes]:
    """Load mesh/texture assets for the robot."""
    assets: dict[str, bytes] = {}
    update_assets(assets, GO2_XML.parent / "assets", meshdir)
    return assets


def get_spec() -> mujoco.MjSpec:
    """Load the MJCF file and attach required assets."""
    spec = mujoco.MjSpec.from_file(str(GO2_XML))
    spec.assets = get_assets(spec.meshdir)
    return spec


##
# Actuator config.
##

# Rotor inertia (reuse same motor rotor inertia as Go1 unless your starter code says otherwise)
ROTOR_INERTIA = 0.000111842

# Go2 uses same hip motors as Go1; knee motor differs (per handout).
HIP_GEAR_RATIO = 6
KNEE_GEAR_RATIO = 12  # Go2 knee motor gear ratio (handout)

# Hip limits are same as Go1; knee limits are Go2-specific (handout).
HIP_VEL_LIMIT = 30.1
HIP_EFFORT_LIMIT = 23.7

KNEE_VEL_LIMIT = 15.70
KNEE_EFFORT_LIMIT = 45.43

HIP_ACTUATOR = ElectricActuator(
    reflected_inertia=reflected_inertia(ROTOR_INERTIA, HIP_GEAR_RATIO),
    velocity_limit=HIP_VEL_LIMIT,
    effort_limit=HIP_EFFORT_LIMIT,
)

KNEE_ACTUATOR = ElectricActuator(
    reflected_inertia=reflected_inertia(ROTOR_INERTIA, KNEE_GEAR_RATIO),
    velocity_limit=KNEE_VEL_LIMIT,
    effort_limit=KNEE_EFFORT_LIMIT,
)

# Natural frequency and damping ratio for PD-like actuator behavior.
# Heuristic from the writeup: k = J*w^2, d = 2*zeta*J*w
NATURAL_FREQ = 10.0 * 2.0 * math.pi  # 10 Hz -> w = 2*pi*f
DAMPING_RATIO = 2.0

STIFFNESS_HIP = HIP_ACTUATOR.reflected_inertia * (NATURAL_FREQ**2)
DAMPING_HIP = 2.0 * DAMPING_RATIO * HIP_ACTUATOR.reflected_inertia * NATURAL_FREQ

STIFFNESS_KNEE = KNEE_ACTUATOR.reflected_inertia * (NATURAL_FREQ**2)
DAMPING_KNEE = 2.0 * DAMPING_RATIO * KNEE_ACTUATOR.reflected_inertia * NATURAL_FREQ

# Builtin PD position actuators for hip and knee joints.
GO2_HIP_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    joint_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=HIP_ACTUATOR.effort_limit,
    armature=HIP_ACTUATOR.reflected_inertia,
)

GO2_KNEE_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    joint_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=KNEE_ACTUATOR.effort_limit,
    armature=KNEE_ACTUATOR.reflected_inertia,
)

##
# Keyframe initial state.
# (You can reuse Go1 stance; adjust height later if Go2 looks too low/high.)
##
INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.278),
    joint_pos={
        ".*thigh_joint": 0.9,
        ".*calf_joint": -1.8,
        ".*R_hip_joint": 0.1,
        ".*L_hip_joint": -0.1,
    },
    joint_vel={".*": 0.0},
)

##
# Collision config (same pattern as Go1).
##
_foot_regex = "^[FR][LR]_foot_collision$"

FEET_ONLY_COLLISION = CollisionCfg(
    geom_names_expr=(_foot_regex,),
    contype=0,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(0.6,),
    solimp=(0.9, 0.95, 0.023),
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_foot_regex: 3, ".*_collision": 1},
    priority={_foot_regex: 1},
    friction={_foot_regex: (0.6,)},
    solimp={_foot_regex: (0.9, 0.95, 0.023)},
    contype=1,
    conaffinity=0,
)

GO2_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(GO2_HIP_ACTUATOR_CFG, GO2_KNEE_ACTUATOR_CFG),
    soft_joint_pos_limit_factor=0.9,
)

def get_go2_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=GO2_ARTICULATION,
    )

##
# Action scaling computation (per writeup):
# action_scale = 0.25 * effort_limit / stiffness
##
GO2_ACTION_SCALE: dict[str, float] = {}
for a in GO2_ARTICULATION.actuators:
    assert isinstance(a, BuiltinPositionActuatorCfg)
    e = a.effort_limit
    s = a.stiffness
    names = a.joint_names_expr
    assert e is not None
    for n in names:
        GO2_ACTION_SCALE[n] = 0.25 * float(e) / float(s) src/mjlab/asset_zoo/robots/unitree_go2/xmls/go2.xml

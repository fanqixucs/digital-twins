"""Kinematics and legal motion for the UR12e in a live TabletopEnv.

Planning reads the simulator's true state (privileged). Motion only ever goes through env.step with
joint_delta actions inside the contract: |increment| <= 0.05 rad, gripper target in [0, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..rc_engine.schema import JointDelta

NJ = 6
STEP_LIMIT = 0.05
# Stay well under the engine's 1.5 m/s TCP/elbow speed scaling so the commanded target is exact.
TCP_SPEED = 0.6  # m/s for planned Cartesian moves
JOINT_SPEED_STEP = 0.035  # rad per step for joint-space moves
DT = 0.05
TOOL0_STEP_LIMIT = 0.24 * DT
PAD_OFFSET = 0.082  # gripperframe -> finger pad centre along the approach (+z), measured at open


def rot_topdown(yaw: float) -> np.ndarray:
    """Gripperframe rotation with approach (z) straight down and finger-open axis (y) at heading `yaw`."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expmap(v: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    ang = float(np.linalg.norm(v))
    mujoco.mju_axisAngle2Quat(q, v / ang if ang > 1e-12 else np.array([1.0, 0, 0]), ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _geom_vertical_extent(model, geom: int, rotation: np.ndarray) -> float:
    size = model.geom_size[geom]
    kind = int(model.geom_type[geom])
    z_axis = rotation[2]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(size[0])
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(np.linalg.norm(size * z_axis))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.abs(z_axis) @ size[:3])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(size[1] * abs(z_axis[2]) + size[0] * np.linalg.norm(z_axis[:2]))
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(size[1] * abs(z_axis[2]) + size[0])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        adr, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[adr:adr + count]
        if count:
            return float(np.max(np.abs(vertices @ z_axis)))
    return float(model.geom_rbound[geom])


def geom_bottom_z(model, data, geom: int) -> float:
    rotation = data.geom_xmat[geom].reshape(3, 3)
    return float(data.geom_xpos[geom, 2] - _geom_vertical_extent(model, geom, rotation))


@dataclass
class Recorder:
    """Per-step records a caller can attach to (observations are rendered by the env each step)."""

    actions: list[np.ndarray] = field(default_factory=list)
    observations: list = field(default_factory=list)
    results: list = field(default_factory=list)


class Arm:
    def __init__(self, env, on_step=None, *, v3: bool = False, recovery: bool = False, order: str | None = None) -> None:
        self.env = env
        self.m = env.model
        self.ik_data = mujoco.MjData(self.m)
        self.ik_data.mocap_pos[:] = env.data.mocap_pos
        self.ik_data.mocap_quat[:] = env.data.mocap_quat
        self.site = env.tip
        self.tool0_body = self.m.body("tool0").id
        self.gripper = 1.0
        self.on_step = on_step  # callback(action[7], StepResult) after every applied step
        self.last = None
        robot_root = self.m.body_rootid[self.m.body("base_link").id]
        self.robot_geoms = {g for g in range(self.m.ngeom) if self.m.body_rootid[self.m.geom_bodyid[g]] == robot_root}
        self.gripper_geoms = {
            g for g in self.robot_geoms
            if (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(self.m.geom_bodyid[g])) or "").startswith("gripper/")
            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        }
        fixture_root = self.m.body_rootid[self.m.body("fixture").id]
        self.fixture_geoms = {g for g in range(self.m.ngeom) if self.m.body_rootid[self.m.geom_bodyid[g]] == fixture_root}
        self.robot_collision_geoms = tuple(
            g for g in self.robot_geoms if self.m.geom_contype[g] or self.m.geom_conaffinity[g]
        )
        self.fixture_collision_geoms = tuple(
            g for g in self.fixture_geoms if self.m.geom_contype[g] or self.m.geom_conaffinity[g]
        )
        self.gripper_qpos_adr = np.array([
            int(self.m.jnt_qposadr[joint])
            for joint in range(self.m.njnt)
            if (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, joint) or "").startswith("gripper/")
        ], dtype=int)
        self.fixture_top_z = max(seat.top_z for seat in env.seats.values() if seat.kind != "tray")
        self.v3 = v3
        self.allow_after_done = v3
        self.recovery_pending = recovery
        self.order = order
        self.held_part: str | None = None
        self._transfer_active = False

    # ------------------------------------------------------------------ kinematics

    @property
    def target(self) -> np.ndarray:
        return self.env.target.copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.ik_data
        d.qpos[:] = self.env.data.qpos
        d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def fk_tool0(self, q: np.ndarray) -> np.ndarray:
        d = self.ik_data
        d.qpos[:] = self.env.data.qpos
        d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, d)
        return d.xpos[self.tool0_body].copy()

    def _check_budget(self) -> None:
        pass

    def ik(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, iters: int = 200, tol: float = 1e-4) -> np.ndarray | None:
        """Damped least squares on the arm joints (position + orientation of gripperframe)."""
        d, m = self.ik_data, self.m
        q = np.array(q0, dtype=float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = m.jnt_range[:NJ, 0], m.jnt_range[:NJ, 1]
        qa, qb, er = np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(qa, rot.ravel())
        for iteration in range(iters):
            if iteration % 16 == 0:
                self._check_budget()
            p, r = self.fk(q)
            ep = pos - p
            mujoco.mju_mat2Quat(qb, r.ravel())
            mujoco.mju_subQuat(er, qa, qb)
            er_world = r @ er
            if np.linalg.norm(ep) < tol and np.linalg.norm(er_world) < 10 * tol:
                return q
            err = np.concatenate([ep, er_world])
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.vstack([jp[:, :NJ], jr[:, :NJ]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q = q + dq
            if m.jnt_limited[0]:
                q = np.clip(q, lo, hi)
        return None

    def collisions(self, q: np.ndarray, ignore_parts: bool = True, clearance: float = 0.0) -> list[str]:
        """Arm geoms touching the world (table, fixture, pedestal) at q, by kinematics only."""
        d, m = self.ik_data, self.m
        d.qpos[:] = self.env.data.qpos
        d.qpos[:NJ] = q
        mujoco.mj_forward(m, d)
        hits = []
        for c in d.contact[: d.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            ra, rb = a in self.robot_geoms, b in self.robot_geoms
            if ra == rb or c.dist > 0.0:
                continue
            other = b if ra else a
            if ignore_parts and m.body_rootid[m.geom_bodyid[other]] != 0 and m.geom_bodyid[other] != 0:
                if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_rootid[m.geom_bodyid[other]]) != "fixture":
                    continue
            mine = a if ra else b
            hits.append(f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, mine)}~"
                        f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or other}")
        if clearance > 0:
            for mine in self.robot_collision_geoms:
                radius = float(m.geom_rbound[mine]) + clearance
                center = d.geom_xpos[mine]
                for other in self.fixture_collision_geoms:
                    if not ((m.geom_contype[mine] & m.geom_conaffinity[other])
                            or (m.geom_contype[other] & m.geom_conaffinity[mine])):
                        continue
                    reach = radius + float(m.geom_rbound[other])
                    if float(np.linalg.norm(center - d.geom_xpos[other])) > reach:
                        continue
                    if mujoco.mj_geomDistance(m, d, mine, other, clearance, None) < clearance:
                        hits.append(f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, mine)}~"
                                    f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or other}")
                        return hits
        return hits

    def gripper_reaches_part_surface(self, name: str, max_gap: float = 0.015) -> bool:
        body = self.env.part_body[name]
        part_top = max(
            float(self.ik_data.geom_xpos[geom, 2])
            + _geom_vertical_extent(self.m, geom, self.ik_data.geom_xmat[geom].reshape(3, 3))
            for geom in range(self.m.ngeom)
            if int(self.m.geom_bodyid[geom]) == body
            and (self.m.geom_contype[geom] or self.m.geom_conaffinity[geom])
        )
        pad_geoms = [
            geom for geom in self.gripper_geoms
            if "pad" in (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, geom) or "")
        ]
        return bool(pad_geoms) and min(geom_bottom_z(self.m, self.ik_data, geom) for geom in pad_geoms) <= part_top + max_gap

    def predict_gripper_qpos(self, gripper: float, steps: int) -> np.ndarray:
        data = mujoco.MjData(self.m)
        mujoco.mj_copyData(data, self.m, self.env.data)
        q_cmd = np.asarray(self.env.q_cmd, dtype=float).copy()
        grip_ctrl = self.env.grip_closed_ctrl + gripper * (self.env.grip_open_ctrl - self.env.grip_closed_ctrl)
        for _ in range(steps):
            q_cmd = self.env._drive(data, self.target, q_cmd, np.zeros(NJ), grip_ctrl)
        return data.qpos[self.gripper_qpos_adr].copy()

    # ------------------------------------------------------------------ motion (legal actions only)

    def step(self, delta: np.ndarray, gripper: float | None = None):
        self._check_budget()
        if self.env.protective_stop is not None:
            return self.last
        if gripper is not None:
            self.gripper = float(np.clip(gripper, 0.0, 1.0))
        delta = np.clip(np.asarray(delta, dtype=float), -STEP_LIMIT, STEP_LIMIT)
        start = self.target
        start_pos = self.fk_tool0(start) if delta.any() else None
        if start_pos is not None and np.linalg.norm(self.fk_tool0(start + delta) - start_pos) > TOOL0_STEP_LIMIT:
            lo, hi = 0.0, 1.0
            for _ in range(20):
                scale = 0.5 * (lo + hi)
                if np.linalg.norm(self.fk_tool0(start + scale * delta) - start_pos) <= TOOL0_STEP_LIMIT:
                    lo = scale
                else:
                    hi = scale
            delta *= lo
        result = self.env.step(JointDelta(values=tuple(float(v) for v in delta), gripper=self.gripper))
        self.last = result
        if self.on_step is not None:
            self.on_step(np.concatenate([delta, [self.gripper]]), result)
        return result

    def done(self) -> bool:
        return self.last is not None and self.last.done

    def joint_move(self, q_goal: np.ndarray, per_step: float = JOINT_SPEED_STEP) -> None:
        q_goal = np.asarray(q_goal, dtype=float)
        while self.env.protective_stop is None and (not self.done() or self.allow_after_done):
            diff = q_goal - self.target
            if np.max(np.abs(diff)) < 1e-6:
                return
            n = max(1, math.ceil(np.max(np.abs(diff)) / per_step))
            self.step(diff / n)

    def cart_waypoints(self, pos: np.ndarray, rot: np.ndarray, speed: float = TCP_SPEED, turn: float = 1.0,
                       check: bool = False, q_start: np.ndarray | None = None,
                       clearance: float | None = None) -> list[np.ndarray] | None:
        q_start = self.target if q_start is None else q_start
        clearance = (0.005 if self.v3 else 0.0) if clearance is None else clearance
        p0, r0 = self.fk(q_start)
        dist = float(np.linalg.norm(pos - p0))
        rv = rotvec(r0.T @ rot)
        ang = float(np.linalg.norm(rv))
        n = max(1, math.ceil(dist / (speed * DT)), math.ceil(ang / (turn * DT)))
        q = q_start
        waypoints = []
        for i in range(1, n + 1):
            s = i / n
            qi = self.ik(p0 + (pos - p0) * s, r0 @ expmap(rv * s), q)
            if qi is None or (check and self.collisions(qi, clearance=clearance)):
                return None
            waypoints.append(qi)
            q = qi
        return waypoints

    def cart_move(self, pos: np.ndarray, rot: np.ndarray, speed: float = TCP_SPEED, turn: float = 1.0,
                  check: bool = False) -> bool:
        """Straight-line TCP move with the orientation slerped, IK at each 20 Hz waypoint (`turn` rad/s cap).
        With `check`, refuse a path whose arm touches the table or fixture. Returns False if infeasible."""
        waypoints = self.cart_waypoints(pos, rot, speed=speed, turn=turn, check=check)
        if waypoints is None:
            return False
        for qi in waypoints:
            if self.env.protective_stop is not None or (self.done() and not self.allow_after_done):
                return False
            self.joint_move(qi, per_step=STEP_LIMIT * 0.9)
        return True

    def cart_transfer(self, pos: np.ndarray, rot: np.ndarray, speed: float = TCP_SPEED,
                      turn: float = 1.0, clearance: float = 0.10) -> bool:
        """Carry a part across the fixture at a geometry-derived clearance, then descend vertically."""
        if not self.v3 or self.held_part is None:
            return self.cart_move(pos, rot, speed=speed, turn=turn, check=self.v3)
        p0, r0 = self.fk(self.target)
        if np.linalg.norm(pos[:2] - p0[:2]) < 1e-5 or not self._segment_over_fixture(p0[:2], pos[:2]):
            return self.cart_move(pos, rot, speed=speed, turn=turn, check=self.v3)
        rv = rotvec(r0.T @ rot)
        angle = float(np.linalg.norm(rv))
        n = max(1, math.ceil(angle / (turn * DT)))
        required_z = max(
            self.required_transfer_z(r0 @ expmap(rv * (i / n)), self.held_part, clearance)
            for i in range(n + 1)
        )
        travel_z = max(float(p0[2]), float(pos[2]), required_z)
        if not self.cart_move(np.array([p0[0], p0[1], travel_z]), r0, speed=speed, turn=turn, check=True):
            return False
        self._transfer_active = True
        try:
            if not self.cart_move(np.array([pos[0], pos[1], travel_z]), rot, speed=speed, turn=turn, check=True):
                return False
        finally:
            self._transfer_active = False
        return self.cart_move(pos, rot, speed=speed, turn=turn, check=True)

    def required_transfer_z(self, rot: np.ndarray, part_name: str, clearance: float = 0.10) -> float:
        """TCP height that puts the gripper and the held part above the fixture by `clearance`."""
        p0, r0 = self.fk(self.target)
        d = self.ik_data
        lowest = math.inf
        for geom in self.gripper_geoms:
            center = r0.T @ (d.geom_xpos[geom] - p0)
            local_rot = r0.T @ d.geom_xmat[geom].reshape(3, 3)
            geom_rot = rot @ local_rot
            offset = rot @ center
            lowest = min(lowest, float(offset[2]) - _geom_vertical_extent(self.m, geom, geom_rot))

        body = self.env.part_body[part_name]
        part_pos = self.env.data.xpos[body]
        part_rot = self.env.data.xmat[body].reshape(3, 3)
        tool_part_pos = r0.T @ (part_pos - p0)
        tool_part_rot = r0.T @ part_rot
        for geom in range(self.m.ngeom):
            if int(self.m.geom_bodyid[geom]) != body or not (self.m.geom_contype[geom] or self.m.geom_conaffinity[geom]):
                continue
            body_center = part_rot.T @ (self.env.data.geom_xpos[geom] - part_pos)
            body_rot = part_rot.T @ self.env.data.geom_xmat[geom].reshape(3, 3)
            center = tool_part_pos + tool_part_rot @ body_center
            local_rot = tool_part_rot @ body_rot
            geom_rot = rot @ local_rot
            offset = rot @ center
            lowest = min(lowest, float(offset[2]) - _geom_vertical_extent(self.m, geom, geom_rot))
        return self.fixture_top_z + clearance - lowest + 0.002

    def _segment_over_fixture(self, start: np.ndarray, end: np.ndarray) -> bool:
        pose = self.env.fixture_pose
        distance = float(np.linalg.norm(end - start))
        count = max(1, math.ceil(distance / 0.01))
        margin = 0.02 + self._assembly_xy_radius()
        return any(pose.distance(start + (end - start) * (i / count)) <= margin for i in range(count + 1))

    def _assembly_xy_radius(self) -> float:
        p0, r0 = self.fk(self.target)
        d = self.ik_data
        radius = 0.0
        for geom in self.gripper_geoms:
            local = r0.T @ (d.geom_xpos[geom] - p0)
            radius = max(radius, float(np.linalg.norm(local[:2]) + self.m.geom_rbound[geom]))
        if self.held_part is not None:
            body = self.env.part_body[self.held_part]
            body_pos = self.env.data.xpos[body]
            body_rot = self.env.data.xmat[body].reshape(3, 3)
            body_tool = r0.T @ (body_pos - p0)
            part_tool = r0.T @ body_rot
            for geom in range(self.m.ngeom):
                if int(self.m.geom_bodyid[geom]) == body and (self.m.geom_contype[geom] or self.m.geom_conaffinity[geom]):
                    center = body_tool + part_tool @ (body_rot.T @ (self.env.data.geom_xpos[geom] - body_pos))
                    radius = max(radius, float(np.linalg.norm(center[:2]) + self.m.geom_rbound[geom]))
        return radius

    def recovery_miss(self, xy: np.ndarray, z: float, rot: np.ndarray) -> bool:
        """Use the episode's one intentional miss before the first real grasp."""
        if not self.recovery_pending:
            return True
        self.recovery_pending = False
        offset_axis = rot[:, 0]
        for sign in (1.0, -1.0):
            miss_xy = np.asarray(xy, dtype=float) + sign * 0.035 * offset_axis[:2]
            clear = True
            for miss_z in np.arange(z, z + 0.051, 0.01):
                q = self.ik(np.array([miss_xy[0], miss_xy[1], miss_z]), rot, self.target, iters=400)
                if q is None or self.collisions(q, ignore_parts=False):
                    clear = False
                    break
            if not clear:
                continue
            if not self.cart_move(np.array([miss_xy[0], miss_xy[1], z + 0.05]), rot, speed=0.3):
                return False
            if not self.cart_move(np.array([miss_xy[0], miss_xy[1], z]), rot, speed=0.2):
                return False
            self.hold(8, gripper=0.0)
            if not self.cart_move(np.array([miss_xy[0], miss_xy[1], z + 0.05]), rot, speed=0.2):
                return False
            self.hold(8, gripper=1.0)
            if not self.cart_move(np.array([xy[0], xy[1], z + 0.05]), rot, speed=0.2):
                return False
            return self.cart_move(np.array([xy[0], xy[1], z]), rot, speed=0.2)
        return False

    def hold(self, steps: int, gripper: float | None = None) -> None:
        for _ in range(steps):
            if self.env.protective_stop is not None or (self.done() and not self.allow_after_done):
                return
            self.step(np.zeros(NJ), gripper)

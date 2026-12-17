#!/usr/bin/env python3
"""cognition.py v4.1 - math + quantum + human cognition. Depends only on memory_crystal.

No pygame, no rendering. env.py imports math / QuantumState / HumanModel from here.
Skeleton + poses come from skeleton.json / poses.json via memory_crystal.

================================================================================
v4.1 MODEL CLASSIFICATION (F.1) - READ BEFORE INTERPRETING RESULTS
================================================================================
HumanModel is a SIMPLIFIED FORWARD-KINEMATIC humanoid with:
  - a 1-D balance spring (balance_offset / balance_vel),
  - a ground-height clamp on base[1],
  - a scalar `prone` model (NOT body orientation),
  - PD-style joint updates with a torque clamp.
It is NOT a rigid-body dynamics simulation. There is no mass matrix, no
Coriolis, no contact Jacobian, no friction cone, no self-collision. COM,
support_polygon, zmp, capture_point are computed quantities over FK joint
positions and must NOT be interpreted as mechanically validated. Real-world
biomechanical claims are out of scope.

================================================================================
v4.1 AUTHORITY (E.1)
================================================================================
CONTACT -> STABILITY -> STATE -> PERMISSION -> POLICY -> ACTION -> PHYSICS
       -> AUDIT -> LEARNING

The hard permission gate G(x) = C/A/L/R in step_physics is the SOLE authorizer
of `recovery_progress`. The RecoverySM (recovery_sm.py) is a verification
layer that reads OBSERVED state. The TransitionAuditor (auditor.py) records
hash-chained transitions from `HumanModel.snapshot()` (never policy self-report).
`d_G` (manifold.py) is AUXILIARY ONLY - it never authorizes.

================================================================================
v4.1 PATCHES APPLIED (Sections S.1-S.13)
================================================================================
S.1  Double-Q: per-table traces, replay no-trace, deterministic alternation, `done`.
S.2  Reward: _reward_decomposed with validity + anti-oscillation + full ablation.
S.3  spawn_supine / spawn_seated: full state reset.
S.4  leg_locked honored in _gait_targets and step_physics override application.
S.5  Torque clamp on the FULL applied acceleration (Option A: clamp to +-eff*0.1).
S.6  Curriculum advanced only by external curriculum_gate (no policy auto-advance).
S.7  _key_v2 available (EXPERIMENTAL; default remains _key v1).
S.8  pose_name is display-only; _pose_override_active gates gait.
S.9  RecoverySM hook (observe each tick; verified gates R_terminal).
S.10 TransitionAuditor hook (record each transition).
S.11 Action commitment (commit_action / commit_ticks / _commit_abort).
S.12 d_G manifold (auxiliary; default beta=0.0).
S.13 VERSION="4.1"; autopilot.json schema includes q1/q2/traces/_update_counter.
"""
from __future__ import annotations
import math, random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
VERSION = "4.1"
from memory_crystal import load_json, DEFAULT_SKELETON, DEFAULT_POSES
# v4.1 auxiliary modules (lazy import inside methods to avoid hard dependency
# at module-load time; the recovery core works without them).
try:
    from reward import snapshot_from_human, compute_reward_parts, physical_recovery_valid, detect_oscillation, gate_predicates
except Exception:
    snapshot_from_human = None; compute_reward_parts = None
    physical_recovery_valid = None; detect_oscillation = None; gate_predicates = None
try:
    from recovery_sm import RecoverySM, UPRIGHT_VERIFIED, SUPINE as SM_SUPINE
except Exception:
    RecoverySM = None; UPRIGHT_VERIFIED = "UPRIGHT_VERIFIED"; SM_SUPINE = "SUPINE"
try:
    from auditor import TransitionAuditor
except Exception:
    TransitionAuditor = None
try:
    from manifold import compute_dG
except Exception:
    compute_dG = None

CFG_J = load_json("skeleton.json", DEFAULT_SKELETON)
POSES_J = load_json("poses.json", DEFAULT_POSES)
JOINT_MASS = {"head":5.0,"neck":1.0,"chest":10.0,"spine":10.0,"pelvis":10.0,"shoulder_l":2.0,"shoulder_r":2.0,"elbow_l":1.5,"elbow_r":1.5,"wrist_l":1.0,"wrist_r":1.0,"hip_l":4.0,"hip_r":4.0,"knee_l":2.0,"knee_r":2.0,"ankle_l":1.0,"ankle_r":1.0}
BELL_DENSITY = {}
def bell_density_matrix():
    return [[0.5,0,0,0.5],[0,0,0,0],[0,0,0,0],[0.5,0,0,0.5]]
def segment_segment_distance(p1,p2,q1,q2):
    d1=[p2[i]-p1[i] for i in range(3)]; d2=[q2[i]-q1[i] for i in range(3)]; r=[p1[i]-q1[i] for i in range(3)]
    a=sum(x*x for x in d1); e=sum(x*x for x in d2)
    if a<=1e-12 and e<=1e-12: return vdist(p1,q1),0.0,0.0
    if a<=1e-12:
        t=clamp(sum(d2[i]*r[i] for i in range(3))/e if e>1e-12 else 0.0,0,1); s=0.0
    else:
        cc=sum(d1[i]*r[i] for i in range(3))
        if e<=1e-12: t=0.0; s=clamp(-cc/a,0,1)
        else:
            b=sum(d1[i]*d2[i] for i in range(3)); den=a*e-b*b
            s=clamp((b*sum(d2[i]*r[i] for i in range(3))-cc*e)/den if den>1e-12 else 0.0,0,1) if den>1e-12 else 0.0
            t=(b*s+sum(d2[i]*r[i] for i in range(3)))/e if e>1e-12 else 0.0
            if t<0: t=0.0; s=clamp(-cc/a,0,1)
            elif t>1: t=1.0; s=clamp((b-cc)/a,0,1)
    cp1=[p1[i]+d1[i]*s for i in range(3)]; cp2=[q1[i]+d2[i]*t for i in range(3)]
    return vdist(cp1,cp2),s,t
def calibrate_absorption():
    parts={"arm":0.75,"leg":0.60,"torso":0.475,"pelvis":0.50,"head":0.35}; out={}
    for h in (1.0,2.0,3.0):
        ke=1.0*9.81*h; out[f"h={h}m_KE={ke:.1f}J"]={k:round(ke*v,2) for k,v in parts.items()}
    return out

# ---------------------------------------------------------------- vector
def v3(x=0.0, y=0.0, z=0.0): return [float(x), float(y), float(z)]
def vadd(a, b): return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]
def vsub(a, b): return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]
def vscale(a, s): return [a[0]*s, a[1]*s, a[2]*s]
def vdot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def vcross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def vlen(a): return math.sqrt(vdot(a, a))
def vlen_sq(a): return vdot(a, a)
def vdist(a, b): return vlen(vsub(a, b))
def vnorm(a):
    l = vlen(a); return [a[0]/l, a[1]/l, a[2]/l] if l > 1e-9 else [0.0, 0.0, 0.0]
def vlerp(a, b, t): return [a[i]+(b[i]-a[i])*t for i in range(3)]
def vreflect(v, n): return vsub(v, vscale(n, 2.0*vdot(v, n)))
def vclamp_mag(v, mx):
    l = vlen(v); return vscale(v, mx/l) if l > mx else list(v)
def clamp(x, lo, hi): return max(lo, min(hi, x))

# ---------------------------------------------------------------- matrix
def m_identity(): return [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]
def m_mul(a, b):
    out = [0.0]*16
    for c in range(4):
        for r in range(4): out[c*4+r] = sum(a[k*4+r]*b[c*4+k] for k in range(4))
    return out
def m_translate(x, y, z):
    m = m_identity(); m[12], m[13], m[14] = x, y, z; return m
def m_scale(x, y, z):
    m = m_identity(); m[0], m[5], m[10] = x, y, z; return m
def m_rotate_y(a):
    c, s = math.cos(a), math.sin(a); return [c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]
def m_rotate_x(a):
    c, s = math.cos(a), math.sin(a); return [1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]
def m_rotate_z(a):
    c, s = math.cos(a), math.sin(a); return [c,s,0,0, -s,c,0,0, 0,0,1,0, 0,0,0,1]
def m_transpose(m): return [m[r*4+c] for c in range(4) for r in range(4)]
def m_perspective(fov_deg, aspect, near, far):
    f = 1.0/math.tan(math.radians(fov_deg)/2.0); nf = 1.0/(near-far)
    return [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]
def m_look_at(eye, target, up):
    f = vnorm(vsub(target, eye)); s = vnorm(vcross(f, up)); u = vcross(s, f)
    return [s[0],u[0],-f[0],0, s[1],u[1],-f[1],0, s[2],u[2],-f[2],0,
            -vdot(s, eye),-vdot(u, eye),vdot(f, eye),1]
def m_transform_point(m, p):
    x, y, z = p[0], p[1], p[2]
    w = m[3]*x+m[7]*y+m[11]*z+m[15]
    if abs(w) < 1e-9: w = 1e-9
    return [(m[0]*x+m[4]*y+m[8]*z+m[12])/w, (m[1]*x+m[5]*y+m[9]*z+m[13])/w,
            (m[2]*x+m[6]*y+m[10]*z+m[14])/w, w]
def m_inverse(m):
    a = [[m[c*4+r] for c in range(4)] for r in range(4)]
    inv = [[1.0 if i==j else 0.0 for j in range(4)] for i in range(4)]
    for i in range(4):
        pivot = max(range(i, 4), key=lambda r: abs(a[r][i]))
        if abs(a[pivot][i]) < 1e-12: raise ValueError("singular matrix")
        a[i], a[pivot] = a[pivot], a[i]; inv[i], inv[pivot] = inv[pivot], inv[i]
        pv = a[i][i]; a[i] = [x/pv for x in a[i]]; inv[i] = [x/pv for x in inv[i]]
        for r in range(4):
            if r == i: continue
            f = a[r][i]
            a[r] = [a[r][c]-f*a[i][c] for c in range(4)]
            inv[r] = [inv[r][c]-f*inv[i][c] for c in range(4)]
    out = [0.0]*16
    for c in range(4):
        for r in range(4): out[c*4+r] = inv[r][c]
    return out
def m_inverse_or_none(m):
    try: return m_inverse(m)
    except ValueError: return None

# ---------------------------------------------------------------- quaternion
def q_identity(): return [0.0, 0.0, 0.0, 1.0]
def q_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx,
            aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz]
def q_normalize(q):
    l = math.sqrt(sum(c*c for c in q)); return [c/l for c in q] if l > 1e-9 else q_identity()
def q_conjugate(q): return [-q[0], -q[1], -q[2], q[3]]
def q_rotate_vec(q, v):
    r = q_mul(q_mul(q, [v[0], v[1], v[2], 0.0]), q_conjugate(q)); return [r[0], r[1], r[2]]
def q_from_axis_angle(axis, angle):
    a = vnorm(axis); s = math.sin(angle/2.0); return [a[0]*s, a[1]*s, a[2]*s, math.cos(angle/2.0)]
def q_from_euler(rx, ry, rz):
    q = q_identity()
    for axis, ang in (([1,0,0], rx), ([0,1,0], ry), ([0,0,1], rz)): q = q_mul(q_from_axis_angle(axis, ang), q)
    return q_normalize(q)
def q_to_matrix(q):
    x, y, z, w = q_normalize(q)
    return [1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w), 0,
            2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w), 0,
            2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y), 0, 0,0,0,1]
def q_slerp(a, b, t):
    dot = sum(a[i]*b[i] for i in range(4))
    if dot < 0: b = [-c for c in b]; dot = -dot
    if dot > 0.9995: return q_normalize([a[i]+t*(b[i]-a[i]) for i in range(4)])
    th = math.acos(max(-1.0, min(1.0, dot))); so = math.sin(th)
    return [(math.sin((1-t)*th)/so)*a[i] + (math.sin(t*th)/so)*b[i] for i in range(4)]
def q_integrate(q, omega, dt):
    dq = q_mul([omega[0], omega[1], omega[2], 0.0], q)
    return q_normalize([q[i]+0.5*dq[i]*dt for i in range(4)])

# ---------------------------------------------------------------- quantum
@dataclass
class QuantumState:
    alpha: complex = 1.0+0j; beta: complex = 0.0+0j
    entangled_with: Optional[int] = None; decoherence: float = 0.0
    t1: float = 5.0; t2: float = 2.0
    gate_history: List[str] = field(default_factory=list)
    def normalize(self):
        n = math.sqrt(abs(self.alpha)**2+abs(self.beta)**2)
        if n > 1e-9: self.alpha /= n; self.beta /= n
    def probability_one(self): return abs(self.beta)**2
    def purity(self):
        p1 = self.probability_one(); return 1.0-2.0*p1*(1.0-p1)*(1.0-max(0.0, 1.0-self.decoherence))
    def von_neumann_entropy(self):
        p = max(1e-12, min(1-1e-12, self.probability_one()))
        return -(p*math.log2(p)+(1-p)*math.log2(1-p))
    def measure(self, rng, readout_err=0.02):
        true = 1 if rng.random() < self.probability_one() else 0
        out = 1-true if rng.random() < readout_err else true
        self.alpha, self.beta = (0.0+0j, 1.0+0j) if out else (1.0+0j, 0.0+0j)
        self.decoherence = 1.0; self.gate_history.append(f"M->{out}")
        if len(self.gate_history)>100: del self.gate_history[:-100]
        return out
    def measure_shots(self, rng, shots=100, readout_err=0.02):
        pp=self.probability_one(); cnt=sum(1 for _ in range(shots) if rng.random()<pp)
        flips=sum(1 for _ in range(shots) if rng.random()<readout_err)
        cnt=max(0,min(shots,cnt+(flips if rng.random()<0.5 else -flips)))
        out=1 if cnt>=shots/2 else 0
        self.alpha,self.beta=(0.0+0j,1.0+0j) if out else (1.0+0j,0.0+0j)
        self.decoherence=1.0; self.gate_history.append(f"M{shots}->{out}({cnt})")
        if len(self.gate_history)>100: del self.gate_history[:-100]
        return cnt,out
    def effective_mass_factor(self):
        return 1.0+(self.probability_one()-0.5)*0.2
    def effective_restitution_factor(self):
        return 1.0+(self.probability_one()-0.5)*0.2
    def _gate(self, name, a2, b2):
        a, b = self.alpha, self.beta; self.alpha, self.beta = a2(a, b), b2(a, b)
        self.normalize(); self.gate_history.append(name)
        if len(self.gate_history)>100: del self.gate_history[:-100]
    def apply_hadamard(self): self._gate("H", lambda a,b:(a+b)/math.sqrt(2.0), lambda a,b:(a-b)/math.sqrt(2.0))
    def apply_phase(self, th): self.beta *= complex(math.cos(th), math.sin(th)); self.gate_history.append(f"S({th:.2f})")
    def apply_x(self): self._gate("X", lambda a,b:b, lambda a,b:a)
    def apply_y(self): self._gate("Y", lambda a,b:-1j*b, lambda a,b:1j*a)
    def apply_z(self): self._gate("Z", lambda a,b:a, lambda a,b:-b)
    def apply_rx(self, th):
        c, s = math.cos(th/2.0), math.sin(th/2.0)
        self._gate(f"RX({th:.2f})", lambda a,b:c*a-1j*s*b, lambda a,b:-1j*s*a+c*b)
    def apply_ry(self, th):
        c, s = math.cos(th/2.0), math.sin(th/2.0)
        self._gate(f"RY({th:.2f})", lambda a,b:c*a-s*b, lambda a,b:s*a+c*b)
    def apply_rz(self, th):
        self._gate(f"RZ({th:.2f})", lambda a,b:complex(math.cos(-th/2.0), math.sin(-th/2.0))*a,
                    lambda a,b:complex(math.cos(th/2.0), math.sin(th/2.0))*b)
    def decohere(self, rate, dt, still=False):
        if still or rate<0.025:
            self.decoherence=max(0.0,self.decoherence-0.08*dt+rate*dt*0.3)
        else:
            self.decoherence=min(1.0,self.decoherence+rate*dt)
        self.beta*=math.exp(-dt/max(1e-6,self.t2))*(1.0-rate*dt*0.1)
        self.alpha=self.alpha*math.exp(-dt/max(1e-6,self.t1)*0.05)+0j; self.normalize()
    def bloch_vector(self):
        a, b = self.alpha, self.beta
        return (2*(a.conjugate()*b).real, 2*(a.conjugate()*b).imag, abs(a)**2-abs(b)**2)

# ---------------------------------------------------------------- human
@dataclass
class Joint:
    name: str; parent: Optional[str]; offset: List[float]
    angle: float = 0.0; min_angle: float = -math.pi; max_angle: float = math.pi
    angular_velocity: float = 0.0
    torque: float = 0.0; max_torque: float = 12.0; fatigue: float = 0.0
    world_pos: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    desired_angle: float = 0.0
    lateral_angle: float = 0.0; lateral_vel: float = 0.0; desired_lateral: float = 0.0
    def clamp(self):
        self.angle = clamp(self.angle, self.min_angle, self.max_angle)
        self.desired_angle = clamp(self.desired_angle, self.min_angle, self.max_angle)
        self.lateral_angle = clamp(self.lateral_angle, -1.0, 1.0); self.desired_lateral = clamp(self.desired_lateral, -1.0, 1.0)
@dataclass
class Limb:
    name: str; joint_a: str; joint_b: str; length: float; radius: float; color: Tuple[int, int, int]

class HumanModel:
    def __init__(self, base_pos=(0.0, 0.0, 2.5), entity_id='E1', label_gender='unspecified', pronoun='they/them', display_name=None, morphology=None):
        # base = FEET on ground (y=0), not pelvis height. Pelvis offset in
        # skeleton.json (+1.0) puts pelvis at 1.0, feet at ~0.05. Old base
        # y=1.0 floated the whole body 1m up and put the starter cube (0,2,0)
        # right through the human.
        self.base = list(base_pos); self.entity_id = entity_id; self.label_gender = label_gender; self.pronoun = pronoun; self.display_name = display_name or entity_id; self.morphology = dict(morphology) if morphology else {'height_m': 1.75, 'mass_kg': 72.0, 'torque_scale': 1.0}; self.joints: Dict[str, Joint] = {}; self.limbs: List[Limb] = []
        # ALL state BEFORE any transform call (init-order fix).
        self.balance_offset = 0.0; self.balance_vel = 0.0
        self.walk_phase = 0.0; self.walk_speed = 0.0
        self.crouch = 0.0; self.jump_vel = 0.0; self.grounded = True
        self.ragdoll = False; self.pose_name = "idle"
        self.gaze_target: List[float] = [0.0, 1.5, 5.0]
        self.pose_record: List[Dict[str, float]] = []; self.recording = False
        self.push_vel: List[float] = [0.0, 0.0, 0.0]
        self.prone=0.0; self.compliance=0.0; self.compliance_timer=0.0; self.crouch_bump=0.0; self.stagger_vel=[0.0,0.0,0.0]; self.sway=0.0
        self.strafe_speed=0.0; self.strafe_smooth=0.0; self.walk_smooth=0.0; self.strafe_phase=0.0; self.breath_phase=0.0
        self.autopilot_override={}; self.absorbed_energy=0.0; self.time=0.0
        self.limb_state = {}; self.env_sensation = {'terrain_h': 0.0, 'terrain_type': 'flat', 'water_depth': 0.0, 'water_cold': 0.0, 'fire_heat': 0.0, 'cold': 0.0, 'hot': 0.0, 'wet': 0.0}; self.limb_impact_energy = {}; self.ragdoll_limbs = set(); self.collapse_progress = 0.0
        self.recovery_progress=0.0; self.recovery_fatigue_timer=0.0; self.failed_pushes=0
        self.time_in_prone=0.0; self.prev_action=-1; self.prev_com=None; self.com_vel=[0.0,0.0,0.0]
        # v4.0: continuous yaw, supine support
        self.yaw = 0.0
        self.yaw_vel = 0.0
        self.on_back = False
        self.spawn_mode = "standing"
        self.leg_locked = False

        self.foot_l_contact=True; self.foot_r_contact=True; self.double_support=True
        self.toe_off_timer=0.0; self.heel_strike_timer=0.0; self.prev_walk_phase=0.0
        self.grf=[0.0,0.0,0.0]; self.last_hit_direction=[0.0,0.0,0.0]
        # v4.1 S.8: _pose_override_active gates gait; pose_name is display-only.
        self._pose_override_active=False
        # v4.1 S.4: seated leg pose snapshot, restored each tick when leg_locked.
        self._seated_leg_pose: Dict[str, Tuple[float,float]] = {}
        # v4.1 S.10: physical_write_scope log (list of {tick, attr, old, new, reason}).
        self._physical_write_log: List[Dict] = []
        self._physical_write_scope_reason: Optional[str] = None
        # v4.1 S.9: optional RecoverySM (attached by env/benchmark runner).
        self.recovery_sm: Optional[Any] = None
        self._build_skeleton()
        for n, r in self.REST.items(): self.joints[n].desired_angle = r; self.joints[n].angle = r
        self.update_world_transforms()
    def _build_skeleton(self):
        # Skeleton comes from skeleton.json — joints/limbs are data, not code.
        from memory_crystal import load_palette
        pal = load_palette(); HC = {k: tuple(v) for k, v in pal["HUMAN_COLORS"].items()}
        for j in CFG_J["joints"]:
            self.joints[j["name"]] = Joint(j["name"], j["parent"], list(j["offset"]),
                                           0.0, j["min"], j["max"])
        for name, ja, jb, length, radius, col in CFG_J["limbs"]:
            self.limbs.append(Limb(name, ja, jb, length, radius, HC[col]))
    def _topo_order(self):
        order, seen = [], set()
        def visit(n):
            if n in seen: return
            seen.add(n); p = self.joints[n].parent
            if p: visit(p)
            order.append(n)
        for n in list(self.joints): visit(n)
        return order
    def update_world_transforms(self):
        for j in self.joints.values(): j.clamp()
        root = self.joints["pelvis"]; bal = getattr(self, "balance_offset", 0.0)
        root.world_pos = [self.base[0]+self.sway, self.base[1]+root.offset[1]+bal-self.crouch*0.35-self.prone*0.50, self.base[2]]
        # Cumulative rotation: a segment's direction is rotated by the SUM of
        # its ancestors' angles (same axis family), not just its own angle.
        # Old code rotated each offset by only its own angle, so the elbow
        # segment ignored the shoulder and the arm could never hang / fold.
        # Arms (Z family, offsets along X) and torso/legs (X family, offsets
        # along Y) keep separate cumulative angles — mixing axes would be wrong.
        cum = {"pelvis": root.angle}
        for name in self._topo_order():
            j = self.joints[name]
            if j.parent is None: continue
            parent = self.joints[j.parent]; ox, oy, oz = j.offset
            is_z = "shoulder" in name or "elbow" in name or "wrist" in name
            parent_is_z = "shoulder" in j.parent or "elbow" in j.parent or "wrist" in j.parent
            parent_cum = cum.get(j.parent, 0.0) if (is_z == parent_is_z) else 0.0
            c, s = math.cos(parent_cum), math.sin(parent_cum)
            if is_z:
                # Rotate offset in XY plane by parent's cumulative Z angle.
                j.world_pos = [parent.world_pos[0]+ox*c-oy*s, parent.world_pos[1]+ox*s+oy*c, parent.world_pos[2]+oz]
            else:
                # Rotate offset in YZ plane by parent's cumulative X angle.
                j.world_pos = [parent.world_pos[0]+ox, parent.world_pos[1]+oy*c-oz*s, parent.world_pos[2]+oy*s+oz*c]
            cum[name] = parent_cum + j.angle

    # ---- v3.0: per-limb ragdoll / collapse ----
    def _ensure_limb_state(self):
        if not getattr(self, 'limb_state', None):
            self.limb_state = {}
        for limb in self.limbs:
            if limb.name not in self.limb_state:
                self.limb_state[limb.name] = {'collapse': 0.0, 'prone_limb': 0.0, 'recovery': 0.0, 'impact': 0.0}
        return self.limb_state
    def enter_ragdoll(self, limb=None, impact=1.0):
        self._ensure_limb_state()
        if limb is None:
            self.ragdoll = True
            for k in self.limb_state: self.limb_state[k]['collapse'] = 1.0; self.limb_state[k]['impact'] = max(self.limb_state[k]['impact'], impact)
            self.ragdoll_limbs = set(self.limb_state.keys())
        else:
            if limb in self.limb_state:
                self.limb_state[limb]['collapse'] = 1.0; self.limb_state[limb]['impact'] = max(self.limb_state[limb]['impact'], impact)
                self.ragdoll_limbs.add(limb)
                if limb in ('torso', 'chest', 'spine', 'pelvis', 'head', 'neck'):
                    self.ragdoll = True
        self.collapse_progress = sum(v['collapse'] for v in self.limb_state.values()) / max(1, len(self.limb_state))
        return self.collapse_progress
    def exit_ragdoll(self, limb=None):
        self._ensure_limb_state()
        if limb is None:
            self.ragdoll = False; self.ragdoll_limbs = set()
            for k in self.limb_state: self.limb_state[k]['collapse'] = 0.0
        else:
            if limb in self.limb_state:
                self.limb_state[limb]['collapse'] = 0.0; self.ragdoll_limbs.discard(limb)
                if not self.ragdoll_limbs: self.ragdoll = False
        self.collapse_progress = sum(v['collapse'] for v in self.limb_state.values()) / max(1, len(self.limb_state))
        return self.collapse_progress
    def per_limb_fall_step(self, dt, impact_point=None, impact_vel=None):
        self._ensure_limb_state()
        if getattr(self, 'prone', 0.0) < 0.05 and getattr(self, 'recovery_progress', 0.0) > 0.05:
            for v in self.limb_state.values():
                v['collapse'] = max(0.0, v['collapse'] - dt * 0.8 * self.recovery_progress)
                v['recovery'] = min(1.0, v['recovery'] + dt * 0.5)
        if impact_point is not None and impact_vel is not None:
            try:
                best, bd = None, 1e9
                for limb in self.limbs:
                    ja = self.joints.get(limb.joint_a); jb = self.joints.get(limb.joint_b)
                    if ja is None or jb is None: continue
                    mid = [(ja.world_pos[i]+jb.world_pos[i])/2.0 for i in range(3)]
                    d = sum((mid[i]-impact_point[i])**2 for i in range(3))**0.5
                    if d < bd: best, bd = limb.name, d
                if best is not None:
                    speed = sum(x*x for x in impact_vel)**0.5
                    self.limb_state[best]['impact'] = max(self.limb_state[best]['impact'], speed)
                    if speed > 2.0: self.limb_state[best]['collapse'] = min(1.0, self.limb_state[best]['collapse'] + 0.35)
                    self.limb_impact_energy[best] = self.limb_state[best]['impact']
            except Exception:
                pass
        self.collapse_progress = sum(v['collapse'] for v in self.limb_state.values()) / max(1, len(self.limb_state))
        return self.collapse_progress
    def limb_collapse_progress(self):
        self._ensure_limb_state()
        return {k: round(v['collapse'], 3) for k, v in self.limb_state.items()}
    def apply_env_sensation(self, terrain_h=0.0, terrain_type='flat', water_depth=0.0, water_cold=0.0, fire_heat=0.0):
        def _c(x): return max(0.0, min(1.0, float(x)))
        self.env_sensation = {'terrain_h': float(terrain_h), 'terrain_type': str(terrain_type), 'water_depth': _c(water_depth), 'water_cold': _c(water_cold), 'fire_heat': _c(fire_heat), 'cold': _c(water_cold*0.7), 'hot': _c(fire_heat*0.8), 'wet': _c(water_depth)}
        return dict(self.env_sensation)
    def buried_status(self):
        com_h = self.com()[1] if hasattr(self, 'com') else 1.0
        buried = bool(getattr(self, 'prone', 0.0) > 0.7 and com_h < 0.45)
        return {'buried': buried, 'prone': round(float(getattr(self, 'prone', 0.0)), 3), 'com_height': round(float(com_h), 3), 'entity_id': getattr(self, 'entity_id', 'E1')}
    def com(self):
        tot=0.0; acc=[0.0,0.0,0.0]
        for n,j in self.joints.items():
            m=JOINT_MASS.get(n,1.0); tot+=m
            for i in range(3): acc[i]+=j.world_pos[i]*m
        return [a/tot for a in acc] if tot>0 else [0.0,0.0,0.0]
    def com_velocity(self,dt):
        cc=self.com()
        if self.prev_com is None or dt<=0: self.prev_com=list(cc); return [0.0,0.0,0.0]
        v=[(cc[i]-self.prev_com[i])/dt for i in range(3)]; self.prev_com=list(cc); self.com_vel=v; return v
    def support_polygon(self):
        try:
            lx=self.joints['ankle_l'].world_pos; rx=self.joints['ankle_r'].world_pos
        except Exception: return [-0.15,0.15,-0.15,0.15,0.0,0.0]
        xs=[lx[0],rx[0]]; zs=[lx[2],rx[2]]
        return [min(xs)-0.12,max(xs)+0.12,min(zs)-0.12,max(zs)+0.12,(min(xs)+max(xs))/2,(min(zs)+max(zs))/2]
    def capture_point(self):
        c=self.com(); h=max(0.2,c[1]); om=math.sqrt(9.81/h); cv=self.com_vel
        return [c[0]+cv[0]/om, c[1], c[2]+cv[2]/om]
    def zmp(self):
        c=self.com(); cv=self.com_vel; h=max(0.2,c[1]); om=math.sqrt(9.81/h)
        return [c[0]-cv[0]/om*0.5, 0.0, c[2]-cv[2]/om*0.5]
    def zmp_in_support(self):
        z=self.zmp(); sp=self.support_polygon(); return sp[0]<=z[0]<=sp[1] and sp[2]<=z[2]<=sp[3]
    REST = {"shoulder_l": 1.4, "shoulder_r": -1.4, "elbow_l": -0.3, "elbow_r": 0.3}
    def clear_pose_targets(self):
        # Rest = arms hanging down, not T-pose. All other joints -> 0.
        # v4.1 S.8: clearing targets also deactivates the pose override.
        self._pose_override_active = False
        for j in self.joints.values(): j.desired_angle = self.REST.get(j.name, 0.0); j.desired_lateral = 0.0
    def set_pose(self, name: str):
        # RENDER FIX: idle now clears every leftover target - no more
        # stuck wave/crouch targets twisting the body after the key is released.
        # v4.1 S.8: pose_name is DISPLAY-ONLY. _pose_override_active is the
        # boolean that gates _gait_targets. "idle" -> False; any other -> True.
        self.pose_name = name
        self.clear_pose_targets()
        if name != "idle":
            self._pose_override_active = True
        for k, v in POSES_J.get(name, {}).items():
            if k in self.joints: self.joints[k].desired_angle = v
        self.crouch = 1.0 if name == "crouch" else 0.0
    def ik_two_bone(self, side, target):
        hip, knee = f"hip_{side}", f"knee_{side}"
        hp = self.joints[hip].world_pos; L1, L2 = 0.45, 0.45
        d = clamp(vdist(hp, target), 0.05, L1+L2-1e-3)
        cos_k = clamp((L1*L1+L2*L2-d*d)/(2*L1*L2), -1.0, 1.0)
        dx, dy = target[0]-hp[0], target[1]-hp[1]
        hip_des = math.atan2(dx, -dy)-math.asin(clamp(L2*math.sin(math.pi-math.acos(cos_k))/d, -1.0, 1.0))
        self.joints[hip].desired_angle = hip_des
        # Shank direction = hip + knee (cumulative), so knee = bend - hip.
        self.joints[knee].desired_angle = (math.pi-math.acos(cos_k)) - hip_des
    def ik_ccd(self, side, target, iters=6):
        chain = [f"shoulder_{side}", f"elbow_{side}", f"wrist_{side}"]
        for _ in range(iters):
            for n in reversed(chain):
                jp = self.joints[n].world_pos; end = self.joints[f"wrist_{side}"].world_pos
                a, b = vnorm(vsub(end, jp)), vnorm(vsub(target, jp))
                ang = math.acos(clamp(vdot(a, b), -1.0, 1.0))
                cross = vcross(a, b); sign = 1.0 if cross[2] >= 0 else -1.0
                j = self.joints[n]; j.desired_angle = clamp(j.desired_angle+sign*ang*0.5, j.min_angle, j.max_angle)
                self.update_world_transforms()
    def segment_colliders(self):
        spec=[('head',0.16,0.35,'head'),('chest',0.24,0.45,'torso'),('spine',0.19,0.50,'torso'),('pelvis',0.22,0.50,'pelvis'),('shoulder_l',0.09,0.75,'arm'),('elbow_l',0.08,0.75,'arm'),('wrist_l',0.07,0.75,'arm'),('shoulder_r',0.09,0.75,'arm'),('elbow_r',0.08,0.75,'arm'),('wrist_r',0.07,0.75,'arm'),('hip_l',0.10,0.60,'leg'),('knee_l',0.08,0.60,'leg'),('ankle_l',0.07,0.60,'leg'),('hip_r',0.10,0.60,'leg'),('knee_r',0.08,0.60,'leg'),('ankle_r',0.07,0.60,'leg')]
        out=[]
        for name,r,absorp,part in spec:
            if name in self.joints: out.append((name,list(self.joints[name].world_pos),r,absorp,part))
        return out
    def capsule_colliders(self):
        out=[]
        for limb in self.limbs:
            ja=self.joints.get(limb.joint_a); jb=self.joints.get(limb.joint_b)
            if ja is None or jb is None: continue
            part='arm' if 'arm' in limb.name else ('leg' if 'leg' in limb.name else 'torso')
            absorp=0.75 if part=='arm' else (0.60 if part=='leg' else 0.475)
            if 'head' in limb.name: absorp=0.35; part='head'
            out.append((limb.name,list(ja.world_pos),list(jb.world_pos),limb.radius+0.03,absorp,part))
        return out
    def raycast_first_contact(self,prev_pos,new_pos,radius=0.1):
        best=None; best_t=1e9
        for name,a,b,rad,absorp,part in self.capsule_colliders():
            d,t_traj,t_cap=segment_segment_distance(prev_pos,new_pos,a,b)
            if d<rad+radius and t_traj<best_t: best_t=t_traj; best=(name,t_traj,[prev_pos[i]+(new_pos[i]-prev_pos[i])*t_traj for i in range(3)],absorp,part)
        return best
    def apply_impact(self,point,velocity,mass):
        vel=list(velocity); speed=vlen(vel)
        if speed<1e-6: return 0.0,0.0
        direction=vnorm(vel); ke=0.5*mass*speed*speed
        best,bd=None,1e9
        for cc in self.segment_colliders():
            d=vdist(point,cc[1])
            if d<bd: best,bd=cc,d
        name,_,_,absorp,part=best; absorbed=ke*absorp; transferred=ke-absorbed; self.absorbed_energy+=absorbed
        self.compliance=min(1.0,self.compliance+speed*0.12); self.compliance_timer=0.35
        self.crouch_bump=min(0.7,self.crouch_bump+speed*0.07*absorp+abs(velocity[1])*0.03)
        self.stagger_vel=vadd(self.stagger_vel,vscale(direction,speed*mass*0.10*(1.0-absorp*0.4)))
        self.balance_vel+=direction[0]*speed*0.06+direction[2]*speed*0.04
        self.last_hit_direction=list(direction)
        try:
            _com=self.com(); _r=[point[i]-_com[i] for i in range(3)]; _imp=[direction[i]*speed*mass for i in range(3)]; _tq=vcross(_r,_imp)
            self.balance_vel+=_tq[2]*0.02; self.stagger_vel=vadd(self.stagger_vel,vscale(direction,abs(_tq[1])*0.01))
        except Exception: pass
        if part=='arm':
            side='l' if '_l' in name else 'r'
            self.joints[f'elbow_{side}'].desired_angle+=0.5*absorp if side=='r' else -0.5*absorp
            self.joints[f'shoulder_{side}'].desired_angle+=direction[0]*0.3
        elif part=='torso':
            self.joints['spine'].desired_angle+=direction[2]*0.35+direction[0]*0.15; self.joints['chest'].desired_angle+=direction[2]*0.25
        elif part=='head':
            self.joints['neck'].desired_angle+=direction[0]*0.4+direction[1]*0.2
        elif part=='pelvis':
            self.joints['pelvis'].desired_angle+=direction[2]*0.2
        return absorbed,transferred
    def apply_push(self, direction, strength=3.0):
        self.push_vel = vadd(self.push_vel, vscale(vnorm(direction), strength)); self.balance_vel += strength*0.3

    def set_yaw(self, yaw: float):
        """Set continuous yaw in radians, wrapped to [-pi, pi]."""
        self.yaw = ((yaw + math.pi) % (2 * math.pi)) - math.pi

    def add_yaw_vel(self, vel: float, dt: float):
        self.yaw_vel = vel
        self.set_yaw(self.yaw + vel * dt)

    def spawn_supine(self):
        """Place entity on its back. v4.1 S.3: FULL state reset (D6/D8/D24).

        Resets recovery_progress, failed_pushes, balance_offset/vel, push_vel,
        stagger_vel, limb_state, ragdoll, autopilot_override, compliance,
        crouch, crouch_bump, yaw, time_in_prone, recovery_fatigue_timer.
        Sets pelvis.desired_angle to 0.9 (matching step_physics's prone*0.9),
        NOT 1.2 (which step_physics would immediately clobber - D8).
        """
        self.prone = 1.0
        self.on_back = True
        self.spawn_mode = "supine"
        self.base[1] = 0.15
        # S.3 full reset
        self.recovery_progress = 0.0
        self.recovery_fatigue_timer = 0.0
        self.failed_pushes = 0
        self.time_in_prone = 0.0
        self.balance_offset = 0.0
        self.balance_vel = 0.0
        self.push_vel = [0.0, 0.0, 0.0]
        self.stagger_vel = [0.0, 0.0, 0.0]
        self.ragdoll = False
        self.ragdoll_limbs = set()
        self.limb_state = {}
        self.collapse_progress = 0.0
        self.autopilot_override = {}
        self.compliance = 0.0
        self.compliance_timer = 0.0
        self.crouch = 0.0
        self.crouch_bump = 0.0
        self.yaw = 0.0
        self.yaw_vel = 0.0
        self.jump_vel = 0.0
        self.grounded = True
        # Supine is not seated -> legs are free.
        self.leg_locked = False
        self._seated_leg_pose = {}
        # D8 fix: set pelvis.desired to 0.9 (prone*0.9), matching step_physics.
        if hasattr(self, "joints") and "pelvis" in self.joints:
            self.joints["pelvis"].desired_angle = 0.9
        # Reset SM if attached
        if self.recovery_sm is not None:
            try: self.recovery_sm.reset()
            except Exception: pass
        self.update_world_transforms()

    def spawn_seated(self):
        """Seat entity; lock legs for hand-only scenarios. v4.1 S.3+S.4.

        Full state reset (like spawn_supine) PLUS leg_locked=True, which
        _gait_targets and step_physics now HONOR (S.4): leg desired angles
        hold their spawn-pose values; the policy cannot move them.
        """
        self.spawn_mode = "seated"
        self.leg_locked = True
        self.prone = 0.0
        self.base[1] = 0.45
        # S.3 full reset
        self.recovery_progress = 0.0
        self.recovery_fatigue_timer = 0.0
        self.failed_pushes = 0
        self.time_in_prone = 0.0
        self.balance_offset = 0.0
        self.balance_vel = 0.0
        self.push_vel = [0.0, 0.0, 0.0]
        self.stagger_vel = [0.0, 0.0, 0.0]
        self.ragdoll = False
        self.ragdoll_limbs = set()
        self.limb_state = {}
        self.collapse_progress = 0.0
        self.autopilot_override = {}
        self.compliance = 0.0
        self.compliance_timer = 0.0
        self.crouch = 0.0
        self.crouch_bump = 0.0
        self.yaw = 0.0
        self.yaw_vel = 0.0
        self.jump_vel = 0.0
        self.grounded = True
        self.on_back = False
        for name in ("hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r"):
            if name in self.joints:
                self.joints[name].desired_angle = 1.4 if "knee" in name else 0.0
                self.joints[name].desired_lateral = 0.0
        # S.4: snapshot the seated leg pose so _gait_targets can restore it
        # each tick (legs hold their spawn pose; policy cannot move them).
        self._seated_leg_pose = {
            n: (float(self.joints[n].desired_angle), float(self.joints[n].desired_lateral))
            for n in ("hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r")
            if n in self.joints
        }
        if self.recovery_sm is not None:
            try: self.recovery_sm.reset()
            except Exception: pass
        self.update_world_transforms()

    def jump(self):
        if self.grounded: self.jump_vel = 4.5; self.grounded = False

    def _gait_targets(self, dt):
        # v4.1 S.4 wrapper: when leg_locked (spawn_seated), legs hold their
        # spawn-pose desired angles. The inner function still writes leg
        # desireds (preserving v4.0 dynamics for the unlocked case); we
        # snapshot them before, restore them after. Early returns inside the
        # inner function are handled by the try/finally.
        leg_locked = bool(getattr(self, 'leg_locked', False))
        _saved = None
        if leg_locked and getattr(self, '_seated_leg_pose', None):
            _saved = {
                n: (float(self.joints[n].desired_angle), float(self.joints[n].desired_lateral))
                for n in self._seated_leg_pose if n in self.joints
            }
        try:
            self._gait_targets_inner(dt)
        finally:
            if leg_locked and _saved:
                for n, (a, lat) in _saved.items():
                    if n in self.joints:
                        self.joints[n].desired_angle = a
                        self.joints[n].desired_lateral = lat

    def _gait_targets_inner(self, dt):
        k=1.0-math.exp(-8.0*dt); self.walk_smooth+=(self.walk_speed-self.walk_smooth)*k; self.strafe_smooth+=(self.strafe_speed-self.strafe_smooth)*k
        self.breath_phase+=dt*1.4; breath=0.025*math.sin(self.breath_phase)
        cf=1.0 if getattr(self,'double_support',True) else 0.35
        if not getattr(self,'grounded',True): cf=0.15
        self.walk_phase+=self.walk_smooth*dt*2.6*cf; self.strafe_phase+=self.strafe_smooth*dt*2.3*cf
        if self.walk_phase-self.prev_walk_phase>1.0: self.toe_off_timer=0.15; self.heel_strike_timer=0.12
        self.prev_walk_phase=self.walk_phase
        if self.toe_off_timer>0: self.toe_off_timer-=dt
        if self.heel_strike_timer>0: self.heel_strike_timer-=dt
        w=abs(self.walk_smooth); s=abs(self.strafe_smooth); tot=w+s
        if tot<0.05:
            # v4.1 S.8: _pose_override_active gates gait (was pose_name!='idle').
            if getattr(self, '_pose_override_active', False):
                self.joints['spine'].desired_angle+=(breath-self.joints['spine'].desired_angle)*(1.0-2.0*dt); self.sway*=(1.0-3.0*dt); return
            if self.crouch>0.5:
                for sd in ('l','r'): self.joints[f'hip_{sd}'].desired_angle=0.8; self.joints[f'knee_{sd}'].desired_angle=1.2
                self.sway*=(1.0-3.0*dt); return
            for n in ('hip_l','hip_r','knee_l','knee_r'): self.joints[n].desired_angle*=(1.0-3.0*dt); self.joints[n].desired_lateral*=(1.0-3.0*dt)
            for n,rest in self.REST.items(): self.joints[n].desired_angle+=(rest-self.joints[n].desired_angle)*(1.0-3.0*dt)
            self.joints['spine'].desired_angle+=(breath-self.joints['spine'].desired_angle)*(1.0-2.0*dt); self.joints['chest'].desired_angle+=(-breath-self.joints['chest'].desired_angle)*(1.0-2.0*dt); self.sway*=(1.0-3.0*dt); return
        wf=w/tot if tot>0 else 0.0; sf=s/tot if tot>0 else 0.0; speed_f=clamp(tot/1.5,0.2,1.5); fwd={}; lat={}
        if wf>0.01:
            ph=self.walk_phase
            for side,off in (('l',0.0),('r',math.pi)):
                pp=ph+off; swing=math.sin(pp)
                fwd[f'hip_{side}']=0.55*swing*speed_f; fwd[f'knee_{side}']=max(0.05,0.95*max(0.0,math.sin(pp-0.9))*speed_f+0.08)
                fwd[f'ankle_{side}']=-0.18*swing+(0.35 if self.toe_off_timer>0 else 0.0)-(0.20 if self.heel_strike_timer>0 else 0.0)
                arm_p=pp+math.pi+0.35; fwd[f'shoulder_{side}']=self.REST[f'shoulder_{side}']+0.55*math.sin(arm_p)*speed_f
                flex=0.45*max(0.0,math.sin(arm_p))+0.15; fwd[f'elbow_{side}']=(0.3+flex) if side=='r' else -(0.3+flex); fwd[f'wrist_{side}']=0.35*math.sin(arm_p+0.6)
            fwd['spine']=0.08*math.sin(ph)+breath; fwd['chest']=-0.06*math.sin(ph)-breath; fwd['sway']=0.05*math.sin(ph); fwd['neck']=0.04*math.sin(2*ph)
        if sf>0.01:
            sign=1.0 if self.strafe_smooth>=0 else -1.0; ph=self.strafe_phase
            for side,off in (('l',0.0),('r',math.pi)):
                pp=ph+off; out=math.sin(pp)
                lat[f'hip_{side}_lat']=0.50*out*sign*speed_f; lat[f'knee_{side}_lat']=0.28*out*sign*speed_f; lat[f'ankle_{side}_lat']=-0.18*out*sign*speed_f
                lat[f'hip_{side}']=0.30*math.sin(pp+0.8)*speed_f if s>1.0 else 0.08*math.sin(pp); lat[f'knee_{side}']=0.55*max(0.0,out)*speed_f+0.08; lat[f'ankle_{side}']=0.0
            lat['shoulder_l']=self.REST['shoulder_l']+0.55*sign*speed_f+0.18*math.sin(ph); lat['shoulder_r']=self.REST['shoulder_r']-0.55*sign*speed_f-0.18*math.sin(ph); lat['elbow_l']=-0.45; lat['elbow_r']=0.45
            lat['spine']=0.06*sign*speed_f+breath; lat['chest']=-0.04*sign*speed_f-breath; lat['sway']=0.13*math.sin(ph)*sign; lat['neck']=-0.06*sign
        for side in ('l','r'):
            self.joints[f'hip_{side}'].desired_angle=fwd.get(f'hip_{side}',0.0)*wf+lat.get(f'hip_{side}',0.0)*sf
            self.joints[f'knee_{side}'].desired_angle=fwd.get(f'knee_{side}',0.0)*wf+lat.get(f'knee_{side}',0.0)*sf
            self.joints[f'ankle_{side}'].desired_angle=fwd.get(f'ankle_{side}',0.0)*wf+lat.get(f'ankle_{side}',0.0)*sf
            self.joints[f'shoulder_{side}'].desired_angle=fwd.get(f'shoulder_{side}',self.REST[f'shoulder_{side}'])*wf+lat.get(f'shoulder_{side}',self.REST[f'shoulder_{side}'])*sf
            self.joints[f'elbow_{side}'].desired_angle=fwd.get(f'elbow_{side}',0.0)*wf+lat.get(f'elbow_{side}',0.0)*sf
            self.joints[f'wrist_{side}'].desired_angle=fwd.get(f'wrist_{side}',0.0)*wf
            self.joints[f'hip_{side}'].desired_lateral=lat.get(f'hip_{side}_lat',0.0)*sf; self.joints[f'knee_{side}'].desired_lateral=lat.get(f'knee_{side}_lat',0.0)*sf; self.joints[f'ankle_{side}'].desired_lateral=lat.get(f'ankle_{side}_lat',0.0)*sf
        self.joints['spine'].desired_angle=fwd.get('spine',breath)*wf+lat.get('spine',breath)*sf; self.joints['chest'].desired_angle=fwd.get('chest',-breath)*wf+lat.get('chest',-breath)*sf
        self.sway=fwd.get('sway',0.0)*wf+lat.get('sway',0.0)*sf; self.joints['neck'].desired_angle=fwd.get('neck',0.0)*wf+lat.get('neck',0.0)*sf
    def step_physics(self, dt):
        self.time+=dt
        try:
            _sp=self.support_polygon(); _sup=_sp[4]; _com0=self.com(); _cv=self.com_velocity(dt); _tb=clamp(_sup-_com0[0],-0.4,0.4); soft=1.0-self.compliance*0.55; acc=40.0*soft*(_tb-self.balance_offset)-6.0*self.balance_vel; acc+=self.last_hit_direction[0]*abs(self.last_hit_direction[0])*2.0
        except Exception:
            soft=1.0-self.compliance*0.55; acc=40.0*soft*(0.0-self.balance_offset)-6.0*self.balance_vel
        self.balance_vel+=acc*dt; self.balance_offset+=self.balance_vel*dt; self.balance_offset=clamp(self.balance_offset,-0.4,0.4)
        self.base=vadd(self.base,vscale(self.push_vel,dt)); self.push_vel=vscale(self.push_vel,max(0.0,1.0-3.0*dt))
        self.base=vadd(self.base,vscale(self.stagger_vel,dt)); self.stagger_vel=vscale(self.stagger_vel,max(0.0,1.0-2.5*dt))
        if self.compliance_timer>0:
            self.compliance_timer-=dt
            if self.compliance_timer<=0: self.compliance=0.0
        else: self.compliance=max(0.0,self.compliance-1.5*dt)
        self.crouch_bump=max(0.0,self.crouch_bump-0.9*dt)
        if self.prone>0.01: self.time_in_prone+=dt
        else: self.time_in_prone=0.0
        if self.recovery_fatigue_timer>0: self.recovery_fatigue_timer-=dt
        if abs(self.balance_offset)>0.30 or abs(self.balance_vel)>2.2:
            _dm=1.0+abs(self.last_hit_direction[0])*0.5; self.prone=clamp(self.prone+dt*1.2*_dm,0.0,1.0)
        elif self.prone>0.0:
            centred=abs(self.balance_offset)<0.12 and abs(self.balance_vel)<0.8
            _lp=(abs(self.joints['shoulder_l'].desired_angle-1.4)>0.7 and abs(self.joints['elbow_l'].desired_angle+0.3)>0.6); _rp=(abs(self.joints['shoulder_r'].desired_angle+1.4)>0.7 and abs(self.joints['elbow_r'].desired_angle-0.3)>0.6)
            arms_push=_lp and _rp; one_arm=(_lp ^ _rp); legs_push=self.joints['knee_l'].desired_angle>0.35 and self.joints['knee_r'].desired_angle>0.35; released=self.crouch_bump<0.25 and self.crouch<0.5
            if self.recovery_fatigue_timer<=0:
                if centred and arms_push and legs_push and released: self.recovery_progress=clamp(self.recovery_progress+dt*0.8,0.0,1.0); self.failed_pushes=0
                elif centred and one_arm and legs_push and released: self.recovery_progress=clamp(self.recovery_progress+dt*0.4,0.0,1.0)
                elif (_lp or _rp) and not (centred and legs_push and released):
                    self.failed_pushes+=1; self.recovery_progress=max(0.0,self.recovery_progress-dt*0.6)
                    if self.failed_pushes>300: self.recovery_fatigue_timer=2.0; self.failed_pushes=0
                else: self.recovery_progress=max(0.0,self.recovery_progress-dt*1.2)
            else: self.recovery_progress=max(0.0,self.recovery_progress-dt*1.2)
            if self.recovery_progress>0.05:
                self.prone=max(0.0,self.prone-dt*0.45*self.recovery_progress)
                for _n in ('shoulder_l','shoulder_r','elbow_l','elbow_r'): self.joints[_n].fatigue=clamp(self.joints[_n].fatigue+dt*0.05,0.0,1.0)
            if self.recovery_progress<=0.05:
                for _j in self.joints.values(): _j.fatigue=max(0.0,_j.fatigue-dt*0.02)
        self.joints['pelvis'].desired_angle=self.prone*0.9
        if self.grounded:
            _tby=-self.prone*0.15; self.base[1]+=(_tby-self.base[1])*min(1.0,8.0*dt)
        if not self.grounded:
            self.jump_vel+=-9.81*dt; self.base[1]+=self.jump_vel*dt
            if self.base[1]<=-self.prone*0.15: self.base[1]=-self.prone*0.15; self.grounded=True; self.jump_vel=0.0
        self._gait_targets(dt)
        # v4.1 S.4: when leg_locked, skip leg joints in autopilot_override.
        _leg_set = ('hip_l','hip_r','knee_l','knee_r','ankle_l','ankle_r')
        _leg_locked = bool(getattr(self, 'leg_locked', False))
        for k,v in self.autopilot_override.items():
            if k=='crouch': self.crouch=float(v)
            elif k.endswith('_lat') and k[:-4] in self.joints:
                if _leg_locked and k[:-4] in _leg_set: continue
                self.joints[k[:-4]].desired_lateral=float(v)
            elif k in self.joints:
                if _leg_locked and k in _leg_set: continue
                self.joints[k].desired_angle=float(v)
        if self.prone>0.01: self.joints['spine'].desired_angle+=self.prone*0.45; self.joints['chest'].desired_angle+=self.prone*0.35
        dx,dz=self.gaze_target[0]-self.base[0],self.gaze_target[2]-self.base[2]
        self.joints['neck'].desired_angle=clamp(self.joints['neck'].desired_angle+math.atan2(dx,dz)*0.1,-0.6,0.6)
        stiff=42.0*(1.0-self.compliance*0.55); damp=8.5*(1.0-self.compliance*0.30)
        for j in self.joints.values():
            if self.ragdoll: j.desired_angle=j.angle; j.desired_lateral=j.lateral_angle
            # v4.1 S.5 (D9): clamp the FULL applied acceleration.
            # v4.0 had: omega += (torque_clamped*0.1 + (stiff*err-damp*omega)*0.9)*dt
            # where the 0.9 spring-damper term was UNCLAMPED, so fatigue's
            # `eff` reduction was partially bypassed.
            # Option A (per blueprint): use raw torque in both split terms
            # (so acc_raw = raw), then clamp to +-eff*0.1. This bounds the
            # joint acceleration to the torque-limited value, making fatigue
            # fully effective, while preserving v4.0 dynamics when |raw| is
            # small (|raw| < eff*0.1 -> acc = raw, same as v4.0 unclamped).
            _eff=j.max_torque*(1.0-j.fatigue*0.5); err=j.desired_angle-j.angle
            _raw=stiff*err-damp*j.angular_velocity
            j.torque=clamp(_raw,-_eff,_eff)  # stored torque (telemetry/audit)
            _acc_raw=_raw*0.1 + _raw*0.9  # = _raw (Option A)
            _acc_limit=_eff*0.1
            j.angular_velocity+=clamp(_acc_raw,-_acc_limit,_acc_limit)*dt
            j.angle+=j.angular_velocity*dt; j.clamp()
            lerr=j.desired_lateral-j.lateral_angle; j.lateral_vel+=(stiff*lerr-damp*j.lateral_vel)*dt; j.lateral_angle+=j.lateral_vel*dt; j.clamp()
        if self.recording: self.pose_record.append({n:j.angle for n,j in self.joints.items()})
        try: self.per_limb_fall_step(dt)
        except Exception: pass
        self.update_world_transforms()
        try:
            _al=self.joints['ankle_l'].world_pos; _ar=self.joints['ankle_r'].world_pos; self.foot_l_contact=_al[1]<=0.06; self.foot_r_contact=_ar[1]<=0.06; self.double_support=self.foot_l_contact and self.foot_r_contact; _mf=min(_al[1],_ar[1])
            if _mf<0.02 and self.grounded: _push=(0.02-_mf)*0.5; self.base[1]+=_push; self.grf=[0.0,_push*60.0,0.0]
            else: self.grf=[0.0,0.0,0.0]
        except Exception: self.foot_l_contact=True; self.foot_r_contact=True; self.double_support=True
    def head_position(self): return self.joints["head"].world_pos
    def right_hand_position(self): return self.joints["wrist_r"].world_pos
    def set_walk(self, speed: float): self.walk_speed = speed
    def set_strafe(self, speed: float): self.strafe_speed = speed

    # ---- v4.1 S.10 / K.2: snapshot + physical_write_scope ----
    def snapshot(self) -> dict:
        """Canonical physical-state snapshot (v4.1 Section K.1/R.3).

        Pure read; returns a fresh dict of physical fields. The auditor and
        the reward function read this, never policy self-report.
        """
        if snapshot_from_human is not None:
            return snapshot_from_human(self)
        # Fallback if reward module failed to import
        com = self.com()
        return {
            "prone": float(self.prone), "recovery_progress": float(self.recovery_progress),
            "com_h": float(com[1]), "balance_offset": float(self.balance_offset),
            "balance_vel": float(self.balance_vel),
            "foot_l": bool(self.foot_l_contact), "foot_r": bool(self.foot_r_contact),
            "double_support": bool(self.double_support), "grounded": bool(self.grounded),
            "base": list(self.base), "crouch": float(self.crouch),
            "crouch_bump": float(self.crouch_bump),
            "joints": {n: float(j.desired_angle) for n, j in self.joints.items()},
            "omega_sum": sum(abs(float(j.angular_velocity)) for j in self.joints.values()),
        }

    class _PhysicalWriteScope:
        """Context manager that logs every direct write to prone /
        recovery_progress (benchmark harness only). The writes themselves
        are NOT blocked - v4.1 enforces the authority boundary via the
        auditor's inconsistency check and via code review (TEST-AUTH-01),
        not via runtime property guards. State this in the README."""
        def __init__(self, human, reason: str):
            self.human = human; self.reason = reason
        def __enter__(self):
            self.human._physical_write_scope_reason = self.reason
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            self.human._physical_write_scope_reason = None
            return False

    def physical_write_scope(self, reason: str = "benchmark"):
        """Documented context manager for benchmark harness direct writes."""
        return HumanModel._PhysicalWriteScope(self, reason)

    def _log_physical_write(self, attr: str, old, new):
        """Called by code that directly writes _prone/_recovery_progress."""
        if self._physical_write_scope_reason is not None:
            self._physical_write_log.append({
                "tick": int(getattr(self, "time", 0.0) * 60.0),
                "attr": attr, "old": old, "new": new,
                "reason": self._physical_write_scope_reason,
            })

class AutoPilot:
    ACTIONS=[{"name":"hold","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{}},{"name":"lean_l","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{"spine":0.25,"chest":0.2}},{"name":"lean_r","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{"spine":-0.25,"chest":-0.2}},{"name":"crouch_low","walk":0.0,"strafe":0.0,"crouch":1.0,"joints":{"hip_l":0.8,"hip_r":0.8,"knee_l":1.2,"knee_r":1.2}},{"name":"push_up_extend","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{"hip_l":0.3,"hip_r":0.3,"knee_l":0.7,"knee_r":0.7,"shoulder_l":0.4,"shoulder_r":-0.4,"elbow_l":-1.1,"elbow_r":1.1,"pelvis":0.0}},{"name":"step_fwd","walk":1.5,"strafe":0.0,"crouch":0.0,"joints":{}},{"name":"step_back","walk":-1.0,"strafe":0.0,"crouch":0.0,"joints":{}},{"name":"side_l","walk":0.0,"strafe":-1.2,"crouch":0.0,"joints":{}},{"name":"side_r","walk":0.0,"strafe":1.2,"crouch":0.0,"joints":{}},{"name":"swing_arms","walk":0.8,"strafe":0.0,"crouch":0.0,"joints":{"shoulder_l":0.2,"shoulder_r":-0.2,"elbow_l":-0.8,"elbow_r":0.8}},{"name":"twist","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{"spine":0.35,"chest":-0.3,"neck":0.3}},{"name":"arm_push","walk":0.0,"strafe":0.0,"crouch":0.2,"joints":{"shoulder_l":0.6,"shoulder_r":-0.6,"elbow_l":-1.0,"elbow_r":1.0}},{"name":"jump_try","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{},"jump":True},{"name":"flail","walk":0.0,"strafe":0.0,"crouch":0.0,"joints":{"shoulder_l":2.0,"shoulder_r":-2.0,"hip_l":0.8,"hip_r":-0.8}}]
    GOALS=['wander','balance','explore','approach']
    # v4.1 S.11: actions eligible for commitment (recovery-commit set).
    COMMIT_ACTIONS = {4}  # push_up_extend

    def __init__(self,human,rng=None):
        self.human=human; self.rng=rng or random.Random(1234)
        self.q={}; self.q1={}; self.q2={}
        # v4.1 S.1 (D1 fix): per-table traces. v4.0 had a single shared dict.
        self.traces={"q1":{},"q2":{}}
        # v4.1 S.1 (D1 fix): deterministic alternation counters.
        # `_update_counter` drives online table selection; `_replay_counter`
        # drives replay table selection (separate so online alternation is
        # not shifted by replay - clean pairing for Exp D/E).
        self._update_counter=0; self._replay_counter=0
        # v4.1 S.1: replay buffer as deque (was list with pop(0) = O(n)).
        from collections import deque
        self._replay_deque = deque(maxlen=10000)
        self.replay = []  # backward-compat alias (list view of deque)
        self.replay_capacity=10000
        # v4.1 S.1: terminal transitions carry done=True. Threaded via step().
        self._last_done = False
        self.lam=0.8; self.alpha=0.25; self.gamma=0.92
        self.curriculum_stage=0
        # v4.1 S.6 (D12): curriculum_stages kept for stats() backward compat,
        # but curriculum is advanced ONLY by curriculum_gate (external).
        self.curriculum_stages=['no_recovery_demonstrated','recovery_under_centred','recovery_under_offbalance','recovery_under_moving']
        self.log_rows=[]
        self.ablate_push_reward=False; self.ablate_coarse=False
        self.epsilon=0.9
        self.last_state=None; self.last_action=0
        self.prev_prone=0.0; self.prev_pos=list(human.base)
        self.total_reward=0.0; self.steps=0
        self.action_timer=0.0; self.goal_timer=0.0; self.goal='wander'
        self.best_reward=-1e9; self.episode_reward=0.0
        self._prev_bal=0.0; self.dyad_bonus=0.0; self.entity_id='E1'
        # v4.1 S.2 (D5/D6): previous-state snapshot for reward validity.
        self._prev_snapshot=None
        # v4.1 S.2 (I.3): prone history for anti-oscillation.
        self._prone_hist: List[float] = []
        # v4.1 S.7 (D13): key variant. Default v1; v2 is EXPERIMENTAL (Exp C).
        self.key_variant='v1'
        # v4.1 S.9: optional RecoverySM (attached by env/benchmark runner).
        self.recovery_sm=None
        # v4.1 S.10: optional TransitionAuditor.
        self.auditor=None
        # v4.1 S.11 (D17): action commitment state.
        self.commit_action=None; self.commit_ticks=0
        self.commit_start_failed_pushes=0; self.commit_abort_reason=None
        # v4.1 S.12 (D18): manifold shaping weight. Default 0.0 (off).
        self.manifold_beta=0.0
        # v4.1 S.2: last reward parts (for audit/telemetry).
        self._last_reward_parts={"recovery":0.0,"balance":0.0,"effort":0.0,"stability":0.0,"invalid":0.0,"progress":0.0,"terminal":0.0}
        self._last_reward_justification={"valid_recovery":False,"reasons":[],"oscillating":False,"ablate_push_reward":False}
        # tick counter (independent of self.steps which is per-action).
        self._tick=0
        self.load()

    # ---------- state keys ----------
    def _key(self,h):
        # v4.1 S.7: dispatch on key_variant. Default v1 (unchanged from v4.0).
        if self.key_variant=='v2': return self._key_v2(h)
        return self._key_v1(h)
    def _key_v1(self,h):
        def b(x,s): return int(clamp(x/s,-3,3))
        com=h.com(); com_h=int(clamp(com[1]/0.3,0,4)); com_v=b(h.com_vel[0],0.5); tip=int(clamp(getattr(h,'time_in_prone',0.0)/1.0,0,3)); prev_a=getattr(h,'prev_action',-1); sh_l=b(h.joints['shoulder_l'].angle-1.4,0.5); el_l=b(h.joints['elbow_l'].angle+0.3,0.5); kn_l=b(h.joints['knee_l'].angle,0.4); kn_r=b(h.joints['knee_r'].angle,0.4); rec=int(getattr(h,'recovery_progress',0.0)*2)
        if self.ablate_coarse: return f"{b(h.balance_offset,0.2)}|{int(h.prone*2)}|{int(h.crouch)}"
        return f"{b(h.balance_offset,0.1)}|{b(h.balance_vel,0.5)}|{int(h.prone*3)}|{int(h.crouch*2)}|{b(h.walk_smooth,0.5)}|{b(h.strafe_smooth,0.5)}|{sh_l}|{el_l}|{kn_l}|{kn_r}|{com_h}|{com_v}|{tip}|{prev_a}|{rec}"
    def _key_v2(self,h):
        # v4.1 S.7 (D13): EXPERIMENTAL. 19 fields (vs v1's 15). Adds
        # foot_l/r, double_support, ragdoll, grounded, right-arm, fatigue,
        # crouch_bump. Default remains v1 until Exp C shows held-out benefit.
        def b2(x,s): return int(max(-3,min(3,round(x/s))))
        com=h.com()
        foot_l=int(getattr(h,'foot_l_contact',True)); foot_r=int(getattr(h,'foot_r_contact',True))
        ds=int(getattr(h,'double_support',True)); rag=int(int(getattr(h,'ragdoll',False)))
        grounded=int(getattr(h,'grounded',True))
        sh_l=b2(h.joints['shoulder_l'].angle-1.4,0.7); el_l=b2(h.joints['elbow_l'].angle+0.3,0.6)
        sh_r=b2(h.joints['shoulder_r'].angle+1.4,0.7); el_r=b2(h.joints['elbow_r'].angle-0.3,0.6)
        kn_l=int(round(h.joints['knee_l'].angle/0.35)); kn_r=int(round(h.joints['knee_r'].angle/0.35))
        com_h=int(min(4,round(com[1]/0.3)))
        tip=int(min(3,getattr(h,'time_in_prone',0.0)))
        rec=int(round(getattr(h,'recovery_progress',0.0)*4))
        prev_a=getattr(h,'prev_action',-1)
        bal=b2(h.balance_offset,0.12); bvel=b2(h.balance_vel,0.8)
        crouch=int(round(getattr(h,'crouch',0.0)*2))
        return f"{bal}|{bvel}|{int(round(h.prone*4))}|{crouch}|{foot_l}|{foot_r}|{ds}|{rag}|{grounded}|{sh_l}|{el_l}|{sh_r}|{el_r}|{kn_l}|{kn_r}|{com_h}|{tip}|{rec}|{prev_a}"

    # ---------- Q-table helpers ----------
    def _qrow(self,k):
        if k not in self.q: self.q[k]=[0.0]*len(self.ACTIONS)
        if k not in self.q1: self.q1[k]=[0.0]*len(self.ACTIONS)
        if k not in self.q2: self.q2[k]=[0.0]*len(self.ACTIONS)
        return [(a+b)/2.0 for a,b in zip(self.q1[k],self.q2[k])]
    def _qrow_single(self,table,k):
        if k not in table: table[k]=[0.0]*len(self.ACTIONS)
        return table[k]

    # ---------- curriculum (v4.1 S.6) ----------
    def _check_curriculum_advance(self):
        # v4.1 S.6 (D12): NO-OP. The policy no longer auto-advances
        # curriculum on a single optimistic Q-value. Curriculum is advanced
        # ONLY by curriculum_gate.maybe_advance(ap, eval_result), called by
        # the benchmark runner after a controlled experiment.
        return

    # ---------- logging ----------
    def _log_step(self,state,act,reward):
        h=self.human; self.log_rows.append({"cycles":self.steps,"state":state,"action":act,"action_name":self.ACTIONS[act]['name'],"reward":round(reward,4),"epsilon":round(self.epsilon,4),"goal":self.goal,"stage":self.curriculum_stage,"prone":round(h.prone,3),"balance_offset":round(h.balance_offset,3),"recovery_progress":round(getattr(h,'recovery_progress',0.0),3),"time_in_prone":round(getattr(h,'time_in_prone',0.0),3)})

    # ---------- Double-Q (v4.1 S.1) ----------
    def _double_q_update(self,s,a,r,s2,done=False):
        # v4.1 S.1 (D1/D2/D3 fixes):
        #  - deterministic alternation (_update_counter % 2), not random 50/50
        #  - per-table traces (traces["q1"], traces["q2"])
        #  - replay does NOT call this routine (separate _replay_update)
        #  - `done` param: terminal -> target=r, bootstrap=0, clear traces[upd]
        upd_name = "q1" if self._update_counter % 2 == 0 else "q2"
        tgt_name = "q2" if upd_name == "q1" else "q1"
        self._update_counter += 1
        upd = self.q1 if upd_name=="q1" else self.q2
        tgt = self.q2 if upd_name=="q1" else self.q1
        ru=self._qrow_single(upd,s); rt=self._qrow_single(tgt,s2); ru2=self._qrow_single(upd,s2)
        best_next=max(range(len(self.ACTIONS)),key=lambda i: ru2[i])
        bootstrap = 0.0 if done else self.gamma*rt[best_next]
        target = r + bootstrap
        td = target - ru[a]
        ru[a] += self.alpha * td
        # Per-table accumulating traces (online only)
        tr = self.traces[upd_name]
        for k in list(tr.keys()):
            if k==(s,a): continue
            tr[k] *= self.gamma * self.lam
            if tr[k] < 0.01: del tr[k]
            else:
                t1=self._qrow_single(upd,k[0]); t1[k[1]] += self.alpha * td * tr[k]
        tr[(s,a)] = tr.get((s,a),0.0) + 1.0
        if done: tr.clear()  # terminal clears traces for the update table
        # mirror
        self.q[s]=[(x+y)/2.0 for x,y in zip(self._qrow_single(self.q1,s),self._qrow_single(self.q2,s))]

    def _replay_update(self,batch=16):
        # v4.1 S.1 (D2 fix): replay uses a SEPARATE routine that does NOT
        # touch traces. Uses _replay_counter so online alternation is not
        # shifted by replay (clean pairing for Exp D/E).
        if len(self.replay)<8: return
        for _ in range(min(batch,len(self.replay))):
            s,a,r,s2,done=self.replay[self.rng.randrange(len(self.replay))]
            upd_name = "q1" if self._replay_counter % 2 == 0 else "q2"
            tgt_name = "q2" if upd_name == "q1" else "q1"
            self._replay_counter += 1
            upd = self.q1 if upd_name=="q1" else self.q2
            tgt = self.q2 if upd_name=="q1" else self.q1
            ru=self._qrow_single(upd,s); rt=self._qrow_single(tgt,s2); ru2=self._qrow_single(upd,s2)
            best_next=max(range(len(self.ACTIONS)),key=lambda i: ru2[i])
            bootstrap = 0.0 if done else self.gamma*rt[best_next]
            target = r + bootstrap
            td = target - ru[a]
            ru[a] += self.alpha * td
            # NO trace access here (S.1/D2 fix).
            self.q[s]=[(x+y)/2.0 for x,y in zip(self._qrow_single(self.q1,s),self._qrow_single(self.q2,s))]

    def _reward_dyad(self, dyad=None):
        if not dyad: return 0.0
        r = 0.0
        try:
            r += 0.20 * float(dyad.get('joint_progress_delta', 0.0))
            r += 0.10 * float(dyad.get('fairness', 0.0))
            if dyad.get('turn_monopoly_holder') == getattr(self, 'entity_id', None): r -= 0.15
            if dyad.get('boundary_violation'): r -= 0.40
        except Exception:
            return 0.0
        return max(-0.4, min(0.4, r))

    # ---------- reward (v4.1 S.2) ----------
    def _reward(self,h,dt,bodies=None):
        # v4.1 S.2: backward-compat scalar wrapper. The real logic is in
        # _reward_decomposed (returns (r, parts)). Kept for env.py callers
        # that expect a scalar.
        r, parts, just = self._reward_decomposed(h, dt, bodies)
        return r

    def _reward_decomposed(self, h, dt, bodies=None):
        # v4.1 S.2 (D4/D5/D11 fixes):
        #  - decomposed reward with named parts
        #  - validity gating via _physical_recovery_valid (I.2)
        #  - anti-oscillation (I.3)
        #  - ablate_push_reward zeroes R_recovery + R_progress + R_terminal
        #  - R_terminal gated by RecoverySM.verified == UPRIGHT_VERIFIED
        cur_snap = h.snapshot() if hasattr(h, 'snapshot') else None
        prev_snap = self._prev_snapshot
        # Update prone history
        try:
            self._prone_hist.append(float(h.prone))
            if len(self._prone_hist) > 10: self._prone_hist = self._prone_hist[-10:]
        except Exception:
            self._prone_hist = []

        # Compute decomposed parts via reward.py helper if available
        sm_verified = ""
        if self.recovery_sm is not None:
            try: sm_verified = self.recovery_sm.verified
            except Exception: sm_verified = ""
        if compute_reward_parts is not None and cur_snap is not None:
            total, parts, just = compute_reward_parts(
                prev_snap, cur_snap, self._prone_hist, sm_verified,
                bool(self.ablate_push_reward),
            )
            self._last_reward_parts = parts
            self._last_reward_justification = just
        else:
            # Fallback to v4.0-style scalar (used if reward.py failed to import)
            upright=(1.0-h.prone)*(1.0-abs(h.balance_offset)/0.4); height=clamp(h.com()[1]/1.8,0.0,1.0)
            energy=sum(abs(j.angular_velocity) for j in h.joints.values())*0.008
            moved=vdist(h.base,self.prev_pos)
            r=0.55*upright+0.30*height-0.08*energy-0.40*h.prone
            r+=0.6*getattr(h,'recovery_progress',0.0)
            r+=0.3*max(0.0,abs(self._prev_bal)-abs(h.balance_offset))
            self._prev_bal=h.balance_offset
            if not getattr(self,'ablate_push_reward',False):
                if h.prone<self.prev_prone-1e-4: r+=1.2
                elif h.prone>self.prev_prone+1e-4: r-=0.8
            else:
                if h.prone<self.prev_prone-1e-4: r+=0.1
            total=r; parts={"recovery":0.0,"balance":0.0,"effort":-0.08*energy,"stability":0.55*upright,"invalid":0.0,"progress":0.0,"terminal":0.0}
            just={"valid_recovery":False,"reasons":[],"oscillating":False,"ablate_push_reward":bool(self.ablate_push_reward)}

        # Goal bonus (unchanged from v4.0; advisory shaping)
        upright=(1.0-h.prone)*(1.0-abs(h.balance_offset)/0.4)
        moved=vdist(h.base,self.prev_pos)
        goal_bonus=0.0
        if self.goal=='wander': goal_bonus=min(0.3,moved*2.0)
        elif self.goal=='balance': goal_bonus=0.2*upright
        elif self.goal=='explore': goal_bonus=0.15*moved+(0.1 if self.rng.random()<0.05 else 0.0)
        elif self.goal=='approach' and bodies:
            alive=[b for b in bodies if getattr(b,'alive',True)]
            if alive:
                d=min(vdist(b.position,h.base) for b in alive); goal_bonus=clamp(0.3-d*0.05,-0.2,0.3)

        # v4.1 S.12: manifold shaping (auxiliary; default beta=0.0 = off)
        if self.manifold_beta > 0.0 and compute_dG is not None:
            try:
                dG, _ = compute_dG(h)
                # NEGATIVE shaping only (penalty for distance from gate)
                total += -float(self.manifold_beta) * dG
            except Exception:
                pass

        total += goal_bonus
        # Save prev snapshot for next tick
        self._prev_snapshot = cur_snap
        self.prev_prone=h.prone; self.prev_pos=list(h.base)
        return total, parts, just

    # ---------- action application ----------
    def _apply(self,a):
        # v4.1: writes DESIRED channels ONLY. Never writes actual joint
        # angles, prone, recovery_progress, base, or balance_offset/vel.
        # Authority boundary enforced by code review (TEST-AUTH-01) and
        # auditor inconsistency check (TEST-AUD-01).
        h=self.human; h.set_walk(a.get('walk',0.0)); h.set_strafe(a.get('strafe',0.0))
        h.autopilot_override=dict(a.get('joints',{})); h.autopilot_override['crouch']=a.get('crouch',0.0)
        if a.get('jump'): h.jump()

    def _recovery_gate_preview(self, h, act_idx):
        # v4.1 S.11: PURE read-only preview. Does NOT mutate h. Returns True
        # if applying ACTIONS[act_idx] would set the desired channels such
        # that the v4.0 gate G(x) would hold. Used by commitment entry.
        try:
            a = self.ACTIONS[act_idx]
            joints = dict(a.get('joints', {}))
            crouch = float(a.get('crouch', 0.0))
            # Read current desired (preview)
            bal = float(h.balance_offset); bvel = float(h.balance_vel)
            sh_l = float(joints.get('shoulder_l', h.joints['shoulder_l'].desired_angle))
            sh_r = float(joints.get('shoulder_r', h.joints['shoulder_r'].desired_angle))
            el_l = float(joints.get('elbow_l', h.joints['elbow_l'].desired_angle))
            el_r = float(joints.get('elbow_r', h.joints['elbow_r'].desired_angle))
            kn_l = float(joints.get('knee_l', h.joints['knee_l'].desired_angle))
            kn_r = float(joints.get('knee_r', h.joints['knee_r'].desired_angle))
            cb = float(getattr(h, 'crouch_bump', 0.0))
            C = abs(bal) < 0.12 and abs(bvel) < 0.8
            lp = abs(sh_l - 1.4) > 0.7 and abs(el_l + 0.3) > 0.6
            rp = abs(sh_r + 1.4) > 0.7 and abs(el_r - 0.3) > 0.6
            A = lp and rp
            L = kn_l > 0.35 and kn_r > 0.35
            R = cb < 0.25 and crouch < 0.5
            return bool(C and A and L and R)
        except Exception:
            return False

    def _commit_abort(self, h):
        # v4.1 S.11: safety-triggered abort conditions. Does NOT extend the
        # commitment; only ends it early. Does NOT force a retry.
        if h.failed_pushes > self.commit_start_failed_pushes: return "failed_pushes_increased"
        if not getattr(h, 'grounded', True): return "airborne"
        if abs(h.balance_offset) > 0.30 or abs(h.balance_vel) > 2.2: return "fall_trigger"
        if h.prone < 0.05: return "recovered"
        if getattr(h, 'recovery_fatigue_timer', 0.0) > 0: return "fatigue_lockout"
        return None

    # ---------- step (v4.1 S.1/S.2/S.6/S.9/S.10/S.11) ----------
    def step(self, dt, bodies=None, done=False):
        h = self.human
        self._tick += 1
        self.action_timer -= dt; self.goal_timer -= dt
        if self.goal_timer <= 0:
            self.goal = self.rng.choice(self.GOALS)
            self.goal_timer = self.rng.uniform(3.0, 6.0)

        # v4.1 S.11: action commitment. If active, hold the action unless
        # a safety abort fires.
        if self.commit_action is not None:
            self.commit_ticks -= 1
            abort = self._commit_abort(h)
            if abort is not None:
                self.commit_abort_reason = abort
                self.commit_action = None
            elif self.commit_ticks <= 0:
                self.commit_action = None
            else:
                # Hold the committed action; still update reward/learning
                r, parts, just = self._reward_decomposed(h, dt, bodies)
                r += float(getattr(self, 'dyad_bonus', 0.0) or 0.0)
                self.total_reward += r * dt; self.episode_reward += r * dt
                self._apply(self.ACTIONS[self.commit_action])
                self.steps += 1
                # Observe SM if attached
                if self.recovery_sm is not None:
                    try: self.recovery_sm.observe(h)
                    except Exception: pass
                return

        # v4.1 S.2: decomposed reward
        r, parts, just = self._reward_decomposed(h, dt, bodies)
        r += float(getattr(self, 'dyad_bonus', 0.0) or 0.0)
        self.total_reward += r * dt; self.episode_reward += r * dt

        if self.action_timer > 0: return

        _dur={'push_up_extend':0.5,'hold':0.25,'crouch_low':0.35,'jump_try':0.3,'flail':0.2}
        self.action_timer=_dur.get(self.ACTIONS[self.last_action]['name'] if self.steps else 'hold',0.25)
        state=self._key(h)

        if self.last_state is not None:
            # v4.1 S.1: thread `done` (D3 fix). Replay buffer stores 5-tuples.
            self._double_q_update(self.last_state, self.last_action, r, state, done=done)
            self.replay.append((self.last_state, self.last_action, r, state, bool(done)))
            if len(self.replay) > self.replay_capacity:
                # deque maxlen handles this, but if `replay` is a plain list:
                if hasattr(self.replay, '__delitem__'):
                    try: del self.replay[0]
                    except Exception: pass
            self._replay_update(batch=16)
            self._log_step(self.last_state, self.last_action, r)
            h.prev_action = self.last_action
            self._check_curriculum_advance()  # S.6: no-op

        # v4.1 S.9: observe SM if attached (for verified -> R_terminal)
        if self.recovery_sm is not None:
            try: self.recovery_sm.observe(h)
            except Exception: pass

        # v4.1 S.10: record transition with auditor if attached
        if self.auditor is not None:
            try:
                prev_snap = self._prev_snapshot or {}
                cur_snap = h.snapshot() if hasattr(h, 'snapshot') else {}
                perm = self._gate_predicates_from_snapshot(cur_snap)
                sm_state = {"proposed": "", "observed": "", "verified": ""}
                if self.recovery_sm is not None:
                    sm_state = {"proposed": self.recovery_sm.proposed,
                                "observed": self.recovery_sm.observed,
                                "verified": self.recovery_sm.verified}
                self.auditor.record(
                    entity_id=getattr(self, 'entity_id', 'E1'),
                    tick=self._tick,
                    prev=prev_snap, cur=cur_snap,
                    action_proposed=self.ACTIONS[self.last_action]['name'] if self.steps else 'hold',
                    permission=perm,
                    action_applied=self.ACTIONS[self.last_action]['name'] if self.steps else 'hold',
                    reward={"total": float(r), "parts": parts},
                    reward_justification=just,
                    sm_transition=sm_state,
                )
            except Exception:
                pass

        self.epsilon = max(0.08, self.epsilon * 0.9995)
        if self.rng.random() < self.epsilon:
            act = self.rng.randrange(len(self.ACTIONS))
        else:
            act = max(range(len(self.ACTIONS)), key=lambda i: self._qrow(state)[i])

        # v4.1 S.11: action commitment entry. If the chosen action is in the
        # recovery-commit set AND a read-only gate preview says it would
        # satisfy G(x) AND there is something to recover from, commit for
        # 30 ticks (0.5 s at 60 Hz). The commitment does NOT force success.
        if (act in self.COMMIT_ACTIONS and self.commit_action is None
                and getattr(h, 'prone', 0.0) > 0.05
                and self._recovery_gate_preview(h, act)):
            self.commit_action = act
            self.commit_ticks = 30
            self.commit_start_failed_pushes = int(getattr(h, 'failed_pushes', 0))
            self.commit_abort_reason = None

        self.last_state, self.last_action = state, act
        self._apply(self.ACTIONS[act])
        self.steps += 1
        if self.steps % 200 == 0: self.save()

    @staticmethod
    def _gate_predicates_from_snapshot(snap):
        # Helper for auditor: compute C/A/L/R from a snapshot dict.
        if gate_predicates is not None:
            try: return gate_predicates(snap)
            except Exception: pass
        return {"C": False, "A": False, "L": False, "R": False, "granted": False}

    # ---------- benchmarks (v4.1 S.9/S.10/S.13) ----------
    def run_knockdown_benchmark(self, n=20, mode='centred'):
        # v4.1 S.9/S.10/S.13:
        #  - uses physical_write_scope (S.10) for direct prone/rec writes
        #  - reports BOTH rates: success_rate (prone<0.1, v4.0 criterion) and
        #    verified_rate (sm.verified == UPRIGHT_VERIFIED, v4.1 criterion)
        #  - attaches a temporary SM if none attached
        successes=0; verified_succ=0; times=[]; orig_eps=self.epsilon; self.epsilon=0.0
        sm_was_none = self.recovery_sm is None
        if sm_was_none and RecoverySM is not None:
            self.recovery_sm = RecoverySM()
            if hasattr(self.human, 'recovery_sm'):
                self.human.recovery_sm = self.recovery_sm
        for trial in range(n):
            h=self.human
            # v4.1 S.10: use physical_write_scope for direct writes
            with h.physical_write_scope(reason="knockdown_setup") if hasattr(h,'physical_write_scope') else _NullCtx():
                h.prone=0.9; h.recovery_progress=0.0; h.time_in_prone=0.0
                h.balance_offset=0.25 if mode=='offbalance' else 0.0
                h.balance_vel=1.0 if mode=='offbalance' else 0.0
                h.crouch=0.0; h.autopilot_override={}
                # Reset v4.1 state
                h._pose_override_active=False
                if hasattr(h, 'recovery_sm') and h.recovery_sm is not None:
                    try: h.recovery_sm.reset()
                    except Exception: pass
                self._prev_snapshot=None; self._prone_hist=[]
            recovered=False; verified=False
            for step in range(600):
                self.step(1.0/60.0, []); h.step_physics(1.0/60.0)
                if h.prone<0.1:
                    if not recovered:
                        recovered=True; times.append(step/60.0)
                if self.recovery_sm is not None and self.recovery_sm.verified==UPRIGHT_VERIFIED:
                    verified=True
                if recovered and verified: break
            if recovered: successes+=1
            if verified: verified_succ+=1
        self.epsilon=orig_eps
        if sm_was_none:
            self.recovery_sm=None
            if hasattr(self.human, 'recovery_sm'): self.human.recovery_sm=None
        return {
            "mode":mode, "n":n,
            "success_rate":successes/max(1,n), "successes":successes,
            "verified_rate":verified_succ/max(1,n), "verified_successes":verified_succ,
            "mean_recovery_s":sum(times)/len(times) if times else None,
            "criterion":"prone<0.1 (v4.0) AND sm.verified==UPRIGHT_VERIFIED (v4.1)",
        }

    def run_ablation(self, n=10):
        # v4.1 S.2 (D11 fix): ablate_push_reward now zeroes the ENTIRE
        # recovery part (R_recovery + R_progress + R_terminal).
        results={}
        for name,po,co in [('baseline',False,False),('no_push_reward',True,False),('coarse_state',False,True)]:
            self.ablate_push_reward=po; self.ablate_coarse=co
            results[name]=self.run_knockdown_benchmark(n=n,mode='centred')
        self.ablate_push_reward=False; self.ablate_coarse=False
        return results

    # ---------- persistence (v4.1 S.13) ----------
    def save(self):
        try:
            from memory_crystal import save_json
            save_json('autopilot.json', {
                "q":self.q, "q1":self.q1, "q2":self.q2,
                # v4.1 S.1: persist per-table traces
                "traces": self.traces,
                "_update_counter": self._update_counter,
                "_replay_counter": self._replay_counter,
                "epsilon":self.epsilon,
                "total_reward":self.total_reward,
                "steps":self.steps,
                "curriculum_stage":self.curriculum_stage,
                "key_variant": self.key_variant,
                "manifold_beta": self.manifold_beta,
                "version": VERSION,  # v4.1 S.13
            })
        except Exception: pass
    def load(self):
        try:
            from memory_crystal import load_json; d=load_json('autopilot.json',None)
            if isinstance(d,dict) and isinstance(d.get('q'),dict):
                self.q={k:[float(x) for x in v] for k,v in d['q'].items()}
                self.q1={k:[float(x) for x in v] for k,v in d.get('q1',d['q']).items()}
                self.q2={k:[float(x) for x in v] for k,v in d.get('q2',d['q']).items()}
                self.curriculum_stage=int(d.get('curriculum_stage',0))
                self.epsilon=float(d.get('epsilon',self.epsilon))
                self.total_reward=float(d.get('total_reward',0.0))
                # v4.1 S.1: restore per-table traces if present
                tr = d.get('traces')
                if isinstance(tr, dict) and 'q1' in tr and 'q2' in tr:
                    self.traces = {"q1": dict(tr['q1']), "q2": dict(tr['q2'])}
                self._update_counter = int(d.get('_update_counter', 0))
                self._replay_counter = int(d.get('_replay_counter', 0))
                self.key_variant = str(d.get('key_variant', 'v1'))
                self.manifold_beta = float(d.get('manifold_beta', 0.0))
        except Exception: pass

    def stats(self):
        # v4.1: traces is now a dict of two sub-dicts; report total count.
        tr_count = sum(len(v) for v in self.traces.values()) if isinstance(self.traces, dict) else len(self.traces)
        return {
            "on":True, "goal":self.goal, "epsilon":round(self.epsilon,3),
            "curriculum_stage": (self.curriculum_stages[self.curriculum_stage]
                                 if 0 <= self.curriculum_stage < len(self.curriculum_stages)
                                 else str(self.curriculum_stage)),
            "replay":len(self.replay), "traces":tr_count,
            "total_reward":round(self.total_reward,2), "steps":self.steps,
            "q_states":len(self.q),
            "prone":round(self.human.prone,2),
            "last_action":self.ACTIONS[self.last_action]['name'] if self.steps else '-',
            "version":VERSION,
            "commit_active": self.commit_action is not None,
            "sm_verified": (self.recovery_sm.verified if self.recovery_sm is not None else "none"),
            "key_variant": self.key_variant,
        }


class _NullCtx:
    """No-op context manager (used when HumanModel lacks physical_write_scope)."""
    def __enter__(self): return self
    def __exit__(self, *a): return False

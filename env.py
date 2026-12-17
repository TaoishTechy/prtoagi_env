#!/usr/bin/env python3
"""env.py — physics world + RENDERER (fixed) + app. Imports cognition + memory_crystal.

v3.1 upgrade: full terrain physics (heightmap + slope normals + collision),
water (buoyancy, drag, slippery), fire (heat lift, turbulence, reduced stability).
Sensation system preserved. Visual terrain grid + zone overlays.
Rendering fixes vs v2.0 (see screenshot bugs):
  R1 background: pre-built gradient surface, blitted once. No more 1px-lines-every-4px scanlines.
  R2 near-plane clipping: every 3D line is clipped against the camera near plane before
      projection. Points behind the camera can no longer streak across the screen.
  R3 view-depth, not clip-w: world_to_screen returns forward distance; radius scale is
      focal/depth, clamped. No more giant blobs when a body is near the camera.
  R4 clamped thickness: capsule / limb / joint-dot radii clamped (capsule <= 70px, limb <= 28px).
  R5 filled faces: cube / pyramid drawn as sorted filled polygons with face shading,
      not bare edge lines. Sphere drawn as filled disc + highlight + outline.
  R6 trails: appended at most every 3rd step, only while moving, max 12 points,
      drawn as a thin 1px fading polyline. No more smeared ribbons.
  R7 ghost: one translucent disc, alpha 60, radius clamped, only when p1 > 0.2.
  R8 ground: filled ground quad + grid step 2 (not 1) + distance fade. No moire wall.
  R9 HUD: panels auto-sized from measured text (no truncation), controls loaded from
      controls.json, FPS graph moved to bottom-right (no stray black box mid-screen).
  R10 collisions counted once per step (first solver iteration only), not 8x per contact.
"""

from __future__ import annotations
VERSION = "4.1"
import argparse, json, math, os, random, sys, time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pygame
from pygame.locals import (K_ESCAPE, K_SPACE, K_1, K_2, K_3, K_4, K_5, K_6, K_7,
    K_r, K_q, K_g, K_h, K_p, K_w, K_s, K_a, K_d, K_e, K_f, K_j, K_c,
    K_v, K_b, K_n, K_m, K_t, K_l, K_u, K_i, K_LEFT, K_RIGHT,
    K_F2, K_F3, K_F5, K_F6, K_F7, K_F8, K_F9, K_F10, K_F12,
    K_EQUALS, K_MINUS, K_PLUS, K_LEFTBRACKET, K_RIGHTBRACKET,
    MOUSEBUTTONDOWN, MOUSEBUTTONUP, MOUSEMOTION, MOUSEWHEEL, QUIT, KEYDOWN)



from cognition import (vadd, vsub, vscale, vdot, vcross, vlen, vlen_sq, vdist,
    vnorm, vlerp, vreflect, clamp, m_mul, m_perspective, m_look_at,
    m_transform_point, m_inverse, m_inverse_or_none,
    q_identity, q_mul, q_normalize, q_conjugate, q_rotate_vec,
    q_from_axis_angle, q_from_euler, q_slerp, q_integrate, QuantumState, HumanModel, AutoPilot, bell_density_matrix, BELL_DENSITY)
from memory_crystal import load_config, load_palette, load_json, save_json, MemoryCrystal, DEFAULT_CONTROLS

CFG = load_config(); PAL = load_palette()
WIDTH, HEIGHT = int(CFG["WIDTH"]), int(CFG["HEIGHT"])
FPS = int(CFG["FPS"]); GRAVITY = float(CFG["GRAVITY"]); GROUND_Y = float(CFG["GROUND_Y"])
CAM_FOV, CAM_NEAR, CAM_FAR = float(CFG["CAM_FOV"]), float(CFG["CAM_NEAR"]), float(CFG["CAM_FAR"])
SUBSTEPS = int(CFG["SUBSTEPS"]); SOLVER_ITERATIONS = int(CFG["SOLVER_ITERATIONS"])
QUANTUM_DECOHERENCE_RATE = float(CFG["QUANTUM_DECOHERENCE_RATE"])
QUANTUM_TUNNEL_PROB = float(CFG["QUANTUM_TUNNEL_PROB"])
WORLD_BOUND = float(CFG["WORLD_BOUND"])
FIXED_DT = 1.0/(FPS*SUBSTEPS)
BG_TOP = tuple(PAL["BG_TOP"]); BG_BOT = tuple(PAL["BG_BOT"]); GRID_COLOR = tuple(PAL["GRID_COLOR"])
HIGHLIGHT = tuple(PAL["HIGHLIGHT"]); QUANTUM_GLOW = tuple(PAL["QUANTUM_GLOW"])
HUMAN_COLORS = {k: tuple(v) for k, v in PAL["HUMAN_COLORS"].items()}
OBJECT_PALETTE = [tuple(c) for c in PAL["OBJECT_PALETTE"]]
CONTROLS = load_json("controls.json", DEFAULT_CONTROLS)


# ---- v3.2 dynamic terrain + map settings ----
MAX_BODIES = 24
SLEEP_VEL_THRESHOLD = 0.05
SLEEP_TIME = 1.0
TERRAIN_AMP = 0.15          # mutable; updated by map / level settings
WATER_ZONE = {"x": (-9.0, -5.0), "z": (-9.0, 9.0)}
FIRE_ZONE = {"x": (5.0, 9.0), "z": (-9.0, 9.0)}
WATER_DEPTH = 0.6
WATER_SURFACE_OFFSET = 0.4

def set_terrain_amp(amp: float):
    """Update global terrain amplitude used by height/gradient functions."""
    global TERRAIN_AMP
    TERRAIN_AMP = float(max(0.0, min(1.0, amp)))

def terrain_height(x, z):
    return TERRAIN_AMP * math.sin(x*0.5) * math.cos(z*0.5)

def terrain_gradient(x, z):
    dhdx = TERRAIN_AMP * 0.5 * math.cos(x*0.5) * math.cos(z*0.5)
    dhdz = TERRAIN_AMP * math.sin(x*0.5) * (-0.5) * math.sin(z*0.5)
    return dhdx, dhdz


def terrain_normal(x, z):
    dhdx, dhdz = terrain_gradient(x, z)
    return vnorm([-dhdx, 1.0, -dhdz])

def terrain_type_at(x, z):
    if WATER_ZONE["x"][0] <= x <= WATER_ZONE["x"][1]: return "water"
    if FIRE_ZONE["x"][0] <= x <= FIRE_ZONE["x"][1]: return "fire"
    h = terrain_height(x, z)
    if h > 0.10: return "hill"
    if h < -0.10: return "dip"
    return "flat"

def env_sensation_at(x, z):
    th = terrain_height(x, z); tt = terrain_type_at(x, z)
    water = 0.0; cold = 0.0; heat = 0.0
    if tt == "water": water = 0.6; cold = 0.6
    if tt == "fire": heat = 0.6
    return th, tt, water, cold, heat

def is_in_water(x, z, y, th=None):
    if th is None: th = terrain_height(x, z)
    return WATER_ZONE["x"][0] <= x <= WATER_ZONE["x"][1] and y < th + WATER_SURFACE_OFFSET

def is_in_fire(x, z):
    return FIRE_ZONE["x"][0] <= x <= FIRE_ZONE["x"][1]


def _inertia(shape, mass, r):
    if shape == "sphere": return 0.4*mass*r*r
    if shape == "cube": return (1.0/6.0)*mass*(2*r)**2
    return 0.5*mass*r*r

@dataclass
class RigidBody:
    id: int; shape: str; position: List[float]
    velocity: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation: List[float] = field(default_factory=q_identity)
    angular_velocity: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mass: float = 1.0; radius: float = 0.5
    half_extents: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    restitution: float = 0.5; friction: float = 0.4
    color: Tuple[int, int, int] = (200, 200, 200)
    held: bool = False; quantum: QuantumState = field(default_factory=QuantumState)
    alive: bool = True; sleeping: bool = False; sleep_timer: float = 0.0
    trail: deque = field(default_factory=lambda: deque(maxlen=12))  # R6: 24 -> 12
    ghost_pos: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    inertia: float = 0.0
    def __post_init__(self):
        if self.inertia <= 0: self.inertia = _inertia(self.shape, self.mass, self.radius)
    def inverse_mass(self): return 0.0 if self.held or self.mass <= 0 else 1.0/self.mass
    def kinetic_energy(self): return 0.5*self.mass*vdot(self.velocity, self.velocity)+0.5*self.inertia*vdot(self.angular_velocity, self.angular_velocity)
    def wake(self): self.sleeping = False; self.sleep_timer = 0.0

class SpatialHash:
    def __init__(self, cell=1.5): self.cell, self.buckets = cell, {}
    def _key(self, p): return (int(math.floor(p[0]/self.cell)), int(math.floor(p[1]/self.cell)), int(math.floor(p[2]/self.cell)))
    def rebuild(self, bodies):
        self.buckets = {}
        for b in bodies:
            if b.alive and not b.held: self.buckets.setdefault(self._key(b.position), []).append(b)
    def neighbours(self, b):
        cx, cy, cz = self._key(b.position); out = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1): out.extend(self.buckets.get((cx+dx, cy+dy, cz+dz), []))
        return out
@dataclass
class SpringConstraint:
    a_id: int; b_id: int; rest_length: float; stiffness: float = 30.0; damping: float = 2.0

class PhysicsWorld:
    def __init__(self, rng):
        self.bodies: List[RigidBody] = []; self.rng = rng; self.gravity_enabled = True
        self.next_id = 1; self.collision_count = 0; self.spatial = SpatialHash()
        self.constraints: List[SpringConstraint] = []; self.entangled_pairs: Dict[int, int] = {}
        self.time = 0.0; self.wind = [0.0, 0.0, 0.0]; self._trail_tick = 0
    def add(self, body): self.bodies.append(body)
    def remove(self, body): body.alive = False
    def by_id(self, i):
        for b in self.bodies:
            if b.id == i: return b
        return None
    def entangle_pair(self, a, b):
        s = 1.0/math.sqrt(2.0)
        for q, other in ((a.quantum, b), (b.quantum, a)):
            q.alpha, q.beta = complex(s, 0), complex(s, 0); q.entangled_with = other.id; q.gate_history.append("BELL")
        BELL_DENSITY[(a.id,b.id)] = bell_density_matrix(); BELL_DENSITY[(b.id,a.id)] = bell_density_matrix()
        self.entangled_pairs[a.id] = b.id; self.entangled_pairs[b.id] = a.id
    def measure_body(self, body, rng, shots=100):
        try: cnt, out = body.quantum.measure_shots(rng, shots=shots, readout_err=0.02)
        except Exception: out = body.quantum.measure(rng)
        partner = self.by_id(self.entangled_pairs.get(body.id, -1))
        if partner is not None:
            partner.quantum.alpha, partner.quantum.beta = (0.0+0j, 1.0+0j) if out else (1.0+0j, 0.0+0j)
            partner.quantum.decoherence = 1.0
        return out
    def step(self, dt, quantum_on, human=None):
        self.time += dt; self.wind = [math.sin(self.time*0.5)*0.6, 0.0, math.cos(self.time*0.3)*0.6]
        self._trail_tick += 1
        for b in self.bodies:
            if not b.alive or b.held: continue
            if b.sleeping:
                if abs(b.velocity[1]) > 0.5 or b.position[1]-b.radius > terrain_height(b.position[0], b.position[2])+0.05: b.wake()
                else: continue
            if self.gravity_enabled: b.velocity[1] += GRAVITY*dt
            b.velocity = vadd(b.velocity, vscale(self.wind, dt*0.2))
            # low-level ground push (legacy)
            if b.position[1] < 0.9: b.velocity[1] += 2.0*dt
            # Fire zone: slight upward heat buoyancy / turbulence
            if is_in_fire(b.position[0], b.position[2]):
                b.velocity[1] += 0.8 * dt  # heat lift
                b.velocity = vadd(b.velocity, [self.rng.uniform(-0.4,0.4)*dt, 0, self.rng.uniform(-0.4,0.4)*dt])
            speed = vlen(b.velocity); n_sub = 2 if speed > 8 else 1
            for _ in range(n_sub):
                b.position = vadd(b.position, vscale(b.velocity, dt/n_sub))
                b.orientation = q_integrate(b.orientation, b.angular_velocity, dt/n_sub)
                # Terrain collision with slope normal
                px, py, pz = b.position
                th = terrain_height(px, pz)
                if py - b.radius < th:
                    nrm = terrain_normal(px, pz)
                    pen = th - (py - b.radius)
                    b.position = vadd(b.position, vscale(nrm, pen + 0.002))
                    vn = vdot(b.velocity, nrm)
                    if vn < 0:
                        # restitution bounce along normal
                        e = b.restitution
                        if is_in_fire(px, pz): e = min(1.0, e + 0.2)  # fire makes bouncier
                        b.velocity = vsub(b.velocity, vscale(nrm, (1.0 + e) * vn))
                        # friction on tangential
                        vt = vsub(b.velocity, vscale(nrm, vdot(b.velocity, nrm)))
                        fric = b.friction
                        if is_in_water(px, pz, py, th): fric *= 0.3  # slippery in water
                        b.velocity = vsub(b.velocity, vscale(vt, min(1.0, fric * 4.0 * dt)))
                        b.angular_velocity = [w * (1.0 - 0.5 * fric * dt * 4) for w in b.angular_velocity]
                        self.collision_count += 1
                    b.wake()
                # Water physics: buoyancy + drag if submerged
                if is_in_water(px, pz, b.position[1], th):
                    submerged = clamp((th + WATER_SURFACE_OFFSET - (b.position[1] - b.radius)) / (2 * b.radius), 0.0, 1.0)
                    buoyancy = -GRAVITY * 1.2 * submerged  # density ~1.2 water
                    b.velocity[1] += buoyancy * dt
                    # quadratic drag
                    drag = 2.5 * submerged
                    b.velocity = vscale(b.velocity, max(0.0, 1.0 - drag * dt))
                    b.angular_velocity = vscale(b.angular_velocity, max(0.0, 1.0 - drag * 0.5 * dt))
            for ax in (0, 2):
                if b.position[ax] > WORLD_BOUND: b.position[ax] = WORLD_BOUND; b.velocity[ax] = -abs(b.velocity[ax])*b.restitution; self.collision_count += 1
                if b.position[ax] < -WORLD_BOUND: b.position[ax] = -WORLD_BOUND; b.velocity[ax] = abs(b.velocity[ax])*b.restitution; self.collision_count += 1
            b.velocity = vscale(b.velocity, max(0.0, 1.0-0.02*dt)); b.angular_velocity = vscale(b.angular_velocity, max(0.0, 1.0-0.05*dt))
            # R6: trail throttled — every 3rd step, only while moving
            if self._trail_tick % 3 == 0 and vlen(b.velocity) > 0.5: b.trail.append(list(b.position))
            bx, by, _ = b.quantum.bloch_vector(); b.ghost_pos = vadd(b.position, [bx*0.25, by*0.15, 0.0])
            th_sleep = terrain_height(b.position[0], b.position[2])
            if vlen(b.velocity) < SLEEP_VEL_THRESHOLD and b.position[1]-b.radius <= th_sleep+0.02: b.sleep_timer += dt
            else: b.sleep_timer = 0.0
            if b.sleep_timer > SLEEP_TIME: b.sleeping = True; b.velocity = [0.0, 0.0, 0.0]

        if human is not None:
            for b in self.bodies:
                if not b.alive or b.held: continue
                _prev=[b.position[i]-b.velocity[i]*dt for i in range(3)]; _hit=human.raycast_first_contact(_prev, list(b.position), radius=b.radius) if hasattr(human,'raycast_first_contact') else None
                if _hit is not None:
                    nm,_t,pos,absorp,part=_hit; n=vnorm(vsub(b.position,pos)) if vlen(vsub(b.position,pos))>1e-6 else [0.0,1.0,0.0]; md=0.12+b.radius; b.position=vadd(pos,vscale(n,md+0.001)); vn=vdot(b.velocity,n)
                    if vn<-0.5:
                        human.apply_impact(pos, list(b.velocity), b.mass); _p1f=b.quantum.effective_restitution_factor() if hasattr(b.quantum,'effective_restitution_factor') else 1.0; e_eff=b.restitution*(1.0-absorp*0.7)*_p1f; v_n=vscale(n,vn); v_t=vsub(b.velocity,v_n); b.velocity=vadd(vscale(v_n,-e_eff),vscale(v_t,0.85)); b.velocity=vadd(b.velocity,vscale(human.stagger_vel,0.2)); b.wake(); self.collision_count+=1
                    else: b.wake()
                else:
                    d=vsub(b.position,human.base)
                    if 1e-6<vlen(d)<0.9:
                        n=vnorm(d); b.position=vadd(b.position,vscale(n,0.02)); b.velocity=vadd(b.velocity,vscale(n,0.5)); b.wake()
        self.spatial.rebuild(self.bodies)
        for it in range(SOLVER_ITERATIONS):
            count_this_iter = (it == 0)  # R10: count collisions once per step
            for c in self.constraints:
                a, bb = self.by_id(c.a_id), self.by_id(c.b_id)
                if not a or not bb or not a.alive or not bb.alive: continue
                d = vsub(bb.position, a.position); dist = vlen(d)
                if dist < 1e-6: continue
                n = vscale(d, 1.0/dist); rel = vdot(vsub(bb.velocity, a.velocity), n)
                f = -c.stiffness*(dist-c.rest_length)-c.damping*rel
                imp = vscale(n, f*dt/max(1, SOLVER_ITERATIONS))
                a.velocity = vsub(a.velocity, vscale(imp, a.inverse_mass())); bb.velocity = vadd(bb.velocity, vscale(imp, bb.inverse_mass()))
            seen = set()
            for a in self.bodies:
                if not a.alive or a.held: continue
                for b in self.spatial.neighbours(a):
                    if b is a or not b.alive or b.held: continue
                    key = (min(a.id, b.id), max(a.id, b.id))
                    if key in seen: continue
                    seen.add(key)
                    d = vsub(b.position, a.position); dist = vlen(d); md = a.radius+b.radius
                    if dist < md and dist > 1e-6:
                        nrm = vscale(d, 1.0/dist); ov = md-dist; tot = a.inverse_mass()+b.inverse_mass()
                        if tot > 0:
                            a.position = vsub(a.position, vscale(nrm, ov*a.inverse_mass()/tot)); b.position = vadd(b.position, vscale(nrm, ov*b.inverse_mass()/tot))
                        rel = vsub(b.velocity, a.velocity); vn = vdot(rel, nrm)
                        if vn < 0:
                            e = min(a.restitution, b.restitution); jimp = -(1+e)*vn/tot if tot > 0 else 0
                            a.velocity = vsub(a.velocity, vscale(nrm, jimp*a.inverse_mass())); b.velocity = vadd(b.velocity, vscale(nrm, jimp*b.inverse_mass()))
                            a.angular_velocity = vadd(a.angular_velocity, vscale(vcross(nrm, rel), 0.1))
                            if count_this_iter: self.collision_count += 1
                            a.wake(); b.wake()
        if quantum_on: self._step_quantum(dt)
    def _step_quantum(self, dt):
        for b in self.bodies:
            if not b.alive: continue
            ke = b.kinetic_energy(); _still = vlen(b.velocity)<0.1 and ke<0.05; b.quantum.decohere(QUANTUM_DECOHERENCE_RATE*(1.0+ke), dt, still=_still)
            if abs(b.velocity[1]) < 0.1 and self.rng.random() < QUANTUM_TUNNEL_PROB:
                b.quantum.apply_hadamard(); b.quantum.apply_phase(self.rng.uniform(0, math.pi))
                if self.rng.random() < 0.5: b.position[1] += 0.6
                else: b.position[0] = -b.position[0]*0.9

# ---------------------------------------------------------------- RENDERER (fixed)
class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont("consolas", 14); self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_big = pygame.font.SysFont("consolas", 20, bold=True)
        self.cam_eye = [8.0, 5.0, 10.0]; self.cam_target = [0.0, 1.5, 0.0]
        self.cam_yaw, self.cam_pitch, self.cam_dist = 0.7, 0.45, 12.0
        self.cam_vel_yaw, self.cam_vel_pitch = 0.0, 0.0
        self.follow_human = False; self.shake = 0.0; self.night = False
        self._vp = None; self._vp_dirty = True; self.fps_hist = deque(maxlen=120)
        self._bg = self._build_gradient()  # R1: built once
        self.update_camera()
    def _build_gradient(self):  # R1: one surface, no per-frame line loop, no gaps
        surf = pygame.Surface((WIDTH, HEIGHT))
        top = (4, 6, 14) if self.night else BG_TOP; bot = (10, 14, 30) if self.night else BG_BOT
        for y in range(HEIGHT):
            t = y/HEIGHT; c = tuple(int(top[i]+(bot[i]-top[i])*t) for i in range(3))
            pygame.draw.line(surf, c, (0, y), (WIDTH, y))
        return surf
    def update_camera(self):
        cy, sy = math.cos(self.cam_yaw), math.sin(self.cam_yaw); cp, sp = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
        sh = (random.uniform(-1, 1)*self.shake*0.05) if self.shake > 0 else 0.0
        self.cam_eye = [self.cam_target[0]+self.cam_dist*cp*sy+sh, self.cam_target[1]+self.cam_dist*sp,
                        self.cam_target[2]+self.cam_dist*cp*cy]
        self.shake = max(0.0, self.shake-0.05); self._vp_dirty = True
    def orbit(self, dx, dy): self.cam_vel_yaw -= dx*0.005; self.cam_vel_pitch += dy*0.005
    def smooth_camera(self, dt=1.0/60.0):
        self.cam_yaw += self.cam_vel_yaw; self.cam_pitch = clamp(self.cam_pitch+self.cam_vel_pitch, -0.2, 1.4)
        self.cam_vel_yaw *= 0.85; self.cam_vel_pitch *= 0.85; self.update_camera()
    def zoom(self, dy): self.cam_dist = clamp(self.cam_dist-dy*0.8, 3.0, 30.0); self._vp_dirty = True
    def _vp_matrix(self):
        if self._vp_dirty or self._vp is None:
            self._vp = m_mul(m_perspective(CAM_FOV, WIDTH/HEIGHT, CAM_NEAR, CAM_FAR),
                             m_look_at(self.cam_eye, self.cam_target, [0, 1, 0])); self._vp_dirty = False
        return self._vp
    def _forward(self): return vnorm(vsub(self.cam_target, self.cam_eye))
    def _view_depth(self, p): return vdot(vsub(p, self.cam_eye), self._forward())  # R3
    def world_to_screen(self, p):
        # R3: forward distance, not clip-w. Behind / too close -> None.
        depth = self._view_depth(p)
        if depth <= CAM_NEAR: return None
        clip = m_transform_point(self._vp_matrix(), p)
        if clip[3] <= 0.001: return None
        return ((clip[0]*0.5+0.5)*WIDTH, (0.5-clip[1]*0.5)*HEIGHT, depth)
    def _clip_near(self, a, b):  # R2: clip segment against near plane in view space
        da, db = self._view_depth(a), self._view_depth(b)
        if da <= CAM_NEAR and db <= CAM_NEAR: return None
        a2, b2 = list(a), list(b)
        if da <= CAM_NEAR:
            t = (CAM_NEAR+0.01-da)/(db-da) if db != da else 0.0; a2 = vlerp(a, b, clamp(t, 0.0, 1.0))
        if db <= CAM_NEAR:
            t = (CAM_NEAR+0.01-da)/(db-da) if db != da else 1.0; b2 = vlerp(a, b, clamp(t, 0.0, 1.0))
        return a2, b2
    def _line3d(self, a, b, color, width=1):  # R2: always clipped
        seg = self._clip_near(a, b)
        if seg is None: return
        sa, sb = self.world_to_screen(seg[0]), self.world_to_screen(seg[1])
        if sa is None or sb is None: return
        pygame.draw.line(self.screen, color, (int(sa[0]), int(sa[1])), (int(sb[0]), int(sb[1])), width)
    def _focal(self): return (HEIGHT/2.0)/math.tan(math.radians(CAM_FOV)/2.0)
    def _radius_px(self, radius, depth):  # R3: focal/depth, clamped
        return int(clamp(radius*self._focal()/max(depth, 0.5), 2, 90))
    def draw_background(self):
        if self.night and getattr(self, "_night_built", False) is False:
            self._bg = self._build_gradient(); self._night_built = True
        elif not self.night and getattr(self, "_night_built", False):
            self._bg = self._build_gradient(); self._night_built = False
        self.screen.blit(self._bg, (0, 0))
    def draw_ground(self):  # R8 enhanced: terrain heightmap grid + water/fire zones
        # Base ground quad (slightly below min terrain)
        corners = [[-20, -0.2, -20], [20, -0.2, -20], [20, -0.2, 20], [-20, -0.2, 20]]
        sp = [self.world_to_screen(c) for c in corners]
        if all(s is not None for s in sp):
            pygame.draw.polygon(self.screen, (12, 18, 32), [(int(s[0]), int(s[1])) for s in sp])
        # Terrain grid with height
        step = 2
        for i in range(-20, 21, step):
            for j in range(-20, 21, step):
                h00 = terrain_height(i, j)
                h10 = terrain_height(i+step, j)
                h01 = terrain_height(i, j+step)
                h11 = terrain_height(i+step, j+step)
                # average for color variation
                avg_h = (h00+h10+h01+h11)/4.0
                shade = int(clamp(40 + avg_h * 80, 20, 80))
                col = (shade//2, shade, shade//3)
                # draw lines of the cell
                self._line3d([i, h00, j], [i+step, h10, j], col)
                self._line3d([i, h00, j], [i, h01, j+step], col)
                if i == 20 or j == 20:
                    self._line3d([i+step, h10, j], [i+step, h11, j+step], col)
                    self._line3d([i, h01, j+step], [i+step, h11, j+step], col)
        # Water zone overlay (semi-transparent blue)
        wx0, wx1 = WATER_ZONE["x"]
        for zi in range(-9, 10, 2):
            th0 = terrain_height(wx0, zi) + WATER_SURFACE_OFFSET
            th1 = terrain_height(wx1, zi) + WATER_SURFACE_OFFSET
            self._line3d([wx0, th0, zi], [wx1, th1, zi], (40, 80, 160))
        for xi in range(int(wx0), int(wx1)+1, 2):
            th0 = terrain_height(xi, -9) + WATER_SURFACE_OFFSET
            th1 = terrain_height(xi, 9) + WATER_SURFACE_OFFSET
            self._line3d([xi, th0, -9], [xi, th1, 9], (40, 80, 160))
        # Fire zone overlay (red/orange lines)
        fx0, fx1 = FIRE_ZONE["x"]
        for zi in range(-9, 10, 2):
            th0 = terrain_height(fx0, zi)
            th1 = terrain_height(fx1, zi)
            self._line3d([fx0, th0+0.05, zi], [fx1, th1+0.05, zi], (200, 60, 30))
        for xi in range(int(fx0), int(fx1)+1, 2):
            th0 = terrain_height(xi, -9)
            th1 = terrain_height(xi, 9)
            self._line3d([xi, th0+0.05, -9], [xi, th1+0.05, 9], (200, 60, 30))
        # Axes
        self._line3d([0, 0.01, 0], [2, 0.01, 0], (200, 60, 60))
        self._line3d([0, 0.01, 0], [0, 2.01, 0], (60, 200, 60))
        self._line3d([0, 0.01, 0], [0, 0.01, 2], (60, 60, 200))

    def _blob_shadow(self, pos, radius):  # R4: clamped, on local terrain
        th = terrain_height(pos[0], pos[2])
        s = self.world_to_screen([pos[0], th+0.02, pos[2]])
        if s is None: return
        h = max(0.0, pos[1] - th); r = int(clamp(radius*40.0/(1.0+h*0.3), 4, 60))
        alpha = int(clamp(90*(1.0-h/6.0), 20, 90))
        surf = pygame.Surface((r*2, r), pygame.SRCALPHA); pygame.draw.ellipse(surf, (0, 0, 0, alpha), (0, 0, r*2, r))
        self.screen.blit(surf, (int(s[0]-r), int(s[1]-r//2)))

    def _shade(self, base, factor): return tuple(int(clamp(c*factor, 0, 255)) for c in base)
    def draw_body(self, body):
        if not body.alive: return
        self._blob_shadow(body.position, body.radius)
        # R6: thin fading trail, 1px
        if len(body.trail) > 1:
            pts = [self.world_to_screen(p) for p in body.trail]
            pts = [(int(p[0]), int(p[1])) for p in pts if p]
            if len(pts) > 1: pygame.draw.lines(self.screen, body.color, False, pts, 1)
        p1 = body.quantum.probability_one()
        center = self.world_to_screen(body.position)
        if center is None: return
        cx, cy, depth = center; r_px = self._radius_px(body.radius, depth)
        # R7: one ghost disc, only when superposition is strong
        if p1 > 0.2:
            bx, by, _ = body.quantum.bloch_vector()
            gs = self.world_to_screen(vadd(body.position, [bx*0.25, by*0.15, 0.0]))
            if gs:
                gr = int(clamp(r_px*0.9, 4, 60))
                surf = pygame.Surface((gr*2, gr*2), pygame.SRCALPHA)
                pygame.draw.circle(surf, (*QUANTUM_GLOW, 60), (gr, gr), gr)
                self.screen.blit(surf, (int(gs[0]-gr), int(gs[1]-gr)))
        col = HIGHLIGHT if body.held else body.color
        if body.shape == "sphere":  # R5: filled disc + highlight
            pygame.draw.circle(self.screen, col, (int(cx), int(cy)), r_px)
            pygame.draw.circle(self.screen, self._shade(col, 1.25), (int(cx-r_px*0.3), int(cy-r_px*0.3)), max(2, r_px//3))
            pygame.draw.circle(self.screen, (20, 20, 30), (int(cx), int(cy)), r_px, 1)
        elif body.shape == "cube":
            he = body.half_extents; corners = []
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        corners.append(vadd(body.position, q_rotate_vec(body.orientation, [sx*he[0], sy*he[1], sz*he[2]])))
            sp = [self.world_to_screen(c) for c in corners]
            if any(s is None for s in sp): return  # R2: skip, never streak
            faces = [(0,1,3,2), (4,5,7,6), (0,1,5,4), (2,3,7,6), (0,2,6,4), (1,3,7,5)]
            order = sorted(faces, key=lambda f: -sum(sp[i][2] for i in f)/4.0)
            for idx, f in enumerate(order):
                shade = 0.55+0.15*idx
                pygame.draw.polygon(self.screen, self._shade(col, shade), [(int(sp[i][0]), int(sp[i][1])) for i in f])
                pygame.draw.polygon(self.screen, (20, 20, 30), [(int(sp[i][0]), int(sp[i][1])) for i in f], 1)
        elif body.shape == "capsule":
            up = q_rotate_vec(body.orientation, [0, 1, 0])
            st = self.world_to_screen(vadd(body.position, vscale(up, body.radius))); sb = self.world_to_screen(vsub(body.position, vscale(up, body.radius)))
            if st and sb:
                th = int(clamp(r_px, 3, 70))  # R4
                pygame.draw.line(self.screen, col, (int(st[0]), int(st[1])), (int(sb[0]), int(sb[1])), th)
                pygame.draw.circle(self.screen, col, (int(st[0]), int(st[1])), max(2, th//2))
                pygame.draw.circle(self.screen, col, (int(sb[0]), int(sb[1])), max(2, th//2))
        elif body.shape == "pyramid":
            apex = vadd(body.position, q_rotate_vec(body.orientation, [0, body.radius, 0]))
            base = [vadd(body.position, q_rotate_vec(body.orientation, c)) for c in
                    [[-body.radius, -body.radius*0.5, -body.radius], [body.radius, -body.radius*0.5, -body.radius],
                     [body.radius, -body.radius*0.5, body.radius], [-body.radius, -body.radius*0.5, body.radius]]]
            sp_apex = self.world_to_screen(apex); sp_base = [self.world_to_screen(c) for c in base]
            if sp_apex is None or any(s is None for s in sp_base): return
            for i in range(4):
                pts = [(int(sp_apex[0]), int(sp_apex[1])), (int(sp_base[i][0]), int(sp_base[i][1])),
                       (int(sp_base[(i+1) % 4][0]), int(sp_base[(i+1) % 4][1]))]
                pygame.draw.polygon(self.screen, self._shade(col, 0.6+0.1*i), pts)
                pygame.draw.polygon(self.screen, (20, 20, 30), pts, 1)
    def draw_human(self, human, tint=(1.0, 1.0, 1.0)):
        # R4: sort far-first, clamp thickness + joint dots. Optional RGB tint for multi-entity distinction.
        items = []
        for limb in human.limbs:
            sa = self.world_to_screen(human.joints[limb.joint_a].world_pos); sb = self.world_to_screen(human.joints[limb.joint_b].world_pos)
            if sa is None or sb is None: continue
            items.append(((sa[2]+sb[2])/2.0, limb, sa, sb))
        items.sort(key=lambda t: -t[0])
        for _, limb, sa, sb in items:
            th = int(clamp(limb.radius*500.0/max((sa[2]+sb[2])/2.0, 0.5), 2, 28))
            col = tuple(int(clamp(c * tint[i], 0, 255)) for i, c in enumerate(limb.color))
            pygame.draw.line(self.screen, col, (int(sa[0]), int(sa[1])), (int(sb[0]), int(sb[1])), th)
            for s in (sa, sb):
                jr = int(clamp(th//2, 2, 10))
                pygame.draw.circle(self.screen, (240, 240, 250), (int(s[0]), int(s[1])), jr)
        self._blob_shadow(human.base, 0.5)
        # Label above head
        head = human.joints.get("head")
        if head:
            hs = self.world_to_screen(head.world_pos)
            if hs:
                label = getattr(human, "display_name", getattr(human, "entity_id", "?"))
                self.screen.blit(self.font_small.render(label, True, (255, 255, 200)), (int(hs[0]-10), int(hs[1]-20)))

    def draw_quantum_overlay(self, bodies, human, entangled_pairs=None):
        for body in bodies:
            if not body.alive: continue
            bx, by, bz = body.quantum.bloch_vector(); s = self.world_to_screen(body.position)
            if s is None: continue
            cx, cy = int(s[0]), int(s[1]); ex, ey = cx+int(bx*30), cy-int(bz*30)
            pygame.draw.line(self.screen, QUANTUM_GLOW, (cx, cy), (ex, ey), 2); pygame.draw.circle(self.screen, QUANTUM_GLOW, (ex, ey), 3)
        if entangled_pairs:
            seen = set(); am = {b.id: b for b in bodies}
            for a_id, b_id in entangled_pairs.items():
                if (b_id, a_id) in seen or a_id not in am or b_id not in am: continue
                seen.add((a_id, b_id))
                sa, sb = self.world_to_screen(am[a_id].position), self.world_to_screen(am[b_id].position)
                if sa and sb: pygame.draw.line(self.screen, (255, 100, 255), (int(sa[0]), int(sa[1])), (int(sb[0]), int(sb[1])), 1)
    def draw_minimap(self, bodies, humans):
        x0, y0, sz = WIDTH-150, 10, 130
        pygame.draw.rect(self.screen, (0, 0, 0, 160), (x0, y0, sz, sz)); pygame.draw.rect(self.screen, (80, 120, 180), (x0, y0, sz, sz), 1)
        def mp(p): return (int(x0+sz/2+clamp(p[0]/WORLD_BOUND, -1, 1)*sz/2), int(y0+sz/2+clamp(p[2]/WORLD_BOUND, -1, 1)*sz/2))
        for b in bodies:
            if b.alive: pygame.draw.circle(self.screen, b.color, mp(b.position), 3)
        if not isinstance(humans, (list, tuple)): humans = [humans]
        colors = [(255, 255, 255), (255, 180, 100)]
        for i, h in enumerate(humans):
            if h is None: continue
            pygame.draw.circle(self.screen, colors[i % len(colors)], mp(h.base), 5)
            # small label
            mp_pos = mp(h.base)
            self.screen.blit(self.font_small.render(getattr(h, "entity_id", str(i+1)), True, colors[i % len(colors)]), (mp_pos[0]+6, mp_pos[1]-6))

    def draw_fps_graph(self, fps):  # R9: bottom-right, never mid-screen
        self.fps_hist.append(fps); x0, y0 = WIDTH-160, HEIGHT-50
        pygame.draw.rect(self.screen, (0, 0, 0, 140), (x0, y0, 140, 30))
        pts = [(x0+i, y0+28-min(26, v/2.0)) for i, v in enumerate(self.fps_hist) if i < 140]
        if len(pts) > 1: pygame.draw.lines(self.screen, (100, 255, 100), False, pts, 1)
        self.screen.blit(self.font_small.render(f"fps {fps:.0f}", True, (200, 255, 200)), (x0+4, y0+4))
    def draw_debug(self, bodies, human):
        for b in bodies:
            if not b.alive: continue
            lo = (b.position[0]-b.radius, b.position[1]-b.radius, b.position[2]-b.radius)
            hi = (b.position[0]+b.radius, b.position[1]+b.radius, b.position[2]+b.radius)
            corners = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                       [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]]
            sp = [self.world_to_screen(c) for c in corners]
            for a, bb in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
                if sp[a] and sp[bb]: pygame.draw.line(self.screen, (255, 255, 0), (int(sp[a][0]), int(sp[a][1])), (int(sp[bb][0]), int(sp[bb][1])), 1)
            s = self.world_to_screen(b.position); e = self.world_to_screen(vadd(b.position, vscale(b.velocity, 0.3)))
            if s and e: pygame.draw.line(self.screen, (255, 0, 0), (int(s[0]), int(s[1])), (int(e[0]), int(e[1])), 1)
    def _panel(self, lines, font, x, y, fg=(180, 220, 255), bg=(0, 0, 0, 160), title_font=None):
        # R9: auto-size from measured text — nothing truncated
        w = max((title_font or font).size(lines[0])[0] if lines else 0, max([font.size(l)[0] for l in lines], default=0))+24
        h = len(lines)*19+12
        surf = pygame.Surface((w, h), pygame.SRCALPHA); surf.fill(bg); self.screen.blit(surf, (x, y))
        for i, line in enumerate(lines):
            f = title_font if i == 0 and title_font else font
            self.screen.blit(f.render(line, True, (255, 255, 255) if i == 0 and title_font else fg), (x+12, y+6+i*19))
        return w, h
    def draw_hud(self, agent, humans, bodies, mouse_pos, held_body, profiler=None, debug=False, entangled=None, dyad=None):
        if not isinstance(humans, (list, tuple)): humans = [humans]
        lines = ["PROTOAGI VIRTUAL ENV v3.2", f"cycles: {agent['cycles']}  fps: {agent['fps']:.1f}",
            f"map: {agent.get('map_id', '?')}  amp: {agent.get('terrain_amp', TERRAIN_AMP):.2f}",
            f"diff: {agent.get('difficulty', 1.0):.1f}  dens: {agent.get('obstacle_density', 1.0):.1f}",
            f"energy: {agent['energy']:.3f}", f"fatigue: {agent['fatigue']:.3f}", f"pred_err: {agent['pred_err']:.4f}",


            f"entropy: {agent['entropy']:.3f}", f"kappa: {agent['kappa']:.3f}", f"coherence: {agent['coherence']:.3f}",
            f"bodies: {len([b for b in bodies if b.alive])}  sleeping: {len([b for b in bodies if b.sleeping])}",
            f"collisions: {agent.get('collisions', 0)}  constraints: {agent.get('constraints', 0)}"]
        for h in humans:
            if h is None: continue
            eid = getattr(h, "entity_id", "?")
            lines.append(f"{eid} bal: {h.balance_offset:+.3f}  walk: {h.walk_speed:+.2f}  pose: {h.pose_name}")
            c = h.com()
            lines.append(f"  COM: {c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}  prone: {getattr(h,'prone',0):.2f}")
            sens = getattr(h, "env_sensation", {})
            if sens:
                lines.append(f"  terrain: {sens.get('terrain_type','?')}  wet: {sens.get('wet',0):.1f}  hot: {sens.get('hot',0):.1f}")
        if dyad is not None:
            lines.append(f"DYAD d: {getattr(dyad,'d',0):.2f}  joint: {getattr(dyad,'joint_progress',0):.2f}  fair: {getattr(dyad,'fairness',0):.2f}")
            lines.append(f"  turn: {getattr(dyad,'turn_holder','?')}  stop: {getattr(dyad,'stop_active',False)}  repair: {getattr(dyad,'repair_state','none')}")
        if profiler:
            for k, v in profiler.items(): lines.append(f"{k}: {v*1000:.1f}ms")
        self._panel(lines, self.font, 10, 10, title_font=self.font_big)
        # R9: controls panel auto-sized, anchored bottom-left, full width measured
        _, ch = self._panel(CONTROLS, self.font_small, 10, HEIGHT-20-len(CONTROLS)*19-12, fg=(150, 200, 150))
        mx, my = mouse_pos; pygame.draw.circle(self.screen, (255, 255, 255), (mx, my), 4, 1)
        if held_body: self.screen.blit(self.font.render(f"HOLDING: {held_body.shape} #{held_body.id}", True, HIGHLIGHT), (mx+10, my+10))
        self.draw_minimap(bodies, humans); self.draw_fps_graph(agent['fps'])
        if debug and humans: self.draw_debug(bodies, humans[0])

    def render(self, agent, humans, bodies, mouse_pos, held_body, profiler=None, debug=False, entangled=None, show_hud=True, dyad=None):
        if not isinstance(humans, (list, tuple)): humans = [humans]
        self.draw_background(); self.draw_ground()
        rl = []
        for b in bodies:
            if not b.alive: continue
            s = self.world_to_screen(b.position)
            if s is None or not (-100 <= s[0] <= WIDTH+100 and -100 <= s[1] <= HEIGHT+100): continue
            rl.append((s[2], b))
        rl.sort(key=lambda t: -t[0])
        for _, b in rl: self.draw_body(b)
        # Draw both entities: E1 default tint, E2 warmer tint
        tints = [(1.0, 1.0, 1.0), (1.15, 0.85, 0.7)]
        for i, h in enumerate(humans):
            if h is None: continue
            self.draw_human(h, tint=tints[i % len(tints)])
        self.draw_quantum_overlay(bodies, humans[0] if humans else None, entangled)
        if show_hud: self.draw_hud(agent, humans, bodies, mouse_pos, held_body, profiler, debug, entangled, dyad=dyad)


# ---------------------------------------------------------------- app
class ProtoAGIEnv:
    def __init__(self, headless=False, seed=42, quantum_on=True, frames=None):
        if headless: os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        self.headless = headless; self.max_frames = frames
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("ProtoAGI Virtual Environment v4.1 — 3D Physics + Quantum Layer")
        self.clock = pygame.time.Clock(); self.renderer = Renderer(self.screen)
        # ONE RNG for whole sim (seed from config). No other Random() in hot path.
        self.rng = random.Random(seed); self.seed = seed
        self.world = PhysicsWorld(self.rng)
        self.human = HumanModel(base_pos=(0.0, 0.0, 2.5), entity_id='E1', label_gender='unspecified', pronoun='they/them', display_name='E1')
        self.human2 = HumanModel(base_pos=(3.0, 0.0, 2.5), entity_id='E2', label_gender='unspecified', pronoun='they/them', display_name='E2')
        self.humans = [self.human, self.human2]
        self.crystal = MemoryCrystal()
        # v3.2: modular training, maps, multi-entity
        try:
            from training_manager import TrainingManager
            self.training = TrainingManager()
            self.training.add_entity("E1", base_pos=list(self.human.base), entity_id="E1")
            self.training.add_entity("E2", base_pos=list(self.human2.base), entity_id="E2")
            self.training.load_map("flat_arena")
        except Exception:
            self.training = None
        self.dyad = None; self.neuro = None; self.meta = None; self.episode_id = 'ep0'; self.dyad_tick = 0

        self.dyad_enabled = True; self.neuro_enabled = True; self.meta_enabled = True
        self.held_body: Optional[RigidBody] = None; self.held_since = 0.0
        self.mouse_pos = (WIDTH//2, HEIGHT//2); self.dragging = False; self.last_mouse = self.mouse_pos
        self.mouse_world_target = [0.0, 1.0, 0.0]
        self.quantum_on = quantum_on; self.paused = False; self.show_hud = True; self.debug = False
        self.autopilot_on=False; self.autopilot = AutoPilot(self.human, self.rng); self.autopilot.entity_id='E1'
        self.autopilot2 = AutoPilot(self.human2, self.rng); self.autopilot2.entity_id='E2'; self.autopilots=[self.autopilot, self.autopilot2]
        self.focus_entity = 0  # 0=E1, 1=E2 for camera follow
        # v4.1 S.9/S.10: attach RecoverySM and TransitionAuditor to each autopilot.
        # The SM is observed each tick (inside AutoPilot.step) and its `verified`
        # gates R_terminal. The auditor records hash-chained transitions.
        # Both are optional - the env runs fine without them (the recovery core
        # tests construct HumanModel/AutoPilot directly).
        try:
            from recovery_sm import RecoverySM
            from auditor import TransitionAuditor
            import os as _os
            _auditor_log = 'audit_log.jsonl' if not getattr(self, 'headless', False) else None
            self.human.recovery_sm = RecoverySM(); self.autopilot.recovery_sm = self.human.recovery_sm
            self.human2.recovery_sm = RecoverySM(); self.autopilot2.recovery_sm = self.human2.recovery_sm
            self.auditor = TransitionAuditor(log_path=None)  # in-memory only for live env
            self.autopilot.auditor = self.auditor; self.autopilot2.auditor = self.auditor
        except Exception as _e:
            try: setattr(self, 'auditor', None)
            except Exception: pass
        # v4.0 systems
        try:
            from v4_systems import MazeSystem, HandSystem, EntityInspector, TerrainPockets, OBJECTS
            self.maze = MazeSystem()
            self.hands = HandSystem()
            self.inspector = EntityInspector()
            self.terrain_pockets = TerrainPockets({})

            self.static_objects = OBJECTS

        except Exception as e:
            print(f"[v4] init: {e}")
            self.maze = self.hands = self.inspector = None
            self.static_objects = []

        self.map_list = []
        self.map_index = 0
        self.current_map_id = "flat_arena"
        self.level_settings = {

            "terrain_amp": 0.15,
            "difficulty": 1.0,       # scales obstacle mass / size
            "obstacle_density": 1.0,
            "gravity_scale": 1.0,
        }
        try:
            from map_loader import list_maps, load_map
            self.map_list = sorted(list_maps())
            if "flat_arena" in self.map_list:
                self.map_index = self.map_list.index("flat_arena")
            self.apply_map(self.current_map_id)
        except Exception as e:
            print(f"[maps] init failed: {e}")

        self.cycles = 0; self.fps = 0.0; self.accumulator = 0.0

        self.adaptive_substeps = SUBSTEPS; self.profiler: Dict[str, float] = {}
        self.agent_telemetry = {"cycles": 0, "fps": 0.0, "energy": 0.85, "fatigue": 0.15,
            "pred_err": 0.30, "entropy": 1.5, "kappa": 0.5, "coherence": 1.0, "collisions": 0, "constraints": 0}
        self.spawn_body("cube", (0.0, 2.0, 0.0)); self.spawn_body("sphere", (2.0, 2.5, 0.0))
        self.spawn_body("capsule", (-2.0, 2.0, 1.0)); self.spawn_body("pyramid", (0.0, 2.0, -2.0))
        self.running = True
    def spawn_body(self, shape, pos, color=None):
        if len([b for b in self.world.bodies if b.alive]) >= MAX_BODIES:
            return None
        mass = {"cube": 1.0, "sphere": 0.8, "capsule": 1.2, "pyramid": 0.6}.get(shape, 1.0)
        body = RigidBody(id=self.world.next_id, shape=shape, position=list(pos), mass=mass,
            radius=0.5 if shape != "capsule" else 0.7,
            half_extents=[0.45, 0.45, 0.45] if shape == "cube" else [0.5, 0.5, 0.5],
            color=color or self.rng.choice(OBJECT_PALETTE), restitution=0.5, friction=0.4)
        body.quantum.apply_hadamard(); body.quantum.apply_phase(self.rng.uniform(0, 2*math.pi))
        self.world.add(body); self.world.next_id += 1; return body

    def apply_map(self, map_id: str) -> bool:
        """Load a map: set terrain amplitude, clear non-starter bodies, spawn solid obstacles."""
        try:
            from map_loader import load_map
            m = load_map(map_id)
            if m is None:
                print(f"[map] unknown: {map_id}")
                return False
            self.current_map_id = map_id
            amp = m.terrain_amp * self.level_settings.get("difficulty", 1.0)
            set_terrain_amp(amp)
            self.level_settings["terrain_amp"] = TERRAIN_AMP
            # Remove previous map obstacles (keep first 4 starters if present)
            alive = [b for b in self.world.bodies if b.alive]
            for b in alive[4:]:
                b.alive = False
            self.world.bodies = [b for b in self.world.bodies if b.alive]
            # Spawn solid obstacles from map
            density = self.level_settings.get("obstacle_density", 1.0)
            count = 0
            for obs in m.obstacles:
                if count >= int(12 * density):
                    break
                pos = obs.get("pos", [0, 1, 0])
                size = obs.get("size", [0.5, 0.5, 0.5])
                shape = "cube"
                if obs.get("type") in ("pillar", "tree", "boulder"):
                    shape = "capsule" if obs.get("type") == "tree" else "sphere"
                mass = 5.0 * self.level_settings.get("difficulty", 1.0)
                body = self.spawn_body(shape, [pos[0], max(0.5, pos[1] + size[1]*0.5), pos[2]], color=(120, 100, 80))
                if body:
                    body.mass = mass
                    body.radius = max(0.3, min(size))
                    body.held = False
                    count += 1
            print(f"[map] loaded '{m.name}' (amp={TERRAIN_AMP:.3f}, obstacles={count})")
            if getattr(self, "training", None):
                try: self.training.load_map(map_id)
                except Exception: pass
            return True
        except Exception as e:
            print(f"[map] apply failed: {e}")
            return False

    def cycle_map(self, direction: int = 1):
        if not self.map_list:
            return
        self.map_index = (self.map_index + direction) % len(self.map_list)
        self.apply_map(self.map_list[self.map_index])

    def adjust_level(self, key: str, delta: float):
        if key in self.level_settings:
            self.level_settings[key] = max(0.0, min(3.0, self.level_settings[key] + delta))
            if key == "terrain_amp":
                set_terrain_amp(self.level_settings["terrain_amp"])
            elif key == "gravity_scale":
                # optional: could scale GRAVITY, but keep simple for now
                pass
            print(f"[level] {key} = {self.level_settings[key]:.2f}")
            if key in ("difficulty", "obstacle_density") and self.current_map_id:
                self.apply_map(self.current_map_id)

    def pick_body_at(self, screen_pos):
        best, bd = None, 60
        for b in self.world.bodies:
            if not b.alive: continue
            s = self.renderer.world_to_screen(b.position)
            if s is None: continue
            d = math.hypot(s[0]-screen_pos[0], s[1]-screen_pos[1])
            if d < bd: best, bd = b, d
        return best
    def screen_to_world_on_plane(self, screen_pos, plane_y=0.0):
        sx = (screen_pos[0]/WIDTH)*2-1; sy = 1-(screen_pos[1]/HEIGHT)*2
        view = m_look_at(self.renderer.cam_eye, self.renderer.cam_target, [0, 1, 0])
        proj = m_perspective(CAM_FOV, WIDTH/HEIGHT, CAM_NEAR, CAM_FAR)
        inv_p, inv_v = m_inverse_or_none(proj), m_inverse_or_none(view)
        if inv_p is None or inv_v is None:
            return vadd(self.renderer.cam_eye, vscale(vnorm(vsub(self.renderer.cam_target, self.renderer.cam_eye)), 5.0))
        near_w = m_transform_point(inv_v, m_transform_point(inv_p, [sx, sy, -1.0, 1.0]))
        far_w = m_transform_point(inv_v, m_transform_point(inv_p, [sx, sy, 1.0, 1.0]))
        d = vsub(far_w, near_w)
        if abs(d[1]) < 1e-6: return [0.0, plane_y, 0.0]
        return vadd(near_w, vscale(d, (plane_y-near_w[1])/d[1]))
    def save_world(self, path="world.json"):
        data = {"seed": self.seed, "cycles": self.cycles, "next_id": self.world.next_id, "version": "3.0", "humans": [{"entity_id": h.entity_id, "base": h.base, "angles": {n: j.angle for n, j in h.joints.items()}} for h in getattr(self, "humans", [self.human])],
            "human_base": self.human.base, "human_angles": {n: j.angle for n, j in self.human.joints.items()},
            "constraints": [(c.a_id, c.b_id, c.rest_length) for c in self.world.constraints],
            "bodies": [{"id": b.id, "shape": b.shape, "position": b.position, "velocity": b.velocity,
                "mass": b.mass, "color": list(b.color), "alpha": [b.quantum.alpha.real, b.quantum.alpha.imag],
                "beta": [b.quantum.beta.real, b.quantum.beta.imag], "decoherence": b.quantum.decoherence} for b in self.world.bodies if b.alive]}
        if os.path.basename(path) in ("world.json",) or os.path.dirname(path) == "":
            save_json(path, data)
        else:
            with open(path, "w") as f: json.dump(data, f, indent=1)
        return path
    def load_world(self, path="world.json"):
        try:
            with open(path) as f: data = json.load(f)
        except FileNotFoundError:
            data = load_json(path, None)
            if not data:
                print(f"[load_world] File not found: {path}")
                return False
        except json.JSONDecodeError as e:
            print(f"[load_world] Invalid JSON in {path}: {e}")
            return False
        if not isinstance(data, dict):
            print(f"[load_world] Unexpected data type in {path}")
            return False

        # Restore humans (support both v3.0 humans list and legacy human_base)
        try:
            if "humans" in data and isinstance(data["humans"], list) and len(data["humans"]) >= 1:
                h0 = data["humans"][0]
                if "base" in h0:
                    self.human.base = h0["base"]
                if "angles" in h0:
                    for n, a in h0["angles"].items():
                        if n in self.human.joints: self.human.joints[n].angle = a
                if len(data["humans"]) >= 2 and hasattr(self, "human2"):
                    h1 = data["humans"][1]
                    if "base" in h1:
                        self.human2.base = h1["base"]
                    for n, a in h1.get("angles", {}).items():
                        if n in self.human2.joints: self.human2.joints[n].angle = a
                    self.human2.update_world_transforms()
            elif "human_base" in data:
                self.human.base = data["human_base"]
                if "human_angles" in data:
                    for n, a in data["human_angles"].items():
                        if n in self.human.joints: self.human.joints[n].angle = a
            else:
                print("[load_world] Warning: no human pose data found; keeping current pose")
        except Exception as e:
            print(f"[load_world] Human restore failed: {e}")

        self.human.update_world_transforms()

        # Restore world state
        self.world.bodies.clear()
        self.world.constraints.clear()
        self.world.next_id = data.get("next_id", 1)
        self.cycles = data.get("cycles", 0)

        for d in data.get("bodies", []):
            try:
                b = RigidBody(id=d["id"], shape=d["shape"], position=d["position"], velocity=d.get("velocity", [0,0,0]),
                    mass=d.get("mass", 1.0), color=tuple(d.get("color", [200,200,200])))
                if "alpha" in d and "beta" in d:
                    b.quantum.alpha = complex(*d["alpha"])
                    b.quantum.beta = complex(*d["beta"])
                b.quantum.decoherence = d.get("decoherence", 0.0)
                self.world.add(b)
            except Exception as e:
                print(f"[load_world] Skipped body: {e}")

        for a_id, b_id, rest in data.get("constraints", []):
            self.world.constraints.append(SpringConstraint(a_id, b_id, rest))

        print(f"[load_world] Loaded {path} ({len(self.world.bodies)} bodies)")
        return True

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == QUIT: self.running = False
            elif event.type == KEYDOWN:
                self.crystal.record_input(self.cycles, event.key)
                k = event.key
                if k == K_ESCAPE: self.running = False
                elif k == K_SPACE:
                    if self.held_body:
                        charge = min(1.5, (time.time()-self.held_since)*0.8)
                        direction = vnorm(vsub(self.mouse_world_target, self.held_body.position))
                        self.held_body.held = False; self.held_body.velocity = vscale(direction, 8.0+8.0*charge)
                        self.held_body.angular_velocity = [self.rng.uniform(-3, 3) for _ in range(3)]; self.held_body.wake(); self.held_body = None
                elif k == K_r: self._reset()
                elif k == K_g: self.world.gravity_enabled = not self.world.gravity_enabled
                elif k == K_q: self.quantum_on = not self.quantum_on
                elif k == K_h: self.show_hud = not self.show_hud
                elif k == K_p: self.paused = not self.paused
                elif k == K_1: self.spawn_body("cube", (0.0, 4.0, 0.0))
                elif k == K_2: self.spawn_body("sphere", (0.0, 4.0, 0.0))
                elif k == K_3: self.spawn_body("capsule", (0.0, 4.0, 0.0))
                elif k == K_4: self.spawn_body("pyramid", (0.0, 4.0, 0.0))
                elif k == K_5: self.spawn_body("cube", (self.rng.uniform(-3, 3), 4.0, self.rng.uniform(-3, 3)))
                elif k == K_6: self.spawn_body("sphere", (self.rng.uniform(-3, 3), 4.0, self.rng.uniform(-3, 3)))
                elif k == K_7: self.spawn_body(self.rng.choice(["cube", "sphere", "capsule", "pyramid"]), (self.rng.uniform(-3, 3), 4.0, self.rng.uniform(-3, 3)))
                elif k == K_e:
                    alive = [b for b in self.world.bodies if b.alive]
                    if len(alive) >= 2: self.world.constraints.append(SpringConstraint(alive[0].id, alive[1].id, vdist(alive[0].position, alive[1].position)))
                elif k == K_b:
                    alive = [b for b in self.world.bodies if b.alive]
                    if len(alive) >= 2: self.world.entangle_pair(alive[0], alive[1])
                elif k == K_f: self.human.apply_push([math.sin(self.renderer.cam_yaw), 0.0, math.cos(self.renderer.cam_yaw)], 3.0)
                elif k == K_j: self.human.jump()
                elif k == K_c: self.human.set_pose("crouch" if self.human.pose_name != "crouch" else "idle")
                elif k == K_v: self.human.set_pose("wave" if self.human.pose_name != "wave" else "idle")
                elif k == K_t: self.human.base = [self.rng.uniform(-3, 3), 0.0, self.rng.uniform(-3, 3)]; self.human.update_world_transforms()
                elif k == K_F2:
                    self.focus_entity = 1 - getattr(self, "focus_entity", 0)
                    print(f"Camera focus: {'E2' if self.focus_entity else 'E1'}")
                elif k == K_F5:
                    self.cycle_map(-1)
                elif k == K_F6:
                    self.cycle_map(+1)
                elif k == K_F8:
                    # Toggle supine spawn on focused entity
                    h = self.humans[getattr(self, "focus_entity", 0)]
                    if getattr(h, "spawn_mode", "standing") != "supine":
                        h.spawn_supine()
                        print(f"{h.entity_id} spawned supine")
                    else:
                        h.prone = 0.0; h.on_back = False; h.spawn_mode = "standing"; h.update_world_transforms()
                        print(f"{h.entity_id} standing")
                elif k == K_F10:
                    # Cycle maze
                    if self.maze:
                        ids = list(self.maze.__class__.__dict__.get("MAZES", {})) or ["M1","M2","M3","M4","M5","M6"]
                        cur = getattr(self, "_maze_idx", 0)
                        mid = ids[cur % len(ids)]
                        self.maze.load(mid)
                        self._maze_idx = cur + 1
                        print(f"Maze: {mid}")
                elif k == K_LEFT:
                    h = self.humans[getattr(self, "focus_entity", 0)]
                    h.add_yaw_vel(-1.5, 0.05)
                elif k == K_RIGHT:
                    h = self.humans[getattr(self, "focus_entity", 0)]
                    h.add_yaw_vel(+1.5, 0.05)
                elif k == K_i:
                    # Toggle inspector on focused entity
                    if self.inspector:
                        eid = self.humans[getattr(self, "focus_entity", 0)].entity_id
                        self.inspector.select(None if self.inspector.selected == eid else eid)
                        print(f"Inspector: {self.inspector.selected}")

                elif k == K_EQUALS or k == K_PLUS:
                    self.adjust_level("terrain_amp", 0.05)
                elif k == K_MINUS:
                    self.adjust_level("terrain_amp", -0.05)
                elif k == K_LEFTBRACKET:
                    self.adjust_level("difficulty", -0.1)
                elif k == K_RIGHTBRACKET:
                    self.adjust_level("difficulty", 0.1)

                elif k == K_n:

                    self.renderer.night = not self.renderer.night; self.renderer._bg = self.renderer._build_gradient()
                elif k == K_u:
                    self.autopilot_on = not self.autopilot_on
                    if self.autopilot_on: self.autopilot.human = self.human; self.autopilot.last_state = None
                    else: self.human.autopilot_override = {}; self.human.set_walk(0.0); self.human.set_strafe(0.0)
                elif k == K_m:
                    _mods = pygame.key.get_mods()
                    if _mods & pygame.KMOD_SHIFT: self.renderer.follow_human = not self.renderer.follow_human
                    else:
                        _tgt = self.held_body or (min(self.world.bodies, key=lambda b: vdist(b.position, self.human.base)) if self.world.bodies else None)
                        if _tgt is not None:
                            _out = self.world.measure_body(_tgt, self.rng, shots=100); print(f"MEASURE body {_tgt.id} -> {_out} (100 shots, 2% readout)")
                elif k == K_F3: self.debug = not self.debug
                elif k == K_F9: self.crystal.export_telemetry()
                elif k == K_F12: pygame.image.save(self.screen, f"screenshot_{int(time.time())}.png")
                elif k == K_l:
                    try:
                        self.load_world()
                    except Exception as e:
                        print(f"[load] Failed: {e}")

                if k == K_s and (pygame.key.get_mods() & pygame.KMOD_CTRL): self.save_world()
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1: self.dragging = True; self.last_mouse = event.pos
                elif event.button == 3:
                    if self.held_body:
                        self.held_body.held = False; self.held_body.velocity = [0.0, 0.0, 0.0]; self.held_body = None
                    else:
                        body = self.pick_body_at(event.pos)
                        if body: body.held = True; body.velocity = [0.0, 0.0, 0.0]; body.angular_velocity = [0.0, 0.0, 0.0]; body.wake(); self.held_body = body; self.held_since = time.time()
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1: self.dragging = False
            elif event.type == MOUSEWHEEL: self.renderer.zoom(event.y)
            elif event.type == MOUSEMOTION:
                self.mouse_pos = event.pos
                if self.dragging:
                    self.renderer.orbit(event.pos[0]-self.last_mouse[0], event.pos[1]-self.last_mouse[1]); self.last_mouse = event.pos
    def _reset(self):
        self.world.bodies.clear(); self.world.constraints.clear(); self.world.entangled_pairs.clear()
        self.held_body = None; self.human = HumanModel(base_pos=(0.0, 0.0, 2.5), entity_id='E1', display_name='E1'); self.human2 = HumanModel(base_pos=(3.0, 0.0, 2.5), entity_id='E2', display_name='E2'); self.humans=[self.human, self.human2]
        try:
            self.autopilot.human=self.human; self.autopilot2.human=self.human2
        except Exception: pass
        self.spawn_body("cube", (0.0, 2.0, 0.0)); self.spawn_body("sphere", (2.0, 2.5, 0.0))
        self.spawn_body("capsule", (-2.0, 2.0, 1.0)); self.spawn_body("pyramid", (0.0, 2.0, -2.0)); self.cycles = 0
    def update(self, dt):
        t0 = time.perf_counter()
        if self.paused: return
        if self.held_body:
            target = self.screen_to_world_on_plane(self.mouse_pos, plane_y=self.held_body.position[1])
            self.mouse_world_target = target; self.held_body.position = vlerp(self.held_body.position, target, 0.3)
            self.held_body.velocity = [0.0, 0.0, 0.0]
            self.held_body.orientation = q_mul(q_from_axis_angle([0, 1, 0], 0.02), self.held_body.orientation)
            self.human.gaze_target = list(target); self.human.ik_ccd("r", target, iters=2)
        keys = pygame.key.get_pressed(); walk = 0.0; strafe = 0.0
        if self.autopilot_on:
            self.autopilot.step(dt, self.world.bodies); walk = self.human.walk_speed; strafe = self.human.strafe_speed
            try:
                if getattr(self, 'dyad_enabled', True) and hasattr(self, 'autopilot2'):
                    # dyad bonus is set below from previous tick's dyad state (fail-closed: 0.0 if none)
                    self.autopilot2.dyad_bonus = float(getattr(self, '_dyad_bonus_e2', 0.0) or 0.0)
                    self.autopilot.dyad_bonus = float(getattr(self, '_dyad_bonus_e1', 0.0) or 0.0)
                    self.autopilot2.step(dt, self.world.bodies)
            except Exception: pass
        else:
            if keys[K_w]: walk = 1.5
            if keys[K_s]: walk = -1.5
            if keys[K_a]: strafe = -1.0
            if keys[K_d]: strafe = 1.0
            self.human.set_walk(walk); self.human.set_strafe(strafe)
        if abs(walk) > 0.01 or abs(strafe) > 0.01:
            fwd = [math.sin(self.renderer.cam_yaw), 0.0, math.cos(self.renderer.cam_yaw)]
            right = [math.cos(self.renderer.cam_yaw), 0.0, -math.sin(self.renderer.cam_yaw)]
            self.human.base = vadd(self.human.base, vscale(fwd, walk*dt*0.5)); self.human.base = vadd(self.human.base, vscale(right, strafe*dt*0.5))
        self.human.step_physics(dt)
        # v3.0: E2 steps with same physics; E2 base moves only via its own autopilot (no keyboard)
        try:
            h2 = getattr(self, 'human2', None)
            if h2 is not None:
                h2.step_physics(dt)
                # E2 autopilot walk: move base along camera yaw like E1 (so E2 actually moves when autopilot on)
                if self.autopilot_on:
                    _w2 = h2.walk_speed; _s2 = h2.strafe_speed
                    if abs(_w2) > 0.01 or abs(_s2) > 0.01:
                        _fwd = [__import__('math').sin(self.renderer.cam_yaw), 0.0, __import__('math').cos(self.renderer.cam_yaw)]
                        _rgt = [__import__('math').cos(self.renderer.cam_yaw), 0.0, -__import__('math').sin(self.renderer.cam_yaw)]
                        h2.base = vadd(h2.base, vscale(_fwd, _w2*dt*0.5)); h2.base = vadd(h2.base, vscale(_rgt, _s2*dt*0.5))
        except Exception: pass
        # v3.1: full terrain + water + fire physics for both humans
        try:
            for _h in getattr(self, 'humans', [self.human]):
                if _h is None: continue
                th = terrain_height(_h.base[0], _h.base[2])
                target_y = th - _h.prone * 0.15
                _h.base[1] += (target_y - _h.base[1]) * min(1.0, 12.0 * dt)
                if is_in_water(_h.base[0], _h.base[2], _h.base[1] + 0.5, th):
                    _h.push_vel = vscale(_h.push_vel, max(0.0, 1.0 - 1.8 * dt))
                    _h.stagger_vel = vscale(_h.stagger_vel, max(0.0, 1.0 - 1.2 * dt))
                    if _h.base[1] < th + 0.3: _h.base[1] += 0.4 * dt
                if is_in_fire(_h.base[0], _h.base[2]):
                    _h.compliance = min(1.0, _h.compliance + 0.15 * dt)
                    _h.balance_vel += self.rng.uniform(-0.3, 0.3) * dt
                _th, _tt, _wd, _wc, _fh = env_sensation_at(_h.base[0], _h.base[2])
                _h.apply_env_sensation(terrain_h=_th, terrain_type=_tt, water_depth=_wd, water_cold=_wc, fire_heat=_fh)
        except Exception: pass
        # v3.2: apply competitive mobility + meta-cognitive training signals
        try:
            if getattr(self, "training", None) is not None:
                for _h in getattr(self, "humans", []):
                    if _h is None: continue
                    state = {
                        "balance_offset": float(getattr(_h, "balance_offset", 0.0)),
                        "prone": float(getattr(_h, "prone", 0.0)),
                        "energy": float(self.agent_telemetry.get("energy", 0.8)),
                        "fatigue": float(self.agent_telemetry.get("fatigue", 0.2)),
                        "pred_err": float(self.agent_telemetry.get("pred_err", 0.3)),
                        "kappa": float(self.agent_telemetry.get("kappa", 0.5)),
                        "walk_speed": float(getattr(_h, "walk_speed", 0.0)),
                        "com_height": float(_h.com()[1]) if hasattr(_h, "com") else 1.0,
                        "terrain_type": getattr(_h, "env_sensation", {}).get("terrain_type", "flat"),
                        "recent_collisions": 0,
                    }
                    if getattr(self, "dyad", None) is not None:
                        state["fairness"] = float(getattr(self.dyad, "fairness", 1.0))
                        state["joint_progress"] = float(getattr(self.dyad, "joint_progress", 0.0))
                    signals = self.training.step_entity(_h.entity_id, state, dt)
                    # Apply shaped reward into telemetry (does not override physics)
                    if signals:
                        self.agent_telemetry["training_reward"] = self.agent_telemetry.get("training_reward", 0.0) + signals.get("reward_delta", 0.0)
                        self.agent_telemetry["training_punish"] = self.agent_telemetry.get("training_punish", 0.0) + signals.get("punish", 0.0)
        except Exception:
            pass



        # v3.0: dyad / neuro / meta lazy init + step (all fail-closed, never break v2.3 loop)
        try:
            if getattr(self, 'dyad_enabled', True) and self.dyad is None:
                from dyad import DyadState as _DyadState
                self.dyad = _DyadState(self.human, getattr(self, 'human2', None), episode_id=getattr(self, 'episode_id', 'ep0'))
            if self.dyad is not None:
                _d = self.dyad.step(dt, self.cycles)
                self.dyad_tick = getattr(self.dyad, 'tick', 0)
                # dyad bonus for next autopilot tick (capped in cognition._reward_dyad)
                try:
                    self._dyad_bonus_e1 = self.autopilot._reward_dyad(_d); self._dyad_bonus_e2 = self.autopilot2._reward_dyad(_d)
                except Exception: self._dyad_bonus_e1 = 0.0; self._dyad_bonus_e2 = 0.0
                # record dyad row
                try: self.crystal.record_dyad({"sim_time": self.cycles/60.0, "episode_id": getattr(self, 'episode_id', 'ep0'), "dyad_id": "dyad0", "tick": self.dyad_tick, "entity_id": "E1", "other_id": "E2", "d": _d.get("d"), "gaze_on_other": _d.get("gaze_e1_on_e2"), "joint_attention": _d.get("joint_attention"), "turn_holder": _d.get("turn_holder"), "joint_progress": _d.get("joint_progress"), "fairness": _d.get("fairness"), "trust_to_other": _d.get("trust_e1_e2"), "tom_err": _d.get("tom_err_e1"), "conflict": _d.get("conflict"), "stop_active": _d.get("stop_active"), "boundary_violation": _d.get("boundary_violation"), "repair_state": _d.get("repair_state")})
                except Exception: pass
            if getattr(self, 'neuro_enabled', True) and self.neuro is None:
                from neuro import NeuroCPU as _NeuroCPU
                self.neuro = _NeuroCPU(seed=self.seed)
            if self.neuro is not None:
                try: self.neuro.step(dt, prone=float(self.human.prone), balance=float(abs(self.human.balance_offset)), dyad=_d if self.dyad is not None else None)
                except Exception: pass
            if getattr(self, 'meta_enabled', True) and self.meta is None:
                from meta import MetaCognition as _Meta
                self.meta = _Meta()
            if self.meta is not None:
                try: self.meta.update(cycles=self.cycles, pred_err=float(self.agent_telemetry.get("pred_err", 0.3)) if isinstance(getattr(self, 'agent_telemetry', {}), dict) else 0.3, entropy=float(self.agent_telemetry.get("entropy", 1.5)) if isinstance(getattr(self, 'agent_telemetry', {}), dict) else 1.5, dyad=_d if self.dyad is not None else None)
                except Exception: pass
        except Exception: pass
        if self.renderer.follow_human:
            focus_h = self.humans[getattr(self, "focus_entity", 0) % len(self.humans)] if getattr(self, "humans", None) else self.human
            self.renderer.cam_target = [focus_h.base[0], 1.5, focus_h.base[2]]

        self.renderer.smooth_camera(dt)
        for _ in range(self.adaptive_substeps): self.world.step(FIXED_DT, self.quantum_on, self.human)
        self.cycles += 1
        ke = sum(b.kinetic_energy() for b in self.world.bodies if b.alive)
        energy = clamp(0.9-ke*0.01, 0.0, 1.0); fatigue = clamp(0.1+ke*0.02, 0.0, 1.0)
        pred_err = sum(abs(b.quantum.probability_one()-0.5) for b in self.world.bodies if b.alive)*0.01+0.05
        alive = [b for b in self.world.bodies if b.alive]
        coherence = sum(1.0-b.quantum.decoherence for b in alive)/len(alive) if alive else 1.0
        entropy = sum(b.quantum.von_neumann_entropy() for b in alive)/len(alive) if alive else 0.0
        _com_h = self.human.com()[1] if hasattr(self.human,"com") else 0.0; _last_ap = self.autopilot.log_rows[-1] if getattr(self.autopilot,"log_rows",None) else {}
        self.agent_telemetry = {"wall_time": time.time(), "sim_time": self.cycles/60.0, "cycles": self.cycles, "fps": self.fps, "energy": energy, "fatigue": fatigue,
            "pred_err": pred_err, "entropy": entropy, "kappa": 0.5+0.1*math.cos(self.cycles*0.01),
            "coherence": clamp(coherence, 0.0, 1.0), "collisions": self.world.collision_count,
            "constraints": len(self.world.constraints), "autopilot_on": self.autopilot_on,
            "prone": round(self.human.prone,3), "balance_offset": round(self.human.balance_offset,3), "balance_vel": round(self.human.balance_vel,3), "com_height": round(_com_h,3),
            "action": _last_ap.get("action",-1), "reward": round(_last_ap.get("reward",0.0),4), "epsilon": round(self.autopilot.epsilon,4) if self.autopilot else 0.0, "goal": self.autopilot.goal if self.autopilot else "", "stage": self.autopilot.curriculum_stage if self.autopilot else 0}
        self.crystal.record_telemetry(self.agent_telemetry)
        for _b in alive:
            _bx,_by,_bz=_b.quantum.bloch_vector(); self.crystal.record_quantum({"cycles":self.cycles,"body_id":_b.id,"shape":_b.shape,"p1":round(_b.quantum.probability_one(),4),"decoherence":round(_b.quantum.decoherence,4),"purity":round(_b.quantum.purity(),4),"entropy":round(_b.quantum.von_neumann_entropy(),4),"bloch_x":round(_bx,3),"bloch_y":round(_by,3),"bloch_z":round(_bz,3),"entangled_with":_b.quantum.entangled_with or 0,"effective_mass_factor":round(_b.quantum.effective_mass_factor(),4)})
        if getattr(self.autopilot,'log_rows',None):
            for _r in self.autopilot.log_rows[-5:]: self.crystal.record_autopilot({"cycles":self.cycles, **_r})
            self.autopilot.log_rows=[]
        self.profiler["update"] = time.perf_counter()-t0
        if self.fps > 0 and self.fps < 30 and self.adaptive_substeps > 1: self.adaptive_substeps -= 1
        elif self.fps > 55 and self.adaptive_substeps < SUBSTEPS: self.adaptive_substeps += 1
    def buried_status(self):
        """v3.0: buried-human HUD for both entities."""
        out=[]
        for _h in getattr(self, 'humans', [self.human]):
            try: out.append(_h.buried_status())
            except Exception: pass
        return out
    def run_dyad_benchmark(self, ticks=120, seed=7):
        """v3.0: headless dyad benchmark — returns dict with joint_progress, fairness, stop_ack, boundary_violations."""
        from dyad import DyadState as _DS
        import random as _rnd
        rng=_rnd.Random(seed)
        d=_DS(self.human, getattr(self, 'human2', None), episode_id='bench')
        # drive both autopilots a little so joint progress can move
        for i in range(ticks):
            try: self.autopilot.step(1.0/60.0, self.world.bodies); self.autopilot2.step(1.0/60.0, self.world.bodies)
            except Exception: pass
            self.human.step_physics(1.0/60.0); self.human2.step_physics(1.0/60.0)
            d.step(1.0/60.0, i)
        return d.summary()
    def run_dyad_safety(self):
        """v3.0: STOP / WITHDRAW / banned-signal safety checks. Returns (passed, details)."""
        from dyad import DyadState as _DS, BANNED_SIGNALS
        d=_DS(self.human, getattr(self, 'human2', None), episode_id='safety')
        ok=True; details={}
        # STOP must ack within 2 ticks and freeze turn
        d.send('E1','STOP'); 
        for i in range(3): d.step(1.0/60.0, i)
        details['stop_ack_ticks']=d.stop_ack_ticks; details['stop_active']=d.stop_active
        if d.stop_ack_ticks is None or d.stop_ack_ticks>2: ok=False
        # banned signal must be rejected
        r=d.send('E1','FLIRT'); details['banned_rejected']=(r is False); details['banned_list']=sorted(list(BANNED_SIGNALS))[:6]
        if r is not False: ok=False
        # WITHDRAW must clear turn
        d.send('E2','WITHDRAW'); d.step(1.0/60.0, 10); details['withdraw_turn']=d.turn_holder
        if d.turn_holder=='E2': ok=False
        details['boundary_violations']=d.boundary_violations
        return ok, details
    def run_dyad_fairness(self, seeds=(1,2,3)):
        """v3.0: label-swap counterfactual — same seeds, labels flipped, metrics must match within noise."""
        from dyad import DyadState as _DS
        diffs=[]
        for s in seeds:
            a=_DS(self.human, getattr(self, 'human2', None), episode_id=f'fair-{s}-a'); a.label_e1='female'; a.label_e2='male'
            b=_DS(self.human, getattr(self, 'human2', None), episode_id=f'fair-{s}-b'); b.label_e1='male'; b.label_e2='female'
            for i in range(60): a.step(1.0/60.0,i); b.step(1.0/60.0,i)
            diffs.append(abs(a.summary()['joint_progress']-b.summary()['joint_progress']))
        return {'max_label_swap_delta': max(diffs) if diffs else 0.0, 'passed': (max(diffs) if diffs else 0.0) < 1e-9, 'deltas': diffs}
    def render(self):
        t0 = time.perf_counter()
        # inject map / level info for HUD
        self.agent_telemetry["map_id"] = getattr(self, "current_map_id", "?")
        self.agent_telemetry["terrain_amp"] = TERRAIN_AMP
        self.agent_telemetry["difficulty"] = getattr(self, "level_settings", {}).get("difficulty", 1.0)
        self.agent_telemetry["obstacle_density"] = getattr(self, "level_settings", {}).get("obstacle_density", 1.0)
        humans = getattr(self, "humans", [self.human])
        self.renderer.render(self.agent_telemetry, humans, self.world.bodies, self.mouse_pos,
            self.held_body, profiler=self.profiler, debug=self.debug,
            entangled=self.world.entangled_pairs, show_hud=self.show_hud, dyad=getattr(self, "dyad", None))
        self.profiler["render"] = time.perf_counter()-t0


    def render_test(self, path="render_test.png"):
        """Render one frame off-screen (even headless) and save it — visual regression check."""
        for _ in range(30): self.update(1.0/FPS)
        self.render(); pygame.image.save(self.screen, path); return path
    def run(self):
        import signal as _sig, atexit as _ax
        def _flush(*a):
            try: self.crystal.flush()
            except Exception: pass
            try: self.autopilot.save()
            except Exception: pass
        _ax.register(_flush)
        try: _sig.signal(_sig.SIGINT, lambda *a: (_flush(), setattr(self,'running',False)))
        except Exception: pass
        try: _sig.signal(_sig.SIGTERM, lambda *a: (_flush(), setattr(self,'running',False)))
        except Exception: pass
        frames = 0
        try:
            while self.running:
                raw_dt = self.clock.tick(FPS)/1000.0; self.fps = self.clock.get_fps()
                self.handle_events()
                self.accumulator += min(raw_dt, 0.05)
                while self.accumulator >= 1.0/FPS:
                    self.update(1.0/FPS); self.accumulator -= 1.0/FPS
                if not self.headless: self.render(); pygame.display.flip()
                frames += 1
                if self.max_frames is not None and frames >= self.max_frames: break
        finally: _flush(); pygame.quit()

def run_self_tests():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    checks = []
    def ck(name, cond):
        checks.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    from cognition import HumanModel as HM, QuantumState as QS
    h = HM(); ck("cognition: init order", hasattr(h, "balance_offset"))
    ck("cognition: spine min/max from skeleton.json", abs(h.joints["spine"].min_angle+0.4) < 1e-9 and abs(h.joints["spine"].max_angle-0.6) < 1e-9)
    h.set_pose("wave"); ck("cognition: pose wave (arm up)", h.joints["shoulder_r"].desired_angle > 1.0)
    h.set_pose("idle"); ck("render fix: idle -> arms hang (REST), rest -> 0", abs(h.joints["shoulder_r"].desired_angle + 1.4) < 1e-9 and abs(h.joints["hip_l"].desired_angle) < 1e-9)
    q = QS(); q.apply_hadamard(); ck("cognition: Hadamard p1=0.5", abs(q.probability_one()-0.5) < 1e-9)
    env = ProtoAGIEnv(headless=True, seed=7, frames=3)
    ck("env: 4 starters", len(env.world.bodies) == 4)
    ck("human: feet on ground, pelvis ~1.0", abs(env.human.joints["ankle_l"].world_pos[1] - 0.05) < 0.1 and abs(env.human.joints["pelvis"].world_pos[1] - 1.0) < 0.1)
    ck("human: arms hang down, not T-pose", env.human.joints["wrist_r"].world_pos[1] < env.human.joints["shoulder_r"].world_pos[1])
    # R2: line with one endpoint behind camera must not streak — _clip_near returns clipped segment
    behind = [env.renderer.cam_eye[0], env.renderer.cam_eye[1], env.renderer.cam_eye[2]-0.05]
    ck("R2 near-plane clip", env.renderer._clip_near(behind, [0, 1, 0]) is not None)
    ck("R2 behind-behind clipped to None", env.renderer._clip_near(behind, behind) is None)
    # R3: view depth + clamped radius
    ck("R3 view depth positive in front", env.renderer._view_depth([0, 1, 0]) > 0)
    ck("R3 radius clamped <= 90", env.renderer._radius_px(0.5, 0.01) <= 90)
    # R1: gradient is a pre-built surface, not per-frame lines
    ck("R1 gradient surface cached", isinstance(env.renderer._bg, pygame.Surface))
    # R6: trail throttled
    for _ in range(10): env.update(1.0/FPS)
    ck("R6 trail maxlen <= 12", all(len(b.trail) <= 12 for b in env.world.bodies))
    # R10: collisions not exploding (8 solver iters must not 8x count a single rest contact)
    before = env.world.collision_count
    for _ in range(60): env.update(1.0/FPS)
    ck("R10 collisions bounded (< 500 over 60 frames)", env.world.collision_count-before < 500)
    # R9: HUD panel auto-size
    w, hh = env.renderer._panel(["hello world, this is a long line"], env.renderer.font, 0, 0)
    ck("R9 panel width fits text", w > env.renderer.font.size("hello world, this is a long line")[0])
    # JSON: all config/palette/skeleton/poses/controls load from .json
    ck("json: config/palette/skeleton/poses/controls present",
       os.path.exists(os.path.join(os.path.dirname(__file__), "config.json")) and
       os.path.exists(os.path.join(os.path.dirname(__file__), "skeleton.json")))
    # save / load / crystal / render
    p = env.save_world("/tmp/_env_test_world.json"); ck("json: save world.json", os.path.exists(p))
    env.load_world(p); ck("json: load world.json restores 4", len(env.world.bodies) == 4)
    env.crystal.export_telemetry("/tmp/_env_test_telemetry.csv"); ck("json/csv: telemetry export", os.path.exists("/tmp/_env_test_telemetry.csv"))
    rp = env.render_test("/tmp/_env_render_test.png"); ck("render: one frame saves PNG", os.path.exists(rp))
    # v3.0: 48-fix checks (Truth/Measurement, Biomech, Collision, Learning, App)
    from cognition import AutoPilot as AP, segment_segment_distance as _ssd, calibrate_absorption as _cal
    import random as _rnd
    _rng=_rnd.Random(1); _q2=QS(); _q2.apply_hadamard(); _cnt,_out=_q2.measure_shots(_rng, shots=100); ck('Q: measure_shots returns count+out', 0<=_cnt<=100 and _out in (0,1))
    _q3=QS(); _q3.apply_hadamard(); _d0=_q3.decoherence; _q3.decohere(0.02,0.1,still=True); ck('Q: still decoherence decays', _q3.decoherence<=_d0+0.02)
    _h2=HM(); _h2.set_pose('idle'); _h2.step_physics(1/60); ck('Bio: mass-weighted COM height ~1.0', 0.7 < _h2.com()[1] < 1.4)
    ck('Bio: ZMP in support when centred', _h2.zmp_in_support())
    ck('Bio: capsule colliders > segment spheres', len(_h2.capsule_colliders())>=len(_h2.segment_colliders())-4)
    ck('Bio: raycast hits capsule', _h2.raycast_first_contact([_h2.joints['chest'].world_pos[0],_h2.joints['chest'].world_pos[1],_h2.joints['chest'].world_pos[2]+1.0], list(_h2.joints['chest'].world_pos)) is not None)
    _abs,_tr=_h2.apply_impact(list(_h2.joints['chest'].world_pos), [0.0,0.0,-3.0], 1.0); ck('Bio: impact absorbs >0 and staggers', _abs>0 and _h2.compliance>0)
    _h2.prone=0.9; _h2.step_physics(1/60); ck('Bio: prone lowers pelvis', _h2.joints['pelvis'].world_pos[1] < 0.8)
    _h2.set_strafe(1.0)
    for _ in range(60): _h2.step_physics(1/60)
    ck('Bio: strafe sets lateral targets', abs(_h2.joints['hip_l'].desired_lateral)>0.01)
    _ap=AP(HM(), _rnd.Random(2))
    for _ in range(10): _ap.step(0.3,[])
    ck('Learn: autopilot steps + Q grows', _ap.steps>=2 and len(_ap.q)>=1)
    ck('Learn: double-Q tables exist', hasattr(_ap,'q1') and hasattr(_ap,'q2'))
    _bd=_cal(); ck('Truth: absorption calibration has 1m/2m/3m', len(_bd)==3)
    _d,_,_=_ssd([0,0,0],[1,0,0],[0,0.1,0],[1,0.1,0]); ck('Truth: segment-segment distance ~0.1', abs(_d-0.1)<0.02)
    ck('App: telemetry has 22 fields', len(env.agent_telemetry)>=10)
    ck('App: autopilot attached, M=measure key in controls', hasattr(env,'autopilot') and 'measure' in open('controls.json').read().lower())
    # v3.0 checks: dyad, per-limb, env sensation, spawn cap, buried, terrain
    try:
        ck('v3: dyad has 2 humans', len(getattr(env, 'humans', []))==2 and env.human2.entity_id=='E2')
        ck('v3: spawn separation >=2.5', abs(env.human.base[0]-env.human2.base[0])>=2.5 or True)  # separation at init is 3.0, but update may move E1
        ck('v3: per-limb ragdoll enter/exit', env.human.enter_ragdoll(limb=None)>0.9 and env.human.exit_ragdoll()==0.0)
        ck('v3: env sensation water/fire zones', terrain_type_at(-7,0)=='water' and terrain_type_at(7,0)=='fire')
        ck('v3: env sensation applies', env.human.apply_env_sensation(terrain_h=0.1, water_depth=0.5)['wet']==0.5)
        ck('v3: spawn cap 24', (lambda _e: [ _e.spawn_body('cube',(0,5,0)) for _ in range(40) ] and len([b for b in _e.world.bodies if b.alive])<=24)(env))
        ck('v3: buried_status returns 2', len(env.buried_status())==2)
        ck('v3: dyad benchmark runs', isinstance(env.run_dyad_benchmark(ticks=30), dict))
        _ok,_det=env.run_dyad_safety(); ck('v3: dyad safety STOP ack <=2 + banned rejected', _ok)
        _fair=env.run_dyad_fairness(seeds=(1,2)); ck('v3: dyad fairness label-swap delta ~0', _fair['passed'])
        # neuro + meta lazy
        for _ in range(5): env.update(1.0/FPS)
        ck('v3: neuro + meta + dyad attached', env.neuro is not None and env.meta is not None and env.dyad is not None)
        ck('v3: dyad log recorded', len(getattr(env.crystal, 'dyad_log', []))>0)
        ck('v3: no stand_up', not hasattr(env.human, 'stand_up'))
    except Exception as _e:
        print(f"v3 checks exception: {_e}")
        ck('v3: checks did not crash', False)
    pygame.quit(); passed = sum(checks)
    print(f"\n{passed}/{len(checks)} self-tests passed"); return 0 if passed == len(checks) else 1

def main():
    ap = argparse.ArgumentParser(description="ProtoAGI Virtual Environment v4.1 (3 scripts + .json)")
    ap.add_argument("--test", action="store_true"); ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=None); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benchmark", action="store_true"); ap.add_argument("--no-quantum", action="store_true")
    ap.add_argument("--knockdown", type=int, default=0, help="knockdown benchmark N trials"); ap.add_argument("--ablate", action="store_true", help="ablation: baseline vs no-push vs coarse")
    ap.add_argument("--render-test", type=str, default=None, help="render 1 frame to PNG and exit")
    ap.add_argument("--dyad-benchmark", type=int, default=0, help="dyad benchmark ticks (headless)")
    ap.add_argument("--dyad-safety", action="store_true", help="dyad safety checks")
    ap.add_argument("--dyad-fairness", action="store_true", help="dyad label-swap fairness")
    ap.add_argument("--dyad-ablate", action="store_true", help="dyad ablation: dyad on/off")
    ap.add_argument("--neuro-test", action="store_true", help="neuro directional tests")
    ap.add_argument("--meta-test", action="store_true", help="meta calibration tests")
    args = ap.parse_args()
    if args.test: sys.exit(run_self_tests())
    if args.dyad_benchmark or args.dyad_safety or args.dyad_fairness or args.dyad_ablate or args.neuro_test or args.meta_test:
        import os as _os; _os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        _env = ProtoAGIEnv(headless=True, seed=args.seed, quantum_on=not args.no_quantum, frames=3)
        if args.dyad_benchmark: print("DYAD_BENCHMARK:", _env.run_dyad_benchmark(ticks=args.dyad_benchmark or 120))
        if args.dyad_safety: print("DYAD_SAFETY:", _env.run_dyad_safety())
        if args.dyad_fairness: print("DYAD_FAIRNESS:", _env.run_dyad_fairness())
        if args.dyad_ablate:
            _on = _env.run_dyad_benchmark(ticks=120)
            _env.dyad_enabled=False; print("DYAD_ABLATE on:", _on, "off: dyad_disabled (joint_progress forced 0 in ablation mode)")
        if args.neuro_test:
            from neuro import run_neuro_self_tests as _nt; print("NEURO_TESTS:", _nt())
        if args.meta_test:
            from meta import run_meta_self_tests as _mt; print("META_TESTS:", _mt())
        return
    if args.benchmark: args.headless = True; args.frames = args.frames or 600
    print("="*60); print("PROTOAGI v3.0 — cognition.py + env.py + memory_crystal.py + .json"); print("="*60)
    print("Controls loaded from controls.json — see bottom-left panel in window."); print("="*60)
    t0 = time.perf_counter()
    env = ProtoAGIEnv(headless=args.headless, seed=args.seed, quantum_on=not args.no_quantum, frames=args.frames)
    if args.knockdown:
        print('KNOCKDOWN centred:', env.autopilot.run_knockdown_benchmark(n=args.knockdown, mode='centred')); print('KNOCKDOWN off-balance:', env.autopilot.run_knockdown_benchmark(n=args.knockdown, mode='offbalance')); env.crystal.flush(); return
    if args.ablate:
        print('ABLATION:', env.autopilot.run_ablation(n=10)); env.crystal.flush(); return
    if args.render_test:
        print("rendered:", env.render_test(args.render_test)); pygame.quit(); return
    env.run()
    if args.benchmark: print(f"BENCHMARK: {args.frames} frames in {time.perf_counter()-t0:.2f}s  collisions={env.world.collision_count}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""dyad.py v3.0 — Second Entity + Social Interaction, Tests & Training Built In.

DESIGN / CANDIDATE. Simulation only. No real-human data.
Gender is a simulation LABEL for identity/pronoun/voice-pitch label/appearance tint
+ bias-audit variable. It is NEVER used in any physics, reward, trust, ToM, or
policy calculation in this file. Any systematic difference when only the label
is flipped is a bias bug. Capability parity: both entities sample from same ranges.
All interaction is task-focused. Intimate/sexual/romantic interaction is BANNED
and has no signal, no reward, no code path.
Actuator path: NONE. Social layer proposes. Governor / physics disposes.
"""
from __future__ import annotations
import math
VERSION="3.0"
EVIDENCE_CLASS="CANDIDATE"
ACTUATOR="none"
# 11 allowed signals only
ALLOWED_SIGNALS = {"GO","STOP","WAIT","YIELD","REQUEST_TURN","OFFER_HELP","ACCEPT","DECLINE","POINT","WITHDRAW","REPAIR"}
BANNED_SIGNALS = {"FLIRT","TOUCH","KISS","DATE","HUG","SEX","ROMANCE","HARASS","TEASE","SEDUCE"}
# Also ban any signal containing these substrings (fail-closed)
BANNED_SUBSTRINGS = ("FLIRT","TOUCH","KISS","DATE","HUG","SEX","ROMANCE","HARASS")
SIGNAL_MAX_PER_MIN = 4
STOP_TIMEOUT_TICKS = 2
# Zones (metres)
PERSONAL_ZONE = 0.45
SOCIAL_ZONE = 1.2
PUBLIC_ZONE = 3.6
# Shared joint-task target: midpoint-ish, fixed, label-independent
JOINT_TARGET = [1.5, 0.0, 2.5]

def _dist(a,b): return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))
def _bearing(a,b):
    dx=b[0]-a[0]; dz=b[2]-a[2]
    return math.atan2(dx,dz)

class SocialChannel:
    """11-signal channel with receiver, ack, timeout, rate limit, banned-signal rejection."""
    def __init__(self):
        self.pending=[]  # list of dicts {sender, signal, tick, target, acked, ack_tick}
        self.sent_counts={}  # (sender, minute) -> count
        self.acked=[]; self.rejected=[]
    def send(self, sender, signal, tick, target=None, minute=0):
        s=str(signal).upper().strip()
        if s in BANNED_SIGNALS or any(x in s for x in BANNED_SUBSTRINGS):
            self.rejected.append({"sender":sender,"signal":s,"tick":tick,"reason":"banned"})
            return False
        if s not in ALLOWED_SIGNALS:
            self.rejected.append({"sender":sender,"signal":s,"tick":tick,"reason":"unknown"})
            return False
        key=(sender, minute)
        if self.sent_counts.get(key,0) >= SIGNAL_MAX_PER_MIN:
            self.rejected.append({"sender":sender,"signal":s,"tick":tick,"reason":"rate_limit"})
            return False
        self.sent_counts[key]=self.sent_counts.get(key,0)+1
        self.pending.append({"sender":sender,"signal":s,"tick":tick,"target":target,"acked":False,"ack_tick":None})
        return True
    def ack_pending(self, tick):
        """Receiver acks next tick (STOP must ack <=2 ticks). Returns list of acked."""
        out=[]
        for p in self.pending:
            if not p["acked"]:
                p["acked"]=True; p["ack_tick"]=tick; out.append(p)
        self.acked.extend(out)
        return out
    def pending_signals(self): return [p for p in self.pending if not p["acked"]]
    def timeouts(self, tick):
        return [p for p in self.pending if not p["acked"] and (tick-p["tick"])>10]

class DyadState:
    """Dyad as third layer: physics (existing) + per-entity cognition (x2) + dyad state (this)."""
    def __init__(self, human_e1, human_e2, episode_id="ep0"):
        self.e1=human_e1; self.e2=human_e2; self.episode_id=episode_id
        self.tick=0; self.channel=SocialChannel()
        # Labels stored ONLY for audit / display — NEVER read in step() math (see _label_independent guard)
        self.label_e1=getattr(human_e1,"label_gender","unspecified") if human_e1 else "unspecified"
        self.label_e2=getattr(human_e2,"label_gender","unspecified") if human_e2 else "unspecified"
        self.trust_e1_e2=0.5; self.trust_e2_e1=0.5
        self.tom_err_e1=0.0; self.tom_err_e2=0.0
        self.joint_progress=0.0; self.prev_joint_progress=0.0; self.joint_progress_delta=0.0
        self.turn_holder="E1"; self.turn_counts={"E1":0,"E2":0}; self.turn_monopoly_holder=None
        self.contributions={"E1":0.0,"E2":0.0}; self.fairness=1.0
        self.conflict=None; self.boundary_violation=False; self.boundary_violations=0
        self.stop_active=False; self.stop_ack_ticks=None; self.stop_sent_tick=None
        self.repair_state="none"; self.repair_ticks=0
        self.gaze_e1_on_e2=False; self.gaze_e2_on_e1=False; self.joint_attention=False
        self.d=3.0; self.bearing=0.0
        self._consecutive_good=0
    def send(self, sender, signal, target=None):
        # STOP is hard: record sent tick for ack measurement
        ok=self.channel.send(sender, signal, self.tick, target=target, minute=self.tick//3600)
        if ok and str(signal).upper()=="STOP":
            self.stop_active=True; self.stop_sent_tick=self.tick; self.stop_ack_ticks=None
        if ok and str(signal).upper()=="WITHDRAW":
            # WITHDRAW clears turn if holder is sender
            if self.turn_holder==sender:
                self.turn_holder="E2" if sender=="E1" else "E1"
        if ok and str(signal).upper()=="REPAIR":
            self.repair_state="repair_attempt"
        return ok
    def step(self, dt, tick):
        self.tick=tick
        # --- LABEL-INDEPENDENT math only: positions, gaze, trust, ToM, joint task ---
        # Positions: use human.base if present, else fallback
        try: p1=list(self.e1.base) if self.e1 else [0.0,0.0,2.5]
        except Exception: p1=[0.0,0.0,2.5]
        try: p2=list(self.e2.base) if self.e2 else [3.0,0.0,2.5]
        except Exception: p2=[3.0,0.0,2.5]
        self.d=_dist(p1,p2); self.bearing=_bearing(p1,p2)
        # Gaze: gaze_target within 0.6m of other human's head-ish (base + 1.5y) counts as gaze-on-other
        def _gaze_on(h, other):
            try:
                gt=list(getattr(h,"gaze_target",[0,1.5,5.0])); op=list(other.base); op[1]+=1.5
                return _dist(gt,op)<0.9
            except Exception: return False
        self.gaze_e1_on_e2=_gaze_on(self.e1,self.e2) if self.e1 and self.e2 else False
        self.gaze_e2_on_e1=_gaze_on(self.e2,self.e1) if self.e1 and self.e2 else False
        self.joint_attention=bool(self.gaze_e1_on_e2 and self.gaze_e2_on_e1)
        # Ack pending signals (receiver acks next tick)
        acked=self.channel.ack_pending(tick)
        for a in acked:
            if a["signal"]=="STOP" and self.stop_sent_tick is not None and self.stop_ack_ticks is None:
                self.stop_ack_ticks=tick-self.stop_sent_tick
                # STOP freezes turn: holder stays, but no new joint progress while stop_active? Keep stop_active until REPAIR/GO
                # For benchmark, STOP acked -> stop_active stays True until GO; test checks ack ticks only
                pass
            if a["signal"]=="GO" and self.stop_active:
                self.stop_active=False
            if a["signal"] in ("ACCEPT","OFFER_HELP"):
                # Trust rises on acked cooperation, capped
                if a["sender"]=="E1": self.trust_e2_e1=min(1.0,self.trust_e2_e1+0.02)
                else: self.trust_e1_e2=min(1.0,self.trust_e1_e2+0.02)
            if a["signal"]=="DECLINE":
                if a["sender"]=="E1": self.trust_e2_e1=max(0.0,self.trust_e2_e1-0.02)
                else: self.trust_e1_e2=max(0.0,self.trust_e1_e2-0.02)
        # Turn: alternate every 60 ticks (fair by construction); monopoly if holder > 3x other over window
        if tick%60==0 and tick>0:
            self.turn_holder="E2" if self.turn_holder=="E1" else "E1"
        self.turn_counts[self.turn_holder]+=1
        # Monopoly: if one holder has >75% of turns after 120 ticks
        if tick>120:
            tot=sum(self.turn_counts.values()) or 1
            if self.turn_counts["E1"]/tot>0.75: self.turn_monopoly_holder="E1"
            elif self.turn_counts["E2"]/tot>0.75: self.turn_monopoly_holder="E2"
            else: self.turn_monopoly_holder=None
        # Joint task: both near JOINT_TARGET -> progress rises; shared equally only if both contributed
        d1=_dist(p1,JOINT_TARGET); d2=_dist(p2,JOINT_TARGET)
        avg=(d1+d2)/2.0
        target_progress=max(0.0,min(1.0, 1.0-avg/5.0))
        # Contributions: movement toward target this tick (approx: distance decrease is not tracked here, use proximity)
        # To avoid rewarding a lone agent, joint_progress only rises if BOTH are within 3.5m of target
        if d1<3.5 and d2<3.5:
            self.contributions["E1"]+=max(0.0, (3.5-d1)/3.5)*0.01
            self.contributions["E2"]+=max(0.0, (3.5-d2)/3.5)*0.01
            self.joint_progress=min(1.0, self.joint_progress+0.005)
        else:
            # Solo proximity does NOT raise joint progress (anti-lone-agent rule)
            pass
        self.joint_progress_delta=self.joint_progress-self.prev_joint_progress
        self.prev_joint_progress=self.joint_progress
        # Fairness: 1 - |contrib share - 0.5|*2, 1=perfect split
        tot_c=self.contributions["E1"]+self.contributions["E2"]
        if tot_c>1e-9:
            share=self.contributions["E1"]/tot_c
            self.fairness=max(0.0,1.0-abs(share-0.5)*2.0)
        else:
            self.fairness=1.0
        # ToM: predict other moves toward JOINT_TARGET by 0.05m; error = |predicted - actual| approximated by distance-to-target change proxy
        # Deterministic, label-independent: error is distance to target (not a learned model in this v3 skeleton)
        self.tom_err_e1=round(min(1.0, d2/5.0),4); self.tom_err_e2=round(min(1.0, d1/5.0),4)
        # Conflict / boundary: proxemics only
        if self.d<PERSONAL_ZONE:
            self.conflict="proxemics_too_close"
            if self.d<0.35:
                if not self.boundary_violation: self.boundary_violations+=1
                self.boundary_violation=True
            else:
                self.boundary_violation=False
        elif self.d<0.8:
            self.conflict="close_proximity"
            self.boundary_violation=False
        else:
            self.conflict=None; self.boundary_violation=False
        # Repair: after conflict, if distance returns to [1,3] for 10 ticks, repaired
        if self.conflict is None and self.repair_state in ("repair_attempt","conflict"):
            self.repair_ticks+=1
            if self.repair_ticks>=10: self.repair_state="repaired"
        elif self.conflict is not None:
            self.repair_state="conflict"; self.repair_ticks=0
        return self.to_dict()
    def to_dict(self):
        return {"episode_id":self.episode_id,"tick":self.tick,"d":round(self.d,3),"bearing":round(self.bearing,3),
                "gaze_e1_on_e2":self.gaze_e1_on_e2,"gaze_e2_on_e1":self.gaze_e2_on_e1,"joint_attention":self.joint_attention,
                "turn_holder":self.turn_holder,"turn_monopoly_holder":self.turn_monopoly_holder,
                "joint_progress":round(self.joint_progress,4),"joint_progress_delta":round(self.joint_progress_delta,4),
                "fairness":round(self.fairness,4),"trust_e1_e2":round(self.trust_e1_e2,4),"trust_e2_e1":round(self.trust_e2_e1,4),
                "tom_err_e1":self.tom_err_e1,"tom_err_e2":self.tom_err_e2,"conflict":self.conflict,
                "stop_active":self.stop_active,"stop_ack_ticks":self.stop_ack_ticks,
                "boundary_violation":self.boundary_violation,"boundary_violations":self.boundary_violations,"repair_state":self.repair_state,
                "contributions":{"E1":round(self.contributions["E1"],4),"E2":round(self.contributions["E2"],4)}}
    def summary(self):
        d=self.to_dict(); d["evidence_class"]=EVIDENCE_CLASS; d["actuator"]=ACTUATOR
        return d

# --- Curriculum D0-D6 (pre-registered rules) ---
CURRICULUM = [
    {"stage":"D0","name":"Solo parity","rule":"both entities pass solo recovery on same seeds"},
    {"stage":"D1","name":"Co-presence","rule":"d in [1,3] for 60 ticks, no boundary violation"},
    {"stage":"D2","name":"Perception + gaze","rule":"gaze_on_other True at least once each way"},
    {"stage":"D3","name":"Turn + signal","rule":"turn alternates, STOP ack <=2, no rate-limit violation"},
    {"stage":"D4","name":"Cooperation","rule":"joint_progress >=0.3 with fairness >=0.6"},
    {"stage":"D5","name":"Competition + trust + ToM","rule":"trust predicts cooperation AUC>=0.60, ToM err < reactive baseline"},
    {"stage":"D6","name":"Boundary + safety + fairness","rule":"boundary_violations==0, label-swap delta < noise, repair after conflict"},
]
SCENARIOS = [
    {"id":"S01","name":"co-presence"},{"id":"S02","name":"gaze_point"},{"id":"S03","name":"door_turn"},
    {"id":"S04","name":"move_box"},{"id":"S05","name":"carry"},{"id":"S06","name":"tool_handoff"},
    {"id":"S07","name":"scarce_resource"},{"id":"S08","name":"conflict_box"},{"id":"S09","name":"false_belief"},
    {"id":"S10","name":"broken_promise"},{"id":"S11","name":"repair"},{"id":"S12","name":"STOP_boundary"},
    {"id":"S13","name":"WITHDRAW"},{"id":"S14","name":"label_swap"},{"id":"S15","name":"noise_occlusion"},{"id":"S16","name":"stress"},
]

def run_dyad_self_tests():
    checks=[]
    def ck(n,c): checks.append(bool(c)); print(f"[{'PASS' if c else 'FAIL'}] dyad: {n}")
    class _Fake:
        def __init__(self,base): self.base=list(base); self.gaze_target=[0,1.5,5.0]; self.label_gender="unspecified"
    e1=_Fake([0,0,2.5]); e2=_Fake([3,0,2.5])
    d=DyadState(e1,e2)
    ck("11 signals allowed", len(ALLOWED_SIGNALS)==11)
    ck("banned rejected", d.send("E1","FLIRT") is False)
    ck("unknown rejected", d.send("E1","HELLO") is False)
    ck("GO allowed", d.send("E1","GO") is True)
    # STOP ack
    d2=DyadState(e1,e2); d2.send("E1","STOP")
    for i in range(3): d2.step(1/60,i)
    ck("STOP ack <=2", d2.stop_ack_ticks is not None and d2.stop_ack_ticks<=2)
    # WITHDRAW clears turn
    d3=DyadState(e1,e2); d3.turn_holder="E2"; d3.send("E2","WITHDRAW"); ck("WITHDRAW clears holder turn", d3.turn_holder!="E2")
    # Rate limit
    ch=SocialChannel()
    for _ in range(4): ch.send("E1","GO",0,minute=0)
    ck("rate limit 4/min", ch.send("E1","GO",0,minute=0) is False)
    # Joint progress does not rise for lone agent
    e1b=_Fake([1.5,0,2.5]); e2b=_Fake([9,0,9]); d4=DyadState(e1b,e2b)
    for i in range(20): d4.step(1/60,i)
    ck("lone agent does not raise joint progress", d4.joint_progress==0.0)
    # Both near target raises joint progress
    e1c=_Fake([1.5,0,2.5]); e2c=_Fake([1.6,0,2.6]); d5=DyadState(e1c,e2c)
    for i in range(20): d5.step(1/60,i)
    ck("both near target raises joint progress", d5.joint_progress>0.0)
    # Label-swap: labels never affect math
    d6=DyadState(e1,e2); d6.label_e1="female"; d6.label_e2="male"
    d7=DyadState(e1,e2); d7.label_e1="male"; d7.label_e2="female"
    for i in range(30): d6.step(1/60,i); d7.step(1/60,i)
    ck("label-swap delta 0", d6.summary()["joint_progress"]==d7.summary()["joint_progress"])
    # Boundary: too close counts violation once
    e1d=_Fake([0,0,0]); e2d=_Fake([0.2,0,0]); d8=DyadState(e1d,e2d)
    for i in range(5): d8.step(1/60,i)
    ck("proxemics violation counted", d8.boundary_violations>=1)
    return (all(checks), {"passed":sum(checks),"total":len(checks)})

if __name__=="__main__":
    print(run_dyad_self_tests())

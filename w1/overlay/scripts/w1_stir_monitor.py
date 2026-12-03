"""Measure small reciprocal stirring from physical motion and real contacts."""
import numpy as np


class StirMonitor:
    def __init__(self, minimum_motion_s=2.0, minimum_food_motion_m=.005, stroke_m=.008,
                 minimum_moved_foods=None):
        self.minimum_motion_s=float(minimum_motion_s)
        self.minimum_food_motion_m=float(minimum_food_motion_m)
        self.stroke_m=float(stroke_m)
        if minimum_moved_foods is not None and (not isinstance(minimum_moved_foods,int) or minimum_moved_foods<1):
            raise ValueError('minimum_moved_foods must be a positive integer')
        self.minimum_moved_foods=minimum_moved_foods
        self.reset()

    def reset(self):
        self.active=False;self.motion_s=0.;self.contact_s=0.;self.contact_steps=0
        self.reversals=0;self.peak_food_motion=0.;self.contacted=set()
        self.previous=None;self.anchor=None;self.extreme=None;self.direction=0
        self.axis=None;self.initial_foods={};self.path_m=0.
        self.time_since_contact=float('inf')
        self.peak_planar_food_motion={}

    def begin(self, axis, foods):
        self.reset();self.active=True
        axis=np.asarray(axis,dtype=float)[:2];self.axis=axis/np.linalg.norm(axis)
        self.initial_foods={k:np.asarray(v,dtype=float).copy() for k,v in foods.items()}
        self.peak_planar_food_motion=dict.fromkeys(self.initial_foods,0.)

    def observe(self, dt, tool_xy, inside_pan, contacted_foods, foods):
        if not self.active:return
        point=np.asarray(tool_xy,dtype=float)[:2]
        if self.previous is None:self.previous=point.copy()
        distance=float(np.linalg.norm(point-self.previous));self.previous=point.copy()
        if not inside_pan:
            self.anchor=None;self.extreme=None;self.direction=0
            if self.minimum_moved_foods is not None:self.time_since_contact=float('inf')
            return
        contacts=set(contacted_foods)&set(self.initial_foods)
        self.time_since_contact+=dt
        if contacts:
            self.contacted.update(contacts);self.contact_s+=dt;self.contact_steps+=1
            self.time_since_contact=0.
        # Count actual in-pan motion after contact, never stationary waiting.
        if self.contacted and self.time_since_contact<=.5 and distance/dt>.003:
            self.motion_s+=dt;self.path_m+=distance
            if self.minimum_moved_foods is not None:
                for name, initial in self.initial_foods.items():
                    displacement=float(np.linalg.norm(np.asarray(foods[name])[:2]-initial[:2]))
                    self.peak_planar_food_motion[name]=max(self.peak_planar_food_motion[name],displacement)
        for name in self.contacted:
            self.peak_food_motion=max(self.peak_food_motion,float(np.linalg.norm(np.asarray(foods[name])-self.initial_foods[name])))
        coordinate=float(point@self.axis)
        if self.anchor is None:self.anchor=self.extreme=coordinate
        if self.direction==0:
            if abs(coordinate-self.anchor)>=self.stroke_m:
                self.direction=1 if coordinate>self.anchor else -1;self.extreme=coordinate
        elif self.direction*(coordinate-self.extreme)>=0:self.extreme=coordinate
        elif self.direction*(coordinate-self.extreme)<=-self.stroke_m:
            self.reversals+=1;self.direction*=-1;self.extreme=coordinate

    @property
    def moved_foods(self):
        return sorted(name for name,distance in self.peak_planar_food_motion.items()
                      if distance>=self.minimum_food_motion_m)

    @property
    def success(self):
        moved_enough=(self.peak_food_motion>=self.minimum_food_motion_m if self.minimum_moved_foods is None
                      else len(self.moved_foods)>=self.minimum_moved_foods)
        return bool(self.motion_s+1e-9>=self.minimum_motion_s and self.contact_steps>=2
                    and self.reversals>=1 and moved_enough)

    def report(self):
        result={'success':self.success,'motion_duration_s':self.motion_s,'contact_duration_s':self.contact_s,
                'contact_steps':self.contact_steps,'direction_reversals':self.reversals,
                'maximum_food_displacement_m':self.peak_food_motion,'contacted_foods':sorted(self.contacted),
                'tool_planar_path_m':self.path_m,'minimum_motion_duration_s':self.minimum_motion_s,
                'minimum_food_displacement_m':self.minimum_food_motion_m,
                'minimum_stroke_m':self.stroke_m,
                'duration_definition':'Measured in-pan tool motion after first food contact; stationary waits excluded.'}
        if self.minimum_moved_foods is not None:
            result.update(minimum_moved_foods=self.minimum_moved_foods,moved_foods=self.moved_foods,
                          peak_planar_food_motion_m=self.peak_planar_food_motion.copy(),
                          pre_stir_food_positions_m={name:pos.tolist() for name,pos in self.initial_foods.items()},
                          planar_motion_definition='Peak XY displacement from pre-stir position while the spatula moves in the pan within 0.5 s of food contact; includes food-to-food pushes.')
        return result

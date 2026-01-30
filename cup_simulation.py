"""
C-UAS (Counter-Unmanned Aircraft System) Stadium Defense Simulation

Models:
- Stadium environment with 5 UAVs flying counter-clockwise patrol pattern
- Each UAV has front and back radar with visible arcs
- Intruder drones spawn at 10-60 kts (1-5 at any time)
- Radar illumination detection and interception logic
- C-UAS nets intruders and returns to base
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum


class UAVState(Enum):
    PATROLLING = "patrolling"
    INTERCEPTING = "intercepting"
    RETURNING_TO_BASE = "returning_to_base"
    RESUMING_PATROL = "resuming_patrol"


class IntruderState(Enum):
    INBOUND = "inbound"
    DETECTED = "detected"
    CAPTURED = "captured"
    ESCAPED = "escaped"


@dataclass
class Vector2D:
    x: float
    y: float
    
    def __add__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x + other.x, self.y + other.y)
    
    def __sub__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x - other.x, self.y - other.y)
    
    def __mul__(self, scalar: float) -> 'Vector2D':
        return Vector2D(self.x * scalar, self.y * scalar)
    
    def magnitude(self) -> float:
        return math.sqrt(self.x ** 2 + self.y ** 2)
    
    def normalize(self) -> 'Vector2D':
        mag = self.magnitude()
        if mag == 0:
            return Vector2D(0, 0)
        return Vector2D(self.x / mag, self.y / mag)
    
    def angle(self) -> float:
        """Returns angle in radians from positive x-axis"""
        return math.atan2(self.y, self.x)
    
    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass
class RadarArc:
    """Represents a radar arc with direction and range"""
    direction: float  # Angle in radians (relative to UAV heading)
    arc_width: float  # Total arc width in radians
    range: float  # Detection range in meters
    
    def is_target_in_arc(self, uav_pos: Vector2D, uav_heading: float, 
                          target_pos: Vector2D) -> bool:
        """Check if target is within this radar arc"""
        to_target = target_pos - uav_pos
        distance = to_target.magnitude()
        
        if distance > self.range or distance < 1:
            return False
        
        # Calculate angle to target relative to UAV heading
        target_angle = to_target.angle()
        radar_center = uav_heading + self.direction
        
        # Normalize angle difference to [-pi, pi]
        angle_diff = target_angle - radar_center
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi
        
        return abs(angle_diff) <= self.arc_width / 2


@dataclass
class PatrolUAV:
    """Counter-UAS patrol drone"""
    id: int
    position: Vector2D
    heading: float  # Radians, 0 = East, counter-clockwise positive
    speed: float  # meters per second
    base_speed: float = 15.0  # Base speed when not slowed
    state: UAVState = UAVState.PATROLLING
    
    # Patrol parameters
    patrol_angle: float = 0.0  # Current angle on patrol circle
    patrol_radius: float = 1000.0  # meters from stadium center (1km)
    patrol_center: Vector2D = field(default_factory=lambda: Vector2D(0, 0))
    
    # Radar configuration - 3 radars equiangular (120° apart), 750m range, 90° arc each
    # Forward: 0°, Left-rear: +120°, Right-rear: -120° (relative to heading)
    front_radar: RadarArc = field(default_factory=lambda: RadarArc(0, math.radians(90), 750))
    left_rear_radar: RadarArc = field(default_factory=lambda: RadarArc(math.radians(120), math.radians(90), 750))
    right_rear_radar: RadarArc = field(default_factory=lambda: RadarArc(math.radians(-120), math.radians(90), 750))
    
    # Interception target
    target_intruder_id: Optional[int] = None
    intercept_position: Optional[Vector2D] = None
    
    # Base position for return after capture
    base_position: Vector2D = field(default_factory=lambda: Vector2D(1500, 1500))
    
    # Captured intruder (for visual)
    has_captured: bool = False
    
    # Turn rate limiting: 3x standard turn rate (standard = 3 deg/s)
    # 3 * 3 = 9 degrees per second max
    max_turn_rate: float = math.radians(9)  # radians per second
    
    # Track if friendly is in radar FOV (for speed reduction)
    friendly_in_radar: bool = False
    
    def get_radar_arcs_world(self) -> List[dict]:
        """Get radar arc data in world coordinates for visualization"""
        arcs = []
        radars = [
            (self.front_radar, 'front'),
            (self.left_rear_radar, 'left_rear'),
            (self.right_rear_radar, 'right_rear')
        ]
        for radar, name in radars:
            arc_center_angle = self.heading + radar.direction
            arcs.append({
                'name': name,
                'center_x': self.position.x,
                'center_y': self.position.y,
                'radius': radar.range,
                'start_angle': arc_center_angle - radar.arc_width / 2,
                'end_angle': arc_center_angle + radar.arc_width / 2
            })
        return arcs
    
    def detect_intruder(self, intruder_pos: Vector2D) -> bool:
        """Check if intruder is detected by any radar"""
        return (self.front_radar.is_target_in_arc(self.position, self.heading, intruder_pos) or
                self.left_rear_radar.is_target_in_arc(self.position, self.heading, intruder_pos) or
                self.right_rear_radar.is_target_in_arc(self.position, self.heading, intruder_pos))
    
    def detect_intruder_by_radar(self, intruder_pos: Vector2D) -> str:
        """Return which radar detected the intruder: 'front', 'left_rear', 'right_rear', or 'none'"""
        if self.front_radar.is_target_in_arc(self.position, self.heading, intruder_pos):
            return 'front'
        elif self.left_rear_radar.is_target_in_arc(self.position, self.heading, intruder_pos):
            return 'left_rear'
        elif self.right_rear_radar.is_target_in_arc(self.position, self.heading, intruder_pos):
            return 'right_rear'
        return 'none'
    
    def detect_friendly(self, friendly_pos: Vector2D) -> bool:
        """Check if a friendly UAV is detected by FRONT radar only"""
        return self.front_radar.is_target_in_arc(self.position, self.heading, friendly_pos)
    
    def apply_turn_rate_limit(self, desired_heading: float, dt: float) -> float:
        """Limit heading change to max turn rate, returns new heading"""
        # Normalize angle difference to [-pi, pi]
        angle_diff = desired_heading - self.heading
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi
        
        # Limit turn rate
        max_turn = self.max_turn_rate * dt
        if abs(angle_diff) <= max_turn:
            return desired_heading
        elif angle_diff > 0:
            return self.heading + max_turn
        else:
            return self.heading - max_turn
    
    def get_effective_speed(self, base_speed: float, is_assigned: bool = False) -> float:
        """Get speed: fast if assigned, slow if friendly in front, else default
        
        Speed priority:
        1. If assigned (intercepting) -> 50% faster
        2. If friendly in front radar -> 50% slower  
        3. Otherwise -> default speed
        """
        if is_assigned:
            return base_speed * 1.5
        if self.friendly_in_radar:
            return base_speed * 0.5
        return base_speed


@dataclass 
class IntruderDrone:
    """Hostile intruder drone"""
    id: int
    position: Vector2D
    velocity: Vector2D  # Direction and speed combined
    speed_kts: float  # Speed in knots for display
    state: IntruderState = IntruderState.INBOUND
    target_position: Vector2D = field(default_factory=lambda: Vector2D(0, 0))  # Stadium center
    detected_by: List[int] = field(default_factory=list)  # UAV IDs that detect this intruder
    illuminated: bool = False
    
    def update_illumination(self, detecting_uavs: List[int]):
        """Update which UAVs are detecting this intruder"""
        self.detected_by = detecting_uavs
        self.illuminated = len(detecting_uavs) > 0


class StadiumDefenseSimulation:
    """Main simulation controller for stadium C-UAS defense
    
    Realistic scaling:
    - Inner zone (stadium): 200m radius (playing field + stands)
    - Outer zone (populated): 500m radius (parking, access roads, crowds)
    - Patrol orbit: 1km radius
    - Engagement zone: 2km radius
    - All units in meters, display in km
    """
    
    # Conversion: 1 knot = 0.514444 m/s
    KTS_TO_MS = 0.514444
    
    def __init__(self):
        # Stadium configuration (meters) - realistic stadium scale
        self.stadium_center = Vector2D(0, 0)
        self.inner_radius = 200  # Inner protected zone (stadium itself)
        self.outer_radius = 500  # Outer populated zone (surrounds, parking, crowds)
        self.stadium_radius = self.outer_radius  # For overflight avoidance, use outer
        self.patrol_radius = 1000  # 1km patrol orbit
        
        # Base position (outside patrol pattern)
        self.base_position = Vector2D(1500, 1500)  # 1.5km out
        
        # Simulation bounds
        self.bounds = 2500  # 2.5km from center (engagement zone)
        
        # UAV configuration - realistic speeds
        self.num_patrol_uavs = 5
        self.patrol_speed = 25  # m/s (~49 knots) - typical small UAV cruise
        self.intercept_speed = 25 * 1.5  # 50% faster for intercept (~73 knots)
        self.return_speed = 30  # m/s
        
        # Intruder configuration
        self.min_intruders = 1
        self.max_intruders = 5
        self.intruder_speed_range = (10, 60)  # knots
        self.spawn_interval = 5.0  # seconds between spawn checks
        self.spawn_probability = 0.25  # Probability of spawning when checked
        
        # Capture distance
        self.capture_distance = 30  # meters - net deployment range
        
        # Delta-V threshold for reassignment (m/s)
        # If required delta-v exceeds this, consider reassignment
        self.max_delta_v = 40  # m/s - maximum reasonable velocity change
        
        # Initialize entities
        self.patrol_uavs: List[PatrolUAV] = []
        self.intruders: List[IntruderDrone] = []
        self.next_intruder_id = 1
        
        # Timing
        self.time = 0.0
        self.last_spawn_check = 0.0
        
        # Statistics
        self.total_intruders_spawned = 0
        self.total_intruders_captured = 0
        self.total_intruders_escaped = 0
        
        self._initialize_patrol_uavs()
    
    def _initialize_patrol_uavs(self):
        """Place UAVs evenly around patrol circle"""
        self.patrol_uavs = []
        angle_spacing = 2 * math.pi / self.num_patrol_uavs
        
        for i in range(self.num_patrol_uavs):
            angle = i * angle_spacing
            x = self.stadium_center.x + self.patrol_radius * math.cos(angle)
            y = self.stadium_center.y + self.patrol_radius * math.sin(angle)
            
            # Heading is tangent to circle, counter-clockwise
            heading = angle + math.pi / 2
            
            uav = PatrolUAV(
                id=i,
                position=Vector2D(x, y),
                heading=heading,
                speed=self.patrol_speed,
                patrol_angle=angle,
                patrol_radius=self.patrol_radius,
                patrol_center=self.stadium_center,
                base_position=self.base_position
            )
            self.patrol_uavs.append(uav)
    
    def _spawn_intruder(self):
        """Spawn a new intruder from outside the bounds"""
        # Random spawn angle
        spawn_angle = random.uniform(0, 2 * math.pi)
        spawn_distance = self.bounds + 50  # Start outside bounds
        
        spawn_x = self.stadium_center.x + spawn_distance * math.cos(spawn_angle)
        spawn_y = self.stadium_center.y + spawn_distance * math.sin(spawn_angle)
        
        # Random speed between 10-60 knots
        speed_kts = random.uniform(*self.intruder_speed_range)
        speed_ms = speed_kts * self.KTS_TO_MS
        
        # Direction toward stadium center (with some randomness)
        to_center = self.stadium_center - Vector2D(spawn_x, spawn_y)
        to_center = to_center.normalize()
        
        # Add slight angle variation
        angle_variation = random.uniform(-0.3, 0.3)
        cos_v, sin_v = math.cos(angle_variation), math.sin(angle_variation)
        varied_dir = Vector2D(
            to_center.x * cos_v - to_center.y * sin_v,
            to_center.x * sin_v + to_center.y * cos_v
        )
        
        velocity = varied_dir * speed_ms
        
        intruder = IntruderDrone(
            id=self.next_intruder_id,
            position=Vector2D(spawn_x, spawn_y),
            velocity=velocity,
            speed_kts=speed_kts,
            target_position=self.stadium_center
        )
        
        self.intruders.append(intruder)
        self.next_intruder_id += 1
        self.total_intruders_spawned += 1
    
    def _is_inside_protected_zone(self, pos: Vector2D) -> bool:
        """Check if a position is inside the protected stadium zone (outer radius)"""
        distance = (pos - self.stadium_center).magnitude()
        return distance < self.stadium_radius
    
    def _path_crosses_stadium(self, start: Vector2D, end: Vector2D) -> bool:
        """Check if a straight line path from start to end crosses the protected stadium zone"""
        # If starting inside, we definitely need to handle it
        if self._is_inside_protected_zone(start):
            return True
            
        # Use line-circle intersection test
        # Vector from start to end
        d = end - start
        # Vector from start to stadium center
        f = start - self.stadium_center
        
        a = d.x * d.x + d.y * d.y
        b = 2 * (f.x * d.x + f.y * d.y)
        c = f.x * f.x + f.y * f.y - self.stadium_radius * self.stadium_radius
        
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0 or a < 0.001:
            return False
        
        discriminant = math.sqrt(discriminant)
        t1 = (-b - discriminant) / (2 * a)
        t2 = (-b + discriminant) / (2 * a)
        
        # Check if intersection is within the line segment [0, 1]
        return (0 < t1 < 1) or (0 < t2 < 1)
    
    def _get_exit_waypoint_from_protected_zone(self, pos: Vector2D) -> Vector2D:
        """Get waypoint to exit protected zone in a counter-clockwise direction
        
        When inside the protected zone, exit radially outward but angled
        slightly counter-clockwise to maintain patrol direction consistency.
        """
        to_pos = pos - self.stadium_center
        current_angle = to_pos.angle()
        
        # Exit at a slight counter-clockwise angle (15 degrees)
        exit_angle = current_angle + math.radians(15)
        
        # Place exit waypoint just outside the protected zone (on patrol radius)
        exit_waypoint = Vector2D(
            self.stadium_center.x + self.patrol_radius * math.cos(exit_angle),
            self.stadium_center.y + self.patrol_radius * math.sin(exit_angle)
        )
        return exit_waypoint
    
    def _get_safe_waypoint_around_stadium(self, start: Vector2D, end: Vector2D) -> Vector2D:
        """Get a waypoint to navigate around the stadium (counter-clockwise)
        
        If inside protected zone, exit first. Otherwise route around.
        """
        # If inside protected zone, priority is to exit
        if self._is_inside_protected_zone(start):
            return self._get_exit_waypoint_from_protected_zone(start)
        
        # Find the point on patrol circle that allows going around
        to_start = start - self.stadium_center
        
        start_angle = to_start.angle()
        
        # Go counter-clockwise around - pick a point 45 degrees counter-clockwise from start angle
        waypoint_angle = start_angle + math.radians(45)
        
        # Place waypoint on patrol radius (outside stadium)
        waypoint = Vector2D(
            self.stadium_center.x + self.patrol_radius * math.cos(waypoint_angle),
            self.stadium_center.y + self.patrol_radius * math.sin(waypoint_angle)
        )
        return waypoint
    
    def _select_interceptor(self, intruder: 'IntruderDrone', detecting_uav_ids: List[int], 
                            radar_types: dict) -> Optional[PatrolUAV]:
        """Select best UAV to intercept based on detection type and overflight avoidance
        
        Priority:
        1. If front radar detected -> detecting UAV intercepts
        2. If rear radar (left_rear or right_rear) detected -> next counter-clockwise UAV intercepts
        3. Prefer intercepts that don't require stadium overflight
        """
        if not detecting_uav_ids:
            return None
        
        # Find detecting UAVs with front radar priority
        # Rear includes both left_rear and right_rear
        front_detectors = [uid for uid in detecting_uav_ids if radar_types.get(uid) == 'front']
        rear_detectors = [uid for uid in detecting_uav_ids if radar_types.get(uid) in ['left_rear', 'right_rear']]
        
        candidates = []
        
        # Priority 1: Front radar detector intercepts directly
        for uid in front_detectors:
            uav = next((u for u in self.patrol_uavs if u.id == uid), None)
            if uav and uav.state == UAVState.PATROLLING:
                crosses = self._path_crosses_stadium(uav.position, intruder.position)
                candidates.append((uav, 'front', crosses))
        
        # Priority 2: For rear detection, next counter-clockwise UAV
        for uid in rear_detectors:
            next_uav = self._get_ccw_next_uav(uid)
            if next_uav and next_uav.state == UAVState.PATROLLING:
                crosses = self._path_crosses_stadium(next_uav.position, intruder.position)
                candidates.append((next_uav, 'rear', crosses))
        
        if not candidates:
            # Fallback: any available UAV
            for uav in self.patrol_uavs:
                if uav.state == UAVState.PATROLLING:
                    crosses = self._path_crosses_stadium(uav.position, intruder.position)
                    candidates.append((uav, 'fallback', crosses))
        
        if not candidates:
            return None
        
        # Sort: prefer non-overflight, then front radar, then rear radar
        def score(c):
            uav, detect_type, crosses = c
            overflight_penalty = 100 if crosses else 0
            type_priority = 0 if detect_type == 'front' else (1 if detect_type == 'rear' else 2)
            return overflight_penalty + type_priority
        
        candidates.sort(key=score)
        return candidates[0][0]
    
    def _get_ccw_next_uav(self, detecting_uav_id: int) -> Optional[PatrolUAV]:
        """Get the next UAV in COUNTER-CLOCKWISE direction that is available for intercept"""
        # Sort UAVs by patrol angle
        available_uavs = [uav for uav in self.patrol_uavs 
                         if uav.state == UAVState.PATROLLING and uav.id != detecting_uav_id]
        
        if not available_uavs:
            return None
        
        detecting_uav = next((u for u in self.patrol_uavs if u.id == detecting_uav_id), None)
        if not detecting_uav:
            return available_uavs[0]
        
        # Find next UAV COUNTER-CLOCKWISE (increasing angle in counter-clockwise system)
        detecting_angle = detecting_uav.patrol_angle
        
        # Sort by counter-clockwise distance from detecting UAV
        def counter_clockwise_distance(uav):
            diff = uav.patrol_angle - detecting_angle
            if diff < 0:
                diff += 2 * math.pi
            return diff
        
        available_uavs.sort(key=counter_clockwise_distance)
        return available_uavs[0] if available_uavs else None
    
    def _calculate_intercept_point(self, uav: PatrolUAV, intruder: IntruderDrone) -> Vector2D:
        """Calculate optimal intercept point for UAV to catch intruder"""
        # Simple pursuit - aim slightly ahead of intruder
        intruder_speed = intruder.velocity.magnitude()
        if intruder_speed < 0.1:
            return intruder.position
        
        # Estimate time to intercept
        distance = (intruder.position - uav.position).magnitude()
        relative_speed = self.intercept_speed + intruder_speed * 0.5
        time_estimate = distance / relative_speed if relative_speed > 0 else 0
        
        # Predict intruder position
        predicted_pos = intruder.position + intruder.velocity * time_estimate * 0.7
        return predicted_pos
    
    def _calculate_delta_v(self, uav: PatrolUAV, intruder: IntruderDrone) -> float:
        """Calculate required delta-v for intercept
        
        Returns the velocity change magnitude required to intercept.
        High delta-v indicates difficult/impossible intercept.
        """
        # Current UAV velocity vector (based on heading and speed)
        current_speed = uav.get_effective_speed(self.patrol_speed, is_assigned=False)
        current_vel = Vector2D(
            current_speed * math.cos(uav.heading),
            current_speed * math.sin(uav.heading)
        )
        
        # Calculate intercept point
        intercept_pt = self._calculate_intercept_point(uav, intruder)
        
        # Required velocity to reach intercept point
        to_intercept = intercept_pt - uav.position
        distance = to_intercept.magnitude()
        
        if distance < 1:
            return 0  # Already there
        
        # Time to intercept at max speed
        time_to_intercept = distance / self.intercept_speed
        if time_to_intercept < 0.1:
            time_to_intercept = 0.1
        
        # Required velocity vector
        required_vel = to_intercept * (1.0 / time_to_intercept)
        
        # Delta-v is the difference
        delta_v = required_vel - current_vel
        return delta_v.magnitude()
    
    def _check_reassignment_needed(self, uav: PatrolUAV, intruder: IntruderDrone) -> bool:
        """Check if current assignment needs reassignment due to high delta-v"""
        delta_v = self._calculate_delta_v(uav, intruder)
        return delta_v > self.max_delta_v
    
    def _find_better_interceptor(self, intruder: IntruderDrone, 
                                  current_uav: PatrolUAV) -> Optional[PatrolUAV]:
        """Find a better interceptor with lower delta-v requirement"""
        current_dv = self._calculate_delta_v(current_uav, intruder)
        best_uav = None
        best_dv = current_dv
        
        for uav in self.patrol_uavs:
            if uav.id == current_uav.id:
                continue
            if uav.state != UAVState.PATROLLING:
                continue
            
            dv = self._calculate_delta_v(uav, intruder)
            # Must be significantly better (at least 20% improvement)
            if dv < best_dv * 0.8:
                # Check overflight
                crosses = self._path_crosses_stadium(uav.position, intruder.position)
                if not crosses or best_uav is None:
                    best_dv = dv
                    best_uav = uav
        
        return best_uav
    
    def _update_patrol(self, uav: PatrolUAV, dt: float):
        """Update UAV on patrol pattern"""
        # Get effective speed (slow if friendly in front, else default)
        effective_speed = uav.get_effective_speed(self.patrol_speed, is_assigned=False)
        
        # Move counter-clockwise around patrol circle
        angular_speed = effective_speed / uav.patrol_radius
        uav.patrol_angle += angular_speed * dt
        
        if uav.patrol_angle > 2 * math.pi:
            uav.patrol_angle -= 2 * math.pi
        
        # Update position on circle
        uav.position.x = uav.patrol_center.x + uav.patrol_radius * math.cos(uav.patrol_angle)
        uav.position.y = uav.patrol_center.y + uav.patrol_radius * math.sin(uav.patrol_angle)
        
        # Desired heading tangent to circle (counter-clockwise)
        desired_heading = uav.patrol_angle + math.pi / 2
        
        # Apply turn rate limiting
        uav.heading = uav.apply_turn_rate_limit(desired_heading, dt)
    
    def _update_intercept(self, uav: PatrolUAV, dt: float):
        """Update UAV during interception"""
        if uav.target_intruder_id is None:
            uav.state = UAVState.RESUMING_PATROL
            return
        
        # Find target intruder
        target = next((i for i in self.intruders if i.id == uav.target_intruder_id), None)
        
        if target is None or target.state in [IntruderState.CAPTURED, IntruderState.ESCAPED]:
            uav.target_intruder_id = None
            uav.state = UAVState.RESUMING_PATROL
            return
        
        # Update intercept point
        uav.intercept_position = self._calculate_intercept_point(uav, target)
        
        # Check if we should avoid the protected zone
        # Only enter protected zone if this UAV is the closest to the intruder
        # (excluding returning drones)
        should_avoid_zone = False
        if self._path_crosses_stadium(uav.position, uav.intercept_position):
            # Check if we're the closest intercepting UAV to this target
            my_distance = (uav.position - target.position).magnitude()
            for other_uav in self.patrol_uavs:
                if other_uav.id == uav.id:
                    continue
                # Exclude returning drones from comparison
                if other_uav.state == UAVState.RETURNING_TO_BASE:
                    continue
                other_distance = (other_uav.position - target.position).magnitude()
                if other_distance < my_distance:
                    # Another non-returning UAV is closer, we should avoid the zone
                    should_avoid_zone = True
                    break
        
        # Determine actual target position
        if should_avoid_zone and not self._is_inside_protected_zone(uav.position):
            # Navigate around the protected zone instead
            actual_target = self._get_safe_waypoint_around_stadium(uav.position, uav.intercept_position)
        else:
            actual_target = uav.intercept_position
        
        # Move toward target
        to_target = actual_target - uav.position
        distance = to_target.magnitude()
        
        # Check capture using distance to actual intruder
        to_intruder = target.position - uav.position
        if to_intruder.magnitude() < self.capture_distance:
            # Capture!
            target.state = IntruderState.CAPTURED
            uav.has_captured = True
            uav.state = UAVState.RETURNING_TO_BASE
            self.total_intruders_captured += 1
            return
        
        # Calculate desired heading toward target (may be waypoint or intercept point)
        desired_heading = to_target.normalize().angle()
        
        # Apply turn rate limiting
        uav.heading = uav.apply_turn_rate_limit(desired_heading, dt)
        
        # Get effective speed - FAST when assigned to intercept
        effective_speed = uav.get_effective_speed(self.intercept_speed, is_assigned=True)
        
        # Move in current heading direction (with turn rate limit applied)
        move_direction = Vector2D(math.cos(uav.heading), math.sin(uav.heading))
        uav.position = uav.position + move_direction * effective_speed * dt
    
    def _update_return_to_base(self, uav: PatrolUAV, dt: float):
        """Update UAV returning to base after capture - avoids stadium overflight
        
        Priority:
        1. If inside protected zone -> exit counter-clockwise first
        2. If path to base crosses stadium -> navigate around
        3. Otherwise -> go directly to base
        """
        # Priority 1: If inside protected zone, exit first
        if self._is_inside_protected_zone(uav.position):
            target = self._get_exit_waypoint_from_protected_zone(uav.position)
        # Priority 2: Check if direct path to base crosses stadium
        elif self._path_crosses_stadium(uav.position, uav.base_position):
            # Navigate around stadium - go to waypoint on patrol circle
            target = self._get_safe_waypoint_around_stadium(uav.position, uav.base_position)
        else:
            # Priority 3: Direct to base
            target = uav.base_position
        
        to_target = target - uav.position
        distance = to_target.magnitude()
        
        # Check if arrived at final destination (base)
        to_base = uav.base_position - uav.position
        if to_base.magnitude() < 30:  # Arrived at base
            # "Drop off" captured intruder and resume patrol
            uav.has_captured = False
            uav.state = UAVState.RESUMING_PATROL
            return
        
        # Calculate desired heading toward target (waypoint or base)
        desired_heading = to_target.normalize().angle()
        
        # Apply turn rate limiting
        uav.heading = uav.apply_turn_rate_limit(desired_heading, dt)
        
        # Get effective speed (default, not assigned)
        effective_speed = uav.get_effective_speed(self.return_speed, is_assigned=False)
        
        # Move in current heading direction
        move_direction = Vector2D(math.cos(uav.heading), math.sin(uav.heading))
        uav.position = uav.position + move_direction * effective_speed * dt
    
    def _update_resume_patrol(self, uav: PatrolUAV, dt: float):
        """Update UAV returning to patrol pattern - uses HIGH speed"""
        # Calculate nearest point on patrol circle
        to_center = uav.position - uav.patrol_center
        current_angle = to_center.angle()
        
        target_x = uav.patrol_center.x + uav.patrol_radius * math.cos(current_angle)
        target_y = uav.patrol_center.y + uav.patrol_radius * math.sin(current_angle)
        target = Vector2D(target_x, target_y)
        
        to_target = target - uav.position
        distance = to_target.magnitude()
        
        if distance < 5:  # Close enough to patrol circle
            uav.patrol_angle = current_angle
            uav.state = UAVState.PATROLLING
            uav.target_intruder_id = None
            return
        
        # Calculate desired heading toward patrol circle
        desired_heading = to_target.normalize().angle()
        
        # Apply turn rate limiting
        uav.heading = uav.apply_turn_rate_limit(desired_heading, dt)
        
        # HIGH speed when resuming patrol (is_assigned=True gives 50% boost)
        effective_speed = uav.get_effective_speed(self.intercept_speed, is_assigned=True)
        
        # Move in current heading direction
        move_direction = Vector2D(math.cos(uav.heading), math.sin(uav.heading))
        uav.position = uav.position + move_direction * effective_speed * dt
    
    def _calculate_time_to_protected_zone(self, intruder: IntruderDrone) -> float:
        """Calculate time for intruder to reach the protected zone boundary
        
        Uses intruder's current position and velocity to estimate arrival time.
        Lower time = higher threat priority.
        """
        # Distance from intruder to protected zone edge
        distance_to_center = (intruder.position - self.stadium_center).magnitude()
        distance_to_zone = distance_to_center - self.stadium_radius
        
        if distance_to_zone <= 0:
            return 0  # Already inside - highest priority
        
        # Calculate velocity component toward stadium center
        to_center = self.stadium_center - intruder.position
        to_center_normalized = to_center.normalize()
        
        # Dot product gives velocity component toward center
        speed_toward_center = (intruder.velocity.x * to_center_normalized.x + 
                               intruder.velocity.y * to_center_normalized.y)
        
        if speed_toward_center <= 0:
            # Moving away from stadium - low priority
            return float('inf')
        
        # Time = distance / speed
        time_to_zone = distance_to_zone / speed_toward_center
        return time_to_zone
    
    def _update_intruder(self, intruder: IntruderDrone, dt: float):
        """Update intruder drone position"""
        if intruder.state in [IntruderState.CAPTURED, IntruderState.ESCAPED]:
            return
        
        # Move toward target
        intruder.position = intruder.position + intruder.velocity * dt
        
        # Check if reached stadium (escaped)
        to_stadium = (intruder.position - self.stadium_center).magnitude()
        if to_stadium < self.stadium_radius:
            intruder.state = IntruderState.ESCAPED
            self.total_intruders_escaped += 1
            return
        
        # Check if left bounds (also escaped/lost)
        if abs(intruder.position.x) > self.bounds + 100 or abs(intruder.position.y) > self.bounds + 100:
            intruder.state = IntruderState.ESCAPED
    
    def update(self, dt: float):
        """Main simulation update"""
        self.time += dt
        
        # Spawn check
        if self.time - self.last_spawn_check >= self.spawn_interval:
            self.last_spawn_check = self.time
            active_intruders = len([i for i in self.intruders 
                                   if i.state in [IntruderState.INBOUND, IntruderState.DETECTED]])
            
            if active_intruders < self.max_intruders:
                if active_intruders < self.min_intruders or random.random() < self.spawn_probability:
                    self._spawn_intruder()
        
        # Update intruder positions
        for intruder in self.intruders:
            self._update_intruder(intruder, dt)
        
        # Check for friendlies in radar FOV (for speed reduction)
        for uav in self.patrol_uavs:
            uav.friendly_in_radar = False
            for other_uav in self.patrol_uavs:
                if other_uav.id != uav.id and uav.detect_friendly(other_uav.position):
                    uav.friendly_in_radar = True
                    break
        
        # Update UAV positions based on state
        for uav in self.patrol_uavs:
            if uav.state == UAVState.PATROLLING:
                self._update_patrol(uav, dt)
            elif uav.state == UAVState.INTERCEPTING:
                # Check if reassignment is needed due to high delta-v
                if uav.target_intruder_id is not None:
                    target = next((i for i in self.intruders if i.id == uav.target_intruder_id), None)
                    if target and self._check_reassignment_needed(uav, target):
                        # Try to find better interceptor
                        better = self._find_better_interceptor(target, uav)
                        if better:
                            # Reassign
                            uav.state = UAVState.RESUMING_PATROL
                            uav.target_intruder_id = None
                            better.state = UAVState.INTERCEPTING
                            better.target_intruder_id = target.id
                self._update_intercept(uav, dt)
            elif uav.state == UAVState.RETURNING_TO_BASE:
                self._update_return_to_base(uav, dt)
            elif uav.state == UAVState.RESUMING_PATROL:
                self._update_resume_patrol(uav, dt)
        
        # Collect all detected intruders and calculate time-to-reach for prioritization
        detected_intruders = []
        for intruder in self.intruders:
            if intruder.state not in [IntruderState.INBOUND, IntruderState.DETECTED]:
                continue
            
            # Check which UAVs detect this intruder and by which radar
            detecting_uavs = []
            radar_types = {}  # uav_id -> 'front' or 'rear'
            for uav in self.patrol_uavs:
                radar_type = uav.detect_intruder_by_radar(intruder.position)
                if radar_type != 'none':
                    detecting_uavs.append(uav.id)
                    radar_types[uav.id] = radar_type
            
            intruder.update_illumination(detecting_uavs)
            
            if intruder.illuminated:
                intruder.state = IntruderState.DETECTED
                
                # Calculate time to reach protected zone
                time_to_zone = self._calculate_time_to_protected_zone(intruder)
                detected_intruders.append((intruder, detecting_uavs, radar_types, time_to_zone))
        
        # Sort by time to reach protected zone (most urgent first)
        detected_intruders.sort(key=lambda x: x[3])
        
        # Reassign interceptors to prioritize soonest-arriving intruders
        # First, build a map of current assignments and their priority
        current_assignments = {}  # uav_id -> (intruder_id, time_to_zone)
        for uav in self.patrol_uavs:
            if uav.state == UAVState.INTERCEPTING and uav.target_intruder_id is not None:
                target_intruder = next((i for i in self.intruders if i.id == uav.target_intruder_id), None)
                if target_intruder:
                    time_to_zone = self._calculate_time_to_protected_zone(target_intruder)
                    current_assignments[uav.id] = (uav.target_intruder_id, time_to_zone)
        
        # Process intruders in priority order (soonest first)
        for intruder, detecting_uavs, radar_types, time_to_zone in detected_intruders:
            # Check if already being intercepted
            assigned_uav = next((uav for uav in self.patrol_uavs 
                                if uav.target_intruder_id == intruder.id), None)
            
            if assigned_uav:
                # Already has an interceptor, no action needed for this intruder
                continue
            
            if not detecting_uavs:
                continue
            
            # Try to find an available interceptor
            interceptor = self._select_interceptor(intruder, detecting_uavs, radar_types)
            
            if interceptor:
                interceptor.state = UAVState.INTERCEPTING
                interceptor.target_intruder_id = intruder.id
            else:
                # No available interceptor - consider reassignment from lower priority target
                # Find UAVs chasing less urgent intruders
                for uav in self.patrol_uavs:
                    if uav.state != UAVState.INTERCEPTING:
                        continue
                    if uav.id not in current_assignments:
                        continue
                    
                    _, their_time_to_zone = current_assignments[uav.id]
                    
                    # If this intruder is more urgent (will arrive sooner)
                    # and significantly more urgent (at least 5 seconds sooner)
                    if time_to_zone < their_time_to_zone - 5:
                        # Reassign this UAV to the more urgent threat
                        uav.target_intruder_id = intruder.id
                        # Update our tracking
                        current_assignments[uav.id] = (intruder.id, time_to_zone)
                        break
        
        # Cleanup captured/escaped intruders after a delay
        self.intruders = [i for i in self.intruders 
                        if i.state not in [IntruderState.CAPTURED, IntruderState.ESCAPED] 
                        or (i.position - self.stadium_center).magnitude() < self.bounds]
    
    def get_state(self) -> dict:
        """Get current simulation state for visualization"""
        return {
            'time': self.time,
            'stadium': {
                'center': self.stadium_center.to_tuple(),
                'inner_radius': self.inner_radius,  # Stadium itself
                'outer_radius': self.outer_radius,  # Populated surrounds
                'radius': self.stadium_radius,  # For compatibility
                'patrol_radius': self.patrol_radius
            },
            'base': self.base_position.to_tuple(),
            'bounds': self.bounds,
            'uavs': [
                {
                    'id': uav.id,
                    'position': uav.position.to_tuple(),
                    'heading': uav.heading,
                    'state': uav.state.value,
                    'radar_arcs': uav.get_radar_arcs_world(),
                    'target_intruder_id': uav.target_intruder_id,
                    'has_captured': uav.has_captured,
                    'friendly_in_radar': uav.friendly_in_radar
                }
                for uav in self.patrol_uavs
            ],
            'intruders': [
                {
                    'id': intruder.id,
                    'position': intruder.position.to_tuple(),
                    'velocity': intruder.velocity.to_tuple(),
                    'speed_kts': intruder.speed_kts,
                    'state': intruder.state.value,
                    'illuminated': intruder.illuminated,
                    'detected_by': intruder.detected_by
                }
                for intruder in self.intruders
                if intruder.state not in [IntruderState.CAPTURED, IntruderState.ESCAPED]
            ],
            'stats': {
                'total_spawned': self.total_intruders_spawned,
                'total_captured': self.total_intruders_captured,
                'total_escaped': self.total_intruders_escaped
            }
        }
    
    def reset(self):
        """Reset simulation to initial state"""
        self.intruders = []
        self.next_intruder_id = 1
        self.time = 0.0
        self.last_spawn_check = 0.0
        self.total_intruders_spawned = 0
        self.total_intruders_captured = 0
        self.total_intruders_escaped = 0
        self._initialize_patrol_uavs()


# Test the simulation
if __name__ == "__main__":
    sim = StadiumDefenseSimulation()
    
    print("C-UAS Stadium Defense Simulation")
    print("=" * 40)
    print(f"Stadium radius: {sim.stadium_radius}m")
    print(f"Patrol radius: {sim.patrol_radius}m")
    print(f"Number of patrol UAVs: {sim.num_patrol_uavs}")
    print(f"Base position: {sim.base_position.to_tuple()}")
    print()
    
    # Run a few simulation steps
    for i in range(100):
        sim.update(0.1)
        
        if i % 20 == 0:
            state = sim.get_state()
            print(f"Time: {state['time']:.1f}s")
            print(f"  Active intruders: {len(state['intruders'])}")
            print(f"  Stats: {state['stats']}")
            for uav in state['uavs']:
                print(f"  UAV {uav['id']}: {uav['state']}")
            print()

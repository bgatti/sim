"""
Entity models for battleship C-UAS simulation
"""
import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from enum import Enum
import numpy as np


# ==================== CONSTANTS ====================
class Constants:
    """Simulation constants and radar ambiguities"""
    # Speeds (converting knots to m/s: 1 knot = 0.514444 m/s)
    KNOTS_TO_MS = 0.514444
    
    # Drone speeds
    INCOMING_DRONE_SPEED_KTS = 300  # knots
    CUAS_CRUISE_SPEED_KTS = 250     # knots
    CUAS_ROCKET_SPEED_KTS = 600     # knots
    
    # Distances
    SHIP_RADAR_RANGE_M = 20000      # 20km
    CUAS_RADAR_RANGE_M = 350        # 350m front-facing
    CUAS_ROCKET_RANGE_M = 7000      # 7km rocket launch distance
    
    # Radar ambiguities (standard deviations in meters)
    SHIP_RADAR_RANGE_AMBIGUITY_M = 50       # Range measurement error
    SHIP_RADAR_AZIMUTH_AMBIGUITY_DEG = 0.5  # Azimuth error in degrees
    SHIP_RADAR_ELEVATION_AMBIGUITY_DEG = 1.0  # Elevation error (worse for altitude)
    
    CUAS_RADAR_RANGE_AMBIGUITY_M = 10       # Smaller radar, different error
    CUAS_RADAR_AZIMUTH_AMBIGUITY_DEG = 2.0  # Limited aperture = worse angular resolution
    
    # Position ambiguity from ship relay (GPS denied)
    RELAY_POSITION_AMBIGUITY_M = 100        # Error in relayed position
    RELAY_LATENCY_MS = 200                  # Communication latency
    
    # Altitude estimation ambiguity (significant issue)
    ALTITUDE_AMBIGUITY_M = 75               # Altitude is hardest to estimate
    
    # Simulation
    TICK_RATE_HZ = 30
    
    @classmethod
    def kts_to_ms(cls, knots: float) -> float:
        return knots * cls.KNOTS_TO_MS


@dataclass
class Vector3:
    """3D position/velocity vector"""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0  # altitude
    
    def __add__(self, other: 'Vector3') -> 'Vector3':
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    
    def __sub__(self, other: 'Vector3') -> 'Vector3':
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
    
    def __mul__(self, scalar: float) -> 'Vector3':
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)
    
    def magnitude(self) -> float:
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    
    def magnitude_2d(self) -> float:
        return math.sqrt(self.x**2 + self.y**2)
    
    def normalize(self) -> 'Vector3':
        mag = self.magnitude()
        if mag == 0:
            return Vector3(0, 0, 0)
        return Vector3(self.x / mag, self.y / mag, self.z / mag)
    
    def to_dict(self) -> dict:
        return {'x': self.x, 'y': self.y, 'z': self.z}
    
    @staticmethod
    def from_polar(range_m: float, azimuth_deg: float, elevation_deg: float = 0) -> 'Vector3':
        """Create vector from polar coordinates (range, azimuth, elevation)"""
        az_rad = math.radians(azimuth_deg)
        el_rad = math.radians(elevation_deg)
        x = range_m * math.cos(el_rad) * math.cos(az_rad)
        y = range_m * math.cos(el_rad) * math.sin(az_rad)
        z = range_m * math.sin(el_rad)
        return Vector3(x, y, z)


class EntityState(Enum):
    ACTIVE = "active"
    DESTROYED = "destroyed"
    INTERCEPTED = "intercepted"
    OUT_OF_RANGE = "out_of_range"


@dataclass
class RadarContact:
    """A radar contact with ambiguity"""
    entity_id: str
    true_position: Vector3
    perceived_position: Vector3      # What radar thinks it sees
    ambiguity_ellipse: Tuple[float, float, float]  # Semi-axes of uncertainty ellipse (x, y, z)
    timestamp: float
    velocity_estimate: Optional[Vector3] = None
    
    def to_dict(self) -> dict:
        return {
            'entity_id': self.entity_id,
            'true_position': self.true_position.to_dict(),
            'perceived_position': self.perceived_position.to_dict(),
            'ambiguity': {
                'x': self.ambiguity_ellipse[0],
                'y': self.ambiguity_ellipse[1],
                'z': self.ambiguity_ellipse[2]
            },
            'timestamp': self.timestamp,
            'velocity_estimate': self.velocity_estimate.to_dict() if self.velocity_estimate else None
        }


@dataclass  
class Entity:
    """Base class for all entities"""
    id: str
    position: Vector3
    velocity: Vector3
    state: EntityState = EntityState.ACTIVE
    heading: float = 0.0  # degrees, 0 = north/+x
    
    def update(self, dt: float):
        """Update position based on velocity"""
        if self.state == EntityState.ACTIVE:
            self.position = self.position + self.velocity * dt
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'position': self.position.to_dict(),
            'velocity': self.velocity.to_dict(),
            'state': self.state.value,
            'heading': self.heading,
            'type': self.__class__.__name__
        }


@dataclass
class Battleship(Entity):
    """The central battleship with main radar"""
    radar_range: float = Constants.SHIP_RADAR_RANGE_M
    radar_contacts: List[RadarContact] = field(default_factory=list)
    
    def scan_radar(self, entities: List[Entity], current_time: float) -> List[RadarContact]:
        """Scan for entities and return contacts with ambiguity"""
        self.radar_contacts = []
        
        for entity in entities:
            if entity.state != EntityState.ACTIVE:
                continue
                
            distance = (entity.position - self.position).magnitude()
            
            if distance <= self.radar_range:
                # Calculate true polar coordinates
                rel_pos = entity.position - self.position
                true_range = distance
                true_azimuth = math.degrees(math.atan2(rel_pos.y, rel_pos.x))
                true_elevation = math.degrees(math.atan2(rel_pos.z, rel_pos.magnitude_2d())) if rel_pos.magnitude_2d() > 0 else 0
                
                # Add radar ambiguity
                perceived_range = true_range + random.gauss(0, Constants.SHIP_RADAR_RANGE_AMBIGUITY_M)
                perceived_azimuth = true_azimuth + random.gauss(0, Constants.SHIP_RADAR_AZIMUTH_AMBIGUITY_DEG)
                perceived_elevation = true_elevation + random.gauss(0, Constants.SHIP_RADAR_ELEVATION_AMBIGUITY_DEG)
                
                perceived_pos = self.position + Vector3.from_polar(
                    perceived_range, perceived_azimuth, perceived_elevation
                )
                
                # Ambiguity ellipse (larger at range, worse for altitude)
                range_factor = distance / 1000  # Ambiguity grows with range
                ambiguity = (
                    Constants.SHIP_RADAR_RANGE_AMBIGUITY_M * (1 + range_factor * 0.1),
                    distance * math.radians(Constants.SHIP_RADAR_AZIMUTH_AMBIGUITY_DEG),
                    Constants.ALTITUDE_AMBIGUITY_M * (1 + range_factor * 0.2)  # Altitude worst
                )
                
                # Velocity estimate (with some error)
                vel_estimate = Vector3(
                    entity.velocity.x + random.gauss(0, 5),
                    entity.velocity.y + random.gauss(0, 5),
                    entity.velocity.z + random.gauss(0, 10)
                )
                
                contact = RadarContact(
                    entity_id=entity.id,
                    true_position=entity.position,
                    perceived_position=perceived_pos,
                    ambiguity_ellipse=ambiguity,
                    timestamp=current_time,
                    velocity_estimate=vel_estimate
                )
                self.radar_contacts.append(contact)
        
        return self.radar_contacts
    
    def to_dict(self) -> dict:
        base = super().to_dict()
        base['radar_range'] = self.radar_range
        base['radar_contacts'] = [c.to_dict() for c in self.radar_contacts]
        return base


class CUASState(Enum):
    READY = "ready"
    LAUNCHING = "launching"
    CRUISING = "cruising"
    INTERCEPTING = "intercepting"
    DESTROYED = "destroyed"
    RTB = "return_to_base"  # Return to base


@dataclass
class IncomingDrone(Entity):
    """Hostile incoming drone"""
    target: Vector3 = field(default_factory=lambda: Vector3(0, 0, 0))
    speed_kts: float = Constants.INCOMING_DRONE_SPEED_KTS
    
    def __post_init__(self):
        # Set velocity towards target
        self._update_velocity_to_target()
    
    def _update_velocity_to_target(self):
        direction = (self.target - self.position).normalize()
        speed_ms = Constants.kts_to_ms(self.speed_kts)
        self.velocity = direction * speed_ms
        self.heading = math.degrees(math.atan2(direction.y, direction.x))
    
    def update(self, dt: float):
        super().update(dt)
        # Check if reached target
        if (self.position - self.target).magnitude() < 50:
            self.state = EntityState.DESTROYED  # Impact


@dataclass
class CUASDrone(Entity):
    """Counter-UAS drone"""
    cuas_state: CUASState = CUASState.READY
    assigned_target_id: Optional[str] = None
    target_position: Optional[Vector3] = None  # Perceived target position (with ambiguity)
    actual_target_position: Optional[Vector3] = None  # For visualization
    
    # Radar
    radar_range: float = Constants.CUAS_RADAR_RANGE_M
    radar_fov_deg: float = 60  # Front-facing cone
    
    # Position knowledge (GPS denied - relies on ship relay)
    believed_position: Vector3 = field(default_factory=lambda: Vector3(0, 0, 0))
    position_uncertainty: float = Constants.RELAY_POSITION_AMBIGUITY_M
    
    # Flight phase tracking
    launch_position: Optional[Vector3] = None
    launch_target_distance: float = Constants.CUAS_ROCKET_RANGE_M
    
    def launch(self, target_contact: RadarContact):
        """Launch towards a radar contact"""
        self.cuas_state = CUASState.LAUNCHING
        self.assigned_target_id = target_contact.entity_id
        self.target_position = target_contact.perceived_position  # Note: using perceived, not true
        self.actual_target_position = target_contact.true_position
        self.launch_position = Vector3(self.position.x, self.position.y, self.position.z)
        
        # Initial believed position (with uncertainty from ship)
        self.believed_position = Vector3(
            self.position.x + random.gauss(0, Constants.RELAY_POSITION_AMBIGUITY_M),
            self.position.y + random.gauss(0, Constants.RELAY_POSITION_AMBIGUITY_M),
            self.position.z + random.gauss(0, Constants.ALTITUDE_AMBIGUITY_M)
        )
        
        self._update_velocity_to_target(is_rocket_phase=True)
    
    def _update_velocity_to_target(self, is_rocket_phase: bool = False):
        if self.target_position is None:
            return
            
        # C-UAS navigates based on believed position to perceived target
        # This compounds errors!
        direction = (self.target_position - self.believed_position).normalize()
        
        speed_kts = Constants.CUAS_ROCKET_SPEED_KTS if is_rocket_phase else Constants.CUAS_CRUISE_SPEED_KTS
        speed_ms = Constants.kts_to_ms(speed_kts)
        self.velocity = direction * speed_ms
        self.heading = math.degrees(math.atan2(direction.y, direction.x))
    
    def update_position_from_relay(self, ship_position: Vector3, current_time: float):
        """Update believed position from ship radar relay (with latency and error)"""
        # The ship tells the C-UAS where it thinks the C-UAS is
        # This has relay error + the original position error
        true_rel = self.position - ship_position
        distance = true_rel.magnitude()
        
        # Error grows with distance and includes altitude ambiguity
        pos_error = Constants.RELAY_POSITION_AMBIGUITY_M * (1 + distance / 10000)
        alt_error = Constants.ALTITUDE_AMBIGUITY_M * 1.5  # Altitude is really hard
        
        self.believed_position = Vector3(
            self.position.x + random.gauss(0, pos_error),
            self.position.y + random.gauss(0, pos_error),
            self.position.z + random.gauss(0, alt_error)
        )
        self.position_uncertainty = pos_error
    
    def scan_own_radar(self, target: Entity, current_time: float) -> Optional[RadarContact]:
        """Use own limited radar to acquire target"""
        if target.state != EntityState.ACTIVE:
            return None
            
        rel_pos = target.position - self.position
        distance = rel_pos.magnitude()
        
        if distance > self.radar_range:
            return None
        
        # Check if target is within FOV (front-facing)
        target_bearing = math.degrees(math.atan2(rel_pos.y, rel_pos.x))
        bearing_diff = abs((target_bearing - self.heading + 180) % 360 - 180)
        
        if bearing_diff > self.radar_fov_deg / 2:
            return None
        
        # Small radar has different ambiguity characteristics
        perceived_range = distance + random.gauss(0, Constants.CUAS_RADAR_RANGE_AMBIGUITY_M)
        perceived_azimuth = target_bearing + random.gauss(0, Constants.CUAS_RADAR_AZIMUTH_AMBIGUITY_DEG)
        
        perceived_pos = self.position + Vector3.from_polar(perceived_range, perceived_azimuth, 0)
        
        return RadarContact(
            entity_id=target.id,
            true_position=target.position,
            perceived_position=perceived_pos,
            ambiguity_ellipse=(
                Constants.CUAS_RADAR_RANGE_AMBIGUITY_M,
                distance * math.radians(Constants.CUAS_RADAR_AZIMUTH_AMBIGUITY_DEG),
                20  # Can't really determine altitude with simple radar
            ),
            timestamp=current_time
        )
    
    def update(self, dt: float):
        if self.state != EntityState.ACTIVE:
            return
            
        if self.cuas_state == CUASState.LAUNCHING:
            # Rocket phase - fast but limited range
            if self.launch_position:
                distance_traveled = (self.position - self.launch_position).magnitude()
                if distance_traveled >= self.launch_target_distance:
                    self.cuas_state = CUASState.CRUISING
                    self._update_velocity_to_target(is_rocket_phase=False)
        
        super().update(dt)
        
        # Update believed position (drifts without GPS)
        self.believed_position = self.believed_position + self.velocity * dt
    
    def to_dict(self) -> dict:
        base = super().to_dict()
        base['cuas_state'] = self.cuas_state.value
        base['assigned_target_id'] = self.assigned_target_id
        base['radar_range'] = self.radar_range
        base['believed_position'] = self.believed_position.to_dict()
        base['position_uncertainty'] = self.position_uncertainty
        base['target_position'] = self.target_position.to_dict() if self.target_position else None
        return base

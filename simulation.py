"""
Simulation engine for battleship C-UAS defense
"""
import math
import random
import time
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field

from models import (
    Constants, Vector3, Entity, EntityState,
    Battleship, IncomingDrone, CUASDrone, CUASState,
    RadarContact
)


@dataclass
class SimulationConfig:
    """Configuration for the simulation"""
    num_incoming_drones: int = 5
    num_cuas_drones: int = 10
    spawn_radius_min: float = 15000  # Minimum spawn distance (meters)
    spawn_radius_max: float = 19000  # Maximum spawn distance
    incoming_altitude_range: tuple = (50, 200)  # Altitude range for incoming drones
    time_scale: float = 1.0  # Time multiplier
    auto_launch_cuas: bool = True  # Automatically launch C-UAS when threats detected


class Simulation:
    """Main simulation controller"""
    
    def __init__(self, config: SimulationConfig = None):
        self.config = config or SimulationConfig()
        self.current_time = 0.0
        self.dt = 1.0 / Constants.TICK_RATE_HZ
        self.is_running = False
        
        # Entities
        self.battleship: Battleship = None
        self.incoming_drones: List[IncomingDrone] = []
        self.cuas_drones: List[CUASDrone] = []
        
        # Event callbacks
        self.on_update: Optional[Callable] = None
        self.on_intercept: Optional[Callable] = None
        
        # Statistics
        self.stats = {
            'drones_destroyed': 0,
            'cuas_launched': 0,
            'intercepts': 0,
            'misses': 0
        }
        
        self._initialize()
    
    def _initialize(self):
        """Set up initial simulation state"""
        # Create battleship at origin
        self.battleship = Battleship(
            id="battleship_01",
            position=Vector3(0, 0, 0),
            velocity=Vector3(0, 0, 0)
        )
        
        # Create incoming drones from random directions
        self.incoming_drones = []
        for i in range(self.config.num_incoming_drones):
            drone = self._spawn_incoming_drone(i)
            self.incoming_drones.append(drone)
        
        # Create C-UAS drones (positioned on ship, ready to launch)
        self.cuas_drones = []
        for i in range(self.config.num_cuas_drones):
            cuas = CUASDrone(
                id=f"cuas_{i:02d}",
                position=Vector3(
                    random.uniform(-20, 20),  # Slight spread on deck
                    random.uniform(-20, 20),
                    10  # On deck level
                ),
                velocity=Vector3(0, 0, 0),
                cuas_state=CUASState.READY
            )
            cuas.believed_position = Vector3(cuas.position.x, cuas.position.y, cuas.position.z)
            self.cuas_drones.append(cuas)
    
    def _spawn_incoming_drone(self, index: int) -> IncomingDrone:
        """Spawn an incoming drone from a random direction"""
        # Random angle around the ship
        angle = random.uniform(0, 360)
        distance = random.uniform(self.config.spawn_radius_min, self.config.spawn_radius_max)
        altitude = random.uniform(*self.config.incoming_altitude_range)
        
        position = Vector3.from_polar(distance, angle, 0)
        position.z = altitude
        
        drone = IncomingDrone(
            id=f"hostile_{index:02d}",
            position=position,
            velocity=Vector3(0, 0, 0),
            target=Vector3(0, 0, 0)  # Target the ship
        )
        
        return drone
    
    def get_available_cuas(self) -> List[CUASDrone]:
        """Get C-UAS drones that are ready to launch"""
        return [c for c in self.cuas_drones 
                if c.cuas_state == CUASState.READY and c.state == EntityState.ACTIVE]
    
    def get_active_threats(self) -> List[IncomingDrone]:
        """Get incoming drones that are still active"""
        return [d for d in self.incoming_drones if d.state == EntityState.ACTIVE]
    
    def get_unassigned_threats(self) -> List[RadarContact]:
        """Get radar contacts that don't have a C-UAS assigned"""
        assigned_ids = {c.assigned_target_id for c in self.cuas_drones 
                       if c.cuas_state in [CUASState.LAUNCHING, CUASState.CRUISING, CUASState.INTERCEPTING]}
        
        return [contact for contact in self.battleship.radar_contacts 
                if contact.entity_id not in assigned_ids]
    
    def launch_cuas(self, cuas: CUASDrone, target_contact: RadarContact):
        """Launch a C-UAS drone at a radar contact"""
        cuas.launch(target_contact)
        self.stats['cuas_launched'] += 1
    
    def update(self):
        """Main simulation update loop"""
        self.current_time += self.dt * self.config.time_scale
        
        # Update battleship radar
        all_entities = self.incoming_drones + [c for c in self.cuas_drones 
                                                if c.cuas_state not in [CUASState.READY, CUASState.DESTROYED]]
        self.battleship.scan_radar(all_entities, self.current_time)
        
        # Update incoming drones
        for drone in self.incoming_drones:
            drone.update(self.dt * self.config.time_scale)
        
        # Auto-launch C-UAS if configured
        if self.config.auto_launch_cuas:
            self._auto_launch_cuas()
        
        # Update C-UAS drones
        for cuas in self.cuas_drones:
            self._update_cuas(cuas)
        
        # Check for intercepts
        self._check_intercepts()
        
        # Callback
        if self.on_update:
            self.on_update(self.get_state())
    
    def _auto_launch_cuas(self):
        """Automatically launch C-UAS against unassigned threats"""
        unassigned = self.get_unassigned_threats()
        available = self.get_available_cuas()
        
        for contact in unassigned:
            if not available:
                break
            
            # Find closest available C-UAS
            cuas = available.pop(0)
            self.launch_cuas(cuas, contact)
    
    def _update_cuas(self, cuas: CUASDrone):
        """Update a single C-UAS drone"""
        if cuas.state != EntityState.ACTIVE:
            return
        
        if cuas.cuas_state == CUASState.READY:
            return
        
        # Update position from ship relay periodically
        if int(self.current_time * 5) % 5 == 0:  # Every ~0.2 seconds
            cuas.update_position_from_relay(self.battleship.position, self.current_time)
        
        # Update target position from ship radar
        if cuas.assigned_target_id:
            for contact in self.battleship.radar_contacts:
                if contact.entity_id == cuas.assigned_target_id:
                    # Update with new perceived position (still has ambiguity)
                    old_target = cuas.target_position
                    cuas.target_position = contact.perceived_position
                    cuas.actual_target_position = contact.true_position
                    
                    # Recalculate intercept course
                    if cuas.cuas_state == CUASState.CRUISING:
                        cuas._update_velocity_to_target(is_rocket_phase=False)
                    break
        
        # Check if own radar can acquire target
        if cuas.cuas_state == CUASState.CRUISING and cuas.assigned_target_id:
            target = next((d for d in self.incoming_drones 
                          if d.id == cuas.assigned_target_id), None)
            if target:
                own_contact = cuas.scan_own_radar(target, self.current_time)
                if own_contact:
                    # Switch to own radar guidance (more accurate at close range)
                    cuas.cuas_state = CUASState.INTERCEPTING
                    cuas.target_position = own_contact.perceived_position
        
        cuas.update(self.dt * self.config.time_scale)
    
    def _check_intercepts(self):
        """Check for C-UAS intercepts of incoming drones"""
        intercept_radius = 30  # meters
        
        for cuas in self.cuas_drones:
            if cuas.state != EntityState.ACTIVE:
                continue
            if cuas.cuas_state not in [CUASState.CRUISING, CUASState.INTERCEPTING]:
                continue
            
            for drone in self.incoming_drones:
                if drone.state != EntityState.ACTIVE:
                    continue
                
                distance = (cuas.position - drone.position).magnitude()
                
                if distance < intercept_radius:
                    # Intercept!
                    drone.state = EntityState.INTERCEPTED
                    cuas.state = EntityState.DESTROYED
                    cuas.cuas_state = CUASState.DESTROYED
                    self.stats['intercepts'] += 1
                    
                    if self.on_intercept:
                        self.on_intercept(cuas, drone)
    
    def get_state(self) -> dict:
        """Get current simulation state for visualization"""
        return {
            'time': self.current_time,
            'battleship': self.battleship.to_dict(),
            'incoming_drones': [d.to_dict() for d in self.incoming_drones],
            'cuas_drones': [c.to_dict() for c in self.cuas_drones],
            'radar_contacts': [c.to_dict() for c in self.battleship.radar_contacts],
            'stats': self.stats.copy(),
            'constants': {
                'ship_radar_range': Constants.SHIP_RADAR_RANGE_M,
                'cuas_radar_range': Constants.CUAS_RADAR_RANGE_M,
                'ship_range_ambiguity': Constants.SHIP_RADAR_RANGE_AMBIGUITY_M,
                'ship_azimuth_ambiguity': Constants.SHIP_RADAR_AZIMUTH_AMBIGUITY_DEG,
                'altitude_ambiguity': Constants.ALTITUDE_AMBIGUITY_M,
                'relay_position_ambiguity': Constants.RELAY_POSITION_AMBIGUITY_M
            }
        }
    
    def get_ambiguity_summary(self) -> dict:
        """Get a summary of current ambiguity factors"""
        summary = {
            'sources': [
                {
                    'name': 'Ship Radar Range',
                    'value_m': Constants.SHIP_RADAR_RANGE_AMBIGUITY_M,
                    'description': 'Error in distance measurement'
                },
                {
                    'name': 'Ship Radar Azimuth',
                    'value_deg': Constants.SHIP_RADAR_AZIMUTH_AMBIGUITY_DEG,
                    'description': 'Angular measurement error'
                },
                {
                    'name': 'Altitude Estimation',
                    'value_m': Constants.ALTITUDE_AMBIGUITY_M,
                    'description': 'Height is hardest to measure accurately'
                },
                {
                    'name': 'GPS Denied Relay',
                    'value_m': Constants.RELAY_POSITION_AMBIGUITY_M,
                    'description': 'C-UAS position error from ship relay'
                },
                {
                    'name': 'C-UAS Radar Range',
                    'value_m': Constants.CUAS_RADAR_RANGE_M,
                    'description': 'Limited detection range of C-UAS radar'
                },
                {
                    'name': 'C-UAS Radar Azimuth',
                    'value_deg': Constants.CUAS_RADAR_AZIMUTH_AMBIGUITY_DEG,
                    'description': 'C-UAS angular accuracy (limited aperture)'
                }
            ],
            'compounding_effects': [
                'C-UAS navigates to perceived target position (not actual)',
                'C-UAS believes it is at relayed position (not actual)',
                'Both errors compound, causing intercept course deviation',
                'Altitude is particularly problematic - radar elevation accuracy is poor',
                'C-UAS own radar only works at 350m - may miss target entirely'
            ]
        }
        return summary
    
    def reset(self):
        """Reset the simulation"""
        self.current_time = 0.0
        self.stats = {
            'drones_destroyed': 0,
            'cuas_launched': 0,
            'intercepts': 0,
            'misses': 0
        }
        self._initialize()


# Test the simulation
if __name__ == "__main__":
    sim = Simulation()
    print("Simulation initialized")
    print(f"Battleship at: {sim.battleship.position.to_dict()}")
    print(f"Incoming drones: {len(sim.incoming_drones)}")
    print(f"C-UAS drones: {len(sim.cuas_drones)}")
    
    # Run a few updates
    for i in range(100):
        sim.update()
    
    print(f"\nAfter 100 updates ({sim.current_time:.2f}s):")
    print(f"Stats: {sim.stats}")
    print(f"Radar contacts: {len(sim.battleship.radar_contacts)}")
    
    print("\nAmbiguity Summary:")
    for source in sim.get_ambiguity_summary()['sources']:
        print(f"  - {source['name']}: {source.get('value_m', source.get('value_deg'))} - {source['description']}")

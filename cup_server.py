"""
Web server for C-UAS simulation visualization
Supports multiple simulation types (original and stadium defense)
Uses Flask with WebSocket for real-time updates
"""
import eventlet
eventlet.monkey_patch()

import json
import logging
import time
from flask import Flask, render_template, jsonify, send_from_directory
from flask_socketio import SocketIO, emit

# Import both simulations
from simulation import Simulation, SimulationConfig
from cup_simulation import StadiumDefenseSimulation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['SECRET_KEY'] = 'cuas-sim-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet', ping_timeout=60, ping_interval=25)

# Global simulation instances
simulation = None  # Original simulation
cup_simulation = None  # Stadium defense simulation
current_sim_type = 'original'  # 'original' or 'cup'
simulation_greenlet = None
is_running = False
speed_multiplier = 1.0


def create_simulation(sim_type='original', config: dict = None):
    """Create a new simulation instance"""
    global simulation, cup_simulation, current_sim_type
    
    current_sim_type = sim_type
    
    if sim_type == 'cup':
        cup_simulation = StadiumDefenseSimulation()
        logger.info("Created Stadium Defense simulation")
        return cup_simulation
    else:
        sim_config = SimulationConfig()
        if config:
            if 'num_incoming_drones' in config:
                sim_config.num_incoming_drones = config['num_incoming_drones']
            if 'num_cuas_drones' in config:
                sim_config.num_cuas_drones = config['num_cuas_drones']
            if 'time_scale' in config:
                sim_config.time_scale = config['time_scale']
        
        simulation = Simulation(sim_config)
        logger.info("Created original simulation")
        return simulation


def get_current_simulation():
    """Get the currently active simulation"""
    if current_sim_type == 'cup':
        return cup_simulation
    return simulation


def simulation_loop():
    """Background greenlet for simulation updates"""
    global is_running
    last_emit = 0
    emit_interval = 1.0 / 30  # 30 FPS for socket updates
    tick_count = 0
    dt = 1.0 / 60  # Base timestep
    
    logger.info(f"Simulation loop started (type: {current_sim_type})")
    
    while is_running:
        current_sim = get_current_simulation()
        if current_sim:
            try:
                # Update with speed multiplier
                if current_sim_type == 'cup':
                    current_sim.update(dt * speed_multiplier)
                else:
                    current_sim.update()
                tick_count += 1
                
                # Throttle socket emissions
                now = time.time()
                if now - last_emit >= emit_interval:
                    state = current_sim.get_state()
                    socketio.emit('state_update', state)
                    last_emit = now
                    
                    # Log every 5 seconds
                    if tick_count % 150 == 0:
                        if current_sim_type == 'cup':
                            logger.info(f"Sim time: {state['time']:.1f}s, Intruders: {len(state['intruders'])}, Captured: {state['stats']['total_captured']}")
                        else:
                            logger.info(f"Sim time: {state['time']:.1f}s, Threats: {len([d for d in state['incoming_drones'] if d['state'] == 'active'])}")
            except Exception as e:
                logger.error(f"Simulation error: {e}")
                import traceback
                traceback.print_exc()
        
        eventlet.sleep(dt)
    
    logger.info("Simulation loop stopped")


@app.route('/')
def index():
    """Serve the main visualization page"""
    return send_from_directory('static', 'index.html')


@app.route('/cup')
def cup_index():
    """Serve the stadium defense visualization page"""
    return send_from_directory('static', 'cup.html')


@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)


@app.route('/api/state')
def get_state():
    """Get current simulation state"""
    current_sim = get_current_simulation()
    if current_sim:
        return jsonify(current_sim.get_state())
    return jsonify({'error': 'No simulation running'})


@app.route('/api/ambiguity')
def get_ambiguity():
    """Get ambiguity summary (original sim only)"""
    if simulation and current_sim_type == 'original':
        return jsonify(simulation.get_ambiguity_summary())
    return jsonify({'error': 'Not available'})


@socketio.on('connect')
def handle_connect():
    """Handle new WebSocket connection"""
    logger.info('Client connected')
    emit('simulation_status', {'running': is_running, 'type': current_sim_type})
    current_sim = get_current_simulation()
    if current_sim:
        emit('state_update', current_sim.get_state())
        if current_sim_type == 'original' and simulation:
            emit('ambiguity_info', simulation.get_ambiguity_summary())


@socketio.on('disconnect')
def handle_disconnect():
    """Handle WebSocket disconnection"""
    logger.info('Client disconnected')


@socketio.on('switch_simulation')
def handle_switch(data):
    """Switch between simulation types"""
    global is_running, current_sim_type
    
    sim_type = data.get('simulation', 'original')
    logger.info(f'Switching to simulation: {sim_type}')
    
    # Stop current simulation
    is_running = False
    eventlet.sleep(0.1)
    
    # Create new simulation of requested type
    create_simulation(sim_type)
    
    emit('simulation_status', {'running': False, 'type': current_sim_type})
    current_sim = get_current_simulation()
    if current_sim:
        emit('state_update', current_sim.get_state())


@socketio.on('start_simulation')
def handle_start(config=None):
    """Start or restart the simulation"""
    global is_running, simulation_greenlet
    
    logger.info('Starting simulation...')
    
    # Stop existing simulation
    is_running = False
    if simulation_greenlet:
        eventlet.sleep(0.1)
    
    # Create new simulation if needed
    if get_current_simulation() is None:
        create_simulation(current_sim_type, config)
    
    # Start simulation greenlet
    is_running = True
    simulation_greenlet = eventlet.spawn(simulation_loop)
    
    emit('simulation_started', {'status': 'ok'})
    emit('simulation_status', {'running': True, 'type': current_sim_type})
    
    if current_sim_type == 'original' and simulation:
        emit('ambiguity_info', simulation.get_ambiguity_summary())
    
    logger.info('Simulation started')


@socketio.on('stop_simulation')
def handle_stop():
    """Stop the simulation"""
    global is_running
    logger.info('Stopping simulation')
    is_running = False
    emit('simulation_stopped', {'status': 'ok'})
    emit('simulation_status', {'running': False, 'type': current_sim_type})


@socketio.on('pause_simulation')
def handle_pause():
    """Pause/resume the simulation"""
    global is_running, simulation_greenlet
    is_running = not is_running
    
    if is_running:
        logger.info('Resuming simulation')
        simulation_greenlet = eventlet.spawn(simulation_loop)
    else:
        logger.info('Pausing simulation')
    
    emit('simulation_paused', {'paused': not is_running})
    emit('simulation_status', {'running': is_running, 'type': current_sim_type})


@socketio.on('reset_simulation')
def handle_reset():
    """Reset the simulation"""
    global is_running
    logger.info('Resetting simulation')
    is_running = False
    current_sim = get_current_simulation()
    if current_sim:
        current_sim.reset()
        emit('state_update', current_sim.get_state())
    emit('simulation_status', {'running': False, 'type': current_sim_type})


@socketio.on('control')
def handle_control(data):
    """Handle control commands from client"""
    global is_running, simulation_greenlet, speed_multiplier
    
    action = data.get('action')
    
    if action == 'start':
        if not is_running:
            is_running = True
            simulation_greenlet = eventlet.spawn(simulation_loop)
            emit('simulation_status', {'running': True, 'type': current_sim_type})
            logger.info('Simulation started via control')
    
    elif action == 'stop':
        is_running = False
        emit('simulation_status', {'running': False, 'type': current_sim_type})
        logger.info('Simulation stopped via control')
    
    elif action == 'reset':
        is_running = False
        eventlet.sleep(0.1)
        current_sim = get_current_simulation()
        if current_sim:
            current_sim.reset()
            emit('state_update', current_sim.get_state())
        emit('simulation_status', {'running': False, 'type': current_sim_type})
        logger.info('Simulation reset via control')
    
    elif action == 'set_speed':
        speed_multiplier = float(data.get('speed', 1.0))
        logger.info(f'Speed set to {speed_multiplier}x')
    
    elif action == 'spawn_intruder':
        if current_sim_type == 'cup' and cup_simulation:
            cup_simulation._spawn_intruder()
            logger.info('Manually spawned intruder')


@socketio.on('set_time_scale')
def handle_time_scale(data):
    """Change simulation time scale"""
    global speed_multiplier
    if 'scale' in data:
        speed_multiplier = float(data['scale'])
        if simulation and current_sim_type == 'original':
            simulation.config.time_scale = speed_multiplier
        emit('time_scale_changed', {'scale': speed_multiplier})


if __name__ == '__main__':
    logger.info("Starting C-UAS Simulation Server...")
    logger.info("Open http://localhost:5000 for original simulation")
    logger.info("Open http://localhost:5000/cup for stadium defense simulation")
    
    # Create initial simulation (cup by default now)
    create_simulation('cup')
    
    # Run the server with eventlet
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)

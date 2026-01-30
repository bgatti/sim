"""
Web server for C-UAS simulation visualization
Uses Flask with WebSocket for real-time updates
"""
import eventlet
eventlet.monkey_patch()

import json
import logging
import time
from flask import Flask, render_template, jsonify, send_from_directory
from flask_socketio import SocketIO, emit

from simulation import Simulation, SimulationConfig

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

# Global simulation instance
simulation: Simulation = None
simulation_greenlet = None
is_running = False


def create_simulation(config: dict = None):
    """Create a new simulation instance"""
    global simulation
    
    sim_config = SimulationConfig()
    if config:
        if 'num_incoming_drones' in config:
            sim_config.num_incoming_drones = config['num_incoming_drones']
        if 'num_cuas_drones' in config:
            sim_config.num_cuas_drones = config['num_cuas_drones']
        if 'time_scale' in config:
            sim_config.time_scale = config['time_scale']
    
    simulation = Simulation(sim_config)
    return simulation


def simulation_loop():
    """Background greenlet for simulation updates"""
    global is_running
    last_emit = 0
    emit_interval = 1.0 / 30  # 30 FPS for socket updates
    tick_count = 0
    
    logger.info("Simulation loop started")
    
    while is_running:
        if simulation:
            try:
                simulation.update()
                tick_count += 1
                
                # Throttle socket emissions
                now = time.time()
                if now - last_emit >= emit_interval:
                    state = simulation.get_state()
                    socketio.emit('state_update', state)
                    last_emit = now
                    
                    # Log every 5 seconds
                    if tick_count % 150 == 0:
                        logger.info(f"Sim time: {state['time']:.1f}s, Threats: {len([d for d in state['incoming_drones'] if d['state'] == 'active'])}")
            except Exception as e:
                logger.error(f"Simulation error: {e}")
        
        eventlet.sleep(1.0 / 60)  # 60Hz tick rate
    
    logger.info("Simulation loop stopped")


@app.route('/')
def index():
    """Serve the main visualization page"""
    return send_from_directory('static', 'index.html')


@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)


@app.route('/api/state')
def get_state():
    """Get current simulation state"""
    if simulation:
        return jsonify(simulation.get_state())
    return jsonify({'error': 'No simulation running'})


@app.route('/api/ambiguity')
def get_ambiguity():
    """Get ambiguity summary"""
    if simulation:
        return jsonify(simulation.get_ambiguity_summary())
    return jsonify({'error': 'No simulation running'})


@socketio.on('connect')
def handle_connect():
    """Handle new WebSocket connection"""
    logger.info('Client connected')
    emit('simulation_status', {'running': is_running})
    if simulation:
        emit('state_update', simulation.get_state())
        emit('ambiguity_info', simulation.get_ambiguity_summary())


@socketio.on('disconnect')
def handle_disconnect():
    """Handle WebSocket disconnection"""
    logger.info('Client disconnected')


@socketio.on('start_simulation')
def handle_start(config=None):
    """Start or restart the simulation"""
    global is_running, simulation_greenlet
    
    logger.info('Starting simulation...')
    
    # Stop existing simulation
    is_running = False
    if simulation_greenlet:
        eventlet.sleep(0.1)  # Give loop time to stop
    
    # Create new simulation
    create_simulation(config)
    
    # Start simulation greenlet
    is_running = True
    simulation_greenlet = eventlet.spawn(simulation_loop)
    
    emit('simulation_started', {'status': 'ok'})
    emit('simulation_status', {'running': True})
    emit('ambiguity_info', simulation.get_ambiguity_summary())
    logger.info('Simulation started')


@socketio.on('stop_simulation')
def handle_stop():
    """Stop the simulation"""
    global is_running
    logger.info('Stopping simulation')
    is_running = False
    emit('simulation_stopped', {'status': 'ok'})
    emit('simulation_status', {'running': False})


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
    emit('simulation_status', {'running': is_running})


@socketio.on('reset_simulation')
def handle_reset():
    """Reset the simulation"""
    global is_running
    logger.info('Resetting simulation')
    is_running = False
    if simulation:
        simulation.reset()
        emit('state_update', simulation.get_state())
    emit('simulation_status', {'running': False})


@socketio.on('set_time_scale')
def handle_time_scale(data):
    """Change simulation time scale"""
    if simulation and 'scale' in data:
        simulation.config.time_scale = float(data['scale'])
        emit('time_scale_changed', {'scale': simulation.config.time_scale})


if __name__ == '__main__':
    logger.info("Starting C-UAS Simulation Server...")
    logger.info("Open http://localhost:5000 in your browser")
    
    # Create initial simulation
    create_simulation()
    
    # Run the server with eventlet
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)

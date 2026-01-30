# Vector Simulation

A physics simulation featuring:
- **Ball simulation** - Interactive 3D ball physics with gravity and collisions
- **Cup simulation** - Water cup physics with realistic fluid behavior

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the server:
```bash
# For ball simulation
python server.py

# For cup simulation
python cup_server.py
```

3. Open your browser to `http://localhost:8000`

## Files

- `server.py` / `cup_server.py` - FastAPI web servers
- `simulation.py` / `cup_simulation.py` - Physics simulation logic
- `models.py` - Pydantic data models
- `static/` - HTML frontend files

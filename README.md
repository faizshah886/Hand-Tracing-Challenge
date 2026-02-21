# ✋ Hand Tracing Challenge

A real-time hand-tracking game built with Python, OpenCV, and MediaPipe. Draw shapes in the air using hand gestures, score points, and level up!

## Features

- **Real-time hand tracking** using MediaPipe for accurate landmark detection
- **Shape tracing game** — trace circles, squares, triangles, stars, hearts, pentagons, and hexagons
- **Scoring system** with levels, combos, and a high score tracker
- **Anti-cheat logic** — minimum drawing duration and point thresholds
- **Web-based UI** powered by Flask with live video streaming
- **Color selection** — choose from multiple drawing colors

## Tech Stack

- **Python 3** — Core language
- **OpenCV** — Real-time video capture and frame processing
- **MediaPipe** — Hand landmark detection and tracking
- **Flask** — Web server and MJPEG video streaming
- **NumPy** — Numerical operations for shape generation and validation

## How It Works

1. **Capture Video** — OpenCV captures a live video feed from the webcam
2. **Detect Hands** — Each frame is processed through MediaPipe to detect hand landmarks
3. **Track Drawing** — The index finger position is tracked when the hand is open (not pinched)
4. **Validate Shapes** — Traced points are compared against the target shape for completion
5. **Score & Level Up** — Successfully traced shapes earn points; every 5 shapes advances a level

## Getting Started

### Prerequisites

- Python 3.8+
- Webcam

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd Hand-Tracing-Game

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the App

```bash
python app.py
```

Open your browser and navigate to `http://localhost:5000`

## Project Structure

```
├── app.py                  # Main Flask application with game logic
├── air_canvas_ml.py        # Standalone air canvas drawing tool
├── shape_tracing_game.py   # Standalone shape tracing game (desktop version)
├── templates/
│   └── index.html          # Web UI template
├── static/                 # Static assets
├── requirements.txt        # Python dependencies
└── README.md
```

## Controls

- **Open hand (index finger extended)** — Draw on the canvas
- **Pinch (thumb + index finger together)** — Stop drawing
- **Move finger to top bar** — Select colors or clear canvas
- **Reset Game button** — Restart the game from the web UI

## Algorithm

1. Capture frames from the webcam and process them in real-time
2. Detect hand landmarks using MediaPipe's hand tracking model
3. Track the forefinger coordinates across successive frames
4. Store traced points and compare them against the target shape outline
5. Calculate completion percentage based on proximity of traced points to shape points
6. Advance to the next shape when 85%+ accuracy is achieved

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

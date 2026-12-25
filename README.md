# Hand Visual Studio

Real-time webcam visual effects controlled by hand gestures, built with Python, OpenCV, MediaPipe and NumPy.

## Modes

| Key | Mode |
|---|---|
| 1 | Rainbow frame between your hands |
| 2 | Neon wireframe |
| 3 | Fingertip trails |
| 4 | Particles |
| 5 | Smoke |
| 6 | 3D cube |
| 7 | Vanishing effect |
| 8 | Face mesh |
| 9 | Holograms |

## Controls

- Touch thumb to middle finger: next mode
- `B`: capture the background for vanishing (move out of view during the 5-second countdown)
- `H`: change the hologram
- `Q`: quit

## Run it (Windows, Python 3.12)

```powershell
py -3.12 -m venv venv312
.\venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```
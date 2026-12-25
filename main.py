import math
import random
import time

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not detected!")
    exit()


# ---------- Effects: each takes the camera picture and returns a new one ----------
def rainbow(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    shift = np.uint8(int(time.time() * 80) % 256)
    return cv2.applyColorMap(gray + shift, cv2.COLORMAP_HSV)


def neon(frame):
    layer = np.zeros_like(frame)
    distance = np.linalg.norm(dots[:, None] - dots[None, :], axis=2)
    for a, b in np.argwhere(np.triu(distance < 75, 1)):
        start = (int(dots[a][0]), int(dots[a][1]))
        end = (int(dots[b][0]), int(dots[b][1]))
        cv2.line(layer, start, end, (255, 255, 0), 1, cv2.LINE_AA)
    for x, y in dots:
        cv2.circle(layer, (int(x), int(y)), 3, (255, 0, 255), -1)
    glow = cv2.GaussianBlur(layer, (0, 0), 6)
    layer = cv2.addWeighted(layer, 1.0, glow, 2.0, 0)
    return cv2.add(cv2.convertScaleAbs(frame, alpha=0.25), layer)


background = None  # picture of the room without you
capture_at = None  # time when that picture will be taken


def vanish(frame):
    return frame if background is None else background


# ---------- 3D shapes: each shape is a list of lines made of (x, y, z) points ----------
def circle(radius, height=0.0):
    a = np.linspace(0, 2 * np.pi, 40)
    return np.stack([radius * np.cos(a), np.full(40, height), radius * np.sin(a)], axis=1)


def tilt(points, angle):
    c, n = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, n, 0], [-n, c, 0], [0, 0, 1]])


def globe():
    lines = [circle(math.cos(v), math.sin(v)) for v in np.linspace(-1.2, 1.2, 7)]
    upright = circle(1)[:, [0, 2, 1]]
    for v in np.linspace(0, np.pi, 6, endpoint=False):
        c, n = math.cos(v), math.sin(v)
        lines.append(upright @ np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]]))
    return lines


def dna():
    h = np.linspace(-1.3, 1.3, 40)
    one = np.stack([0.6 * np.cos(h * 3.5), h, 0.6 * np.sin(h * 3.5)], axis=1)
    two = one * [-1, 1, -1]
    return [one, two] + [np.array([one[i], two[i]]) for i in range(0, 40, 3)]


def planet():
    ball = [line * 0.65 for line in globe()]
    rings = [tilt(circle(r), 0.4) for r in (1.0, 1.15, 1.3)]
    return ball + rings


def atom():
    orbits = [tilt(circle(1.2), a) for a in (0, 1.05, 2.1)]
    return orbits + [line * 0.25 for line in globe()]


shapes = [globe(), dna(), planet(), atom()]
shape_number = 0

effects = [("Rainbow", rainbow), ("Neon", neon), ("Trails", None), ("Particles", None), ("Smoke", None), ("3D Cube", None), ("Vanish", vanish), ("Face Mesh", None), ("Hologram", None)]
mode = 0
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.6)
was_pinching = False
dots = None
speeds = None
trail = None  # layer that remembers the fingertip paths
last_points = {}
smoke = None  # layer that holds the smoke
particles = []  # each one is [x, y, speed_x, speed_y, life, colour]

print("Touch thumb to MIDDLE finger to switch effects. Press Q to close.")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]

    # Take the background picture when the countdown ends
    if capture_at is not None and time.time() >= capture_at:
        background = frame.copy()
        capture_at = None

    # Move the neon dots
    if dots is None:
        dots = np.random.rand(150, 2) * [width, height]
        speeds = np.random.uniform(-3, 3, (150, 2))
    dots += speeds
    speeds[(dots < 0) | (dots > [width, height])] *= -1
    dots = np.clip(dots, 0, [width, height])

    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    found = results.multi_hand_landmarks or []

    # Convert every landmark to pixel positions
    all_hands = [
        [(int(p.x * width), int(p.y * height)) for p in hand.landmark]
        for hand in found
    ]

    # ---------- Gesture: thumb (4) touches middle fingertip (12) ----------
    pinching = False
    for h in all_hands:
        hand_size = math.dist(h[0], h[9])  # wrist to middle knuckle
        if math.dist(h[4], h[12]) < 0.35 * hand_size:
            pinching = True
    if pinching and not was_pinching:  # switch once per touch
        mode = (mode + 1) % len(effects)
    was_pinching = pinching

    name, effect_function = effects[mode]

    # ---------- Frame between the two hands ----------
    if name not in ("Trails", "Particles", "Smoke", "3D Cube", "Face Mesh", "Hologram") and len(all_hands) == 2:
        points = [h[i] for h in all_hands for i in (4, 8)]
        shape = cv2.convexHull(np.array(points, dtype=np.int32))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, shape, 255)
        effect = effect_function(frame)
        frame[mask == 255] = effect[mask == 255]
        cv2.polylines(frame, [shape], True, (255, 255, 0), 2, cv2.LINE_AA)

    # ---------- Glowing trails from the index fingertips ----------
    if trail is None:
        trail = np.zeros_like(frame)
    trail = cv2.convertScaleAbs(trail, alpha=0.88)  # old lines slowly fade
    new_points = {}
    if name == "Trails":
        frame = cv2.convertScaleAbs(frame, alpha=0.35)  # dim the background
        # thumb, index, middle, ring, little (colours are Blue, Green, Red)
        tips = {4: (0, 128, 255), 8: (255, 255, 0), 12: (0, 255, 0),
                16: (255, 0, 255), 20: (0, 255, 255)}
        dots_now = np.zeros_like(frame)
        for h, side in zip(all_hands, results.multi_handedness or []):
            label = side.classification[0].label
            for number, colour in tips.items():
                tip = h[number]
                key = (label, number)
                if key in last_points:
                    cv2.line(trail, last_points[key], tip, colour, 8, cv2.LINE_AA)
                    cv2.line(trail, last_points[key], tip, (255, 255, 255), 2, cv2.LINE_AA)
                new_points[key] = tip
                cv2.circle(dots_now, tip, 10, colour, -1, cv2.LINE_AA)
        light = cv2.add(trail, dots_now)
        glow = cv2.GaussianBlur(light, (0, 0), 8)
        frame = cv2.add(frame, cv2.addWeighted(light, 1.0, glow, 2.0, 0))
    else:
        trail[:] = 0
    last_points = new_points

    # ---------- Particles bursting from the index fingertips ----------
    if name == "Particles":
        for h in all_hands:
            x, y = h[8]
            for _ in range(8):  # new particles per frame
                colour = random.choice(
                    [(255, 255, 0), (255, 0, 255), (0, 255, 255), (0, 128, 255)]
                )
                particles.append(
                    [x, y, random.uniform(-4, 4), random.uniform(-6, 2), 30, colour]
                )
        layer = np.zeros_like(frame)
        for p in particles:
            p[0] += p[2]  # move sideways
            p[1] += p[3]  # move up or down
            p[3] += 0.3  # gravity
            p[4] -= 1  # get older
            cv2.circle(layer, (int(p[0]), int(p[1])), 1 + p[4] // 7, p[5], -1)
        particles = [p for p in particles if p[4] > 0]
        glow = cv2.GaussianBlur(layer, (0, 0), 6)
        frame = cv2.add(frame, cv2.addWeighted(layer, 1.0, glow, 1.5, 0))
    else:
        particles = []

    # ---------- Colourful smoke from all fingertips ----------
    if smoke is None:
        smoke = np.zeros_like(frame)
    if name == "Smoke":
        move_up = np.float32([[1, 0, 0], [0, 1, -4]])
        smoke = cv2.warpAffine(smoke, move_up, (width, height))  # drift upward
        smoke = cv2.GaussianBlur(smoke, (0, 0), 4)  # spread out
        smoke = cv2.convertScaleAbs(smoke, alpha=0.95)  # fade
        hue = int(time.time() * 40) % 180  # colour changes over time
        for h in all_hands:
            for number, tip in enumerate((4, 8, 12, 16, 20)):
                one = np.uint8([[[(hue + number * 30) % 180, 255, 255]]])
                colour = tuple(int(c) for c in cv2.cvtColor(one, cv2.COLOR_HSV2BGR)[0, 0])
                x, y = h[tip]
                for _ in range(3):
                    spot = (x + random.randint(-12, 12), y + random.randint(-12, 12))
                    cv2.circle(smoke, spot, random.randint(10, 18), colour, -1)
        frame = cv2.addWeighted(cv2.convertScaleAbs(frame, alpha=0.45), 1.0, smoke, 1.2, 0)
    else:
        smoke[:] = 0

    # ---------- Spinning 3D cube held by your hands ----------
    if name == "3D Cube" and all_hands:
        if len(all_hands) == 2:  # between the two hands
            a, b = all_hands[0][8], all_hands[1][8]
            size = math.dist(a, b) * 0.25
        else:  # between thumb and index of one hand
            a, b = all_hands[0][4], all_hands[0][8]
            size = math.dist(a, b) * 0.6
        centre = np.add(a, b) / 2

        # The 8 corners of a cube, as (x, y, z)
        corners = np.array(
            [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float
        )
        t = time.time()
        c, n = math.cos(t), math.sin(t)
        turn_y = np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]])  # spin left-right
        c, n = math.cos(t * 0.7), math.sin(t * 0.7)
        turn_x = np.array([[1, 0, 0], [0, c, -n], [0, n, c]])  # tumble up-down
        turned = corners @ turn_y @ turn_x

        # Perspective: nearer corners look bigger
        scale = 4 / (4 + turned[:, 2:3])
        flat = (turned[:, :2] * scale * size + centre).astype(int)

        layer = np.zeros_like(frame)
        for i in range(8):
            for j in range(i + 1, 8):
                # An edge joins corners that differ in only one of x, y, z
                if np.sum(corners[i] != corners[j]) == 1:
                    cv2.line(layer, flat[i].tolist(), flat[j].tolist(),
                             (255, 255, 0), 3, cv2.LINE_AA)
        for point in flat:
            cv2.circle(layer, point.tolist(), 6, (255, 0, 255), -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(layer, (0, 0), 8)
        frame = cv2.convertScaleAbs(frame, alpha=0.5)
        frame = cv2.add(frame, cv2.addWeighted(layer, 1.0, glow, 2.0, 0))

    # ---------- Neon mesh on your face ----------
    if name == "Face Mesh":
        faces = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        layer = np.zeros_like(frame)
        for face in faces.multi_face_landmarks or []:
            points = [(int(p.x * width), int(p.y * height)) for p in face.landmark]
            hue = int(time.time() * 40) % 180  # colour changes over time
            one = np.uint8([[[hue, 255, 255]]])
            colour = tuple(int(c) for c in cv2.cvtColor(one, cv2.COLOR_HSV2BGR)[0, 0])
            for a, b in mp_face.FACEMESH_TESSELATION:  # thin triangles
                cv2.line(layer, points[a], points[b], colour, 1, cv2.LINE_AA)
            for a, b in mp_face.FACEMESH_CONTOURS:  # eyes, lips, face outline
                cv2.line(layer, points[a], points[b], (255, 255, 255), 2, cv2.LINE_AA)
        glow = cv2.GaussianBlur(layer, (0, 0), 5)
        frame = cv2.convertScaleAbs(frame, alpha=0.5)
        frame = cv2.add(frame, cv2.addWeighted(layer, 0.8, glow, 1.2, 0))

    # ---------- Holograms floating above your palms ----------
    if name == "Hologram":
        layer = np.zeros_like(frame)
        t = time.time()
        c, n = math.cos(t), math.sin(t)
        spin = np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]])
        for number, h in enumerate(all_hands):
            palm = np.mean([h[0], h[5], h[17]], axis=0)
            size = math.dist(h[0], h[9])
            centre = palm - [0, size * 1.8 + 5 * math.sin(t * 2)]  # gentle bobbing

            # Light beam from the palm up to the object
            beam = np.zeros_like(frame)
            cone = np.array([palm, centre - [size, 0], centre + [size, 0]], dtype=np.int32)
            cv2.fillConvexPoly(beam, cone, (90, 60, 0))
            layer = cv2.add(layer, beam)

            for line in shapes[(shape_number + number) % len(shapes)]:
                turned = tilt(line @ spin, 0.2)
                turned = turned @ np.array([[1, 0, 0], [0, 0.94, -0.34], [0, 0.34, 0.94]])
                scale = 4 / (4 + turned[:, 2:3])  # perspective
                flat = (turned[:, :2] * scale * size * 0.9 + centre).astype(np.int32)
                cv2.polylines(layer, [flat], False, (255, 230, 60), 1, cv2.LINE_AA)

        layer[::4] = layer[::4] // 3  # scan lines, like a projector
        glow = cv2.GaussianBlur(layer, (0, 0), 6)
        frame = cv2.convertScaleAbs(frame, alpha=0.4)
        flicker = random.uniform(0.85, 1.0)
        frame = cv2.add(frame, cv2.addWeighted(layer, flicker, glow, 1.6, 0))

    for hand in (found if name not in ("Trails", "Smoke", "3D Cube", "Face Mesh", "Hologram") else []):
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, name, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)
    cv2.putText(frame, name, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    if capture_at is not None:
        message = f"Move out of view: {int(capture_at - time.time()) + 1}"
    elif name == "Vanish" and background is None:
        message = "Press B, then move out of view"
    else:
        message = ""
    cv2.putText(frame, message, (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Hand Visual Studio", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q")):
        break
    if key in (ord("h"), ord("H")):
        shape_number += 1  # next hologram
    if key in (ord("b"), ord("B")):
        capture_at = time.time() + 5  # 5 second countdown
    if ord("1") <= key < ord("1") + len(effects):
        mode = key - ord("1")  # number keys jump straight to a mode

cap.release()
cv2.destroyAllWindows()
hands.close()
face_mesh.close()
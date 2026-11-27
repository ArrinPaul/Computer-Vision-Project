"""Synthetic hand landmarks so gesture logic can be tested with no webcam.

Coordinates are normalized (0-1, y grows downward) like MediaPipe output.
"""

from core.hand_tracker_enhanced import HandPose, HandState

WRIST, THUMB_TIP, THUMB_IP = 0, 4, 3
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20


def make_landmarks(fingers=(0, 0, 0, 0, 0), pinch=False, cx=0.5, cy=0.6):
    """21 landmarks for a right hand. `fingers` is [thumb, index, middle,
    ring, pinky] with 1 = extended. `pinch` puts the thumb tip on the index tip."""
    lm = [[cx, cy, 0.0] for _ in range(21)]
    lm[WRIST] = [cx, cy + 0.3, 0.0]
    lm[9] = [cx, cy, 0.0]  # middle knuckle: gives hand_size ~0.3

    # thumb (right hand: extended when tip.x > ip.x)
    lm[THUMB_IP] = [cx - 0.10, cy + 0.10, 0.0]
    lm[THUMB_TIP] = [cx + 0.0 if fingers[0] else cx - 0.20, cy + 0.05, 0.0]

    pips = (INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)
    tips = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
    for k, (pip, tip) in enumerate(zip(pips, tips)):
        x = cx - 0.09 + 0.06 * k
        lm[pip] = [x, cy - 0.05, 0.0]
        lm[tip] = [x, cy - 0.25 if fingers[k + 1] else cy + 0.05, 0.0]

    if pinch:
        lm[THUMB_TIP] = [lm[INDEX_TIP][0] + 0.01, lm[INDEX_TIP][1] + 0.01, 0.0]
    return lm


def make_state(pose, hand_id=0, center=(0.5, 0.5), velocity=(0.0, 0.0),
               confidence=0.9, handedness="Right"):
    return HandState(
        hand_id=hand_id,
        landmarks=make_landmarks(),
        handedness=handedness,
        confidence=0.95,
        pose=pose,
        pose_confidence=confidence,
        center=center,
        hand_size=0.3,
        velocity=velocity,
    )


def make_hand_at(x, y, pinch=False, confidence=0.95, hand_id=0, pose=None, fingers=None, velocity=(0.0, 0.0)):
    """A hand whose index fingertip is at normalized (x, y)."""
    lm = make_landmarks(fingers=fingers or (0, 1, 0, 0, 0), pinch=pinch)
    dx, dy = x - lm[INDEX_TIP][0], y - lm[INDEX_TIP][1]
    lm = [[p[0] + dx, p[1] + dy, p[2]] for p in lm]
    return HandState(
        hand_id=hand_id,
        landmarks=lm,
        handedness="Right",
        confidence=confidence,
        pose=pose or (HandPose.PINCH if pinch else HandPose.POINT),
        pose_confidence=0.9,
        center=(x, y),
        hand_size=0.3,
        velocity=velocity,
    )

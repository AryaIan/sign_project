import numpy as np

def hands_to_numbers(result):
    """Turn MediaPipe's result into 84 numbers (left hand, then right hand)."""
    numbers = [0.0] * 84
    for hand, side in zip(result.hand_landmarks, result.handedness):
        offset = 0 if side[0].category_name == "Left" else 42
        for i, point in enumerate(hand):
            numbers[offset + i * 2] = point.x
            numbers[offset + i * 2 + 1] = point.y
    return numbers

def normalize_hand(values):
    points = np.array(values).reshape(21, 2)
    if not points.any():
        return np.zeros(42)
    points = points - points[0]
    size = np.abs(points).max()
    return (points / size).flatten()

def normalize_row(numbers):
    return np.concatenate([normalize_hand(numbers[:42]), normalize_hand(numbers[42:])])
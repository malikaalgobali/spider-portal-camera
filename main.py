import cv2
import mediapipe as mp
import numpy as np
import random






def comic_filter(image):
    smooth = cv2.bilateralFilter(image, 9, 80, 80)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        7
    )

    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1].astype(np.float32) * 1.7,
        0,
        255
    ).astype(np.uint8)

    hsv[:, :, 2] = np.clip(
        hsv[:, :, 2].astype(np.float32) * 1.1,
        0,
        255
    ).astype(np.uint8)

    colorful = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return cv2.bitwise_and(colorful, edges)


def thermal_filter(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return cv2.applyColorMap(
        gray,
        cv2.COLORMAP_TURBO
    )


def glitch_filter(image):
    result = image.copy()

    blue, green, red = cv2.split(result)

    red = np.roll(red, 8, axis=1)
    blue = np.roll(blue, -8, axis=1)

    result = cv2.merge([blue, green, red])

    for y in range(0, result.shape[0], 6):
        result[y:y + 2] = (
            result[y:y + 2] * 0.45
        ).astype(np.uint8)

    for _ in range(5):
        y = random.randint(
            0,
            max(0, result.shape[0] - 12)
        )

        section_height = random.randint(3, 12)
        movement = random.randint(-20, 20)

        result[y:y + section_height] = np.roll(
            result[y:y + section_height],
            movement,
            axis=1
        )

    return result


def halftone_filter(image):
    small = cv2.resize(
        image,
        None,
        fx=0.22,
        fy=0.22,
        interpolation=cv2.INTER_AREA
    )

    pixelated = cv2.resize(
        small,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    gray = cv2.cvtColor(
        pixelated,
        cv2.COLOR_BGR2GRAY
    )

    dots = np.zeros_like(gray)

    spacing = 8

    for y in range(0, gray.shape[0], spacing):
        for x in range(0, gray.shape[1], spacing):
            brightness = gray[y, x]

            radius = int(
                (255 - brightness) / 255 * 4
            )

            if radius > 0:
                cv2.circle(
                    dots,
                    (x, y),
                    radius,
                    255,
                    -1
                )

    dots = cv2.bitwise_not(dots)
    dots = cv2.cvtColor(
        dots,
        cv2.COLOR_GRAY2BGR
    )

    return cv2.addWeighted(
        pixelated,
        0.8,
        dots,
        0.35,
        0
    )


def red_comic_filter(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.equalizeHist(gray)

    _, mask = cv2.threshold(
        gray,
        105,
        255,
        cv2.THRESH_BINARY
    )

    output = np.zeros_like(image)

    output[:] = (20, 15, 30)
    output[mask > 0] = (45, 35, 220)

    edges = cv2.Canny(
        gray,
        80,
        160
    )

    output[edges > 0] = (0, 0, 0)

    return cv2.addWeighted(
        image,
        0.8,
        output,
        0.2, 
        0
    )


def grid_filter(image):
    result = image.copy()
    overlay = np.zeros_like(result)

    height, width = result.shape[:2]

    for x in range(0, width, 35):
        cv2.line(
            overlay,
            (x, 0),
            (x, height),
            (255, 255, 255),
            1
        )

    for y in range(0, height, 35):
        cv2.line(
            overlay,
            (0, y),
            (width, y),
            (255, 255, 255),
            1
        )

    return cv2.addWeighted(
        result,
        0.7,
        overlay,
        0.6,
        0
    )


FILTERS = [
    comic_filter,
    thermal_filter,
    glitch_filter,
    halftone_filter,
    red_comic_filter,
    grid_filter
]

FILTER_NAMES = [
    "COMIC",
    "THERMAL",
    "GLITCH",
    "HALFTONE",
    "MILES RED",
    "DIMENSION GRID"
]






def landmark_point(
    hand_landmarks,
    landmark_id,
    width,
    height
):
    landmark = hand_landmarks.landmark[landmark_id]

    return np.array(
        [
            int(landmark.x * width),
            int(landmark.y * height)
        ],
        dtype=np.float32
    )


def order_hands(hand_data):
    return sorted(
        hand_data,
        key=lambda hand: hand["center"][0]
    )


def smooth_point(
    previous,
    current,
    smoothing=0.72
):
    if previous is None:
        return current

    return (
        previous * smoothing
        + current * (1 - smoothing)
    )


def create_portal_points(
    left_hand,
    right_hand,
    width,
    height
):
    left_index = landmark_point(
        left_hand,
        8,
        width,
        height
    )

    left_thumb = landmark_point(
        left_hand,
        4,
        width,
        height
    )

    right_index = landmark_point(
        right_hand,
        8,
        width,
        height
    )

    right_thumb = landmark_point(
        right_hand,
        4,
        width,
        height
    )

    return np.array(
        [
            left_index,
            right_index,
            right_thumb,
            left_thumb
        ],
        dtype=np.float32
    )


def polygon_area(points):
    return abs(
        cv2.contourArea(
            points.astype(np.float32)
        )
    )






def render_portal(
    frame,
    portal_points,
    filtered_image
):
    height, width = frame.shape[:2]

    polygon = portal_points.astype(np.int32)

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.fillPoly(
        mask,
        [polygon],
        255
    )

    output = frame.copy()

    output[mask == 255] = filtered_image[mask == 255]

    cv2.polylines(
        output,
        [polygon],
        True,
        (255, 80, 220),
        3,
        cv2.LINE_AA
    )

    cv2.polylines(
        output,
        [polygon],
        True,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return output






def is_spider_gesture(hand_landmarks):
    index_up = (
        hand_landmarks.landmark[8].y
        < hand_landmarks.landmark[6].y
    )

    middle_down = (
        hand_landmarks.landmark[12].y
        > hand_landmarks.landmark[10].y
    )

    ring_down = (
        hand_landmarks.landmark[16].y
        > hand_landmarks.landmark[14].y
    )

    pinky_up = (
        hand_landmarks.landmark[20].y
        < hand_landmarks.landmark[18].y
    )

    return (
        index_up
        and middle_down
        and ring_down
        and pinky_up
    )


def create_spider_mode(frame):
    red_effect = red_comic_filter(frame)

    output = cv2.addWeighted(
        frame,
        0.3,
        red_effect,
        0.7,
        0
    )

    blue, green, red = cv2.split(output)

    blue = np.roll(blue, -6, axis=1)
    red = np.roll(red, 6, axis=1)

    output = cv2.merge(
        [blue, green, red]
    )

    cv2.putText(
        output,
        "SPIDER MODE",
        (30, 65),
        cv2.FONT_HERSHEY_DUPLEX,
        1.3,
        (255, 255, 255),
        3,
        cv2.LINE_AA
    )

    return output
def draw_web(frame, hand_landmarks, width, height):
    index = landmark_point(
        hand_landmarks,
        8,
        width,
        height
    )

    x = int(index[0])
    y = int(index[1])

    end_x = x
    end_y = -150


    cv2.line(
        frame,
        (x, y),
        (end_x, end_y),
        (255, 255, 255),
        3,
        cv2.LINE_AA
    )


    for i in range(8):
        t = (i + 1) / 9

        px = int(x + (end_x - x) * t)
        py = int(y + (end_y - y) * t)

        cv2.line(
            frame,
            (px, py),
            (px - 10, py - 8),
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.line(
            frame,
            (px, py),
            (px + 10, py - 8),
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )



def main():
    camera = cv2.VideoCapture(0)

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1280
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        720
    )

    if not camera.isOpened():
        print("Camera could not be opened.")
        return

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    filter_index = 0

    previous_points = [
        None,
        None,
        None,
        None
    ]

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65
    ) as hands:

        while True:
            success, frame = camera.read()

            if not success:
                print("Camera could not be opened.")
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_frame)

            hand_data = []
            spider_mode = False

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:

                    if is_spider_gesture(hand_landmarks):
                        spider_mode = True
                        draw_web(
                            frame,
                            hand_landmarks,
                            width,
                            height
                        )

                    wrist = landmark_point(
                        hand_landmarks,
                        0,
                        width,
                        height
                    )

                    hand_data.append(
                        {
                            "landmarks": hand_landmarks,
                            "center": wrist
                        }
                    )

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

            output = frame.copy()

            if spider_mode:
                output = create_spider_mode(frame)

            elif len(hand_data) == 2:
                ordered_hands = order_hands(hand_data)

                left_hand = ordered_hands[0]["landmarks"]
                right_hand = ordered_hands[1]["landmarks"]

                current_points = create_portal_points(
                    left_hand,
                    right_hand,
                    width,
                    height
                )

                smoothed_points = []

                for index, point in enumerate(current_points):
                    smooth = smooth_point(
                        previous_points[index],
                        point
                    )

                    previous_points[index] = smooth
                    smoothed_points.append(smooth)

                portal_points = np.array(
                    smoothed_points,
                    dtype=np.float32
                )

                if polygon_area(portal_points) > 6000:
                    filtered_frame = FILTERS[
                        filter_index
                    ](frame)

                    output = render_portal(
                        frame,
                        portal_points,
                        filtered_frame
                    )

            else:
                cv2.putText(
                    output,
                    "SHOW BOTH HANDS OR MAKE SPIDER SIGN",
                    (30, 60),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            if not spider_mode:
                cv2.putText(
                    output,
                    f"SPIDER FILTER: {FILTER_NAMES[filter_index]}",
                    (30, height - 35),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    output,
                    "SPACE: Change Filter | Q: Quit",
                    (30, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            cv2.imshow(
                "Spider-Verse Portal",
                output
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == 32:
                filter_index = (
                    filter_index + 1
                ) % len(FILTERS)

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
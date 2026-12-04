import cv2


def draw_detections(frame, detections, ids=None):
    h, w = frame.shape[:2]
    scale = max(w, h) / 1000.0            # bigger frame -> bigger text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, scale * 0.9)
    text_thickness = max(2, int(scale * 2))
    box_thickness = max(2, int(scale * 2.5))
    green = (0, 200, 0)

    for n, d in enumerate(detections):
        xmin, ymin, xmax, ymax = d["box"]
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), green, box_thickness)

        text = f'{d["label"]} {d["score"]:.2f}'
        if ids is not None:
            text = f'#{ids[n]} {text}'

        (tw, th), base = cv2.getTextSize(text, font, font_scale, text_thickness)
        top = max(ymin - th - base - 6, 0)

        # solid label background so the text is easy to read
        cv2.rectangle(frame, (xmin, top), (xmin + tw + 8, top + th + base + 6), green, -1)
        cv2.putText(frame, text, (xmin + 4, top + th + 2),
                    font, font_scale, (0, 0, 0), text_thickness)
    return frame
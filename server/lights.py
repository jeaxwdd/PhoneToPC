"""Which lamp of a detected traffic light is lit (colour of the crop, no model).

A lit lamp is a SMALL, bright, saturated patch. Three things look similar and are
sorted out here: a painted housing or a red sign (colour covers most of the box),
the orange-ish glow of an over-exposed red lamp (decided by its position: red is
the top lamp), and the sky behind the light (blue hues are ignored).
"""

import cv2
import numpy as np

UNKNOWN, RED, YELLOW, GREEN = 0, 1, 2, 3


def light_state(rgb):
    """RED / YELLOW / GREEN, or UNKNOWN (seen from behind, off, too small, grey)."""
    h, w = rgb.shape[:2]
    if h < 6 or w < 4:
        return UNKNOWN
    k = 64.0 / max(h, w)
    if k < 1.0:
        rgb = cv2.resize(rgb, (max(4, int(w * k)), max(4, int(h * k))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    bright = val > 105
    vivid = bright & (sat > 105)
    red = bright & (sat > 80) & ((hue <= 10) | (hue >= 160))    # far lamps wash out to pastel
    yellow = vivid & (hue > 10) & (hue <= 31)
    green = vivid & (hue >= 54) & (hue <= 99)
    # A far green lamp is pale. So is a green-painted housing against the sky, and a
    # false "green" is worse than "unknown": pale only counts as one compact bright dot.
    pale = (val > 150) & (sat > 55) & (hue >= 54) & (hue <= 92)
    ys, xs = np.nonzero(pale)
    if (len(ys) and ys.std() < 0.10 * h and xs.std() < 0.22 * w and ys.mean() > 0.35 * h
            and val[pale].max() > 215):
        other = red | yellow
        # A tan housing next to a lit green lamp has more colour, but it does not shine.
        if not other.any() or (pale.sum() >= 4 and
                np.percentile(val[pale], 75) > np.percentile(val[other], 95) + 15):
            green, red, yellow = green | pale, red & False, yellow & False
    glow = sat * val ** 3                   # the lamp itself outweighs its halo

    tall = h > 1.7 * w
    orange = vivid & (hue >= 4) & (hue <= 20) & (red | yellow)
    if tall and orange.any():
        # Cameras turn both red and yellow lamps orange; the position tells them apart.
        row = (orange * glow * np.arange(h)[:, None]).sum() / (orange * glow).sum() / h
        if row < 0.36:
            red, yellow = red | yellow, yellow & False
        elif row < 0.64:
            red, yellow = red & ~orange, yellow | orange

    scores = [0.0] + [float((m * glow).sum()) for m in (red, yellow, green)]
    best = int(np.argmax(scores))
    mask = (red, yellow, green)[best - 1] if best else None
    if mask is None or mask.sum() < max(3, 0.004 * h * w):
        return UNKNOWN
    peak = np.percentile(val[mask], 90)
    if (mask.mean() > 0.25 and peak < 215) or (best == YELLOW and peak < 185):
        return UNKNOWN                      # painted housing or sign: not bright like a lamp
    if tall and best != GREEN and np.nonzero(mask)[0].std() > (0.12 if best == YELLOW else 0.17) * h:
        return UNKNOWN                      # colour runs down the whole housing, one lamp does not
    if not 0.15 < np.nonzero(mask)[1].mean() / w < 0.85:
        return UNKNOWN                      # something behind the housing's edge
    if (best == YELLOW and scores[RED] > 0.3 * scores[YELLOW]
            and np.nonzero(yellow)[0].mean() - np.nonzero(red)[0].mean() > 0.2 * h):
        return RED                          # red lamp above the yellow one: still stop
    return best


if __name__ == "__main__":
    def lamp(colour, pos, body=(40, 45, 42)):
        img = np.full((60, 24, 3), body, np.uint8)
        if colour:
            cv2.circle(img, (12, 10 + 20 * pos), 7, colour, -1)
        return img

    for want, img in ((RED, lamp((235, 40, 35), 0)), (RED, lamp((250, 140, 40), 0)),
                      (YELLOW, lamp((250, 170, 30), 1)), (GREEN, lamp((30, 220, 150), 2)),
                      (UNKNOWN, lamp(None, 0)), (UNKNOWN, lamp(None, 0, (205, 130, 20))),
                      (UNKNOWN, np.full((60, 24, 3), 128, np.uint8))):
        got = light_state(img)
        assert got == want, (want, got)
    print("LIGHTS PASS")

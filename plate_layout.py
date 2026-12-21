"""Locate Ethiopian tricolors and the main row of plate characters."""

import cv2
import numpy as np
from PIL import Image


def _flag(rgb):
    height, width = rgb.shape[:2]
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    color = (sat >= 55) & (val >= 65)
    green = color & (hue >= 44) & (hue <= 96)
    yellow = color & (hue >= 15) & (hue <= 43)
    red = color & ((hue <= 11) | (hue >= 167))
    # Bridge small gaps in each stripe caused by the central emblem.
    kernel = np.ones((1, max(3, (height // 20)*2+1)), np.uint8)
    bands = cv2.morphologyEx(green.astype('uint8'), cv2.MORPH_CLOSE, kernel)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(bands)[2][1:].tolist():
        if not (.045*width <= w <= .29*width and 2*h <= w <= 10*h
                and area >= .35*w*h and y + 2*h < height):
            continue
        # Require all three bands in vertical order, at the same horizontal position.
        h = min(h, max(1, round(w / 4)))
        middle = yellow[y+h:y+2*h, x:x+w]
        bottom = red[y+2*h:y+4*h, x:x+w]
        if middle.mean() < .18 or bottom.mean() < .12:
            continue
        last = np.flatnonzero(bottom.mean(axis=1) > .22)
        if last.size:
            return x, y, x+w, y+2*h+int(last[-1])+1


def _row_bounds(ink, flag):
    """Find a single line of similarly sized characters, ignoring smaller labels."""
    height, width = ink.shape
    components = cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
    chars = sorted((x, y, w, h) for x, y, w, h, area in components
                   if .26*height < h < .93*height and .06*h < w < 1.25*h
                   and area > .10*w*h)
    if not 4 <= len(chars) <= 40:
        return

    # Pick the dominant height and baseline, allowing a slight camera tilt.
    def aligned(anchor):
        _, y, _, h = anchor
        return [c for c in chars if .74*h <= c[3] <= 1.34*h
                and abs(c[1]+c[3]/2 - (y+h/2)) <= .3*h]

    row = max(map(aligned, chars), key=lambda group: sum(c[3] for c in group))
    if not 4 <= len(row) <= 10:
        return
    scale = float(np.median([h for x, y, w, h in row]))
    # Avoid discarding plausible characters or choosing between two main lines.
    if any(c not in row and c[3] >= .72*scale for c in chars):
        return
    if any(not -.15*scale <= b[0]-a[0]-a[2] <= .9*scale
           for a, b in zip(row, row[1:])):
        return
    left = row[0][0]
    right = row[-1][0]+row[-1][2]
    if right-left < .32*width:
        return
    pad = max(2, round(.15*scale))
    x1, x2 = max(0, left-pad), min(width, right+pad)
    y1 = max(0, min(y for x,y,w,h in row)-pad)
    y2 = min(height, max(y+h for x,y,w,h in row)+pad)
    if flag:
        if left >= flag[2]:
            x1 = max(x1, flag[2])
        elif right <= flag[0]:
            x2 = min(x2, flag[0])
        elif flag[3] > y1 and flag[1] < y2:
            return
    return x1, y1, x2, y2


def _text_row(rgb, flag):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Check both dark-on-light and light-on-dark registrations.
    if cv2.countNonZero(ink) > ink.size // 2:
        ink = cv2.bitwise_not(ink)
    return _row_bounds(ink, flag) or _row_bounds(cv2.bitwise_not(ink), flag)


def detect_layout(image):
    """Return full-resolution flag and optional serial bounds, or None."""
    if not 1.5 <= image.width / image.height <= 6:
        return
    small = image.copy()
    small.thumbnail((960, 320))
    rgb = np.asarray(small)
    flag = _flag(rgb)

    def original(box):
        return tuple(round(n*factor) for n, factor in zip(
            box, (image.width/small.width, image.height/small.height)*2))

    row = _text_row(rgb, flag)
    if flag or row:
        return original(flag) if flag else None, original(row) if row else None


def find_plate(image):
    """Cut out and level a light plate inside a looser or tilted photo, or return None."""
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    contours = []
    # Higher cut-offs separate a white plate from a mid-toned background.
    for level_ in (otsu, otsu + 30, otsu + 60):
        light = (gray > level_).astype('uint8')
        contours += cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        center, (w, h), angle = cv2.minAreaRect(contour)
        if w < h:
            w, h, angle = h, w, angle - 90
        angle = (angle + 90) % 180 - 90
        if (h < 20 or not 2 <= w / h <= 7 or abs(angle) > 25
                or w * h < .08 * gray.size
                or cv2.contourArea(contour) < .7 * w * h):
            continue
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        level = cv2.warpAffine(rgb, matrix, image.size, flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
        size = (round(w), round(h))
        return Image.fromarray(cv2.getRectSubPix(level, size, center))

"""Thermal image normalisation.

Training IR frames are grayscale, but ~29% of test IR frames are rendered with a
pseudo-colour (ironbow-like) palette. Those palettes are close to monotonic in
luminance, so converting every IR frame to luminance puts both on one scale.
"""
import cv2


def ir_to_gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

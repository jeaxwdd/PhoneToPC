package com.phonetopc.stream

/**
 * Geometry shared by the camera preview, the test surface and the box overlay.
 *
 * CameraX's `PreviewView` with `scaleType="fillCenter"` (center-crop) scales the
 * 4:3 sensor image until it COVERS the view, then crops the overflow evenly. The
 * overlay must apply the exact same transform, otherwise boxes drift away from the
 * objects by the difference between the two aspect ratios - which on a 16:9 phone
 * showing a 4:3 stream is a shift of ~15% of the screen height.
 *
 * Pure Kotlin (no Android types) so it is unit-tested on a plain JVM; see
 * tests/android-jvm.
 */
object PreviewGeometry {

    /** Frame the phone sends, and therefore the space boxes are normalised in. */
    const val FRAME_WIDTH = 640f
    const val FRAME_HEIGHT = 480f

    class Result(
        /** Pixels per frame pixel (same on both axes: the aspect is preserved). */
        val scale: Float,
        /** Where the frame's top-left lands, in view pixels (may be negative). */
        val offsetX: Float,
        val offsetY: Float,
        val drawnWidth: Float,
        val drawnHeight: Float,
    ) {
        /** Map a normalised frame coordinate (0..1) to a view coordinate. */
        fun x(nx: Float): Float = offsetX + nx * drawnWidth
        fun y(ny: Float): Float = offsetY + ny * drawnHeight

        /** Map a view coordinate back to normalised frame space (for hit tests). */
        fun nx(px: Float): Float = if (drawnWidth == 0f) 0f else (px - offsetX) / drawnWidth
        fun ny(py: Float): Float = if (drawnHeight == 0f) 0f else (py - offsetY) / drawnHeight
    }

    /**
     * Center-crop ("fill") fit: scale to cover, centre the overflow.
     *
     * @param viewW/viewH size of the view in pixels.
     * @param frameW/frameH size of the source frame (defaults to 640x480).
     */
    fun fillCenter(
        viewW: Float,
        viewH: Float,
        frameW: Float = FRAME_WIDTH,
        frameH: Float = FRAME_HEIGHT,
    ): Result {
        if (viewW <= 0f || viewH <= 0f || frameW <= 0f || frameH <= 0f) {
            return Result(1f, 0f, 0f, 0f, 0f)
        }
        val scale = maxOf(viewW / frameW, viewH / frameH)
        val drawnW = frameW * scale
        val drawnH = frameH * scale
        return Result(
            scale = scale,
            offsetX = (viewW - drawnW) * 0.5f,
            offsetY = (viewH - drawnH) * 0.5f,
            drawnWidth = drawnW,
            drawnHeight = drawnH,
        )
    }
}

package com.phonetopc.stream

import android.graphics.Bitmap

/**
 * A synthetic frame for the test view: a Bitmap plus the EXIF orientation the
 * camera would report. [FrameEncoder] understands BitmapFrame directly and uses
 * the same code path as a CameraX YUV frame (rotate -> 416x312 -> grayscale JPEG).
 */
class BitmapFrame private constructor(
    val bitmap: Bitmap,
    val rotationDegrees: Int,
) {
    /** When this picture was put on the screen. */
    val ts = System.nanoTime()

    companion object {
        fun wrap(bitmap: Bitmap, rotationDegrees: Int): BitmapFrame =
            BitmapFrame(bitmap, rotationDegrees)
    }
}

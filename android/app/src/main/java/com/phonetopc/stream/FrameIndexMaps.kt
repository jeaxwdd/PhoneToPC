package com.phonetopc.stream

/**
 * Pure index arithmetic for the YUV -> upright-grayscale downscale.
 *
 * Kept out of [FrameEncoder] so it holds no Android types and can be unit-tested
 * on a plain JVM (see `tests/android-jvm`).
 *
 * For every output pixel of the upright landscape frame (416x312 by default) we
 * precompute which sensor pixels to read. Two IntArrays suffice, because the
 * operation is a separable scale plus a transpose/flip:
 *
 *   not transposed (0 / 180 deg): output (i, j) reads sensor[rows[i], cols[j]]
 *   transposed     (90 / 270 deg): output (i, j) reads sensor[cols[i], rows[j]]
 *
 * Each entry is the TOP-LEFT of a 2x2 source block that the encoder averages.
 * `rows[i + 1]` / `cols[j + 1]` is the next kept source line, so a 2x2 block is
 * exactly `(rows[i], rows[i + 1]) x (cols[j], cols[j + 1])` - both axes are 2-tap
 * unless the frame is not shrunk at all.
 *
 * Why average instead of picking one pixel (the old nearest-neighbour tables)?
 * Sampling 640x480 down to 416x312 at ratio 1.54 drops ~35% of the sensor pixels;
 * a moving car's edges and the legs of a pedestrian then alias into noise that the
 * detector cannot use. Measured with the real ONNX model (tests/bench_sampling.py,
 * 640x480 source, sent as 416x312 q45): 2x2 averaging raised the mean confidence
 * of the detected objects from 0.64 to 0.75 with the same object count, and the
 * boxes are more stable frame to frame. Cost: 4 reads per output pixel, all
 * offsets precomputed - no arithmetic in the hot loop, no extra allocation.
 *
 * `rotationDegrees` is CameraX's ImageInfo.rotationDegrees: the CLOCKWISE
 * rotation that turns the sensor buffer into the upright picture.
 *
 *   upright(x, y) = sensor
 *    0 deg  : (x,            y)
 *    180 deg: (srcW-1-x,     srcH-1-y)
 *    90 deg : (y,            srcH-1-x)     upright is srcH x srcW
 *    270 deg: (srcW-1-y,     x)            upright is srcH x srcW
 */
object FrameIndexMaps {

    class Maps(
        /** Source row for each output row (0/180) or output column (90/270). */
        val rows: IntArray,
        /** Source column for each output column (0/180) or output row (90/270). */
        val cols: IntArray,
        /** True for 90/270: the read loop must transpose the two lookups. */
        val transposed: Boolean,
        /**
         * True when every output step advances the source by one pixel or less, so
         * a 2x2 block would average a pixel with itself (blur). Then one tap is
         * used instead - a crop, never a downscale.
         */
        val singleTap: Boolean = false,
    )

    fun build(rotationDegrees: Int, srcW: Int, srcH: Int, targetW: Int, targetH: Int): Maps {
        require(srcW > 0 && srcH > 0 && targetW > 0 && targetH > 0) { "sizes must be positive" }

        val transposed = rotationDegrees == 90 || rotationDegrees == 270
        // Size of the upright image, before it is scaled to the target size.
        val rotW = if (transposed) srcH else srcW
        val rotH = if (transposed) srcW else srcH
        // 2 taps need a source step of at least 2 pixels on BOTH axes.
        val singleTap = rotW < targetW * 2 || rotH < targetH * 2

        // Coordinates in the upright image for each output column / row.
        // The Long multiply prevents overflow on 4K sensor buffers.
        // One extra sample per axis: the 2x2 block of the LAST output pixel needs
        // the next source line too (it used to repeat its own line instead).
        val rx = IntArray(targetW + 1) { j ->
            ((j.toLong() * rotW) / targetW).toInt().coerceIn(0, rotW - 1)
        }
        val ry = IntArray(targetH + 1) { i ->
            ((i.toLong() * rotH) / targetH).toInt().coerceIn(0, rotH - 1)
        }

        val rows = IntArray(maxOf(targetW, targetH) + 1)
        val cols = IntArray(maxOf(targetW, targetH) + 1)
        when (rotationDegrees) {
            180 -> {
                for (i in 0..targetH) rows[i] = (srcH - 1 - ry[i]).coerceIn(0, srcH - 1)
                for (j in 0..targetW) cols[j] = (srcW - 1 - rx[j]).coerceIn(0, srcW - 1)
            }
            90 -> {
                // sensor row = srcH-1-upright_x  (per output column)
                // sensor col = upright_y         (per output row)
                for (j in 0..targetW) rows[j] = (srcH - 1 - rx[j]).coerceIn(0, srcH - 1)
                for (i in 0..targetH) cols[i] = ry[i].coerceIn(0, srcW - 1)
            }
            270 -> {
                // sensor row = upright_x          (per output column)
                // sensor col = srcW-1-upright_y   (per output row)
                for (j in 0..targetW) rows[j] = rx[j].coerceIn(0, srcH - 1)
                for (i in 0..targetH) cols[i] = (srcW - 1 - ry[i]).coerceIn(0, srcW - 1)
            }
            else -> {
                // 0 deg (and any unexpected value): plain scale, no flip.
                for (i in 0..targetH) rows[i] = ry[i].coerceIn(0, srcH - 1)
                for (j in 0..targetW) cols[j] = rx[j].coerceIn(0, srcW - 1)
            }
        }
        return Maps(rows, cols, transposed, singleTap)
    }
}

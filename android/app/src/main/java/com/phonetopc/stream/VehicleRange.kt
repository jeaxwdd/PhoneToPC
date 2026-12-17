package com.phonetopc.stream

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Distance and speed of one vehicle, from how large its box is and how that changes.
 * Plain arithmetic (checked in tests/android-jvm).
 *
 * One camera sees no metres; they come from the usual size of a car, bus or truck and the
 * phone's own lens, so expect about +-20 %. The closing speed is the slope of the distance
 * over [WINDOW] seconds. Against the road a vehicle drives our own speed (GPS) minus that.
 */
class VehicleRange {
    companion object {
        private const val KEEP = 48
        private const val WINDOW = 1.0f
        private const val MIN_SPAN = 0.5f
        private const val MIN_SAMPLES = 8
        const val MAX_GAP = 120f                 // m: farther boxes are a few pixels

        /** Usual width and height in m, same as SIZE_M in server/tracking.py; null = not a vehicle. */
        private fun size(cls: Int): FloatArray? = when (cls) {
            2 -> CAR
            3 -> MOTORCYCLE
            5 -> BUS
            7 -> TRUCK
            else -> null
        }
        private val CAR = floatArrayOf(1.8f, 1.5f)
        private val MOTORCYCLE = floatArrayOf(0.8f, 1.2f)
        private val BUS = floatArrayOf(2.5f, 3.0f)
        private val TRUCK = floatArrayOf(2.3f, 2.6f)

        /**
         * Metres to a vehicle whose box is [w] x [h] (0..1), NaN if unknown. [focalW], [focalH]:
         * focal length in picture widths / heights. A car seen from the side is too wide, a half
         * hidden one too low: believe the farther. A side cut off by the edge tells nothing.
         */
        fun gap(cls: Int, cx: Float, cy: Float, w: Float, h: Float, focalW: Float, focalH: Float): Float {
            val real = size(cls) ?: return Float.NaN
            var m = Float.NaN
            if (cx - w / 2 > 0.01f && cx + w / 2 < 0.99f) m = focalW * real[0] / w
            if (cy - h / 2 > 0.01f && cy + h / 2 < 0.99f) m = if (m.isNaN()) focalH * real[1] / h else maxOf(m, focalH * real[1] / h)
            return m
        }

        /** In our own lane, and not our own bonnet (it ends at the bottom, its top below the horizon). */
        fun ahead(cx: Float, cy: Float, w: Float, h: Float) =
            abs(cx - 0.5f) <= 0.7f * w && !(cy + h / 2 > 0.97f && cy - h / 2 > 0.5f)
    }

    private val t = FloatArray(KEEP)
    private val z = FloatArray(KEEP)
    private var n = 0
    private var origin = 0L

    /** Metres now, NaN = unknown. */
    var metres = Float.NaN
        private set
    /** m/s the gap shrinks by, NaN = not known yet. */
    var closing = Float.NaN
        private set
    /** m/s across the line of sight, only for a camera that stands still. */
    var across = 0f

    /** [raw] = [gap] on the frame taken at [nanos]. */
    fun add(nanos: Long, raw: Float) {
        if (raw.isNaN()) {
            n = 0; metres = Float.NaN; closing = Float.NaN
            return
        }
        if (n == 0) origin = nanos
        val now = (nanos - origin) / 1e9f
        // Another object, or suddenly covered: start again.
        if (n > 0 && (now <= t[n - 1] || now - t[n - 1] > 0.5f || abs(raw - z[n - 1]) > 0.3f * z[n - 1])) {
            n = 0; closing = Float.NaN
            origin = nanos
            return add(nanos, raw)
        }
        var drop = if (n == KEEP) 1 else 0
        while (drop < n && now - t[drop] > WINDOW) drop++
        if (drop > 0) {
            System.arraycopy(t, drop, t, 0, n - drop)
            System.arraycopy(z, drop, z, 0, n - drop)
            n -= drop
        }
        t[n] = now; z[n] = raw; n++

        var mt = 0f; var mz = 0f
        for (i in 0 until n) { mt += t[i]; mz += z[i] }
        mt /= n; mz /= n
        if (n < MIN_SAMPLES || now - t[0] < MIN_SPAN) {
            metres = mz
            return
        }
        var tz = 0f; var tt = 0f
        for (i in 0 until n) { tz += (t[i] - mt) * (z[i] - mz); tt += (t[i] - mt) * (t[i] - mt) }
        val slope = tz / tt
        metres = mz + slope * (now - mt)          // the line's end: no lag, no jitter
        closing = -slope
    }

    /** m/s over the road, NaN = unknown. [own]: our speed; 0 = standing, then crossing counts too. */
    fun speed(own: Float, standing: Boolean): Float = when {
        closing.isNaN() -> Float.NaN
        standing -> hypot(closing, across)
        else -> abs(own - closing)
    }
}

package com.phonetopc.stream

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Keeps a box on its object although the PC's answer is ~100 ms old.
 *
 * The PC says where an object was ON frame N. This class remembers a small grey copy
 * of the last frames, so the object's own pixels can be looked up again in the frame
 * that is on the screen right now. Nothing is guessed from a velocity: hand shake,
 * panning and the car's own motion are all simply measured.
 */
class BoxFollower {

    /** Grey copy of one frame (the visible crop, its longer side [SIZE] px). */
    class Luma(val w: Int, val h: Int) {
        val px = ByteArray(w * h)
        /** Camera timestamp: the same clock the preview reports for the shown picture. */
        var ts = 0L
        /** Id this frame was sent to the PC with, 0 = not sent. */
        var frameId = 0
    }

    companion object {
        const val SIZE = 480

        /** Size of the copy of an ow x oh picture. */
        fun width(ow: Int, oh: Int) = (SIZE * ow / max(ow, oh)).coerceAtLeast(8)
        fun height(ow: Int, oh: Int) = (SIZE * oh / max(ow, oh)).coerceAtLeast(8)

        private const val KEEP = 16              // ~0.5 s at 30 fps
        private const val STEP = 4               // first search step, px
        private const val MIN_PATCH = 14f        // px: smaller objects take some surroundings along
        private const val PENALTY = 0.15f        // grey levels per px away from the start
        private const val BAD = 1e9f
        /**
         * Grey -> logarithmic grey. At night a dark car on a dark road differs by a few
         * levels only; on this scale that counts as much as a contrast in daylight.
         */
        private val TONE = ByteArray(256) { (ln((it + 16) / 16f) / ln(271 / 16f) * 255f).roundToInt().toByte() }
    }

    private val ring = ArrayDeque<Luma>()

    /** Timestamp of the picture that is on the screen now (same clock as [Luma.ts]), 0 = unknown. */
    @Volatile
    var shown = 0L

    /** Add the copy of an ow x oh frame (camera thread). [fill] writes the pixels. */
    fun add(ts: Long, ow: Int, oh: Int, fill: (Luma) -> Unit) {
        val w = width(ow, oh)
        val h = height(ow, oh)
        val l = synchronized(ring) {
            if (ring.size >= KEEP) ring.removeFirst().takeIf { it.w == w && it.h == h } else null
        } ?: Luma(w, h)
        l.ts = ts
        l.frameId = 0
        fill(l)
        for (i in l.px.indices) l.px[i] = TONE[l.px[i].toInt() and 255]
        synchronized(ring) { ring.addLast(l) }
    }

    /** Remember which id the frame taken at [ts] was sent with. */
    fun tag(ts: Long, frameId: Int) = synchronized(ring) { ring.lastOrNull { it.ts == ts }?.frameId = frameId }

    fun sent(frameId: Int): Luma? = synchronized(ring) { ring.lastOrNull { it.frameId == frameId } }

    /** The newest frame not later than [ts] (the picture on screen). */
    fun at(ts: Long): Luma? = synchronized(ring) { ring.lastOrNull { it.ts <= ts } }

    fun after(ts: Long): Luma? = synchronized(ring) { ring.firstOrNull { it.ts > ts } }

    fun exact(ts: Long): Luma? = synchronized(ring) { ring.lastOrNull { it.ts == ts } }

    private var reported = 0L
    private var period = 33_333_333L

    /**
     * The preview is about to draw a new frame. A TextureView reports the timestamp BEFORE
     * it takes the new picture over (that happens on the render thread), so [ts] is the
     * previous one: measured on the phone, 100 % of frames. The new one is a frame later.
     */
    fun previewDraws(ts: Long) {
        if (ts - reported in 5_000_000L..70_000_000L) period = ts - reported
        reported = ts
        val next = ts + period
        val known = after(ts)?.ts ?: 0L
        shown = if (abs(known - next) < period / 2) known else next
    }

    fun clear() = synchronized(ring) { ring.clear(); shown = 0L; reported = 0L }

    private var plane = ByteArray(0)        // camera thread only

    /**
     * Copy a camera Y plane. Upright pixel (x, y) of the visible ow x oh crop is at
     * [base] + x * [stepX] + y * [stepY]; every output pixel averages 2x2 of them.
     * (The plane is fetched in one go: single reads from a camera buffer are slow, and
     * this copy has to be ready before the same frame reaches the screen.)
     */
    fun copyPlane(l: Luma, buf: ByteBuffer, base: Int, stepX: Int, stepY: Int, ow: Int, oh: Int) {
        val src = buf.duplicate()
        src.rewind()
        if (plane.size < src.remaining()) plane = ByteArray(src.remaining())
        src.get(plane, 0, src.remaining())
        val p = plane
        val cols = IntArray(l.w) { ((it * ow / l.w).coerceAtMost(ow - 2)) * stepX }
        var o = 0
        for (y in 0 until l.h) {
            val row = base + (y * oh / l.h).coerceAtMost(oh - 2) * stepY
            for (x in 0 until l.w) {
                val i = row + cols[x]
                l.px[o++] = (((p[i].toInt() and 255) + (p[i + stepX].toInt() and 255) +
                    (p[i + stepY].toInt() and 255) + (p[i + stepX + stepY].toInt() and 255)) shr 2).toByte()
            }
        }
    }

    // ---- matching (one thread: the overlay's) ------------------------------
    private val gx = IntArray(24)
    private val gy = IntArray(24)
    private var nx = 0
    private var ny = 0

    private fun cost(a: Luma, b: Luma, dx: Int, dy: Int): Float {
        var sum = 0
        var n = 0
        for (j in 0 until ny) {
            val v = gy[j] + dy
            if (v < 0 || v >= b.h) continue
            val ra = gy[j] * a.w
            val rb = v * b.w
            for (i in 0 until nx) {
                val u = gx[i] + dx
                if (u < 0 || u >= b.w) continue
                sum += abs((a.px[ra + gx[i]].toInt() and 255) - (b.px[rb + u].toInt() and 255))
                n++
            }
        }
        return if (n * 2 < nx * ny) BAD else sum.toFloat() / n
    }

    private fun subPixel(before: Float, at: Float, next: Float): Float {
        val d = before - 2 * at + next
        return if (d <= 1e-6f || before >= BAD || next >= BAD) 0f
        else (0.5f * (before - next) / d).coerceIn(-0.5f, 0.5f)
    }

    /**
     * How far the content of a box (0..1) moved from frame [a] to frame [b].
     * [starts]: likely shifts as x, y pairs (frame units), [startCount] pairs used.
     * Writes the shift into [out]; false if the box shows nothing to hold on to.
     */
    fun shift(a: Luma, b: Luma, bx1: Float, by1: Float, bx2: Float, by2: Float,
              starts: FloatArray, startCount: Int, out: FloatArray, grid: Int = 16): Boolean {
        if (a.w != b.w || a.h != b.h) return false
        val w = a.w
        val h = a.h
        val mx = (bx2 - bx1) * w * 0.06f          // corners show the background
        val my = (by2 - by1) * h * 0.06f
        var x1 = bx1 * w + mx
        var x2 = bx2 * w - mx
        var y1 = by1 * h + my
        var y2 = by2 * h - my
        val ex = max(0f, (MIN_PATCH - (x2 - x1)) / 2)
        val ey = max(0f, (MIN_PATCH - (y2 - y1)) / 2)
        x1 = max(0f, x1 - ex); x2 = min(w - 1f, x2 + ex)
        y1 = max(0f, y1 - ey); y2 = min(h - 1f, y2 + ey)
        if (x2 - x1 < 4 || y2 - y1 < 4) return false
        nx = min(grid, (x2 - x1).toInt() + 1)
        ny = min(grid, (y2 - y1).toInt() + 1)
        for (i in 0 until nx) gx[i] = (x1 + (x2 - x1) * i / (nx - 1)).toInt()
        for (i in 0 until ny) gy[i] = (y1 + (y2 - y1) * i / (ny - 1)).toInt()

        // Follow every start to its end and keep the best fit. Choosing by the starts alone
        // took the standing background for a car whose start was a few pixels off.
        var dx = 0
        var dy = 0
        var fit = Float.MAX_VALUE
        for (k in 0 until startCount) {
            val sx = (starts[2 * k] * w).roundToInt()
            val sy = (starts[2 * k + 1] * h).roundToInt()
            var x = sx
            var y = sy
            var best = cost(a, b, x, y)
            var step = STEP
            while (step >= 1) {
                val cx = x
                val cy = y
                for (i in -1..1) for (j in -1..1) {
                    if (i == 0 && j == 0) continue
                    val tx = cx + i * step
                    val ty = cy + j * step
                    val c = cost(a, b, tx, ty) + PENALTY * (abs(tx - sx) + abs(ty - sy))
                    if (c < best) { best = c; x = tx; y = ty }
                }
                if (x == cx && y == cy) step /= 2
            }
            val c = cost(a, b, x, y)
            if (c < fit) { fit = c; dx = x; dy = y }
        }
        val c = cost(a, b, dx, dy)
        if (c >= BAD) return false
        out[0] = (dx + subPixel(cost(a, b, dx - 1, dy), c, cost(a, b, dx + 1, dy))) / w
        out[1] = (dy + subPixel(cost(a, b, dx, dy - 1), c, cost(a, b, dx, dy + 1))) / h
        return true
    }
}

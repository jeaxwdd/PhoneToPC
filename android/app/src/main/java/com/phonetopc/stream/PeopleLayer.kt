package com.phonetopc.stream

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Draws the people analysis on the boxes OverlayView follows: the body's lines, the face's
 * outline, the hands and a card with everything found out about the person.
 */
class PeopleLayer(context: Context, private val labelFont: Typeface, private val boldFont: Typeface) {

    private companion object {
        // Not heard of for this long: not analysed any more. A PC without a graphics card needs
        // 1.5 s per look, so it follows the pace at which the person's news arrive.
        const val FRESH_NS = 700_000_000L
        const val SLOWEST_NS = 5_000_000_000L
        const val SMOOTH_NS = 60_000_000.0
        const val SEEN = 0.35f                      // like server/people.py
        const val BODY = 0xFF34D399.toInt()
        const val FACE = 0xFF67E8F9.toInt()
        const val HAND = 0xFFFBBF24.toInt()
        const val SHADE = 0xFF0B0F14.toInt()
        const val MAX_CARDS = 3

        // The order is the one in server/people.py: ITEMS, STATES, COLORS.
        val ITEMS = intArrayOf(R.string.tag_phone, R.string.tag_tablet, R.string.tag_laptop, R.string.tag_camera,
            R.string.tag_microphone, R.string.tag_remote, R.string.tag_book, R.string.tag_pen, R.string.tag_bottle,
            R.string.tag_cup, R.string.tag_food, R.string.tag_cutlery, R.string.tag_knife, R.string.tag_scissors,
            R.string.tag_umbrella, R.string.tag_bag, R.string.tag_backpack, R.string.tag_suitcase, R.string.tag_box,
            R.string.tag_flower, R.string.tag_ball, R.string.tag_racket, R.string.tag_toy, R.string.tag_guitar,
            R.string.tag_tool, R.string.tag_toothbrush, R.string.tag_glasses, R.string.tag_sunglasses, R.string.tag_hat,
            R.string.tag_helmet, R.string.tag_headphones, R.string.tag_tie, R.string.tag_scarf, R.string.tag_watch)
        val STATES = intArrayOf(R.string.tag_standing, R.string.tag_walking, R.string.tag_sitting, R.string.tag_crouching,
            R.string.tag_lying, R.string.tag_front, R.string.tag_back, R.string.tag_left, R.string.tag_right,
            R.string.tag_hands_up, R.string.tag_hand_up, R.string.tag_on_phone, R.string.tag_smiling,
            R.string.tag_mouth_open, R.string.tag_eyes_closed, R.string.tag_look_camera, R.string.tag_look_left,
            R.string.tag_look_right, R.string.tag_look_up, R.string.tag_look_down, R.string.tag_open_hand,
            R.string.tag_fist, R.string.tag_thumbs_up, R.string.tag_victory, R.string.tag_pointing)
        const val FIRST_FACE = 12                   // index in STATES
        const val FIRST_HAND = 20
        val COLORS = intArrayOf(R.string.color_black, R.string.color_white, R.string.color_grey, R.string.color_red,
            R.string.color_orange, R.string.color_yellow, R.string.color_green, R.string.color_blue,
            R.string.color_purple, R.string.color_pink, R.string.color_brown, R.string.color_beige)
        val SWATCHES = intArrayOf(0xFF111111.toInt(), 0xFFFFFFFF.toInt(), 0xFF9CA3AF.toInt(), 0xFFEF4444.toInt(),
            0xFFF97316.toInt(), 0xFFFACC15.toInt(), 0xFF22C55E.toInt(), 0xFF3B82F6.toInt(), 0xFFA855F7.toInt(),
            0xFFF472B6.toInt(), 0xFF92572B.toInt(), 0xFFD9C3A0.toInt())
    }

    private class Row(val name: String, val text: String, val swatch: Int = 0)

    /** What is on the screen for one person; the points glide to the newest ones. */
    private class Shown {
        var info: PersonInfo? = null
        var body = FloatArray(0)
        var face: FloatArray? = null
        var hands: List<FloatArray> = emptyList()
        var tags: IntArray? = null
        var rows: List<Row> = emptyList()
        var metres = 0f
        var side = 0                                // 0 right of the box, 1 left
    }

    private class Arrived(val info: PersonInfo, val at: Long, val keep: Long)

    private val text = context.resources
    private val dp = text.displayMetrics.density
    private val newest = ConcurrentHashMap<Int, Arrived>()
    private val shown = HashMap<Int, Shown>()
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val words = Paint(Paint.ANTI_ALIAS_FLAG)
    private val buffer = FloatArray(4 * 160)
    private val card = RectF()
    private var step = 1f
    private var cards = 0

    /** Any thread. */
    fun put(info: PersonInfo) {
        val old = newest[info.trackId]
        val now = System.nanoTime()
        if (old != null && info.seq < old.info.seq && now - old.at < FRESH_NS) return      // overtaken on the way
        // The first one waits for the second as long as the slowest PC needs.
        newest[info.trackId] = Arrived(info, now, if (old == null) SLOWEST_NS else ((now - old.at) * 5 / 2).coerceIn(FRESH_NS, SLOWEST_NS))
    }

    fun clear() {
        newest.clear()
        shown.clear()
    }

    /** Once per drawn picture, before the people. */
    fun begin(now: Long, dtNanos: Double) {
        step = (1.0 - exp(-dtNanos / SMOOTH_NS)).toFloat()
        cards = 0
        newest.values.removeIf { now - it.at > it.keep }
        shown.keys.retainAll(newest.keys)
        for ((id, a) in newest) glide(shown.getOrPut(id) { Shown() }, a.info)
    }

    private fun glide(s: Shown, p: PersonInfo) {
        if (s.info == null) s.body = p.body.copyOf() else move(s.body, p.body)
        s.face = p.face?.let { to -> s.face?.also { move(it, to) } ?: to.copyOf() }
        s.hands = if (s.hands.size != p.hands.size || s.hands.zip(p.hands).any { (a, b) -> hypot(a[0] - b[0], a[1] - b[1]) > 0.3f })
            p.hands.map { it.copyOf() } else s.hands.onEachIndexed { i, h -> move(h, p.hands[i]) }
        if (s.info !== p) {
            s.info = p
            s.metres = if (s.metres == 0f || p.metres == 0f) p.metres else s.metres + (p.metres - s.metres) * 0.2f
            val tags = p.tags + s.metres.roundToInt()
            if (!tags.contentEquals(s.tags)) {
                s.tags = tags
                s.rows = rows(p.tags, s.metres.roundToInt())
            }
        }
    }

    private fun move(from: FloatArray, to: FloatArray) {
        for (i in from.indices) from[i] += (to[i] - from[i]) * step
    }

    private fun rows(tags: IntArray, metres: Int): List<Row> {
        fun names(range: IntRange, base: Int, table: IntArray) =
            tags.filter { it in range && it - base < table.size }.joinToString(" · ") { text.getString(table[it - base]) }
        val out = ArrayList<Row>(8)
        fun add(title: Int, value: String, swatch: Int = 0) {
            if (value.isNotEmpty()) out += Row(text.getString(title), value, swatch)
        }
        add(R.string.row_held, names(PersonInfo.HELD until PersonInfo.WORN, PersonInfo.HELD, ITEMS))
        add(R.string.row_worn, names(PersonInfo.WORN until PersonInfo.STATE, PersonInfo.WORN, ITEMS))
        val state = PersonInfo.STATE
        add(R.string.row_body, names(state until state + FIRST_FACE, state, STATES))
        add(R.string.row_face, names(state + FIRST_FACE until state + FIRST_HAND, state, STATES))
        add(R.string.row_hand, names(state + FIRST_HAND until PersonInfo.TOP, state, STATES))
        for (t in tags) {
            if (t < PersonInfo.TOP) continue
            val color = (t - PersonInfo.TOP) % 16
            if (color < COLORS.size) add(if (t < PersonInfo.BOTTOM) R.string.row_top else R.string.row_bottom,
                text.getString(COLORS[color]), SWATCHES[color])
        }
        if (metres > 0) add(R.string.row_distance, "~$metres m")
        return out
    }

    // ------------------------------------------------------------------
    // Body, face, hands
    // ------------------------------------------------------------------

    /** Lines of the person in this box (view pixels). */
    fun drawFigure(canvas: Canvas, id: Int, left: Float, top: Float, w: Float, h: Float, alpha: Int) {
        val s = shown[id] ?: return
        val thick = (w * 0.012f).coerceIn(1.2f * dp, 3f * dp)
        val b = s.body
        var n = 0
        val bones = PersonInfo.BONES
        for (i in bones.indices step 2) {
            val p = bones[i] * 3
            val q = bones[i + 1] * 3
            if (b[p + 2] < SEEN || b[q + 2] < SEEN) continue
            n = segment(n, left + b[p] * w, top + b[p + 1] * h, left + b[q] * w, top + b[q + 1] * h)
        }
        strokes(canvas, n, BODY, thick, alpha)
        for (i in (if (s.face == null) 0 else 5) until PersonInfo.BODY_POINTS) {
            if (b[i * 3 + 2] < SEEN) continue
            val x = left + b[i * 3] * w
            val y = top + b[i * 3 + 1] * h
            fill.color = SHADE; fill.alpha = alpha * 2 / 3
            canvas.drawCircle(x, y, thick * 1.6f, fill)
            fill.color = Color.WHITE; fill.alpha = alpha
            canvas.drawCircle(x, y, thick * 1.1f, fill)
        }
        s.face?.let { f ->
            n = 0
            var at = 0
            for (outline in PersonInfo.FACE_OUTLINES) {
                val count = abs(outline)
                if (count == 4) {                   // an iris: four points on a circle
                    val p = at * 2
                    iris(canvas, left + (f[p] + f[p + 4]) / 2 * w, top + (f[p + 1] + f[p + 5]) / 2 * h,
                        hypot((f[p] - f[p + 4]) * w, (f[p + 1] - f[p + 5]) * h) / 2, thick * 0.45f, alpha)
                    at += count
                    continue
                }
                for (i in 0 until if (outline > 0) count else count - 1) {
                    val p = (at + i) * 2
                    val q = (at + (i + 1) % count) * 2
                    n = segment(n, left + f[p] * w, top + f[p + 1] * h, left + f[q] * w, top + f[q + 1] * h)
                }
                at += count
            }
            strokes(canvas, n, FACE, thick * 0.55f, alpha)
        }
        for (hand in s.hands) {
            n = 0
            val fingers = PersonInfo.FINGERS
            for (i in fingers.indices step 2) {
                val p = fingers[i] * 2
                val q = fingers[i + 1] * 2
                n = segment(n, left + hand[p] * w, top + hand[p + 1] * h, left + hand[q] * w, top + hand[q + 1] * h)
            }
            strokes(canvas, n, HAND, thick * 0.7f, alpha)
        }
    }

    private fun iris(canvas: Canvas, x: Float, y: Float, radius: Float, width: Float, alpha: Int) {
        line.color = Color.WHITE
        line.alpha = alpha
        line.strokeWidth = width
        canvas.drawCircle(x, y, radius, line)
    }

    private fun segment(n: Int, x1: Float, y1: Float, x2: Float, y2: Float): Int {
        buffer[n] = x1; buffer[n + 1] = y1; buffer[n + 2] = x2; buffer[n + 3] = y2
        return n + 4
    }

    private fun strokes(canvas: Canvas, n: Int, color: Int, width: Float, alpha: Int) {
        line.color = SHADE
        line.alpha = alpha / 2
        line.strokeWidth = width + 1.5f * dp
        canvas.drawLines(buffer, 0, n, line)
        line.color = color
        line.alpha = alpha
        line.strokeWidth = width
        canvas.drawLines(buffer, 0, n, line)
    }

    // ------------------------------------------------------------------
    // Card
    // ------------------------------------------------------------------

    /** The card beside the box (view pixels); the nearest people come first and get theirs. */
    fun drawCard(canvas: Canvas, id: Int, box: RectF, viewW: Float, viewH: Float, alpha: Int,
                 taken: (Float, Float, Float, Float) -> Boolean, occupy: (Float, Float, Float, Float) -> Unit) {
        val s = shown[id] ?: return
        if (s.rows.isEmpty() || cards >= MAX_CARDS) return
        val size = 11.5f * dp
        val lineH = size * 1.5f
        val pad = 7f * dp
        val gap = 6f * dp
        words.textSize = size
        words.typeface = labelFont
        val nameW = s.rows.maxOf { words.measureText(it.name) } + gap
        words.typeface = boldFont
        val dot = size * 0.9f
        val wanted = s.rows.maxOf { words.measureText(it.text) + if (it.swatch != 0) dot else 0f }
        val w = minOf(nameW + wanted + 2 * pad, viewW * 0.62f)
        val h = s.rows.size * lineH + 2 * pad * 0.8f
        val valueW = w - nameW - 2 * pad
        if (valueW < 30f * dp) return

        // Beside the person (the same side as last time first), above them, else on their lower part.
        var found = false
        val above = box.top - 26f * dp - h              // leaves room for the label
        for (place in 0 until 4) {
            val side = if (place < 2) (s.side + place) % 2 else place
            val x = when (side) {
                0 -> box.right + gap
                1 -> box.left - gap - w
                else -> box.centerX() - w / 2
            }
            if (side < 2 && (x < 0f || x + w > viewW) || side == 2 && above < 2f) continue
            val cx = x.coerceIn(2f, maxOf(2f, viewW - w - 2f))
            val cy = (if (side < 2) box.top else if (side == 2) above else minOf(box.bottom, viewH) - h - gap)
                .coerceIn(2f, maxOf(2f, viewH - h - 2f))
            if (taken(cx, cy, cx + w, cy + h)) continue
            card.set(cx, cy, cx + w, cy + h)
            if (side < 2) s.side = side
            found = true
            break
        }
        if (!found) return                          // crowd: lines only
        cards++
        occupy(card.left, card.top, card.right, card.bottom)
        fill.color = SHADE
        fill.alpha = alpha * 3 / 4
        canvas.drawRoundRect(card, 8f * dp, 8f * dp, fill)
        var y = card.top + pad * 0.8f + lineH * 0.72f
        for (row in s.rows) {
            words.typeface = labelFont
            words.color = 0xFFA7B0BC.toInt()
            words.alpha = alpha
            canvas.drawText(row.name, card.left + pad, y, words)
            words.typeface = boldFont
            words.color = Color.WHITE
            words.alpha = alpha
            var x = card.left + pad + nameW
            if (row.swatch != 0) {
                fill.color = Color.WHITE; fill.alpha = alpha / 2
                canvas.drawCircle(x + dot * 0.35f, y - size * 0.36f, dot * 0.36f, fill)
                fill.color = row.swatch; fill.alpha = alpha
                canvas.drawCircle(x + dot * 0.35f, y - size * 0.36f, dot * 0.30f, fill)
                x += dot
            }
            val room = card.right - pad - x
            val full = words.measureText(row.text)
            if (full > room) words.textScaleX = (room / full).coerceAtLeast(0.6f)
            canvas.drawText(row.text, 0, words.breakText(row.text, true, room, null), x, y, words)
            words.textScaleX = 1f
            y += lineH
        }
    }
}

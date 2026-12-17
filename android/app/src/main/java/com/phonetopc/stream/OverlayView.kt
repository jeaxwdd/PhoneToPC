package com.phonetopc.stream

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Picture
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import androidx.core.content.res.ResourcesCompat
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.roundToInt

/**
 * Detection overlay: one box + label per tracked object, the read licence plate
 * drawn on the vehicle.
 *
 * Staying on the object
 * ---------------------
 * The PC says where each object was on one exact frame, ~100 ms ago. [BoxFollower]
 * finds the same pixels again in the picture that is on the screen right now, so a
 * box moves exactly when and as far as its object does. No velocity guess: shaking
 * hands and a turning car do not make the boxes swim. Corrections from the PC are
 * blended in over ~0.1 s. Boxes fade in and out; the draw path allocates nothing.
 *
 * Geometry: boxes are normalised 0..1 over the 4:3 analysed frame, and this view
 * covers the same rectangle (CameraSurfaceHost), so 0..1 maps 1:1.
 */
class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    companion object {
        /** Outlives the view: the limit still holds after the phone is turned or the panel hidden. */
        private val limit = SpeedLimit()

        private const val TRAFFIC_LIGHT = 9
        private const val AIRPLANE = 4
        private const val HELICOPTER = 80               // the PC's own number, not COCO
        private const val SKY = 0xFF38BDF8.toInt()

        /** Display labels by COCO id (only streamed classes need one). */
        private val LABEL_RES = intArrayOf(
            0, R.string.label_person, 1, R.string.label_bicycle, 2, R.string.label_car,
            3, R.string.label_motorcycle, 5, R.string.label_bus, 7, R.string.label_truck,
            14, R.string.label_bird, 15, R.string.label_cat, 16, R.string.label_dog,
            17, R.string.label_horse, 18, R.string.label_sheep, 19, R.string.label_cow,
            20, R.string.label_elephant, 21, R.string.label_bear, 22, R.string.label_zebra,
            23, R.string.label_giraffe, AIRPLANE, R.string.label_airplane, HELICOPTER, R.string.label_helicopter)

        // by lit lamp: unknown, red, yellow, green
        private val LIGHT_COLORS = intArrayOf(0xFF9CA3AF.toInt(), 0xFFFF2D2D.toInt(),
            0xFFFFC400.toInt(), 0xFF00E05A.toInt())
        private val LIGHT_RES = intArrayOf(R.string.label_traffic_light, R.string.label_light_red,
            R.string.label_light_yellow, R.string.label_light_green)
        private const val DARK = 0xFF0B0F14.toInt()
        // dot of a vehicle's label: unknown, stopped, moving
        private val MOTION_COLORS = intArrayOf(0xFFFFFFFF.toInt(), 0xFFFBBF24.toInt(), 0xFF34D399.toInt())

        private const val DANGER = 0xFFFF2D2D.toInt()
        private const val WARN_NS = 2_500_000_000L       // the text is shown this long
        private const val CAPTION_NS = 4_500_000_000L
        private const val NUMBERS_NS = 300_000_000L      // numbers change this often: readable
        // With GPS the safe gap follows our speed: the way driven in this time, at least CLOSE_M.
        private const val GAP_S = 0.9f
        private const val CLOSE_M = 5.5f
        private const val DRIVING = 2.8f                 // m/s: below, a small gap is just a queue
        private const val CALM_NS = 1_500_000_000L       // quiet for this long: the next one is new

        const val CAT_PERSON = 0
        const val CAT_VEHICLE = 1
        const val CAT_ANIMAL = 2
        const val CAT_OTHER = 3

        private const val WARN_SPEED = 5
        private const val SPEED_AGAIN_NS = 20_000_000_000L      // still too fast: say it again

        fun category(cls: Int): Int = when (cls) {
            0 -> CAT_PERSON
            1, 2, 3, 5, 7, AIRPLANE, HELICOPTER -> CAT_VEHICLE
            in 14..23 -> CAT_ANIMAL
            else -> CAT_OTHER
        }

        private val CAT_COLORS = intArrayOf(
            0xFF34D399.toInt(),   // person  - emerald
            0xFFFFFFFF.toInt(),   // vehicle - white
            0xFFFBBF24.toInt(),   // animal  - amber
            0xFFE5E7EB.toInt(),   // other   - light grey
        )

        /** A correction from the PC is blended in this slowly, the motion itself is not. */
        private const val CORRECTION_TAU_NS = 120_000_000.0
        private const val SIZE_TAU_NS = 50_000_000.0
        /** Never guess further than this when the shown frame has no copy (yet). */
        private const val MAX_GUESS_NS = 60_000_000L
        private const val FADE_IN_NS = 120_000_000.0
        private const val FADE_OUT_NS = 180_000_000.0
        /** A box missing from the stream this long is gone (after its fade). */
        private const val TRACK_GRACE_NS = 160_000_000L
        /** The camera gave no picture for this long: draw anyway. */
        private const val PICTURE_WAIT_NS = 50_000_000L
        private const val MIN_CONFIDENCE = 0.30f
        private const val MAX_BOX_AREA = 0.80f
    }

    private class TrackVis(val id: Int) {
        var cls = 0
        var cat = CAT_OTHER
        // shown box (centre + size), normalised
        var cx = 0f; var cy = 0f; var w = 0f; var h = 0f
        // from the PC: the box on frame [frameId], velocity (1/s)
        var px = 0f; var py = 0f; var pw = 0f; var ph = 0f
        var vx = 0f; var vy = 0f
        var frameId = 0
        var fresh = false
        // measured: centre on the picture taken at [mts] and its velocity (1/s)
        var mx = 0f; var my = 0f; var mvx = 0f; var mvy = 0f
        var mts = 0L
        // what is left of the last correction
        var ox = 0f; var oy = 0f
        var motion = 0
        var danger = 0
        val range = VehicleRange()
        var metresText = ""
        var speedText = ""
        var numbersNanos = 0L
        var packetNanos = 0L
        var lastSeenNanos = 0L
        var bornNanos = 0L
        var conf = 0f
        var estimated = false
        var light = 0
        var alpha = 0f
        // label cache (no string building per frame)
        // plate
        var plate: PlateInfo? = null
        var plateText = ""
        var plateShownFor = ""
    }

    private val density = resources.displayMetrics.density
    private val scaled = resources.displayMetrics.scaledDensity
    /** Class id -> name in the app's language (values-xx/strings.xml). */
    private val labels = HashMap<Int, String>().also { m ->
        for (i in LABEL_RES.indices step 2) m[LABEL_RES[i]] = resources.getString(LABEL_RES[i + 1])
    }
    private val lightLabels = Array(4) { resources.getString(LIGHT_RES[it]) }
    private val objectLabel = resources.getString(R.string.label_object)
    private val motionLabels = arrayOf("", " · " + resources.getString(R.string.label_stopped),
        " · " + resources.getString(R.string.label_moving))
    private val warnTexts = arrayOf("", resources.getString(R.string.warn_close), resources.getString(R.string.warn_brake),
        resources.getString(R.string.warn_animal), resources.getString(R.string.warn_person),
        resources.getString(R.string.warn_speed))
    private val signs = SignBook(context)
    private var tooFast = false
    private var speedStart = 0L
    private var warnLevel = 0
    private var warnStart = 0L
    private var warnSeen = 0L
    private val fullLabels = HashMap<Int, String>()      // class * 4 + motion -> "Car · Moving"

    private val labelFont: Typeface =
        ResourcesCompat.getFont(context, R.font.barlow_semibold) ?: Typeface.DEFAULT_BOLD
    private val plateFont: Typeface =
        ResourcesCompat.getFont(context, R.font.barlow_bold) ?: Typeface.DEFAULT_BOLD

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = density               // hairline
    }
    private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
        color = Color.BLACK
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.SQUARE
        strokeWidth = 2f * density
    }
    private val lightPaint = Paint().apply { style = Paint.Style.STROKE }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = labelFont
        color = Color.WHITE
    }
    private val platePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = plateFont
        color = 0xFF111111.toInt()
        letterSpacing = 0.04f
    }
    private val rect2 = RectF()
    private val picturePaint = Paint(Paint.FILTER_BITMAP_FLAG)

    /** The last camera frames; the encoder fills it, the preview tells which one is shown. */
    val follower = BoxFollower()
    private val starts = FloatArray(6)
    private val moved = FloatArray(2)
    // whole-picture shift between two frames (hand shake, panning), measured once per pair
    private var viewFrom = 0L
    private var viewTo = 0L
    private var viewX = 0f
    private var viewY = 0f
    private var viewVx = 0f
    private var viewVy = 0f

    @Volatile
    private var frame: DetectionFrame? = null
    private var lastFrameNanos = 0L
    private var lastDrawNanos = 0L

    @Volatile
    var drawFps = 0f
        private set
    private var windowStart = 0L
    private var windowFrames = 0

    /** Visible objects per category, read by the HUD. */
    val categoryCounts = IntArray(4)
    @Volatile
    var plateCount = 0
        private set

    private val tracks = HashMap<Int, TrackVis>(64)
    private val order = ArrayList<TrackVis>(64)
    /** Label chips already drawn this frame (l, t, r, b): crowds must not stack labels. */
    private val placed = FloatArray(4 * 96)
    private var placedCount = 0
    /** On-screen panels (HUD card, buttons) that labels must not hide under. */
    var blockers: List<View> = emptyList()
    private val blockLoc = IntArray(2)
    private val selfLoc = IntArray(2)

    /** Right edge of a visible blocker that overlaps the rect, or -1. */
    private fun blockerRight(l: Float, t: Float, r: Float, b: Float): Float {
        if (blockers.isEmpty()) return -1f
        getLocationInWindow(selfLoc)
        for (v in blockers) {
            if (v.visibility != VISIBLE) continue
            v.getLocationInWindow(blockLoc)
            val bl = (blockLoc[0] - selfLoc[0]).toFloat()
            val bt = (blockLoc[1] - selfLoc[1]).toFloat()
            if (l < bl + v.width && r > bl && t < bt + v.height && b > bt) return bl + v.width
        }
        return -1f
    }
    private val removeIds = IntArray(128)

    /** On foot: no warnings for the driver; the camera stands, so speeds need no GPS. */
    var walking = false
    /** The people analysis: figures and cards on the people, see [PeopleLayer]. */
    val peopleLayer = PeopleLayer(context, labelFont, plateFont)
    var people = false
        set(value) {
            if (field != value) peopleLayer.clear()
            field = value
            invalidate()
        }
    /** Our own speed from GPS in m/s, NaN = unknown. */
    var ownSpeed = Float.NaN
    /** The same as the PC sees it on the road: stands in while there is no GPS. */
    private var cameraSpeed = Float.NaN
    /** Focal length / longer side of the camera picture, from the phone's own lens. */
    var focal = 0.75f
    private var focalW = 1f
    private var focalH = 1f

    private var captionTitle = ""
    private var captionText = ""
    private var captionStart = 0L

    /** Film-style caption in the lower part of the picture; fades by itself. */
    fun caption(title: String, text: String) {
        captionTitle = title.uppercase(resources.configuration.locales[0])
        captionText = text
        captionStart = System.nanoTime()
        invalidate()
    }

    /** Set while a video is recorded: gets what is drawn over each camera frame. */
    var recorder: VideoRecorder? = null
        set(value) { field = value; invalidate() }        // it draws on by itself from here

    /** Focal length in widths / heights of the visible part (the camera gives 16:9 or 3:4). */
    private fun measureLens() {
        val aspect = width / height.toFloat()
        val fullW = if (aspect > 1f) 1f else 0.75f
        val fullH = if (aspect > 1f) 0.5625f else 1f
        focalW = focal / minOf(fullW, fullH * aspect)
        focalH = focal / minOf(fullH, fullW / aspect)
    }

    /** 0 fine, 1 too close, 2 the gap closes fast, 3 an animal in front, 4 a person in front. */
    private fun dangerOf(vis: TrackVis, d: Detection): Int = when {
        walking || people || d.danger == 0 && (vis.cat == CAT_PERSON || vis.cat == CAT_ANIMAL) -> 0
        vis.cat == CAT_PERSON -> 4
        vis.cat == CAT_ANIMAL -> 3
        ownSpeed.isNaN() -> d.danger                       // the PC knows no speed: fixed distance
        ownSpeed < DRIVING -> 0
        d.danger == 2 -> 2
        VehicleRange.ahead(vis.px, vis.py, vis.pw, vis.ph) &&
            vis.range.metres < maxOf(CLOSE_M, ownSpeed * GAP_S) * (if (vis.danger > 0) 1.15f else 1f) -> 1
        else -> 0
    }

    /** Signs of this frame -> the limit that holds; says once when it is exceeded. */
    private fun checkSpeed(now: Long) {
        // The nearest one counts if two are in sight (exit lane, the next village).
        tracks.values.filter { it.cls >= SignBook.FIRST && it.lastSeenNanos == lastFrameNanos }
            .sortedBy { it.ph }.forEach { limit.see(signs.key(it.cls), signs.british, now) }
        limit.tick(now)
        val fast = !walking && !people && limit.exceeded(ownSpeed)
        if (fast && (!tooFast || now - speedStart > SPEED_AGAIN_NS)) speedStart = now
        tooFast = fast
    }

    private fun updateNumbers(vis: TrackVis, now: Long) {
        if (now - vis.numbersNanos < NUMBERS_NS) return
        vis.numbersNanos = now
        val m = vis.range.metres
        vis.metresText = if (m < VehicleRange.MAX_GAP) m.roundToInt().toString() else ""
        val own = if (ownSpeed.isNaN()) cameraSpeed else ownSpeed
        val v = if (walking || !own.isNaN()) vis.range.speed(own, walking) else Float.NaN
        val about = if (walking || !ownSpeed.isNaN()) "" else "~"      // only GPS is exact
        vis.speedText = when {
            v.isNaN() || vis.metresText.isEmpty() -> ""
            vis.motion == 1 && v < 4f || v < 0.8f -> "0"   // the PC sees it stand still on the street
            else -> about + (v * 3.6f).coerceAtMost(250f).roundToInt()
        }
    }

    /** Publish a snapshot (any thread). O(1), never blocks. */
    fun setFrame(newFrame: DetectionFrame) {
        frame = newFrame
        if (tracks.isEmpty()) postInvalidateOnAnimation()      // else it is drawn with the next picture
    }

    fun reset() {
        frame = null
        follower.clear()
        post {
            tracks.clear()
            categoryCounts.fill(0)
            plateCount = 0
            drawFps = 0f
            windowFrames = 0
            windowStart = 0L
            invalidate()
        }
    }

    fun detectionCount(): Int = categoryCounts.sum()

    // ------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------
    private fun consumeNewest() {
        val snapshot = frame ?: return
        if (snapshot.receivedAtNanos == lastFrameNanos) return
        lastFrameNanos = snapshot.receivedAtNanos
        val t = snapshot.receivedAtNanos
        var danger = 0
        measureLens()
        cameraSpeed = snapshot.cameraSpeed

        for (d in snapshot.detections) {
            if (d.confidence < MIN_CONFIDENCE) continue
            val vis = tracks[d.trackId] ?: TrackVis(d.trackId).also {
                tracks[d.trackId] = it
                it.bornNanos = t
            }
            if (vis.cls != d.classId || vis.cat == CAT_OTHER) {
                vis.cls = d.classId
                vis.cat = category(d.classId)
            }
            if (vis.frameId != snapshot.frameId) {       // the stream repeats a frame's boxes
                vis.frameId = snapshot.frameId
                vis.fresh = true
                vis.px = (d.x1 + d.x2) * 0.5f
                vis.py = (d.y1 + d.y2) * 0.5f
                vis.pw = d.x2 - d.x1
                vis.ph = d.y2 - d.y1
                vis.vx = d.vx
                vis.vy = d.vy
                vis.packetNanos = t
                vis.range.add(follower.sent(snapshot.frameId)?.ts ?: t,
                    VehicleRange.gap(d.classId, vis.px, vis.py, vis.pw, vis.ph, focalW, focalH))
            }
            vis.conf = d.confidence
            vis.estimated = d.estimated
            vis.light = d.light
            vis.motion = d.motion
            vis.danger = dangerOf(vis, d)
            danger = maxOf(danger, vis.danger)
            updateNumbers(vis, t)
            vis.lastSeenNanos = t
            val plate = d.plate
            vis.plate = plate
            if (plate != null && plate.text != vis.plateShownFor) {
                vis.plateShownFor = plate.text
                vis.plateText = PlateInfo.format(plate.text)
            }
            if (vis.w == 0f) { vis.w = vis.pw; vis.h = vis.ph }
        }
        checkSpeed(t)
        if (t - warnSeen > CALM_NS || walking || people) warnLevel = 0
        if (danger > 0) warnSeen = t
        if (danger > warnLevel) {               // new or worse: say it once, the red box stays
            warnLevel = danger
            warnStart = t
        }
    }

    /** Shift of a track's box from frame [base] to the picture [pic], into [moved]. */
    private fun shiftTo(vis: TrackVis, base: BoxFollower.Luma, pic: BoxFollower.Luma) {
        moved[0] = 0f
        moved[1] = 0f
        if (pic === base) return
        val age = (pic.ts - base.ts) / 1e9f
        if (viewFrom != base.ts || viewTo != pic.ts) {
            starts[0] = 0f; starts[1] = 0f
            starts[2] = viewVx * age; starts[3] = viewVy * age
            val ok = follower.shift(base, pic, 0f, 0f, 1f, 1f, starts, 2, moved, 24)
            viewX = if (ok) moved[0] else 0f
            viewY = if (ok) moved[1] else 0f
            viewFrom = base.ts; viewTo = pic.ts
            viewVx = viewX / age; viewVy = viewY / age
        }
        starts[0] = viewX; starts[1] = viewY
        starts[2] = vis.vx * age; starts[3] = vis.vy * age
        var n = 2
        if (vis.mts != 0L) {
            val g = (pic.ts - vis.mts) / 1e9f
            starts[4] = vis.mx + vis.mvx * g - vis.px
            starts[5] = vis.my + vis.mvy * g - vis.py
            n = 3
        }
        if (!follower.shift(base, pic, vis.px - vis.pw / 2, vis.py - vis.ph / 2,
                vis.px + vis.pw / 2, vis.py + vis.ph / 2, starts, n, moved)) {
            moved[0] = viewX                            // nothing to hold on to: go with the picture
            moved[1] = viewY
        }
    }

    /** Put the box on the object in the picture that is on the screen. */
    private fun place(vis: TrackVis, now: Long) {
        val base = follower.sent(vis.frameId)
        val shown = follower.shown
        if (base == null || shown == 0L) {              // frame unknown: all that is left is a guess
            val age = (now - vis.packetNanos).coerceIn(0L, MAX_GUESS_NS) / 1e9f
            vis.mts = 0L
            vis.cx = vis.px + vis.vx * age
            vis.cy = vis.py + vis.vy * age
            return
        }
        var pic = follower.at(shown) ?: base
        if (pic.ts < base.ts) pic = base
        if (vis.fresh && vis.mts != 0L && vis.mts >= base.ts) {
            // New box from the PC: find it on the picture measured last. The difference is
            // the PC's correction; blend it in instead of jumping.
            follower.exact(vis.mts)?.let { old ->
                shiftTo(vis, base, old)
                val nx = vis.px + moved[0]
                val ny = vis.py + moved[1]
                vis.ox += vis.mx - nx
                vis.oy += vis.my - ny
                if (abs(vis.ox) > vis.pw * 0.25f || abs(vis.oy) > vis.ph * 0.25f) {
                    vis.ox = 0f; vis.oy = 0f            // way off: jump onto it, do not glide
                }
                vis.mx = nx
                vis.my = ny
            }
        }
        if (vis.fresh || vis.mts != pic.ts) {
            shiftTo(vis, base, pic)
            val nx = vis.px + moved[0]
            val ny = vis.py + moved[1]
            val g = (pic.ts - vis.mts) / 1e9f
            if (vis.mts != 0L && g > 0f) {
                vis.mvx += ((nx - vis.mx) / g - vis.mvx) * 0.6f
                vis.mvy += ((ny - vis.my) / g - vis.mvy) * 0.6f
                // Across the line of sight, without the shake of the hand.
                val across = (vis.mvx - viewVx) * vis.range.metres / focalW
                if (!across.isNaN()) vis.range.across += (across - vis.range.across) * minOf(1f, g / 0.5f)
            } else if (vis.mts == 0L) {
                vis.mvx = vis.vx
                vis.mvy = vis.vy
            }
            vis.mx = nx
            vis.my = ny
            vis.mts = pic.ts
            vis.fresh = false
        }
        // The shown frame's copy is not ready yet: bridge the few ms with the measured motion.
        val lead = (shown - pic.ts).coerceIn(0L, MAX_GUESS_NS) / 1e9f
        vis.cx = vis.mx + vis.mvx * lead + vis.ox
        vis.cy = vis.my + vis.mvy * lead + vis.oy
    }

    /** Gone from the stream while a live box covers it: the same object under a new id. */
    private fun replaced(old: TrackVis): Boolean {
        for (b in tracks.values) {
            if (b.lastSeenNanos != lastFrameNanos || (b.cls == TRAFFIC_LIGHT) != (old.cls == TRAFFIC_LIGHT) ||
                (b.cls >= SignBook.FIRST) != (old.cls >= SignBook.FIRST)) continue
            val iw = minOf(old.cx + old.w / 2, b.cx + b.w / 2) - maxOf(old.cx - old.w / 2, b.cx - b.w / 2)
            val ih = minOf(old.cy + old.h / 2, b.cy + b.h / 2) - maxOf(old.cy - old.h / 2, b.cy - b.h / 2)
            if (iw > 0f && ih > 0f && iw * ih > 0.4f * minOf(old.w * old.h, b.w * b.h)) return true
        }
        return false
    }

    private fun advance(dtNanos: Double, now: Long) {
        val keep = exp(-dtNanos / CORRECTION_TAU_NS).toFloat()
        val sizeA = (1.0 - exp(-dtNanos / SIZE_TAU_NS)).toFloat()
        var removals = 0
        categoryCounts.fill(0)
        var plates = 0
        for (vis in tracks.values) {
            vis.ox *= keep
            vis.oy *= keep
            place(vis, now)
            vis.w += (vis.pw - vis.w) * sizeA
            vis.h += (vis.ph - vis.h) * sizeA

            if (vis.lastSeenNanos != lastFrameNanos && replaced(vis)) {
                if (removals < removeIds.size) removeIds[removals++] = vis.id
                continue
            }
            val missing = now - vis.lastSeenNanos
            if (missing > TRACK_GRACE_NS) {
                vis.alpha -= (dtNanos / FADE_OUT_NS).toFloat()
                if (vis.alpha <= 0f && removals < removeIds.size) removeIds[removals++] = vis.id
            } else {
                vis.alpha = minOf(1f, vis.alpha + (dtNanos / FADE_IN_NS).toFloat())
                categoryCounts[vis.cat]++
                if (vis.plate != null) plates++
            }
        }
        for (i in 0 until removals) tracks.remove(removeIds[i])
        plateCount = plates
    }

    // ------------------------------------------------------------------
    // Draw
    // ------------------------------------------------------------------
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        val now = System.nanoTime()
        val dt = if (lastDrawNanos == 0L) 16.6e6
        else (now - lastDrawNanos).toDouble().coerceIn(2e6, 50e6)
        lastDrawNanos = now

        consumeNewest()
        advance(dt, now)
        if (people) peopleLayer.begin(now, dt)
        val film = recorder?.takeIf { follower.shown != 0L }
        val close = warnLevel > 0 && now - warnStart < WARN_NS
        val fast = !close && tooFast && now - speedStart < WARN_NS
        val warning = close || fast
        val warned = if (close) now - warnStart else if (fast) now - speedStart else -1L
        val warnText = warnTexts[if (fast) WARN_SPEED else warnLevel]
        if (film == null) {
            drawFound(canvas, viewW, viewH, warned, warnText)
        } else {
            val picture = Picture()
            drawFound(picture.beginRecording(width, height), viewW, viewH, warned, warnText)
            picture.endRecording()
            film.add(follower.shown, picture)
            canvas.drawPicture(picture)
        }

        if (windowStart == 0L) windowStart = now
        windowFrames++
        if (now - windowStart >= 1_000_000_000L) {
            drawFps = windowFrames * 1e9f / (now - windowStart)
            windowFrames = 0
            windowStart = now
        }
        val caption = captionStart != 0L && now - captionStart < CAPTION_NS
        if (caption) drawCaption(canvas, viewW, viewH, now - captionStart)
        if (tracks.isNotEmpty() || warning || caption || recorder != null) drawWithNextPicture()
    }

    /** The camera's view inside the preview, if there is one right now. */
    var picture: () -> View? = { null }
    private var waitingSince = 0L
    private val waitForPicture = object : Runnable {
        override fun run() {
            val live = picture()
            if (live != null && !live.isDirty && System.nanoTime() - waitingSince < PICTURE_WAIT_NS) postOnAnimation(this)
            else invalidate()
        }
    }

    /**
     * The boxes move with the picture, so they are drawn when it changes (30 times a second)
     * and not at every refresh of the screen (90): that alone kept the GPU busy.
     */
    private fun drawWithNextPicture() {
        waitingSince = System.nanoTime()
        removeCallbacks(waitForPicture)
        postOnAnimation(waitForPicture)
    }

    /** Everything that also goes into the video: boxes, labels, warning. */
    private fun drawFound(canvas: Canvas, viewW: Float, viewH: Float, warningAge: Long, warnText: String) {
        placedCount = 0
        // Two passes: boxes, then labels (with the plate text) - a neighbour's
        // box outline never paints over a label.
        for (vis in tracks.values) drawTrack(canvas, vis, viewW, viewH, false)
        order.clear()
        order.addAll(tracks.values)
        order.sortByDescending { it.w * it.h }      // the nearest get their text first
        for (vis in order) drawTrack(canvas, vis, viewW, viewH, true)
        drawLimit(canvas, viewH)
        if (warningAge >= 0L) drawWarning(canvas, viewW, warningAge, warnText)
    }

    /** The limit that holds stays in the lower corner; a red ring while we drive faster. */
    private fun drawLimit(canvas: Canvas, viewH: Float) {
        val sign = signs.picture(limit.key) ?: return
        if (walking || people) return
        val h = 52f * density
        val w = h * sign.width / sign.height
        val left = 66f * density                    // right of the night button
        val top = viewH - h - 14f * density
        rect2.set(left, top, left + w, top + h)
        canvas.drawBitmap(sign, null, rect2, picturePaint)
        if (!tooFast) return
        cornerPaint.color = DANGER
        rect2.inset(-5f * density, -5f * density)
        canvas.drawRoundRect(rect2, h / 2, h / 2, cornerPaint)
    }

    private fun fade(age: Long, total: Long, inNs: Double, outNs: Double) =
        (minOf(age / inNs, (total - age) / outNs, 1.0).coerceAtLeast(0.0) * 255).roundToInt()

    private fun drawCaption(canvas: Canvas, viewW: Float, viewH: Float, age: Long) {
        val alpha = fade(age, CAPTION_NS, 500e6, 700e6)
        val y = viewH * 0.80f
        centred(canvas, captionTitle, platePaint, 15f, 0.22f, viewW, y, alpha)
        centred(canvas, captionText, textPaint, 12f, 0.05f, viewW, y + 20f * density, alpha)
    }

    /** One line in the middle, made smaller if the screen is too narrow for it. */
    private fun centred(canvas: Canvas, text: String, paint: Paint, dp: Float, spacing: Float, viewW: Float, y: Float, alpha: Int) {
        val before = paint.letterSpacing
        paint.letterSpacing = spacing
        paint.textSize = dp * density
        val room = viewW - 32f * density
        val w = paint.measureText(text)
        if (w > room) paint.textSize *= room / w
        paint.color = Color.WHITE
        paint.alpha = alpha
        paint.setShadowLayer(4f * density, 0f, density, (alpha * 3 / 4) shl 24)
        canvas.drawText(text, (viewW - paint.measureText(text)) / 2, y, paint)
        paint.clearShadowLayer()
        paint.letterSpacing = before
    }

    /**
     * "24 m   52 km/h" inside the box at its lower left: digits white, units small and dim.
     * One line, two lines or only the metres, whatever fits; a tiny far car gets none.
     */
    private fun drawNumbers(canvas: Canvas, vis: TrackVis, left: Float, top: Float, right: Float, bottom: Float, ai: Int) {
        if (vis.metresText.isEmpty()) return
        val bw = right - left
        val size = (bw * 0.09f).coerceIn(10f * density, 13f * density)
        val pad = size * 0.45f
        val gap = size * 0.75f
        val x = maxOf(left, 0f) + pad
        val y = minOf(bottom, height.toFloat()) - pad
        val mw = numberWidth(vis.metresText, " m", size)
        val sw = if (vis.speedText.isEmpty()) 0f else numberWidth(vis.speedText, " km/h", size)
        val room = bw - 2 * pad
        if (mw > room || y - size < top) return
        val beside = sw > 0f && mw + gap + sw <= room
        val above = sw > 0f && !beside && sw <= room && y - size * 2.3f > top
        val r = x + if (beside) mw + gap + sw else if (above) maxOf(mw, sw) else mw
        val t = y - size * if (above) 2.2f else 1f
        if (overlapsPlaced(x, t, r, y)) return          // a nearer vehicle's text is there
        occupy(x, t, r, y)
        drawNumber(canvas, vis.metresText, " m", x, y, size, ai)
        if (beside) drawNumber(canvas, vis.speedText, " km/h", x + mw + gap, y, size, ai)
        if (above) drawNumber(canvas, vis.speedText, " km/h", x, y - size * 1.2f, size, ai)
    }

    private fun numberWidth(digits: String, unit: String, size: Float): Float {
        platePaint.textSize = size
        textPaint.textSize = size * 0.72f
        return platePaint.measureText(digits) + textPaint.measureText(unit)
    }

    private fun drawNumber(canvas: Canvas, digits: String, unit: String, x: Float, y: Float, size: Float, ai: Int) {
        platePaint.textSize = size
        textPaint.textSize = size * 0.72f
        val shade = (ai * 4 / 5) shl 24
        platePaint.setShadowLayer(2.5f * density, 0f, 0.5f * density, shade)
        textPaint.setShadowLayer(2.5f * density, 0f, 0.5f * density, shade)
        platePaint.color = Color.WHITE
        platePaint.alpha = ai
        textPaint.color = Color.WHITE
        textPaint.alpha = ai * 4 / 5
        canvas.drawText(digits, x, y, platePaint)
        canvas.drawText(unit, x + platePaint.measureText(digits), y, textPaint)
        platePaint.clearShadowLayer()
        textPaint.clearShadowLayer()
    }

    /** Small red pill at the top of the picture, gone by itself. */
    private fun drawWarning(canvas: Canvas, viewW: Float, age: Long, text: String) {
        val alpha = fade(age, WARN_NS, 120e6, 300e6)
        platePaint.textSize = 13f * density
        val pad = 14f * density
        val fit = (viewW - 4 * pad) / platePaint.measureText(text)
        if (fit < 1f) platePaint.textSize *= fit
        val w = platePaint.measureText(text) + 2 * pad
        val h = 27f * density
        val top = 48f * density                    // below the status pill of the sideways screen
        rect2.set((viewW - w) / 2, top, (viewW + w) / 2, top + h)
        fillPaint.color = 0xFFC81E1E.toInt()
        fillPaint.alpha = alpha
        canvas.drawRoundRect(rect2, h / 2, h / 2, fillPaint)
        platePaint.color = Color.WHITE
        platePaint.alpha = alpha
        canvas.drawText(text, rect2.left + pad, top + h / 2 + platePaint.textSize * 0.36f, platePaint)
    }

    private fun drawTrack(canvas: Canvas, vis: TrackVis, viewW: Float, viewH: Float, label: Boolean) {
        if (vis.w * vis.h > MAX_BOX_AREA && vis.danger == 0 && !people) return
        val left = (vis.cx - vis.w * 0.5f) * viewW
        val top = (vis.cy - vis.h * 0.5f) * viewH
        val right = (vis.cx + vis.w * 0.5f) * viewW
        val bottom = (vis.cy + vis.h * 0.5f) * viewH
        val bw = right - left
        val bh = bottom - top
        if (bw < 6f || bh < 6f) return

        val a = (vis.alpha * (if (vis.estimated) 0.6f else 1f)).coerceIn(0f, 1f)
        val ai = (a * 255).roundToInt()
        val isLight = vis.cls == TRAFFIC_LIGHT
        val color = if (isLight) LIGHT_COLORS[vis.light] else if (vis.danger > 0) DANGER
            else if (vis.cls == AIRPLANE || vis.cls == HELICOPTER || vis.cls >= SignBook.FIRST) SKY else CAT_COLORS[vis.cat]
        val pad = if (isLight) 3f * density else 0f     // keep the small lamps uncovered
        if (label) {
            // Seen from behind: frame only, so its lit neighbours stay readable.
            if (isLight && vis.light == 0) return
            drawLabel(canvas, vis, left - pad, top - pad, bw, viewW, color, ai)
            drawNumbers(canvas, vis, left, top, right, bottom, ai)
            if (vis.cls >= SignBook.FIRST) signs.picture(signs.key(vis.cls))?.let { sign ->
                val h = 40f * density               // how it looks from near, beside the small one
                val w = h * sign.width / sign.height
                val x = if (right + 6f * density + w < viewW) right + 6f * density else left - 6f * density - w
                if (overlapsPlaced(x, top, x + w, top + h)) return
                occupy(x, top, x + w, top + h)
                rect2.set(x, top, x + w, top + h)
                picturePaint.alpha = ai
                canvas.drawBitmap(sign, null, rect2, picturePaint)
                picturePaint.alpha = 255
            }
            if (people && vis.cat == CAT_PERSON) {
                rect2.set(left, top, right, bottom)
                peopleLayer.drawCard(canvas, vis.id, rect2, viewW, viewH, ai,
                    { l, t, r, b -> overlapsPlaced(l, t, r, b) || blockerRight(l, t, r, b) >= 0f }, ::occupy)
            }
            return
        }
        if (isLight) {      // own look: solid square-cornered frame in the lamp's colour
            lightPaint.color = DARK
            lightPaint.alpha = (ai * 0.6f).roundToInt()
            lightPaint.strokeWidth = 5f * density
            canvas.drawRect(left - pad, top - pad, right + pad, bottom + pad, lightPaint)
            lightPaint.color = color
            lightPaint.alpha = ai
            lightPaint.strokeWidth = 3f * density
            canvas.drawRect(left - pad, top - pad, right + pad, bottom + pad, lightPaint)
            return
        }

        // Box: hairline with sharp corners, a short slightly heavier tick at each corner.
        haloPaint.alpha = (ai * 0.35f).roundToInt()
        canvas.drawRect(left, top, right, bottom, haloPaint)
        boxPaint.color = color
        boxPaint.alpha = ai
        boxPaint.strokeWidth = if (vis.danger > 0) 3f * density else density
        canvas.drawRect(left, top, right, bottom, boxPaint)
        cornerPaint.color = color
        cornerPaint.alpha = ai
        val c = minOf(6f * density, minOf(bw, bh) * 0.25f)
        canvas.drawLine(left, top, left + c, top, cornerPaint)
        canvas.drawLine(left, top, left, top + c, cornerPaint)
        canvas.drawLine(right, top, right - c, top, cornerPaint)
        canvas.drawLine(right, top, right, top + c, cornerPaint)
        canvas.drawLine(left, bottom, left + c, bottom, cornerPaint)
        canvas.drawLine(left, bottom, left, bottom - c, cornerPaint)
        canvas.drawLine(right, bottom, right - c, bottom, cornerPaint)
        canvas.drawLine(right, bottom, right, bottom - c, cornerPaint)
        if (people && vis.cat == CAT_PERSON) peopleLayer.drawFigure(canvas, vis.id, left, top, bw, bh, ai)
    }

    /**
     * "Araba · Hareketli  34 CAH 11" chip above the box: the name, stopped/moving, then
     * the voted plate in the bold plate font. Size follows the box width.
     */
    private fun drawLabel(canvas: Canvas, vis: TrackVis, left: Float, top: Float, bw: Float,
                          viewW: Float, color: Int, ai: Int) {
        val isLight = vis.cls == TRAFFIC_LIGHT
        val label = if (isLight) lightLabels[vis.light] else fullLabels.getOrPut(vis.cls * 4 + (if (vis.speedText.isEmpty()) vis.motion else 0)) {
            // With the speed in the box, "moving" says nothing new.
            (labels[vis.cls] ?: signs.name(vis.cls) ?: objectLabel) + motionLabels[if (vis.speedText.isEmpty()) vis.motion.coerceAtMost(2) else 0]
        }
        val plate = if (vis.plate != null) vis.plateText else ""
        val size = if (isLight) 12f * scaled else (bw * 0.12f).coerceIn(10f * density, 13f * density)
        textPaint.textSize = size
        val padX = size * 0.45f
        val chipH = size * 1.45f
        val dot = size * 0.32f
        val tw = textPaint.measureText(label)
        platePaint.textSize = size * 1.08f
        val pw = if (plate.isEmpty()) 0f else platePaint.measureText(plate) + size * 0.6f
        val chipW = tw + pw + padX * 2 + dot * 2.2f
        var x = left
        if (x + chipW > viewW - 2f) x = (viewW - chipW - 2f).coerceAtLeast(2f)
        var y = top - chipH - 3f * density
        if (y < 2f || overlapsPlaced(x, y, x + chipW, y + chipH)) {
            y = top + 3f * density                    // no room above: inside the box
            if (overlapsPlaced(x, y, x + chipW, y + chipH)) return   // crowd: box only
        }
        val br = blockerRight(x, y, x + chipW, y + chipH)
        if (br >= 0f) {                               // under the HUD: slide right of it
            x = br + 4f * density
            if (x + chipW > viewW - 2f || overlapsPlaced(x, y, x + chipW, y + chipH)) return
        }
        occupy(x, y, x + chipW, y + chipH)
        rect2.set(x, y, x + chipW, y + chipH)
        fillPaint.color = if (isLight) color else DARK
        fillPaint.alpha = if (isLight) ai else (ai * 0.85f).roundToInt()
        val corner = if (isLight) 2f * density else chipH * 0.5f
        canvas.drawRoundRect(rect2, corner, corner, fillPaint)
        fillPaint.color = if (isLight) DARK else if (vis.motion in 1..2) MOTION_COLORS[vis.motion] else color
        fillPaint.alpha = ai
        canvas.drawCircle(x + padX + dot * 0.5f, y + chipH * 0.5f, dot * 0.5f, fillPaint)
        textPaint.color = if (isLight) DARK else Color.WHITE
        textPaint.alpha = ai
        canvas.drawText(label, x + padX + dot * 1.7f, y + chipH * 0.5f + size * 0.36f, textPaint)
        if (pw > 0f) {
            // settling plates (low agreement) are shown dimmer
            val agree = vis.plate?.agreement?.coerceIn(0f, 1f) ?: 1f
            platePaint.color = Color.WHITE
            platePaint.alpha = (ai * (0.55f + 0.45f * agree)).roundToInt()
            canvas.drawText(plate, x + padX + dot * 1.7f + tw + size * 0.6f,
                y + chipH * 0.5f + size * 0.39f, platePaint)
        }
    }

    private fun occupy(l: Float, t: Float, r: Float, b: Float) {
        if (placedCount >= placed.size / 4) return
        val k = placedCount++ * 4
        placed[k] = l; placed[k + 1] = t; placed[k + 2] = r; placed[k + 3] = b
    }

    private fun overlapsPlaced(l: Float, t: Float, r: Float, b: Float): Boolean {
        for (i in 0 until placedCount) {
            val k = i * 4
            if (l < placed[k + 2] && r > placed[k] && t < placed[k + 3] && b > placed[k + 1]) return true
        }
        return false
    }

}

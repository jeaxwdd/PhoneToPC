package com.phonetopc.stream

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Gravity
import android.view.Surface
import android.view.TextureView
import android.widget.FrameLayout
import android.widget.ImageView
import java.io.File

/**
 * Test source: plays real videos and photos into the REAL pipeline (encoder ->
 * UDP -> PC -> overlay) instead of the camera, so detection, tracking and plates
 * can be checked on recorded traffic.
 *
 * Put files in the app's folder (no permission needed):
 *   adb push clip.mp4 /sdcard/Android/data/com.phonetopc.stream/files/test_media/
 * Videos (mp4/webm/mkv/3gp) play once each, photos (jpg/png/webp) stay 6 s, then
 * the next file starts; the list loops. [next] skips ahead.
 *
 * Geometry: the media is shown centre-cropped ("cover") to the full-screen host -
 * the same rectangle the overlay draws in - and exactly that visible crop is what
 * is sent (longer side OUT, host aspect), so boxes land on the objects as with the camera.
 */
class MediaTestSource(
    private val context: Context,
    private val host: FrameLayout,
    private val encoder: FrameEncoder,
    private var index: Int = -1,
) {
    companion object {
        private const val TAG = "MediaTestSource"
        private const val OUT = 960
        private const val PHOTO_MS = 6_000L
        private const val PHOTO_FPS = 30
        private val VIDEO = setOf("mp4", "webm", "mkv", "3gp", "mov")
        private val PHOTO = setOf("jpg", "jpeg", "png", "webp")

        fun folder(context: Context): File? = context.getExternalFilesDir("test_media")

        fun files(context: Context): List<File> =
            folder(context)?.listFiles()
                ?.filter { it.extension.lowercase() in VIDEO || it.extension.lowercase() in PHOTO }
                ?.sortedBy { it.name.lowercase() }
                .orEmpty()
    }

    private val main = Handler(Looper.getMainLooper())
    private val items = files(context)
    private var running = false

    private var textureView: TextureView? = null
    private var imageView: ImageView? = null
    private var player: MediaPlayer? = null
    private var surface: Surface? = null

    // Output buffers: rotated so the encoder never reads a bitmap being written.
    // The shape follows the host's (screen's) aspect; sized in start(), once laid out.
    private var outW = OUT
    private var outH = 540
    private var outputs = emptyArray<Bitmap>()
    private var canvases = emptyArray<Canvas>()
    private var outIndex = 0
    private var grab: Bitmap? = null
    private val src = Rect()
    private val dst = Rect()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    @Volatile
    var currentName = ""
        private set

    @Volatile
    var framesFed = 0
        private set

    fun isAvailable(): Boolean = items.isNotEmpty()

    fun start() {
        if (running || items.isEmpty()) return
        if (host.width > 0 && host.height > 0) {
            val long = maxOf(host.width, host.height)
            outW = (OUT * host.width / long and 1.inv()).coerceAtLeast(2)
            outH = (OUT * host.height / long and 1.inv()).coerceAtLeast(2)
        }
        if (outputs.isEmpty() || outputs[0].height != outH) {
            outputs = Array(3) { Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888) }
            canvases = Array(3) { Canvas(outputs[it]) }
        }
        dst.set(0, 0, outW, outH)
        running = true
        next()
    }

    fun stop() {
        running = false
        main.removeCallbacksAndMessages(null)
        releaseViews()
    }

    /** The same file again for another screen shape (phone turned). */
    fun restartIn(host: FrameLayout, encoder: FrameEncoder): MediaTestSource {
        stop()
        return MediaTestSource(context, host, encoder, maxOf(index - 1, -1))
    }

    /** Skip to the next file (loops). */
    fun next() {
        if (!running) return
        main.removeCallbacksAndMessages(null)
        releaseViews()
        index = (index + 1) % items.size
        val file = items[index]
        currentName = file.name
        Log.i(TAG, "playing ${file.name}")
        if (file.extension.lowercase() in VIDEO) playVideo(file) else showPhoto(file)
    }

    // ---------------------------------------------------------------- video
    private fun playVideo(file: File) {
        val tv = TextureView(context)
        textureView = tv
        host.addView(tv, 1, FrameLayout.LayoutParams(host.width, host.height, Gravity.CENTER))
        tv.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                val s = Surface(st)
                surface = s
                try {
                    player = MediaPlayer().apply {
                        setDataSource(file.absolutePath)
                        setSurface(s)
                        setVolume(0f, 0f)
                        setOnVideoSizeChangedListener { _, vw, vh -> coverHost(tv, vw, vh) }
                        setOnCompletionListener { main.post { next() } }
                        setOnErrorListener { _, what, extra ->
                            Log.w(TAG, "cannot play ${file.name}: $what/$extra")
                            main.post { next() }
                            true
                        }
                        setOnPreparedListener { it.start() }
                        prepareAsync()
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "cannot open ${file.name}: ${e.message}")
                    main.post { next() }
                }
            }

            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) = Unit
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean = true

            /** One call per decoded video frame: grab it and feed the encoder. */
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {
                if (running) feedFrom(tv)
            }
        }
    }

    /** Size the TextureView to cover the host (centre crop, no stretching). */
    private fun coverHost(tv: TextureView, vw: Int, vh: Int) {
        if (vw <= 0 || vh <= 0) return
        val hw = host.width.toFloat()
        val hh = host.height.toFloat()
        val s = maxOf(hw / vw, hh / vh)
        tv.layoutParams = FrameLayout.LayoutParams((vw * s).toInt(), (vh * s).toInt(), Gravity.CENTER)
    }

    private fun feedFrom(tv: TextureView) {
        val tw = tv.width
        val th = tv.height
        val hw = host.width
        val hh = host.height
        if (tw <= 0 || th <= 0 || hw <= 0 || hh <= 0) return
        // Grab at the output scale: the host maps to exactly outW x outH.
        val f = outW.toFloat() / hw
        val gw = maxOf(outW, (tw * f).toInt())
        val gh = maxOf(outH, (th * f).toInt())
        val g = grab?.takeIf { it.width == gw && it.height == gh }
            ?: Bitmap.createBitmap(gw, gh, Bitmap.Config.ARGB_8888).also { grab?.recycle(); grab = it }
        tv.getBitmap(g)
        val x0 = ((gw - outW) / 2).coerceAtLeast(0)
        val y0 = ((gh - outH) / 2).coerceAtLeast(0)
        src.set(x0, y0, x0 + outW, y0 + outH)
        submit { canvas -> canvas.drawBitmap(g, src, dst, paint) }
    }

    // ---------------------------------------------------------------- photo
    private fun showPhoto(file: File) {
        val bmp = BitmapFactory.decodeFile(file.absolutePath)
        if (bmp == null) {
            Log.w(TAG, "cannot decode ${file.name}")
            main.post { next() }
            return
        }
        val iv = ImageView(context).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            setImageBitmap(bmp)
        }
        imageView = iv
        host.addView(iv, 1, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        // Centre crop of the photo to the output, exactly what CENTER_CROP shows.
        val s = maxOf(outW.toFloat() / bmp.width, outH.toFloat() / bmp.height)
        val cw = (outW / s).toInt()
        val ch = (outH / s).toInt()
        val crop = Rect((bmp.width - cw) / 2, (bmp.height - ch) / 2,
            (bmp.width - cw) / 2 + cw, (bmp.height - ch) / 2 + ch)
        val start = System.currentTimeMillis()
        val tick = object : Runnable {
            override fun run() {
                if (!running) return
                submit { canvas -> canvas.drawBitmap(bmp, crop, dst, paint) }
                if (System.currentTimeMillis() - start >= PHOTO_MS) next()
                else main.postDelayed(this, 1000L / PHOTO_FPS)
            }
        }
        main.post(tick)
    }

    private inline fun submit(draw: (Canvas) -> Unit) {
        val i = outIndex
        outIndex = (outIndex + 1) % outputs.size
        draw(canvases[i])
        encoder.submit(BitmapFrame.wrap(outputs[i], 0))
        framesFed++
    }

    private fun releaseViews() {
        player?.let {
            try {
                it.stop()
            } catch (_: Exception) {
            }
            it.release()
        }
        player = null
        surface?.release()
        surface = null
        textureView?.let { host.removeView(it) }
        textureView = null
        imageView?.let { host.removeView(it) }
        imageView = null
    }

}

package com.phonetopc.stream

import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.util.Log
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Colour path (default, upright sensor frames): the 640x480 YUV frame goes out as
 * a COLOUR JPEG via NV21 + YuvImage (native libjpeg, ~3-5 ms). Colour tells a
 * white dog from a sheep and a red car from the road, and 640x480 keeps small,
 * far objects and licence plates readable. The PC GPU resizes for the model.
 * Rotated sensor frames (90/270, rare in this landscape-locked app) and the old
 * synthetic source still use the grey path below.
 *
 * Grey path: converts CameraX frames into 416x312 grayscale JPEGs (quality 50, typically
 * 15-30 KB depending on scene detail) and hands the bytes to [UdpClient].
 *
 * Why grayscale?  YOLOv8 separates a person from a chair by shape, not by hue,
 * and luma-only JPEG is ~10% smaller than colour AND removes the need to copy
 * the chroma planes: 13-26 chunks per frame at 60 FPS is ~1.2 MB/s, still only a
 * fraction of a 5 GHz Wi-Fi link and of a tailnet on the same network.
 *
 * Pipeline per frame
 * ------------------
 *   1. Luma (Y) is sampled straight from the YUV_420_888 Y plane using its real
 *      rowStride / pixelStride. The full-resolution YUV buffer is never copied.
 *   2. Output coordinates are UPRIGHT LANDSCAPE (416x312). Two index tables fold
 *      the 2x2 box-average downscale and the 0/90/180/270 sensor rotation into
 *      four byte reads per output pixel (one read when there is nothing to
 *      average), so no full-size bitmap is ever allocated/rotated. See
 *      [FrameIndexMaps] and tests/bench_sampling.py for the measured gain over
 *      picking a single sensor pixel: +0.11 mean confidence, steadier boxes.
 *   3. Grey bytes -> int[] ARGB via a 256-entry table -> reused Bitmap -> JPEG
 *      into a reused ByteArrayOutputStream (no per-frame garbage).
 *
 * Scheduling ("Zero-Queue" on the phone)
 * --------------------------------------
 * submit() only enqueues the ImageProxy (microseconds), so the camera pipeline
 * never blocks. The encoder thread always takes the NEWEST queued frame and
 * closes the older ones. If encoding ever exceeds 16 ms it encodes every other
 * frame instead of building a backlog: the network always gets the freshest
 * picture, never a delayed one.
 */
class FrameEncoder(
    private val client: UdpClient,
    private val follower: BoxFollower,
    private val targetWidth: Int = 416,
    private val targetHeight: Int = 312,
    private val jpegQuality: Int = 50,
) {

    companion object {
        private const val TAG = "FrameEncoder"
        private const val QUEUE_CAPACITY = 8
        private const val NIGHT_MEAN = 95f         // brightness night mode lifts a dark picture to
        private const val NIGHT_BELOW = 36f        // only pictures darker than this
        private val NIGHT_MARK = "NGT".toByteArray()           // after the JPEG, see server.py

    }

    /** A queued job: either a live CameraX frame or a synthetic test-view bitmap. */
    private class Job(val image: ImageProxy?, val synthetic: BitmapFrame?) {
        fun close() {
            image?.close()
        }
    }

    private val queue = LinkedBlockingQueue<Job>(QUEUE_CAPACITY)

    /** Output column -> source row (0/180) or source column (90/270). */
    private val srcRow = IntArray(maxOf(targetWidth, targetHeight))
    /** Output row -> source column (0/180) or source row (90/270). */
    private val srcCol = IntArray(maxOf(targetWidth, targetHeight))
    private var transposed = false
    private var singleTap = true

    private val grey by lazy { ByteArray(targetWidth * targetHeight) }
    private val argb by lazy { IntArray(targetWidth * targetHeight) }
    private val jpegStream by lazy { ByteArrayOutputStream(48 * 1024) }
    private var yuv = ByteArray(0)
    private val colorQuality = 60
    private var bitmap: Bitmap? = null

    /** Luma byte -> opaque grey ARGB int. Built once, reused forever. */
    private val greyToArgb by lazy {
        IntArray(256) { v -> 0xFF000000.toInt() or (v shl 16) or (v shl 8) or v }
    }

    // Encoder thread only.
    private var video: VideoEncoder? = null
    private var videoFailed = false         // this phone's encoder gave up: JPEGs until the next start
    private var credit = 0f                 // pictures that may be sent, see [due]
    private var lastNanos = 0L

    private var mode = -1  // last rotationDegrees whose tables are loaded

    @Volatile
    private var running = false
    private var encoderThread: Thread? = null

    // ---- statistics read by the HUD ----
    @Volatile
    var encodedFrames = 0
        private set

    @Volatile
    var droppedFrames = 0
        private set

    @Volatile
    var lastFrameBytes = 0
        private set

    @Volatile
    var lastEncodeMs = 0f
        private set

    @Volatile
    var rotationDegrees = 0
        private set

    fun start() {
        if (running) return
        mode = -1
        running = true
        encoderThread = Thread({ encodeLoop() }, "frame-encoder").apply {
            priority = Thread.NORM_PRIORITY + 1
            start()
        }
        Log.i(TAG, "encoder started ${targetWidth}x$targetHeight q$jpegQuality")
    }

    fun stop() {
        running = false
        encoderThread?.let {
            try {
                it.join(500)
            } catch (_: InterruptedException) {
            }
        }
        encoderThread = null
        drain()
        Log.i(TAG, "encoder stopped")
    }

    /**
     * Called on the CameraX analyzer thread. With STRATEGY_KEEP_ONLY_LATEST at
     * most one call is in flight, so enqueueing is the whole job here.
     */
    fun submit(image: ImageProxy) {
        remember(image)
        if (!queue.offer(Job(image, null))) {
            image.close()
            droppedFrames++
        }
    }

    /**
     * Test-view entry point: the same path a camera frame takes. The bitmap is
     * converted to grey with the same strided read so both sources exercise the
     * real encoder (rotation from the frame, 416x312, JPEG q45).
     */
    fun submit(frame: BitmapFrame) {
        val b = frame.bitmap
        follower.add(frame.ts, b.width, b.height) { l ->
            val small = Bitmap.createScaledBitmap(b, l.w, l.h, true)
            val px = IntArray(l.w * l.h)
            small.getPixels(px, 0, l.w, 0, 0, l.w, l.h)
            for (i in px.indices) l.px[i] = (px[i] shr 8).toByte()      // green is close to luma
            if (small !== b) small.recycle()
        }
        follower.shown = frame.ts           // it was grabbed from the screen
        if (!queue.offer(Job(null, frame))) {
            droppedFrames++
        }
    }

    /** Keep a small grey copy for the overlay, before anything can drop the frame. */
    private fun remember(image: ImageProxy) {
        val w = image.width
        val h = image.height
        val rotation = image.imageInfo.rotationDegrees
        val (x0, y0, ow, oh) = visibleCrop(w, h, rotation)
        val y = image.planes[0]
        val (base, stepX, stepY) = walk(rotation, w, h, y.rowStride, y.pixelStride, x0, y0)
        follower.add(image.imageInfo.timestamp, ow, oh) { l ->
            follower.copyPlane(l, y.buffer, base, stepX, stepY, ow, oh)
        }
    }

    /**
     * How to read a w x h sensor plane as the upright picture: where its pixel (x0, y0) is,
     * and the step to the next one to the right and below.
     */
    private fun walk(rotation: Int, w: Int, h: Int, row: Int, pix: Int, x0: Int, y0: Int): IntArray = when (rotation) {
        90 -> intArrayOf((h - 1 - x0) * row + y0 * pix, -row, pix)
        180 -> intArrayOf((h - 1 - y0) * row + (w - 1 - x0) * pix, -pix, -row)
        270 -> intArrayOf(x0 * row + (w - 1 - y0) * pix, row, -pix)
        else -> intArrayOf(y0 * row + x0 * pix, pix, row)
    }

    /** x0, y0, width, height of what the full-screen preview shows of the upright frame. */
    private fun visibleCrop(w: Int, h: Int, rotation: Int): IntArray {
        val turned = rotation == 90 || rotation == 270
        val fw = if (turned) h else w            // upright frame size
        val fh = if (turned) w else h
        val aspect = CameraSurfaceHost.viewAspect
        var ow = fw
        var oh = fh
        if (aspect > 0f) {
            if (fw / fh.toFloat() > aspect) ow = ((fh * aspect).toInt() and 1.inv()).coerceIn(2, fw)
            else oh = ((fw / aspect).toInt() and 1.inv()).coerceIn(2, fh)
        }
        return intArrayOf(((fw - ow) / 2) and 1.inv(), ((fh - oh) / 2) and 1.inv(), ow, oh)
    }

    private fun drain() {
        while (true) {
            val stale = queue.poll() ?: return
            stale.close()
        }
    }

    private fun encodeLoop() {
        while (running) {
            val first = try {
                queue.poll(100, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                break
            } ?: continue

            // Newest frame wins; close everything that piled up behind it.
            var newest = first
            while (true) {
                val next = queue.poll() ?: break
                newest.close()
                droppedFrames++
                newest = next
            }
            try {
                if (!due()) continue
                val image = newest.image
                if (image != null) encodeCamera(image) else newest.synthetic?.let { encodeBitmap(it) }
            } catch (e: Exception) {
                Log.w(TAG, "encode failed: ${e.message}")
            } finally {
                newest.close()
            }
        }
        drain()
        video?.release()
        video = null
        Log.i(TAG, "encoder thread ended")
    }

    /** False for a picture the PC would not get to anyway: it costs data and nobody looks at it. */
    private fun due(): Boolean {
        val fps = client.usefulFps
        val now = System.nanoTime()
        credit = if (fps == 0) 1f else (credit + (now - lastNanos) / 1e9f * fps).coerceAtMost(1.9f)
        lastNanos = now
        if (credit < 0.95f) return false
        credit -= 1f
        return true
    }

    /**
     * Sends the picture as video if the PC understands it. [nv12] is w x h, [stamp] the frame's
     * timestamp. False = send a JPEG.
     */
    private fun sendVideo(nv12: ByteArray, w: Int, h: Int, stamp: Long, mark: ByteArray?): Boolean {
        try {
            val running = video?.takeIf { it.width == w && it.height == h } ?: run {
                video?.release()
                video = null
                VideoEncoder(w, h).also { video = it }          // begins with a complete picture
            }
            if (client.wantsComplete) {
                client.wantsComplete = false
                running.complete()
            }
            running.encode(nv12, stamp) { picture ->
                follower.tag(picture.stamp, client.sendFrame(if (mark != null) picture.data + mark else picture.data, true))
                encodedFrames++
                lastFrameBytes = picture.data.size
            }
            return true
        } catch (e: Exception) {
            Log.w(TAG, "video encoder failed, JPEG from now on: $e")
            videoFailed = true
            video?.release()
            video = null
            return false
        }
    }

    private fun useVideo() = !videoFailed && client.videoWanted

    private fun encodeCamera(image: ImageProxy) {
        val t0 = System.nanoTime()
        val rotation = image.imageInfo.rotationDegrees
        rotationDegrees = rotation
        val srcW = image.width
        val srcH = image.height
        if (srcW <= 0 || srcH <= 0) return
        if (srcW <= 1280 && srcW % 2 == 0 && srcH % 2 == 0) {
            encodeColor(image, srcW, srcH, rotation, t0)
            return
        }

        if (mode != rotationDegrees) {
            // Rebuild only when the orientation actually changes (rotation lock,
            // device flips). Index tables are pure math, see FrameIndexMaps.
            val maps = FrameIndexMaps.build(rotation, srcW, srcH, targetWidth, targetHeight)
            System.arraycopy(maps.rows, 0, srcRow, 0, maps.rows.size)
            System.arraycopy(maps.cols, 0, srcCol, 0, maps.cols.size)
            transposed = maps.transposed
            singleTap = maps.singleTap
            mode = rotation
            Log.i(TAG, "orientation ${rotation}deg, sensor ${srcW}x$srcH, " +
                "transposed=$transposed, singleTap=$singleTap")
        }

        val yPlane = image.planes[0]
        val buffer = yPlane.buffer
        val rowStride = yPlane.rowStride
        val pixelStride = yPlane.pixelStride
        val limit = buffer.limit()

        var out = 0
        if (!transposed) {
            // 0 / 180 deg: source row depends on the output row.
            if (singleTap) {
                for (i in 0 until targetHeight) {
                    val rowBase = srcRow[i] * rowStride
                    for (j in 0 until targetWidth) {
                        val index = rowBase + srcCol[j] * pixelStride
                        grey[out++] = if (index in 0 until limit) buffer.get(index) else 0
                    }
                }
            } else {
                // 2x2 box average per output pixel (see FrameIndexMaps for why).
                for (i in 0 until targetHeight) {
                    val row0 = srcRow[i] * rowStride
                    val row1 = srcRow[i + 1] * rowStride
                    for (j in 0 until targetWidth) {
                        val c0 = srcCol[j] * pixelStride
                        val c1 = srcCol[j + 1] * pixelStride
                        val i00 = row0 + c0
                        val i01 = row0 + c1
                        val i10 = row1 + c0
                        val i11 = row1 + c1
                        val sum = if (i11 in 0 until limit && i00 >= 0) {
                            buffer.get(i00) + buffer.get(i01) + buffer.get(i10) + buffer.get(i11)
                        } else {
                            0
                        }
                        grey[out++] = (sum shr 2).toByte()
                    }
                }
            }
        } else {
            // 90 / 270 deg: the sensor frame is read transposed - source row
            // depends on the output COLUMN, source column on the output ROW.
            if (singleTap) {
                for (i in 0 until targetHeight) {
                    val colBase = srcCol[i] * pixelStride
                    for (j in 0 until targetWidth) {
                        val index = srcRow[j] * rowStride + colBase
                        grey[out++] = if (index in 0 until limit) buffer.get(index) else 0
                    }
                }
            } else {
                for (i in 0 until targetHeight) {
                    val col0 = srcCol[i] * pixelStride
                    val col1 = srcCol[i + 1] * pixelStride
                    for (j in 0 until targetWidth) {
                        val row0 = srcRow[j] * rowStride
                        val row1 = srcRow[j + 1] * rowStride
                        val i00 = row0 + col0
                        val i01 = row0 + col1
                        val i10 = row1 + col0
                        val i11 = row1 + col1
                        val sum = if (i11 in 0 until limit && i00 >= 0) {
                            buffer.get(i00) + buffer.get(i01) + buffer.get(i10) + buffer.get(i11)
                        } else {
                            0
                        }
                        grey[out++] = (sum shr 2).toByte()
                    }
                }
            }
        }

        val jpeg = encodeJpeg() ?: return
        client.sendFrame(jpeg)
        encodedFrames++
        lastFrameBytes = jpeg.size
        lastEncodeMs = (System.nanoTime() - t0) / 1e6f
    }

    /**
     * YUV_420_888 -> H.264, or NV21 -> colour JPEG for a PC that does not know video. In the same
     * copy the frame is rotated upright and centre-cropped to the screen's aspect
     * (CameraSurfaceHost.viewAspect), i.e. exactly what the full-screen preview
     * shows - so the PC sees the phone's picture and boxes map onto the full view.
     */
    private fun encodeColor(image: ImageProxy, w: Int, h: Int, rotation: Int, t0: Long) {
        val (x0, y0, ow, oh) = visibleCrop(w, h, rotation)
        val size = ow * oh * 3 / 2
        if (yuv.size != size) yuv = ByteArray(size)
        val out = yuv
        val asVideo = useVideo()
        val y = image.planes[0]
        if (rotation == 0 && y.pixelStride == 1) {
            val yBuf = y.buffer
            for (r in 0 until oh) {              // bulk copy, one row at a time
                yBuf.position((r + y0) * y.rowStride + x0)
                yBuf.get(out, r * ow, ow)
            }
        } else {
            copyUpright(y, walk(rotation, w, h, y.rowStride, y.pixelStride, x0, y0), ow, oh, out, 0, 1)
        }
        val base = ow * oh
        // NV12 (U first) for the video encoder, NV21 (V first) for YuvImage
        for ((i, p) in (if (asVideo) intArrayOf(1, 2) else intArrayOf(2, 1)).withIndex()) {
            val c = image.planes[p]
            copyUpright(c, walk(rotation, w / 2, h / 2, c.rowStride, c.pixelStride, x0 / 2, y0 / 2),
                ow / 2, oh / 2, out, base + i, 2)
        }
        val lifted = night && brighten(out, ow, oh)
        if (asVideo) {
            // If it fails this one picture is lost, the next one is a JPEG.
            if (sendVideo(out, ow, oh, image.imageInfo.timestamp, if (lifted) NIGHT_MARK else null))
                lastEncodeMs = (System.nanoTime() - t0) / 1e6f
            return
        }
        jpegStream.reset()
        if (!YuvImage(out, ImageFormat.NV21, ow, oh, null)
                .compressToJpeg(Rect(0, 0, ow, oh), colorQuality, jpegStream)) return
        val jpeg = jpegStream.toByteArray()
        follower.tag(image.imageInfo.timestamp, client.sendFrame(if (lifted) jpeg + NIGHT_MARK else jpeg))
        encodedFrames++
        lastFrameBytes = jpeg.size
        lastEncodeMs = (System.nanoTime() - t0) / 1e6f
    }

    /** Night mode: very dark pictures are cleaned and brightened before the JPEG drops their faint detail. */
    @Volatile
    var night = false
    private val lift = ByteArray(256)
    private var liftGamma = 0f
    private var lifting = false
    private var soft = ByteArray(0)

    /** True if the picture was dark enough; a street with lamps is found better untouched (measured). */
    private fun brighten(luma: ByteArray, w: Int, h: Int): Boolean {
        val count = w * h
        var sum = 0L
        var n = 0
        for (i in 0 until count step 97) { sum += luma[i].toInt() and 0xFF; n++ }
        val mean = (sum.toFloat() / n).coerceAtLeast(4f)
        lifting = mean < if (lifting) NIGHT_BELOW + 8f else NIGHT_BELOW        // no flicker at the limit
        if (!lifting) return false
        val gamma = (ln(NIGHT_MEAN / 255f) / ln(mean / 255f)).coerceAtLeast(0.35f)
        if (abs(gamma - liftGamma) > 0.02f) {
            liftGamma = gamma
            for (v in 0..255) lift[v] = ((v / 255f).pow(gamma) * 255f).roundToInt().toByte()
        }
        // 3x3 Gauss (1 2 1 both ways) against the noise, then the curve.
        if (soft.size < count) soft = ByteArray(count)
        val s = soft
        for (y in 0 until h) {
            val row = y * w
            var a = luma[row].toInt() and 0xFF
            var b = a
            for (x in 0 until w) {
                val c = if (x + 1 < w) luma[row + x + 1].toInt() and 0xFF else b
                s[row + x] = ((a + 2 * b + c + 2) shr 2).toByte()
                a = b; b = c
            }
        }
        for (y in 0 until h) {
            val row = y * w
            val up = if (y > 0) row - w else row
            val down = if (y + 1 < h) row + w else row
            for (x in 0 until w) luma[row + x] = lift[((s[up + x].toInt() and 0xFF) +
                2 * (s[row + x].toInt() and 0xFF) + (s[down + x].toInt() and 0xFF) + 2) shr 2]
        }
        return true
    }

    private var plane = ByteArray(0)

    /**
     * Copies an ow x oh window of a camera plane, walking it as [walk] says, to every [gap]th
     * byte of [out] from [at]. The plane is fetched in one go: single reads from a camera
     * buffer are slow, and a phone held upright needs every pixel turned.
     */
    private fun copyUpright(src: ImageProxy.PlaneProxy, walk: IntArray, ow: Int, oh: Int, out: ByteArray, at: Int, gap: Int) {
        val buf = src.buffer.duplicate()
        buf.rewind()
        val size = buf.remaining()
        if (plane.size < size) plane = ByteArray(size)
        buf.get(plane, 0, size)
        val p = plane
        val (base, stepX, stepY) = walk
        var o = at
        for (y in 0 until oh) {
            var i = base + y * stepY
            for (x in 0 until ow) {
                out[o] = p[i]
                o += gap
                i += stepX
            }
        }
    }

    private fun encodeBitmap(frame: BitmapFrame) {
        val t0 = System.nanoTime()
        val src = frame.bitmap
        if (frame.rotationDegrees == 0) {
            // Test media: already upright and sized - send it in colour as is.
            if (useVideo() && src.width % 2 == 0 && src.height % 2 == 0 && sendVideo(nv12(src), src.width, src.height, frame.ts, null)) {
                lastEncodeMs = (System.nanoTime() - t0) / 1e6f
                return
            }
            jpegStream.reset()
            if (!src.compress(Bitmap.CompressFormat.JPEG, colorQuality, jpegStream)) return
            val jpeg = jpegStream.toByteArray()
            follower.tag(frame.ts, client.sendFrame(jpeg))
            encodedFrames++
            lastFrameBytes = jpeg.size
            lastEncodeMs = (System.nanoTime() - t0) / 1e6f
            return
        }
        val rotation = frame.rotationDegrees
        rotationDegrees = rotation
        val srcW = src.width
        val srcH = src.height
        if (srcW <= 0 || srcH <= 0) return

        // Scale the bitmap straight to the target size, then read luma. Use the
        // same 2x2 averaging as the camera path (not a one-pixel pick), so the
        // test view really exercises the quality the phone streams.
        val scaled = if (srcW == targetWidth && srcH == targetHeight && rotation == 0) {
            src
        } else {
            Bitmap.createScaledBitmap(src, targetWidth, targetHeight, true)
        }
        scaled.getPixels(argb, 0, targetWidth, 0, 0, targetWidth, targetHeight)

        // RGB -> luma (BT.601, integer weights) into the same grey buffer.
        var out = 0
        for (k in argb.indices) {
            val c = argb[k]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            grey[out++] = (((r * 77 + g * 150 + b * 29) shr 8) and 0xFF).toByte()
        }
        if (scaled !== src) scaled.recycle()

        val jpeg = encodeJpeg() ?: return
        client.sendFrame(jpeg)
        encodedFrames++
        lastFrameBytes = jpeg.size
        lastEncodeMs = (System.nanoTime() - t0) / 1e6f
    }

    /** Bitmap -> full range BT.601, like the camera's pictures. */
    private fun nv12(b: Bitmap): ByteArray {
        val w = b.width
        val h = b.height
        val px = IntArray(w * h)
        b.getPixels(px, 0, w, 0, 0, w, h)
        if (yuv.size != w * h * 3 / 2) yuv = ByteArray(w * h * 3 / 2)
        val out = yuv
        for (i in px.indices) {
            val c = px[i]
            out[i] = (((c shr 16 and 255) * 77 + (c shr 8 and 255) * 150 + (c and 255) * 29) shr 8).toByte()
        }
        var o = w * h
        for (y in 0 until h step 2) for (x in 0 until w step 2) {
            val c = px[y * w + x]
            val r = c shr 16 and 255
            val g = c shr 8 and 255
            val bl = c and 255
            out[o++] = ((-43 * r - 85 * g + 128 * bl shr 8) + 128).coerceIn(0, 255).toByte()
            out[o++] = ((128 * r - 107 * g - 21 * bl shr 8) + 128).coerceIn(0, 255).toByte()
        }
        return out
    }

    private fun encodeJpeg(): ByteArray? {
        val bmp = bitmap ?: Bitmap.createBitmap(
            targetWidth, targetHeight, Bitmap.Config.ARGB_8888
        ).also { bitmap = it }

        val table = greyToArgb
        val g = grey
        val px = argb
        for (k in px.indices) {
            px[k] = table[g[k].toInt() and 0xFF]
        }
        bmp.setPixels(px, 0, targetWidth, 0, 0, targetWidth, targetHeight)

        jpegStream.reset()
        if (!bmp.compress(Bitmap.CompressFormat.JPEG, jpegQuality, jpegStream)) return null
        return jpegStream.toByteArray()
    }

}

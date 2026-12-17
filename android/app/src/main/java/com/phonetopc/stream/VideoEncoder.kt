package com.phonetopc.stream

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecInfo.CodecCapabilities
import android.media.MediaFormat
import android.os.Build
import android.os.Bundle
import android.util.Log
import androidx.annotation.RequiresApi
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.pow

/**
 * Pictures -> H.264 with the phone's own encoder chip: only what changed since the last picture
 * is sent, about a seventh of the data of single JPEGs. One thread; a picture goes in and
 * normally comes out of the same call ([encode]).
 */
class VideoEncoder(val width: Int, val height: Int) {

    companion object {
        private const val TAG = "VideoEncoder"
        /**
         * Compression (H.264 quantiser) at which the PC finds the same as in quality 60 JPEGs
         * (measured, see README). Better would be wasted data, worse would cost boxes; so the bit
         * rate follows the scene: little for a still picture, much for a busy street.
         */
        private const val QP = 24f
        private const val START_RATE = 2_500_000
        private const val MIN_RATE = 300_000
        private const val MAX_RATE = 6_000_000
        private const val STEER_EVERY = 8           // pictures
        private const val FPS = 25
        private const val OUTPUT_US = 60_000L
        private val START = byteArrayOf(0, 0, 0, 1)
    }

    /** One finished picture; [stamp] is the one given with it. */
    class Picture(val data: ByteArray, val stamp: Long)

    private val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    private val info = MediaCodec.BufferInfo()
    private val stamps = ArrayDeque<Long>()         // pictures inside, oldest first
    private var header = ByteArray(0)               // SPS + PPS, needed before every complete picture
    private var firstNanos = 0L
    private var rate = START_RATE
    private var qpSum = 0
    private var qpCount = 0

    init {
        try {
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, CodecCapabilities.COLOR_FormatYUV420Flexible)
                setInteger(MediaFormat.KEY_BIT_RATE, START_RATE)
                setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR)
                if (Build.VERSION.SDK_INT >= 33) setInteger(MediaFormat.KEY_VIDEO_ENCODING_STATISTICS_LEVEL,
                    MediaFormat.VIDEO_ENCODING_STATISTICS_LEVEL_1)
                setInteger(MediaFormat.KEY_FRAME_RATE, FPS)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 3600)      // complete pictures only when the PC asks
                setInteger(MediaFormat.KEY_LATENCY, 1)
                setInteger(MediaFormat.KEY_PRIORITY, 0)
                // What the camera delivers; server/video.py reads it the same way.
                setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_FULL)
                setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT601_NTSC)
                setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO)
            }
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            Log.i(TAG, "H.264 ${width}x$height with ${codec.name}")
        } catch (e: Exception) {
            codec.release()
            throw e
        }
    }

    /** The next picture is to stand on its own. */
    fun complete() = codec.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) })

    /**
     * [nv12]: luma, then U and V in turn. [done] gets every picture that is finished by now.
     * Throws if the encoder gives up; the caller goes back to JPEG.
     */
    fun encode(nv12: ByteArray, stamp: Long, done: (Picture) -> Unit) {
        val input = codec.dequeueInputBuffer(OUTPUT_US)
        if (input < 0) throw IllegalStateException("no input buffer")
        fill(input, nv12)
        val now = System.nanoTime()
        if (firstNanos == 0L) firstNanos = now
        codec.queueInputBuffer(input, 0, width * height * 3 / 2, (now - firstNanos) / 1000, 0)
        stamps.addLast(stamp)
        check(stamps.size < 6) { "encoder keeps ${stamps.size} pictures" }

        while (stamps.isNotEmpty()) {
            val output = codec.dequeueOutputBuffer(info, OUTPUT_US)
            if (output == MediaCodec.INFO_TRY_AGAIN_LATER) return           // comes with the next picture
            if (output < 0) continue                                        // format or buffers changed
            val buffer = codec.getOutputBuffer(output)
            val config = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
            val front = if (!config && info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0) header else ByteArray(0)
            val data = front.copyOf(front.size + info.size)
            if (buffer != null && info.size > 0) {
                buffer.position(info.offset)
                buffer.get(data, front.size, info.size)
            }
            if (!config && Build.VERSION.SDK_INT >= 33) steer(output)
            codec.releaseOutputBuffer(output, false)
            if (config) {
                header = data
                Log.i(TAG, "H.264 profile ${data.getOrNull(5)}")
                continue
            }
            val at = stamps.removeFirst()
            if (data.size > 4 && START.indices.all { data[it] == START[it] }) done(Picture(data, at))
            else throw IllegalStateException("not an H.264 byte stream")
        }
    }

    /** Bit rate up or down until the pictures are compressed by [QP]. Without the statistics it stays. */
    @RequiresApi(33)
    private fun steer(output: Int) {
        qpSum += codec.getOutputFormat(output).getInteger(MediaFormat.KEY_VIDEO_QP_AVERAGE, 0).also { if (it <= 0) return }
        if (++qpCount < STEER_EVERY) return
        val qp = qpSum.toFloat() / qpCount
        qpSum = 0
        qpCount = 0
        // 6 steps are about half or double the data; half of the way at once, so it does not swing.
        val next = (rate * 2f.pow((qp - QP) / 12f)).toInt().coerceIn(MIN_RATE, MAX_RATE)
        if (abs(next - rate) < rate / 12) return
        rate = next
        codec.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_VIDEO_BITRATE, rate) })
    }

    private fun fill(index: Int, nv12: ByteArray) {
        val image = codec.getInputImage(index) ?: throw IllegalStateException("no input image")
        val y = image.planes[0]
        for (r in 0 until height) {
            y.buffer.position(r * y.rowStride)
            y.buffer.put(nv12, r * width, width)
        }
        val base = width * height
        val u = image.planes[1].buffer
        val v = image.planes[2].buffer
        if (image.planes[1].pixelStride == 2 && sharesPlane(u, v)) {        // NV12 like ours: whole rows
            for (r in 0 until height / 2) {
                u.position(r * image.planes[1].rowStride)
                u.put(nv12, base + r * width, minOf(width, u.remaining()))
            }
            v.put((height / 2 - 1) * image.planes[2].rowStride + width - 2, nv12[base + width * height / 2 - 1])
            return
        }
        for ((c, plane) in arrayOf(image.planes[1], image.planes[2]).withIndex()) {
            for (r in 0 until height / 2) {
                var at = r * plane.rowStride
                for (x in base + r * width + c until base + (r + 1) * width step 2) {
                    plane.buffer.put(at, nv12[x])
                    at += plane.pixelStride
                }
            }
        }
    }

    /** True if [v] is the same memory as [u], one byte on. */
    private fun sharesPlane(u: ByteBuffer, v: ByteBuffer): Boolean {
        for (mark in byteArrayOf(17, 90)) {
            u.put(1, mark)
            if (v.get(0) != mark) return false
        }
        return true
    }

    fun release() {
        try {
            codec.stop()
        } catch (_: Exception) {
        }
        codec.release()
    }
}

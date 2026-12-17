package com.phonetopc.stream

import android.content.ContentValues
import android.content.Context
import android.graphics.Color
import android.graphics.Picture
import android.graphics.PorterDuff
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.provider.MediaStore
import android.util.Log
import android.util.Range
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraEffect
import androidx.camera.core.CameraSelector
import androidx.camera.core.UseCaseGroup
import androidx.camera.effects.Frame
import androidx.camera.effects.OverlayEffect
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

/**
 * Records the camera with the boxes drawn into it, straight to the gallery (no sound).
 *
 * The screen is not filmed: the video is the camera's own picture. [OverlayView] leaves
 * what it drew for each camera frame in [add]; the video's copy of the frame waits for
 * that drawing. (OverlayEffect's own queue would copy every frame once more, and the GPU
 * is the bottleneck: 25 instead of 30 frames a second at 1080p.)
 */
class VideoRecorder(
    private val context: Context,
    private val onTime: (seconds: Long) -> Unit,
    private val onEnd: (saved: Boolean) -> Unit,
) {
    private companion object {
        const val TAG = "VideoRecorder"
        const val KEEP = 8
        const val WAIT_NS = 20_000_000L          // a frame is on the screen within two refreshes
        const val SAME_FRAME_NS = 4_000_000L
        const val MAX_AGE_NS = 150_000_000L      // the screen stood still for longer: no boxes
    }

    private class Drawing(val ts: Long, val picture: Picture)

    private val drawings = ArrayDeque<Drawing>()
    private var recording: Recording? = null
    val active get() = recording != null
    /** From the start until the file is closed, a moment after [stop]. */
    var busy = false
        private set

    /** What the screen shows over the camera frame taken at [ts]. */
    fun add(ts: Long, picture: Picture) = synchronized(drawings) {
        if (drawings.lastOrNull()?.ts == ts) drawings.removeLast()
        if (drawings.size >= KEEP) drawings.removeFirst()
        drawings.addLast(Drawing(ts, picture))
        (drawings as Object).notifyAll()
    }

    /** Adds the video to the bound preview + analysis and starts to write. Main thread. */
    fun start(provider: ProcessCameraProvider, owner: LifecycleOwner, wide: Boolean, rotation: Int, fps: Range<Int>?) {
        if (busy) return
        busy = true
        synchronized(drawings) { drawings.clear() }
        val thread = HandlerThread("video-overlay", android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
        val effect = OverlayEffect(CameraEffect.VIDEO_CAPTURE, 0, Handler(thread.looper)) {
            Log.e(TAG, "overlay failed", it)
        }
        effect.setOnDrawListener(::draw)
        val recorder = Recorder.Builder()
            .setQualitySelector(QualitySelector.from(Quality.FHD, FallbackStrategy.higherQualityOrLowerThan(Quality.FHD)))
            .setAspectRatio(if (wide) AspectRatio.RATIO_16_9 else AspectRatio.RATIO_4_3)
            .build()
        val capture = VideoCapture.Builder(recorder).setTargetRotation(rotation)
            .apply { if (fps != null) setTargetFrameRate(fps) }.build()
        val release = {
            busy = false
            recording = null
            provider.unbind(capture)
            effect.close()
            thread.quitSafely()
        }
        try {
            provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA,
                UseCaseGroup.Builder().addUseCase(capture).addEffect(effect).build())
            val name = "PhoneToPC_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= 29) put(MediaStore.MediaColumns.RELATIVE_PATH, "Movies/PhoneToPC")
            }
            val target = MediaStoreOutputOptions.Builder(context.contentResolver, MediaStore.Video.Media.EXTERNAL_CONTENT_URI)
                .setContentValues(values).build()
            recording = recorder.prepareRecording(context, target).start(ContextCompat.getMainExecutor(context)) { event ->
                if (event is VideoRecordEvent.Finalize) {
                    // Cut short (camera gone, memory full) is still a video; only "nothing written" is a loss.
                    val bytes = event.recordingStats.numBytesRecorded
                    val saved = !event.hasError() || (bytes > 0 && event.error in listOf(
                        VideoRecordEvent.Finalize.ERROR_SOURCE_INACTIVE,
                        VideoRecordEvent.Finalize.ERROR_INSUFFICIENT_STORAGE,
                        VideoRecordEvent.Finalize.ERROR_FILE_SIZE_LIMIT_REACHED))
                    Log.i(TAG, "video ended: error ${event.error}, $bytes bytes", event.cause)
                    release()
                    onEnd(saved)
                } else {
                    onTime(event.recordingStats.recordedDurationNanos / 1_000_000_000L)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "cannot record", e)
            release()
            onEnd(false)
        }
    }

    fun stop() {
        recording?.stop()
        recording = null
    }

    private fun drawingFor(ts: Long): Picture? = synchronized(drawings) {
        val until = System.nanoTime() + WAIT_NS
        while ((drawings.lastOrNull()?.ts ?: 0L) < ts - SAME_FRAME_NS) {
            val left = (until - System.nanoTime()) / 1_000_000L
            if (left <= 0L) break
            (drawings as Object).wait(left)
        }
        drawings.minByOrNull { abs(it.ts - ts) }?.takeIf { abs(it.ts - ts) < MAX_AGE_NS }?.picture
    }

    /** Overlay thread: the drawing made for this frame, turned the way the sensor lies. */
    private fun draw(frame: Frame): Boolean {
        val canvas = frame.overlayCanvas
        canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
        val picture = drawingFor(frame.timestampNanos) ?: return true
        // The screen shows the middle of the camera picture, cut to the screen's shape.
        val crop = frame.cropRect
        val lying = frame.rotationDegrees % 180 != 0
        val w = (if (lying) crop.height() else crop.width()).toFloat()
        val h = (if (lying) crop.width() else crop.height()).toFloat()
        val scale = minOf(w / picture.width, h / picture.height)
        canvas.translate(crop.exactCenterX(), crop.exactCenterY())
        canvas.rotate(-frame.rotationDegrees.toFloat())
        canvas.scale(scale, scale)
        canvas.translate(-picture.width / 2f, -picture.height / 2f)
        canvas.drawPicture(picture)
        return true
    }
}

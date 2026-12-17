package com.phonetopc.stream

import android.content.Context
import android.util.AttributeSet
import android.widget.FrameLayout

/**
 * Container for the camera preview / test media and the overlay.
 *
 * Phone sideways: the picture fills the whole screen (PreviewView fillCenter = centre crop).
 * Phone upright: full width and at most 3:4 high, i.e. everything the camera sees; a
 * full-screen picture would cut half of the street off at the sides. With the panel hidden
 * ([fill]) the user prefers the larger picture.
 * The encoder crops every frame to this view's aspect ratio, centred, so the PC
 * receives exactly what the phone shows and normalised boxes map 1:1 onto the
 * full view - preview, overlay and PC agree by construction.
 */
class CameraSurfaceHost @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : FrameLayout(context, attrs) {

    companion object {
        /** Width / height of the visible picture; the encoder crops to it. */
        @Volatile
        var viewAspect = 0f
            private set
    }

    var fill = false
        set(value) {
            if (field != value) requestLayout()
            field = value
        }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = MeasureSpec.getSize(heightMeasureSpec)
        super.onMeasure(widthMeasureSpec,
            if (h > w && !fill) MeasureSpec.makeMeasureSpec(minOf(h, w * 4 / 3), MeasureSpec.EXACTLY) else heightMeasureSpec)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0) viewAspect = w / h.toFloat()
    }
}

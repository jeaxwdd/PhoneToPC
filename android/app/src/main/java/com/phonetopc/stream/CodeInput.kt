package com.phonetopc.stream

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.text.InputFilter
import android.text.InputType
import android.util.AttributeSet
import androidx.appcompat.widget.AppCompatEditText
import androidx.core.content.res.ResourcesCompat
import androidx.core.widget.doAfterTextChanged
import java.util.Locale

/**
 * The PC's pairing code in 4 + 4 cells, drawn like the PC shows it. Still an ordinary text
 * field underneath: paste ("6E9X-Q9Y2" works), keyboards and screen readers behave as usual.
 */
class CodeInput @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    AppCompatEditText(context, attrs) {

    /** Called when the last character was typed or pasted. */
    var onComplete: (() -> Unit)? = null
    var invalid = false
        set(value) { field = value; invalidate() }

    private val density = resources.displayMetrics.density
    private val cell = RectF()
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF212832.toInt() }
    private val edge = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2 * density
    }
    private val letter = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFEEF1F5.toInt()
        textAlign = Paint.Align.CENTER
        typeface = ResourcesCompat.getFont(context, R.font.barlow_bold)
    }

    init {
        // "visible password" keeps suggestion bars from rewriting the code while it is typed
        inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD or
            InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS
        filters = arrayOf(InputFilter { s, from, to, _, _, _ ->
            s.subSequence(from, to).filter(Char::isLetterOrDigit).toString().uppercase(Locale.US)
        }, InputFilter.LengthFilter(PcLink.CODE_LENGTH))
        background = null
        textDirection = TEXT_DIRECTION_LTR
        layoutDirection = LAYOUT_DIRECTION_LTR
        setPadding(0, 0, 0, 0)
        doAfterTextChanged {
            invalid = false
            setSelection(length())
            if (length() == PcLink.CODE_LENGTH && hasFocus()) onComplete?.invoke()
        }
    }

    /** Cell width for the available width: 8 cells, 6 small gaps, the middle one wider. */
    private fun cellWidth(w: Int) = minOf(w / (8 + 6 * GAP + MID), 52 * density)

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        setMeasuredDimension(w, (cellWidth(w) * TALL).toInt() + 1)
    }

    override fun onDraw(canvas: Canvas) {
        val w = cellWidth(width)
        val typed = text ?: return
        val inset = edge.strokeWidth / 2
        letter.textSize = w * 0.68f
        var x = 0f
        for (i in 0 until PcLink.CODE_LENGTH) {
            cell.set(x + inset, inset, x + w - inset, w * TALL - inset)
            canvas.drawRoundRect(cell, w * 0.2f, w * 0.2f, fill)
            if (invalid || (isFocused && i == typed.length)) {
                edge.color = if (invalid) 0xFFF87171.toInt() else 0xFF34D399.toInt()
                canvas.drawRoundRect(cell, w * 0.2f, w * 0.2f, edge)
            }
            if (i < typed.length) {
                canvas.drawText(typed, i, i + 1, cell.centerX(),
                    cell.centerY() - (letter.ascent() + letter.descent()) / 2, letter)
            }
            x += w * (1 + if (i == 3) MID else GAP)
        }
    }

    private companion object {
        const val GAP = 0.14f
        const val MID = 0.42f
        const val TALL = 1.22f
    }
}

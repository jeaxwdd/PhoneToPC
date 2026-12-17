package com.phonetopc.stream

/**
 * One person as the PC's people analysis sees them (server/people.py, pack()). Every point is
 * relative to the person's box: 0..1 inside it, x and y in turn.
 */
class PersonInfo(
    val trackId: Int,
    val seq: Long,
    /** 0 = not known. */
    val metres: Float,
    /** What is true of the person: HELD, WORN, STATE, TOP or BOTTOM + index in server/people.py. */
    val tags: IntArray,
    /** 17 x (x, y, confidence), COCO order. */
    val body: FloatArray,
    /** FACE_OUTLINES one after the other, null = face not seen well enough. */
    val face: FloatArray?,
    /** 21 points each. */
    val hands: List<FloatArray>,
) {
    companion object {
        /** Behind every picture while the analysis is on: that is how the PC knows. */
        val MARK = byteArrayOf('P'.code.toByte(), 'P'.code.toByte(), 'L'.code.toByte())

        const val HELD = 0
        const val WORN = 64
        const val STATE = 128
        const val TOP = 192
        const val BOTTOM = 208

        const val BODY_POINTS = 17
        const val HAND_POINTS = 21
        /** Number of points per outline, negative = not closed: face, lips, mouth, 2 eyes, 2 brows, nose, 2 irises. */
        val FACE_OUTLINES = intArrayOf(36, 20, 20, 16, 16, 10, 10, -6, -5, 4, 4)
        val FACE_POINTS = FACE_OUTLINES.sumOf { kotlin.math.abs(it) }
        /** Pairs of body points / hand points that are joined by a line. */
        val BONES = intArrayOf(5, 6, 5, 7, 7, 9, 6, 8, 8, 10, 5, 11, 6, 12, 11, 12, 11, 13, 13, 15, 12, 14, 14, 16)
        val FINGERS = intArrayOf(0, 1, 1, 2, 2, 3, 3, 4, 0, 5, 5, 6, 6, 7, 7, 8, 5, 9, 9, 10, 10, 11, 11, 12,
            9, 13, 13, 14, 14, 15, 15, 16, 13, 17, 17, 18, 18, 19, 19, 20, 0, 17)

        private const val HEAD = 15

        fun isOne(d: ByteArray, size: Int) = size >= HEAD && d[8] == 0xFF.toByte() && d[9] == 0xFF.toByte()

        /** null = cut off or nonsense. */
        fun parse(d: ByteArray, size: Int): PersonInfo? {
            if (!isOne(d, size)) return null
            fun u8(i: Int) = d[i].toInt() and 0xFF
            fun u16(i: Int) = (u8(i) shl 8) or u8(i + 1)
            var pos = HEAD
            val tagCount = u8(14)
            if (pos + tagCount + BODY_POINTS * 3 + 2 > size) return null
            val tags = IntArray(tagCount) { u8(pos + it) }
            pos += tagCount
            val body = FloatArray(BODY_POINTS * 3) {
                val v = u8(pos + it) / 255f
                if (it % 3 == 2) v else v * 1.5f - 0.25f
            }
            pos += body.size

            fun cloud(n: Int): FloatArray? {
                if (pos + 8 + n * 2 > size) return null
                val at = FloatArray(4) { u16(pos + it * 2).toShort() / 10000f }
                pos += 8
                return FloatArray(n * 2) { at[it % 2] + u8(pos + it) / 255f * at[2 + it % 2] }.also { pos += n * 2 }
            }

            val facePoints = u8(pos++)
            if (facePoints != 0 && facePoints != FACE_POINTS) return null
            val face = if (facePoints == 0) null else cloud(facePoints) ?: return null
            if (pos >= size) return null
            val hands = List(u8(pos++).coerceAtMost(2)) { cloud(HAND_POINTS) ?: return null }
            return PersonInfo(u16(10), (u16(4).toLong() shl 16) or u16(6).toLong(), u16(12) / 10f, tags, body, face, hands)
        }
    }
}

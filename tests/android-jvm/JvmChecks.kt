package com.phonetopc.stream

/**
 * Plain-JVM checks for the parts of the Android client that contain no Android
 * types: [FrameIndexMaps] (rotation + scale index math) and the UDP wire helpers
 * of [UdpClient].
 *
 * Build & run: `_scratch/jvmtest/run.ps1` (compiles the real source files with
 * kotlinc against android.jar, so nothing here is a re-implementation).
 *
 * The reference is computed from the mathematical definition of a clockwise
 * rotation, independently of FrameIndexMaps:
 *
 *   upright(x, y) = sensor[ row ][ col ]
 *     0 deg  : (x,          y)
 *     90 deg : (srcH-1-x,   y)        upright is srcH x srcW
 *     180 deg: (srcW-1-x,   srcH-1-y)
 *     270 deg: (x,          srcW-1-y)
 *
 * then nearest-neighbour sampled to 416x312, which is exactly what the encoder
 * has to produce.
 */
object JvmChecks {

    private const val TW = 416
    private const val TH = 312

    @JvmStatic
    fun main(args: Array<String>) {
        var failures = 0
        fun check(name: String, ok: Boolean, detail: String = "") {
            println((if (ok) "PASS " else "FAIL ") + name + if (detail.isEmpty()) "" else "  ($detail)")
            if (!ok) failures++
        }

        val limit = SpeedLimit()
        val s = 1_000_000_000L
        fun over(kmh: Float) = limit.exceeded(kmh / 3.6f)
        check("limit: none known, never too fast", !over(200f))
        limit.see("speed_50", false, 0L)
        check("limit: 50", !over(50f) && !over(53f) && over(56f) && !limit.exceeded(Float.NaN))
        limit.see("stop", false, s); limit.see("speed_camera", false, s)
        check("limit: other signs leave it alone", limit.key == "speed_50")
        limit.see("zone_30", false, s)
        check("limit: zone 30", over(36f) && !over(30f))
        limit.see("us_speed_35", false, s)
        check("limit: USA in miles", !over(57f) && over(62f))
        limit.see("speed_30", true, s)
        check("limit: Britain in miles", !over(49f) && over(54f))
        limit.see("end_all", false, s)
        check("limit: end of all", limit.key == null && !over(200f))
        limit.see("speed_90", false, s)
        limit.tick(200 * s); val kept = limit.key
        limit.tick(400 * s)
        check("limit: forgotten after five minutes", kept == "speed_90" && limit.key == null)

        for ((srcW, srcH) in listOf(640 to 480, 1280 to 720, 480 to 640)) {
            val sensor = Array(srcH) { y -> IntArray(srcW) { x -> (y * 977 + x * 31) % 251 } }

            for (rot in intArrayOf(0, 90, 180, 270)) {
                val maps = FrameIndexMaps.build(rot, srcW, srcH, TW, TH)

                // Upright image dimensions and pixel accessor (pure definition).
                val (rotW, rotH) = if (rot == 90 || rot == 270) srcH to srcW else srcW to srcH
                fun upright(x: Int, y: Int): Int = when (rot) {
                    0 -> sensor[y][x]
                    90 -> sensor[srcH - 1 - x][y]        // dest width = srcH
                    180 -> sensor[srcH - 1 - y][srcW - 1 - x]
                    else -> sensor[x][srcW - 1 - y]      // 270, dest width = srcH
                }

                var bad = 0
                var firstBad = ""
                for (i in 0 until TH) {
                    for (j in 0 until TW) {
                        // What FrameEncoder's loop reads from the sensor buffer:
                        //   not transposed: rows[i]/cols[j] (+1 on each when 2-tap)
                        //   transposed    : rows[j]/cols[i] (+1 on each when 2-tap)
                        val r0 = if (!maps.transposed) maps.rows[i] else maps.rows[j]
                        val c0 = if (!maps.transposed) maps.cols[j] else maps.cols[i]
                        val taps = if (maps.singleTap) 1 else 2
                        val r1 = if (!maps.transposed) maps.rows[i + 1] else maps.rows[j + 1]
                        val c1 = if (!maps.transposed) maps.cols[j + 1] else maps.cols[i + 1]

                        // Reference: the rotation definition sampled over the same
                        // source block, averaged exactly as the encoder averages.
                        val ux = (j.toLong() * rotW / TW).toInt().coerceIn(0, rotW - 1)
                        val uy = (i.toLong() * rotH / TH).toInt().coerceIn(0, rotH - 1)
                        val ux1 = if (taps == 2)
                            ((j + 1).toLong() * rotW / TW).toInt().coerceIn(0, rotW - 1) else ux
                        val uy1 = if (taps == 2)
                            ((i + 1).toLong() * rotH / TH).toInt().coerceIn(0, rotH - 1) else uy
                        val expected = if (taps == 1) {
                            upright(ux, uy)
                        } else {
                            (upright(ux, uy) + upright(ux1, uy) +
                                upright(ux, uy1) + upright(ux1, uy1)) shr 2
                        }
                        val actual = if (taps == 1) {
                            sensor[r0][c0]
                        } else {
                            (sensor[r0][c0] + sensor[r0][c1] +
                                sensor[r1][c0] + sensor[r1][c1]) shr 2
                        }
                        if (actual != expected) {
                            if (bad == 0) firstBad = "first at ($j,$i): got $actual want $expected"
                            bad++
                        }
                    }
                }
                check("tables ${srcW}x$srcH rot ${rot}deg", bad == 0,
                    if (bad == 0) "" else "$bad/${TW * TH} $firstBad")
                // Averages must actually average: 2-tap only when the frame shrinks.
                check("tap mode ${srcW}x$srcH rot ${rot}deg",
                    maps.singleTap == (rotW < TW * 2 || rotH < TH * 2),
                    "singleTap=${maps.singleTap} rot ${rotW}x$rotH -> ${TW}x$TH")
            }

            // Bounds: the tables must never index outside the sensor buffer. The
            // encoder also reads rows[i+1]/cols[j+1], which is why the arrays carry
            // one extra entry and why this checks TH+1 / TW+1 when 2-tap.
            for (rot in intArrayOf(0, 90, 180, 270)) {
                val maps = FrameIndexMaps.build(rot, srcW, srcH, TW, TH)
                val extra = if (maps.singleTap) 0 else 1
                val ok = maps.rows.take(TH + extra).all { it in 0 until srcH } &&
                    maps.cols.take(TW + extra).all { it in 0 until srcW }
                check("bounds ${srcW}x$srcH rot ${rot}deg", ok)
            }
        }

        // ---------- UdpClient wire format (12 B header, 9 floats per box, plates) ----------
        val boxBytes = 9 * 4
        val plateRec = byteArrayOf(0, 51, 178.toByte(), 204.toByte(), 229.toByte(), 83, 8) +
            "34HB1499".toByteArray() + byteArrayOf(2) + "TR".toByteArray()
        val reply = java.nio.ByteBuffer.allocate(12 + boxBytes * 2 + plateRec.size)
            .order(java.nio.ByteOrder.BIG_ENDIAN)
        reply.putInt(77)              // frame id
        reply.putInt(123456)          // stream sequence
        reply.putShort(2)             // boxes
        reply.putShort(1)             // plates
        fun box(x1: Float, y1: Float, x2: Float, y2: Float, conf: Float, cls: Float, meta: Float,
                vx: Float, vy: Float) {
            reply.putFloat(x1); reply.putFloat(y1); reply.putFloat(x2); reply.putFloat(y2)
            reply.putFloat(conf); reply.putFloat(cls); reply.putFloat(meta)
            reply.putFloat(vx); reply.putFloat(vy)
        }
        // meta = flags * 65536 + track id (see server.encode_reply)
        box(0.1f, 0.2f, 0.3f, 0.4f, 0.92f, 2f, (1 * 65536 + 17).toFloat(), 0.25f, -0.05f)
        box(0.5f, 0.6f, 0.7f, 0.8f, 0.5f, 0f, (0 * 65536 + 18).toFloat(), 0f, 0f)
        reply.put(plateRec)

        val parsed = UdpClient.parseReplyForTest(reply.array())
        check("reply frame id", parsed?.first == 77)
        check("reply stream sequence", parsed?.second == 123456L, "${parsed?.second}")
        val boxes = parsed?.third
        check("reply count", boxes?.size == 2, "${boxes?.size}")
        check("reply floats", boxes?.get(0)?.confidence == 0.92f && boxes.get(1)?.classId == 0)
        check("reply box values", boxes?.get(0)?.let {
            it.x1 == 0.1f && it.y1 == 0.2f && it.x2 == 0.3f && it.y2 == 0.4f
        } == true)
        check("velocity decoded", boxes?.get(0)?.vx == 0.25f && boxes.get(0).vy == -0.05f)
        check("track id decoded from meta",
            boxes?.get(0)?.trackId == 17 && boxes.get(1)?.trackId == 18)
        check("flags decoded from meta",
            boxes?.get(0)?.estimated == true && boxes.get(1)?.estimated == false)
        val plate = boxes?.get(0)?.plate
        check("plate on the right box", plate != null && boxes.get(1).plate == null)
        check("plate text + country", plate?.text == "34HB1499" && plate.country == "TR", "$plate")
        check("plate geometry", plate != null && kotlin.math.abs(plate.rx1 - 0.2f) < 0.01f &&
            kotlin.math.abs(plate.ry2 - 0.898f) < 0.01f && kotlin.math.abs(plate.agreement - 0.83f) < 0.01f)
        check("plate text formatted", PlateInfo.format("34HB1499") == "34 HB 1499")

        // An empty snapshot is the heartbeat that proves the PC is alive.
        val heartbeat = java.nio.ByteBuffer.allocate(12)
            .order(java.nio.ByteOrder.BIG_ENDIAN).putInt(9).putInt(1000).putShort(0).putShort(0).array()
        check("empty snapshot is a heartbeat", UdpClient.parseReplyForTest(heartbeat)?.let {
            it.first == 9 && it.third.isEmpty()
        } == true)
        check("truncated reply rejected", UdpClient.parseReplyForTest(byteArrayOf(0, 0)) == null)
        check("lying box count rejected", UdpClient.parseReplyForTest(
            java.nio.ByteBuffer.allocate(12).putInt(1).putInt(1).putShort(5).putShort(0).array()) == null)

        check("own speed at the end of a reply", UdpClient.parseReplyForTest(
            java.nio.ByteBuffer.allocate(14).putInt(9).putInt(1).putShort(0).putShort(0).putShort(2512).array())?.cameraSpeed == 25.12f)
        check("no own speed", UdpClient.parseReplyForTest(heartbeat)?.cameraSpeed?.isNaN() == true)

        // ---------- BoxFollower: finds an object again in a later frame ----------
        // Street texture moves by (3, -2) px (hand shake), a "car" on it by (11, 4) px.
        val fol = BoxFollower()
        fun tex(x: Int, y: Int, seed: Int): Int {       // smooth blobs, not white noise
            fun n(i: Int, j: Int) = (((i * 73856093) xor (j * 19349663) xor (seed * 83492791)) ushr 7) and 255
            val i = Math.floorDiv(x, 8); val j = Math.floorDiv(y, 8)
            val u = Math.floorMod(x, 8) / 8f; val v = Math.floorMod(y, 8) / 8f
            return ((n(i, j) * (1 - u) + n(i + 1, j) * u) * (1 - v) +
                (n(i, j + 1) * (1 - u) + n(i + 1, j + 1) * u) * v).toInt()
        }
        fun scene(camX: Int, camY: Int, carX: Int, carY: Int): (BoxFollower.Luma) -> Unit = { l ->
            for (y in 0 until l.h) for (x in 0 until l.w) {
                val cx = x - 200 - carX; val cy = y - 100 - carY
                l.px[y * l.w + x] = (if (cx in 0 until 80 && cy in 0 until 50) tex(cx, cy, 99)
                    else tex(x - camX, y - camY, 5)).toByte()
            }
        }
        fol.add(1000, 480, 216, scene(0, 0, 0, 0))
        fol.tag(1000, 7)
        fol.add(2000, 480, 216, scene(3, -2, 11, 4))
        val fa = fol.sent(7)!!
        val fb = fol.at(2500)!!
        val mv = FloatArray(2)
        // the PC's velocity is the likely start, a few px off
        val st = floatArrayOf(0f, 0f, 8f / 480, 2f / 216)
        fun near(a: Float, b: Float) = kotlin.math.abs(a - b) < 0.6f
        check("follower finds the car", fol.shift(fa, fb, 200f / 480, 100f / 216, 280f / 480, 150f / 216, st, 2, mv) &&
            near(mv[0] * 480, 11f) && near(mv[1] * 216, 4f), "${mv[0] * 480}, ${mv[1] * 216}")
        check("follower measures the hand shake", fol.shift(fa, fb, 0f, 0f, 1f, 1f, st, 1, mv, 24) &&
            near(mv[0] * 480, 3f) && near(mv[1] * 216, -2f), "${mv[0] * 480}, ${mv[1] * 216}")
        check("frame lookup by time", fol.at(1999)?.frameId == 7 && fol.at(999) == null && fol.exact(2000) === fb)
        // Rotated camera planes must give the same upright picture as an unrotated one.
        val pw = 960; val ph = 432
        fun copied(rot: Int, base: Int, stepX: Int, stepY: Int): ByteArray {
            val bb = java.nio.ByteBuffer.allocate(pw * ph)
            for (y in 0 until ph) for (x in 0 until pw) bb.put(when (rot) {
                180 -> (ph - 1 - y) * pw + pw - 1 - x
                90 -> (pw - 1 - x) * ph + y
                270 -> x * ph + ph - 1 - y
                else -> y * pw + x }, tex(x, y, 3).toByte())
            return BoxFollower.Luma(480, 216).also { fol.copyPlane(it, bb, base, stepX, stepY, pw, ph) }.px
        }
        val up = copied(0, 0, 1, pw)
        check("copy rotated 180", copied(180, (ph - 1) * pw + pw - 1, -1, -pw).contentEquals(up))
        check("copy rotated 90", copied(90, (pw - 1) * ph, -ph, 1).contentEquals(up))
        check("copy rotated 270", copied(270, ph - 1, ph, -1).contentEquals(up))

        // ---------- PreviewGeometry: the transform the boxes are drawn with ----------
        // 4:3 frame on a 16:9 view: must scale to COVER and centre-crop.
        val geo = PreviewGeometry.fillCenter(2205f, 996f)
        check("geometry covers the view", geo.drawnWidth >= 2205f && geo.drawnHeight >= 996f)
        check("geometry crops only vertically",
            kotlin.math.abs(geo.offsetX) < 0.01f && geo.offsetY < 0f)
        // Normalised centre maps to the view centre, whatever the aspect.
        check("centre stays centred",
            kotlin.math.abs(geo.x(0.5f) - 1102.5f) < 0.5f &&
                kotlin.math.abs(geo.y(0.5f) - 498f) < 0.5f)
        // Round trip: view -> normalised -> view.
        check("geometry round trip",
            kotlin.math.abs(geo.x(geo.nx(700f)) - 700f) < 0.01f &&
                kotlin.math.abs(geo.y(geo.ny(300f)) - 300f) < 0.01f)
        check("degenerate sizes are safe", PreviewGeometry.fillCenter(0f, 0f).scale == 1f)

        // ---------- VehicleRange: metres and km/h from the size of the box ----------
        val rnd = java.util.Random(4)
        fun measure(gapAt: (Float) -> Float): VehicleRange {
            val r = VehicleRange()
            for (i in 0..56) {                                      // 2 s at 28 fps, boxes wobble by 1 %
                val g = gapAt(i / 28f)
                val w = 0.75f * 1.8f / g * (1 + rnd.nextGaussian().toFloat() * 0.01f)
                val h = 0.75f / 0.5625f * 1.5f / g * (1 + rnd.nextGaussian().toFloat() * 0.01f)
                r.add(1 + i * 1_000_000_000L / 28, VehicleRange.gap(2, 0.5f, 0.5f, w, h, 0.75f, 0.75f / 0.5625f))
            }
            return r
        }
        val same = measure { 25f }                                  // we drive 90 km/h, so does it
        check("range: 25 m ahead, same speed", kotlin.math.abs(same.metres - 25f) < 1f &&
            kotlin.math.abs(same.speed(25f, false) * 3.6f - 90f) < 5f, "${same.metres} m ${same.speed(25f, false) * 3.6f}")
        val slower = measure { 30f - 8f * it }                      // 8 m/s slower than our 25
        check("range: slower car ahead", kotlin.math.abs(slower.metres - 14f) < 1f &&
            kotlin.math.abs(slower.speed(25f, false) * 3.6f - 61.2f) < 5f, "${slower.metres} m ${slower.speed(25f, false) * 3.6f}")
        val oncoming = measure { 100f - 40f * it }                  // ours 25 + its 15 m/s
        check("range: oncoming car", kotlin.math.abs(oncoming.speed(25f, false) * 3.6f - 54f) < 8f, "${oncoming.speed(25f, false) * 3.6f}")
        val toMe = measure { 40f - 10f * it }                       // standing on the pavement
        check("range: on foot, car comes at 36 km/h", kotlin.math.abs(toMe.speed(Float.NaN, true) * 3.6f - 36f) < 4f, "${toMe.speed(Float.NaN, true) * 3.6f}")
        check("range: a person has no distance", VehicleRange.gap(0, 0.5f, 0.5f, 0.1f, 0.3f, 1f, 1f).isNaN())
        check("range: own bonnet is not ahead", !VehicleRange.ahead(0.5f, 0.84f, 0.99f, 0.3f) && VehicleRange.ahead(0.5f, 0.5f, 0.2f, 0.3f))

        val header = UdpClient.buildChunkHeaderForTest(0x01020304, 0x0506, 0x0708)
        check("chunk header big-endian",
            header.contentEquals(byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8)), header.joinToString(","))

        val film = ByteArray(12000) { (it * 7 + it / 256).toByte() }
        val crc = java.util.zip.CRC32()
        UdpClient.split(9, film, true).forEach { crc.update(it) }
        check("video packets and spares as in tests/test_video.py", crc.value == 4286352262L, "${crc.value}")
        check("a JPEG has no spares", UdpClient.split(9, film, false).size == 11)

        // ---------- PersonInfo: a datagram made by tests/test_people.py --hex ----------
        val person = ("0000000500011170ffff0007002005005a80c0d7803ae58837e57737e5933ae56c3ae5aa51e55551e5b86be5476be5b884e54784e59c87" +
            "e56387e59caee563aee59cd1e563d1e5930d0500b60d05071a0505b5b59f9fb1b198988686d0d0bebef3f3adadc1c19a9ad4d4c3c3cbcb" +
            "cacad6d6caca51514f4f5e5e5050505049495c5c1f1f474732327d7d444457570b0b1d1d373724243a3a21214e4e313161612d2d0909a8" +
            "a8d9d9acacc8c89c9cdbdb909090908f8f000014141515151563632a2a33332f2f5f5f2f2f0707a9a9d7d7aaaaadada5a5dedea6a6a6a6" +
            "a7a707072c2c2b2b2b2b66661212040457574d4d4e4e52525252535347475c5c5454545455555656565684848d8d8585d0d0c7c7c8c8cb" +
            "cbccccccccc2c2d5d5cdcdcececececfcfcfcff9f9252522223838232339391d1d23231c1c1c1c1919a0a09d9db3b39e9eb4b498989e9e" +
            "9797979794945a5a03036969686803030202343434340101aeaeafaffbfbfbfbfcfcfcfcfdfdfefefefeffff021ca5149907d004430000" +
            "0d0d1a1a2626333340404c4d59596666737380808c8c9999a6a6b3b3bfbfccccd9d9e5e5f2f2ffff1ca5149907d0044300000d0d1a1a26" +
            "26333340404c4d59596666737380808c8c9999a6a6b3b3bfbfccccd9d9e5e5f2f2ffff")
            .chunked(2).map { it.toInt(16).toByte() }.toByteArray()
        val who = PersonInfo.parse(person, person.size)
        fun nearly(a: Float, b: Float) = kotlin.math.abs(a - b) < 0.01f
        check("person: head", who != null && who.trackId == 7 && who.seq == 70000L && nearly(who.metres, 3.2f) &&
            who.tags.contentEquals(intArrayOf(0, 90, 128, 192, 215)))
        check("person: body", who != null && nearly(who.body[0], 0.5f) && nearly(who.body[1], 10f / 110) && nearly(who.body[2], 0.9f))
        check("person: face", who?.face?.size == 294 && nearly(who.face!![0], (40 + 20 * 10f / 477 - 20) / 60))
        check("person: hands", who?.hands?.size == 2 && nearly(who.hands[1][41], 70f / 110))
        check("person: cut off is refused", (0 until person.size).all { PersonInfo.parse(person, it) == null })
        check("person: no reply is taken for one", !PersonInfo.isOne(ByteArray(40), 40) &&
            UdpClient.parseReplyForTest(person) == null)

        // The header the phone writes must be the one Python reads back.
        val unpacked = java.nio.ByteBuffer.wrap(header).order(java.nio.ByteOrder.BIG_ENDIAN)
        check("chunk header round-trip",
            unpacked.getInt(0) == 0x01020304 && unpacked.getShort(4) == 0x0506.toShort() &&
                unpacked.getShort(6) == 0x0708.toShort())

        println(if (failures == 0) "\nALL JVM CHECKS PASSED" else "\n$failures CHECK(S) FAILED")
        if (failures != 0) System.exit(1)
    }
}

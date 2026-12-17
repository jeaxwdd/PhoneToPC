package com.phonetopc.stream

import android.util.Log
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.PortUnreachableException
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Monotonic view of the PC's 32-bit stream counter (it wraps every ~10 hours at
 * 120 Hz). Wrap detection uses a half-range comparison, which is exact as long
 * as packets are not reordered by more than 2^31 snapshots.
 */
class StreamSequence {
    private var epoch = 0L
    private var last = -1L

    fun value(): Long = last

    /** Convert one raw 32-bit sequence to its monotonic value. */
    fun value(raw: Long): Long {
        val u = raw and 0xFFFFFFFFL
        if (last >= 0 && u + 0x80000000L < (last and 0xFFFFFFFFL)) epoch += 0x100000000L
        return epoch + u
    }

    fun advance(monotonic: Long) {
        last = monotonic
    }
}

/** A licence plate read on a vehicle, positioned relative to that vehicle's box. */
data class PlateInfo(
    /** Plate rectangle as fractions (0..1) of the vehicle box: rides along with it. */
    val rx1: Float,
    val ry1: Float,
    val rx2: Float,
    val ry2: Float,
    val text: String,
    val country: String,
    /** 0..1: how much the OCR readings of this vehicle agree with [text]. */
    val agreement: Float,
) {
    companion object {
        /** "34HB1499" -> "34 HB 1499": a space at every letter/digit change. */
        fun format(text: String): String {
            val sb = StringBuilder(text.length + 3)
            for (i in text.indices) {
                if (i > 0 && text[i].isDigit() != text[i - 1].isDigit()) sb.append(' ')
                sb.append(text[i])
            }
            return sb.toString()
        }
    }
}

/**
 * One tracked box as streamed by the PC. All geometry is normalised 0..1 over the
 * upright frame, exactly where the object is ON frame [DetectionFrame.frameId]; the
 * overlay carries it on to the picture that is on the screen (see BoxFollower).
 */
data class Detection(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val confidence: Float,
    val classId: Int,
    /** Stable id across packets; the overlay interpolates per id. */
    val trackId: Int = 0,
    val flags: Int = 0,
    /** Server-estimated velocity, normalised frame units per second. */
    val vx: Float = 0f,
    val vy: Float = 0f,
    val plate: PlateInfo? = null,
) {
    val estimated: Boolean get() = flags and FLAG_ESTIMATED != 0
    val paired: Boolean get() = flags and FLAG_PAIRED != 0
    /** Lit lamp of a traffic light: 0 unknown, 1 red, 2 yellow, 3 green. */
    val light: Int get() = (flags shr 2) and 3
    /** Vehicle against the street: 0 unknown, 1 stopped, 2 moving. */
    val motion: Int get() = (flags shr 4) and 3
    /** Vehicle ahead: 0 fine, 1 too close, 2 the gap closes fast (it brakes). */
    val danger: Int get() = (flags shr 6) and 3

    companion object {
        const val FLAG_ESTIMATED = 1   // no detection on the latest frame, position extrapolated
        const val FLAG_PAIRED = 2      // another track is very close (crowd, trees, two cars)
    }
}

/** All boxes of one streamed snapshot plus the local receive time. */
data class DetectionFrame(
    val frameId: Int,
    val detections: List<Detection>,
    val receivedAtNanos: Long,
    /** Monotonic sequence of the stream, used to discard out-of-order snapshots. */
    val streamSeq: Long = 0L,
    /** m/s the phone drives as the PC sees it on the road, NaN = not known. GPS is better. */
    val cameraSpeed: Float = Float.NaN,
)

/** One parsed datagram. */
data class Reply(val first: Int, val second: Long, val third: List<Detection>, val cameraSpeed: Float)

/**
 * Raw-UDP client: sends 416x312 JPEG frames as 1300-byte chunks and parses the
 * binary box stream from the PC.
 *
 * Wire format (network byte order, must match server.py)
 * -----------------------------------------------------
 * Outgoing chunk:
 *     [frame_id: uint32][chunk_index: uint16][total_chunks: uint16][payload ...]
 * Incoming snapshot (streamed at 120 Hz, one datagram each, <= 1240 bytes):
 *     [frame_id u32][stream_seq u32][box_count u16][plate_count u16]
 *     box_count x 9 float32: x1, y1, x2, y2, confidence, class_id, meta, vx, vy
 *     plate_count x [box u8][rx1 ry1 rx2 ry2 u8][agree u8][len u8][text][len u8][country]
 *     optional: own speed u16 in cm/s (two bytes left over at the end)
 *     box_count 0xFFFF: an analysed person instead, see PersonInfo.kt
 *     meta = flags * 65536 + track_id   (exact in float32, see server.encode_reply)
 *
 * Threading
 * ---------
 * sendFrame() is called from the encoder thread. A dedicated receiver thread owns
 * receive(). DatagramSocket allows one reader and one writer concurrently. No
 * locks are taken on the hot path: counters are volatile fields read by the HUD.
 */
class UdpClient(
    host: String,
    port: Int,
    private val listener: Listener,
    /** Direct internet connection: an open socket plus its encryption (see PcLink). */
    private val secure: SecureSession? = null,
    private val openSocket: DatagramSocket? = null,
) {

    /** Snapshot of the constructor arguments (stable, immune to shadowing). */
    private val targetHost: String = host
    private val targetPort: Int = port

    fun endpoint(): Pair<String, Int> = targetHost to targetPort

    interface Listener {
        /** Called on the receiver thread; hop to the UI thread before drawing. */
        fun onDetectionFrame(frame: DetectionFrame)

        /** One analysed person (only while [analysePeople]), same thread. */
        fun onPerson(person: PersonInfo) {}

        /** Called on the receiver thread when a packet could not be parsed/used. */
        fun onClientError(message: String)
    }

    companion object {
        private const val TAG = "UdpClient"

        /**
         * Max bytes per datagram. Tailscale's tunnel MTU is 1280 (1252 bytes of
         * UDP payload): 1300 used to be split into two IP fragments, doubling
         * the chance that a lost packet kills the whole frame.
         */
        const val CHUNK_SIZE = 1200
        const val HEADER_SIZE = 8
        const val PAYLOAD_SIZE = CHUNK_SIZE - HEADER_SIZE

        private const val REPLY_HEADER_SIZE = 12
        private const val DETECTION_BYTES = 9 * 4
        private const val MAX_DETECTIONS = 64
        private const val MAX_CHUNKS_PER_FRAME = 512
        private const val SEND_HISTORY = 256

        // Video (server/video.py): one spare packet per this many, the XOR of their [length u16][data].
        const val SPARE_EVERY = 8
        const val VIDEO_PAYLOAD = PAYLOAD_SIZE - 2
        private const val CONTROL_NS = 3_000_000_000L

        /** The packets of one picture, header included; spare ones at the end if [spare]. */
        fun split(frameId: Int, picture: ByteArray, spare: Boolean): List<ByteArray> {
            val room = if (spare) VIDEO_PAYLOAD else PAYLOAD_SIZE
            val total = (picture.size + room - 1) / room
            val groups = if (spare) (total + SPARE_EVERY - 1) / SPARE_EVERY else 0
            val packets = ArrayList<ByteArray>(total + groups)
            for (i in 0 until total) {
                val from = i * room
                val length = minOf(room, picture.size - from)
                packets.add(buildChunkHeaderForTest(frameId, i, total).copyOf(HEADER_SIZE + length)
                    .also { System.arraycopy(picture, from, it, HEADER_SIZE, length) })
            }
            for (g in 0 until groups) {
                // Only the last packet can be shorter, so the group's first one is the longest.
                val out = buildChunkHeaderForTest(frameId, total + g, total).copyOf(packets[g].size + 2)
                for (i in g until total step groups) {
                    val p = packets[i]
                    val length = p.size - HEADER_SIZE
                    out[HEADER_SIZE] = (out[HEADER_SIZE].toInt() xor (length shr 8)).toByte()
                    out[HEADER_SIZE + 1] = (out[HEADER_SIZE + 1].toInt() xor length).toByte()
                    for (k in HEADER_SIZE until p.size) out[k + 2] = (out[k + 2].toInt() xor p[k].toInt()).toByte()
                }
                packets.add(out)
            }
            return packets
        }

        /**
         * Parse one streamed snapshot. Split out of the receive loop so the wire
         * format is unit-tested on a plain JVM (tests/android-jvm).
         * Returns (frameId, streamSeq, detections) or null if unusable.
         */
        @JvmStatic
        fun parseReplyForTest(data: ByteArray, offset: Int = 0, length: Int = data.size):
            Reply? {
            if (length < REPLY_HEADER_SIZE) return null
            val bb = ByteBuffer.wrap(data, offset, length).order(ByteOrder.BIG_ENDIAN)
            val frameId = bb.getInt(offset)
            val streamSeq = bb.getInt(offset + 4).toLong() and 0xFFFFFFFFL
            val count = bb.getShort(offset + 8).toInt() and 0xFFFF
            val plateCount = bb.getShort(offset + 10).toInt() and 0xFFFF
            val end = offset + length
            if (count > MAX_DETECTIONS) return null
            if (offset + REPLY_HEADER_SIZE + count * DETECTION_BYTES > end) return null

            // Plate records first (they follow the boxes), so each box is built once.
            var plates: Array<PlateInfo?>? = null
            var pos = offset + REPLY_HEADER_SIZE + count * DETECTION_BYTES
            for (p in 0 until plateCount) {
                if (pos + 8 > end) return null
                val index = data[pos].toInt() and 0xFF
                val rel = FloatArray(4) { (data[pos + 1 + it].toInt() and 0xFF) / 255f }
                val agree = (data[pos + 5].toInt() and 0xFF) / 100f
                val tlen = data[pos + 6].toInt() and 0xFF
                if (pos + 7 + tlen + 1 > end) return null
                val text = String(data, pos + 7, tlen, Charsets.US_ASCII)
                val clenAt = pos + 7 + tlen
                val clen = data[clenAt].toInt() and 0xFF
                if (clenAt + 1 + clen > end) return null
                val country = String(data, clenAt + 1, clen, Charsets.US_ASCII)
                pos = clenAt + 1 + clen
                if (index < count) {
                    if (plates == null) plates = arrayOfNulls(count)
                    plates[index] = PlateInfo(rel[0], rel[1], rel[2], rel[3], text, country, agree)
                }
            }

            val detections = ArrayList<Detection>(count)
            var base = offset + REPLY_HEADER_SIZE
            for (i in 0 until count) {
                val meta = bb.getFloat(base + 24).toInt()
                detections.add(
                    Detection(
                        x1 = bb.getFloat(base),
                        y1 = bb.getFloat(base + 4),
                        x2 = bb.getFloat(base + 8),
                        y2 = bb.getFloat(base + 12),
                        confidence = bb.getFloat(base + 16),
                        classId = bb.getFloat(base + 20).toInt(),
                        trackId = meta and 0xFFFF,
                        flags = (meta ushr 16) and 0xFFFF,
                        vx = bb.getFloat(base + 28),
                        vy = bb.getFloat(base + 32),
                        plate = plates?.get(i),
                    )
                )
                base += DETECTION_BYTES
            }
            val speed = if (end - pos >= 2) (bb.getShort(pos).toInt() and 0xFFFF) / 100f else Float.NaN
            return Reply(frameId, streamSeq, detections, speed)
        }

        /** Build the 8-byte chunk header, exposed for the JVM test. */
        @JvmStatic
        fun buildChunkHeaderForTest(frameId: Int, index: Int, total: Int): ByteArray = byteArrayOf(
            (frameId ushr 24).toByte(), (frameId ushr 16).toByte(),
            (frameId ushr 8).toByte(), frameId.toByte(),
            (index ushr 8).toByte(), index.toByte(),
            (total ushr 8).toByte(), total.toByte(),
        )
    }

    /** server/video.py, control(): version 1. */
    private fun isControl(d: ByteArray, size: Int) =
        size == 15 && (8..11).all { d[it] == 0xFF.toByte() } && d[12].toInt() == 1

    private val running = AtomicBoolean(false)
    private val frameCounter = AtomicInteger(0)
    private val sendTimes = LongArray(SEND_HISTORY)

    private var socket: DatagramSocket? = null
    private var rxThread: Thread? = null

    /** Monotonic view of the PC's stream counter; only touched by the rx thread. */
    private val streamSequence = StreamSequence()

    @Volatile
    private var lastReplyAtNanos = 0L

    // ---- statistics read by the HUD (no locking needed) ----
    @Volatile
    var framesSent = 0
        private set

    @Volatile
    var packetsSent = 0L
        private set

    @Volatile
    var packetsReceived = 0L
        private set

    @Volatile
    var repliesReceived = 0
        private set

    @Volatile
    var lastLatencyMs = 0f
        private set

    @Volatile
    var averageLatencyMs = 0f
        private set

    @Volatile
    var lastDetectionCount = 0
        private set

    /** Distinct detection frames seen (frame id changes): the PC's YOLO rate. */
    @Volatile
    var detectionFrames = 0
        private set
    private var lastFrameId = 0

    @Volatile
    var lastError: String? = null
        private set

    @Volatile
    private var parseErrors = 0

    @Volatile
    var sendErrors = 0
        private set

    /** The PC analyses the people in the pictures sent while this is on, and nothing else. */
    @Volatile
    var analysePeople = false

    // What the PC says about itself twice a second; an older PC says nothing and gets JPEGs.
    @Volatile
    private var controlNanos = 0L

    /** Pictures per second the PC gets done (and a few more), 0 = not known. */
    @Volatile
    var usefulFps = 0
        private set

    /** The PC lost a piece of the video and needs a complete picture; the encoder clears it. */
    @Volatile
    var wantsComplete = false

    /** The PC understands video. */
    val videoWanted: Boolean get() = controlNanos != 0L && System.nanoTime() - controlNanos < CONTROL_NS

    val isRunning: Boolean get() = running.get()

    /** Milliseconds since the last valid snapshot (Long.MAX_VALUE before the first). */
    fun millisSinceLastReply(): Long {
        val last = lastReplyAtNanos
        return if (last == 0L) Long.MAX_VALUE else (System.nanoTime() - last) / 1_000_000L
    }

    /**
     * Resolve the address, open the socket and start the receiver thread.
     * Call this from a background thread: DNS resolution and socket setup block.
     */
    fun start() {
        check(!running.get()) { "UdpClient already started" }
        val port = targetPort
        val host = targetHost

        // NOTE: never write `DatagramSocket().apply { connect(InetSocketAddress(address, port)) }`.
        // Inside apply the receiver is the socket, so `port` resolves to
        // DatagramSocket.getPort() (-1 until connected) instead of our port.
        val sock = openSocket ?: DatagramSocket().also {
            require(port in 1..65535) { "invalid UDP port: $port for $host" }
            it.connect(InetSocketAddress(InetAddress.getByName(host), port))
        }
        sock.soTimeout = 250                  // periodic wake-up for the idle check
        sock.receiveBufferSize = 1 shl 20     // 1 MB: a 120 Hz stream never queues
        sock.sendBufferSize = 1 shl 18
        sock.trafficClass = 0x10              // IPTOS_LOWDELAY hint, best effort only

        socket = sock
        running.set(true)
        rxThread = Thread({ receiveLoop(sock) }, "udp-rx").apply {
            isDaemon = true
            priority = Thread.MAX_PRIORITY - 1
            start()
        }
        Log.i(TAG, "UDP client started -> $host:$port")
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        try {
            socket?.close()
        } catch (_: Exception) {
        }
        socket = null
        rxThread?.let {
            try {
                it.join(300)
            } catch (_: InterruptedException) {
            }
        }
        rxThread = null
        Log.i(TAG, "UDP client stopped")
    }

    /** Id of the newest frame sent. */
    val lastSentId get() = frameCounter.get()

    /**
     * Split one picture into chunks and send them. Called by the encoder thread.
     * Returns the frame's id, 0 = not sent.
     */
    fun sendFrame(picture: ByteArray, video: Boolean = false): Int {
        val jpeg = if (analysePeople) picture + PersonInfo.MARK else picture
        val sock = socket ?: return 0
        if (!running.get()) return 0
        if (jpeg.isEmpty() || jpeg.size > MAX_CHUNKS_PER_FRAME * VIDEO_PAYLOAD) return 0

        val frameId = frameCounter.incrementAndGet()
        val sealed = ByteArray(if (secure != null) CHUNK_SIZE + SecureSession.OVERHEAD else 0)
        val packet = DatagramPacket(sealed, 0)
        val now = System.nanoTime()
        sendTimes[frameId and (SEND_HISTORY - 1)] = now

        for (chunk in split(frameId, jpeg, video)) {
            if (secure != null) packet.setData(sealed, 0, secure.seal(chunk, chunk.size, sealed))
            else packet.setData(chunk)
            try {
                // sendto() with an explicit address: a connected socket already
                // knows the peer, but passing it makes the call self-contained and
                // avoids "sendto failed: EISCONN" on stacks that dislike mixing
                // connect() with an explicit address.
                sock.send(packet)
                packetsSent++
            } catch (e: IOException) {
                // A transient ICMP error (e.g. the PC restarted, or WSAECONNRESET
                // from an unreachable network) must never break the stream: the
                // next frame is only a few milliseconds away. Counted, reported
                // once, and the loop continues with the next chunk.
                sendErrors++
                if (sendErrors == 1) {
                    lastError = "send failed: ${e.message}"
                    Log.w(TAG, "send failed (${packetsSent} sent so far): ${e.message}")
                    listener.onClientError("send failed: ${e.message}")
                }
            }
        }
        framesSent++
        return frameId
    }

    private fun receiveLoop(sock: DatagramSocket) {
        val buffer = ByteArray(2048)
        val packet = DatagramPacket(buffer, buffer.size)
        val plain = if (secure != null) ByteArray(2048) else buffer

        while (running.get()) {
            try {
                sock.receive(packet)
            } catch (_: SocketTimeoutException) {
                continue
            } catch (_: PortUnreachableException) {
                continue
            } catch (e: IOException) {
                if (!running.get()) break
                lastError = e.message
                Log.w(TAG, "receive failed: ${e.message}")
                continue
            }

            packetsReceived++
            lastError = null              // it works (again), e.g. back from the background
            val size = secure?.open(buffer, packet.length, plain) ?: packet.length
            if (secure != null && size <= 0) continue      // not genuine, or a leftover punch
            if (isControl(plain, size)) {
                controlNanos = System.nanoTime()
                usefulFps = plain[13].toInt() and 0xFF
                if (plain[14].toInt() != 0) wantsComplete = true
                continue
            }
            if (PersonInfo.isOne(plain, size)) {
                if (analysePeople) PersonInfo.parse(plain, size)?.let(listener::onPerson)
                continue
            }
            val parsed = parseReplyForTest(plain, 0, size)
            if (parsed == null) {
                if (parseErrors++ == 0) {
                    listener.onClientError("malformed reply datagram (${packet.length} bytes)")
                }
                continue
            }
            val (frameId, streamSeq, detections, cameraSpeed) = parsed

            // Out-of-order snapshots are useless: a newer one is already in the
            // overlay. The 32-bit wrap is handled by [StreamSequence].
            val seq = streamSequence.value(streamSeq)
            if (seq <= streamSequence.value()) continue
            streamSequence.advance(seq)

            val now = System.nanoTime()
            val sentAt = sendTimes[frameId and (SEND_HISTORY - 1)]
            if (sentAt != 0L) {
                val latency = (now - sentAt) / 1e6f
                if (latency >= 0f && latency < 5000f) {
                    lastLatencyMs = latency
                    averageLatencyMs = if (averageLatencyMs == 0f) latency
                    else averageLatencyMs * 0.85f + latency * 0.15f
                }
            }

            lastReplyAtNanos = now
            repliesReceived++
            if (frameId != lastFrameId) {
                lastFrameId = frameId
                detectionFrames++
            }
            lastDetectionCount = detections.size
            listener.onDetectionFrame(DetectionFrame(frameId, detections, now, streamSeq, cameraSpeed))
        }
        Log.i(TAG, "receiver thread exited")
    }

}

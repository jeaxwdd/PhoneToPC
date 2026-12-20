package com.phonetopc.stream

import android.util.Base64
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.SocketTimeoutException
import java.net.URL
import java.nio.ByteBuffer
import java.security.SecureRandom
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import javax.crypto.Cipher
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.PBEKeySpec
import javax.crypto.spec.SecretKeySpec
import kotlin.concurrent.thread

/**
 * Finds the paired PC over the internet and opens a direct, encrypted UDP path to
 * it. The whole idea is described in server/pairing.py; both must stay in sync.
 *
 * Mobile carriers give every destination a different public port, so one socket
 * would have to be hit exactly. SOCKETS of them are opened instead: they show which
 * port block the carrier uses, and any one that meets the PC's packets is enough.
 *
 * @param key the pairing key, or codeKey(code) while [pairing]
 */
class PcLink(
    private val key: ByteArray,
    private val pairing: Boolean,
    private val phoneName: String,
    private val onState: (State) -> Unit,
) {
    enum class State { SEARCHING, NOT_FOUND, NO_PATH }

    class Connected(val socket: DatagramSocket, val session: SecureSession, val key: ByteArray, val pcName: String)

    companion object {
        private const val TAG = "PcLink"
        const val RELAY = "https://ntfy.sh"
        const val CODE_LENGTH = 8
        /** The PC never uses I L O 0 1 (pairing.py CODE_CHARS): a code with one of them is mistyped. */
        const val CODE_CHARS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"

        fun isValidCode(code: String) = code.length == CODE_LENGTH && code.all { it in CODE_CHARS }
        private val STUN = listOf("stun.l.google.com" to 19302, "stun.cloudflare.com" to 3478)
        private const val COOKIE = 0x2112A442
        private const val SOCKETS = 8
        private const val ANSWER_MS = 10_000L
        private const val PUNCH_MS = 13_000L
        private val random = SecureRandom()

        /** Slow on purpose (guessing the code offline); call it off the main thread. */
        fun codeKey(code: String): ByteArray =
            SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256").generateSecret(
                PBEKeySpec(code.toCharArray(), "PhoneToPC pair v1".toByteArray(), 200_000, 256)
            ).encoded

        fun hex(b: ByteArray) = b.joinToString("") { "%02x".format(it) }
        fun unhex(s: String) = ByteArray(s.length / 2) { s.substring(2 * it, 2 * it + 2).toInt(16).toByte() }

        private fun topic(key: ByteArray, side: String) =
            "p2p" + hex(hmac(key, "topic $side".toByteArray())).take(40)
    }

    @Volatile
    private var cancelled = false

    @Volatile
    private var stream: HttpURLConnection? = null

    @Volatile
    private var listening = false
    private val inbox = LinkedBlockingQueue<JSONObject>()

    fun cancel() {
        cancelled = true
        inbox.offer(JSONObject())                          // wakes connect()
        thread(isDaemon = true) { stream?.disconnect() }   // closes a TLS socket: not on the main thread
    }

    /** Blocks until connected; null only after cancel(). Keeps trying on its own. */
    fun connect(): Connected? {
        thread(name = "pair-rx", isDaemon = true) { listen() }
        var pause = 5L
        try {
            while (!cancelled) {
                onState(State.SEARCHING)
                val result = try {
                    attempt()
                } catch (e: IOException) {
                    Log.w(TAG, "attempt failed: ${e.message}")
                    State.NOT_FOUND
                }
                if (result is Connected) return result
                if (cancelled) break
                onState(result as State)
                // "up" arrives the moment the PC program starts; otherwise ask again
                // less and less often (the meeting point limits messages per day).
                val end = System.nanoTime() + pause * 1_000_000_000
                while (!cancelled) {
                    val left = end - System.nanoTime()
                    if (left <= 0 || inbox.poll(left, TimeUnit.NANOSECONDS)?.has("up") == true) break
                }
                pause = minOf(pause * 2, 120)
            }
            return null
        } finally {
            cancel()
        }
    }

    /**
     * Asks the PC to shut down. Goes through the meeting point only, so it also works where no
     * direct path is possible. Blocks; the PC's word (see pairing.py _off_request) or "" = no answer.
     */
    fun powerOff(password: String): String {
        thread(name = "pair-off", isDaemon = true) { listen() }
        try {
            if (!awaitListening()) return ""
            val n = hex(ByteArray(16).also(random::nextBytes))
            post(JSONObject().put("n", n).put("t", System.currentTimeMillis() / 1000).put("off", password))
            return awaitAnswer(n)?.optString("off").orEmpty()
        } catch (e: IOException) {
            Log.w(TAG, "power off: ${e.message}")
            return ""
        } finally {
            cancel()
        }
    }

    // ------------------------------------------------------------ meeting point

    private fun listen() {
        while (!cancelled) {
            try {
                val c = URL("$RELAY/${topic(key, "phone")}/json").openConnection() as HttpURLConnection
                c.connectTimeout = 10_000
                c.readTimeout = 100_000                    // a keepalive line comes every ~45 s
                stream = c
                c.inputStream.bufferedReader().useLines { lines ->
                    for (line in lines) {
                        if (cancelled) return
                        val m = JSONObject(line)
                        when (m.optString("event")) {
                            "open" -> listening = true
                            "message" -> openMessage(m.optString("message"))?.let { inbox.offer(it) }
                        }
                    }
                }
            } catch (e: Exception) {
                if (!cancelled) Log.w(TAG, "meeting point: ${e.message}")
            }
            listening = false
            if (!cancelled) Thread.sleep(3000)
        }
    }

    private fun openMessage(text: String): JSONObject? = try {
        val raw = Base64.decode(text, Base64.NO_WRAP)
        val c = Cipher.getInstance("AES/GCM/NoPadding")
        c.init(Cipher.DECRYPT_MODE, SecretKeySpec(hmac(key, "msg".toByteArray()), "AES"), GCMParameterSpec(128, raw, 0, 12))
        c.updateAAD("phone".toByteArray())
        JSONObject(String(c.doFinal(raw, 12, raw.size - 12)))
    } catch (_: Exception) {
        null
    }

    private fun post(obj: JSONObject) {
        val nonce = ByteArray(12).also(random::nextBytes)
        val c = Cipher.getInstance("AES/GCM/NoPadding")
        c.init(Cipher.ENCRYPT_MODE, SecretKeySpec(hmac(key, "msg".toByteArray()), "AES"), GCMParameterSpec(128, nonce))
        c.updateAAD("pc".toByteArray())
        val body = Base64.encode(nonce + c.doFinal(obj.toString().toByteArray()), Base64.NO_WRAP)
        val http = URL("$RELAY/${topic(key, "pc")}").openConnection() as HttpURLConnection
        try {
            http.connectTimeout = 10_000
            http.readTimeout = 10_000
            http.requestMethod = "POST"
            http.doOutput = true
            http.setRequestProperty("Cache", "no")
            http.setRequestProperty("Content-Type", "text/plain")
            http.outputStream.use { it.write(body) }
            if (http.responseCode != 200) throw IOException("meeting point answered ${http.responseCode}")
        } finally {
            http.disconnect()
        }
    }

    // ------------------------------------------------------------ one attempt

    /** Connected, or the State that explains the failure. */
    private fun attempt(): Any {
        if (!awaitListening()) return State.NOT_FOUND
        var sockets = List(SOCKETS) { DatagramSocket() }
        var winner: DatagramSocket? = null
        try {
            val (ip, ports, stable) = publicPorts(sockets) ?: return State.NOT_FOUND
            if (stable) {                                  // ordinary NAT (home Wi-Fi): one port, known exactly
                sockets.drop(1).forEach { it.close() }
                sockets = sockets.take(1)
            }
            Log.i(TAG, "public ports ${ports.min()}..${ports.max()}, stable=$stable")
            val n = ByteArray(16).also(random::nextBytes)
            inbox.clear()
            post(JSONObject().put("n", hex(n)).put("t", System.currentTimeMillis() / 1000)
                .put("ip", ip).put("lo", ports.min()).put("hi", ports.max()).put("name", phoneName)
                .put("l", lanAddresses(sockets)))

            val answer = awaitAnswer(hex(n)) ?: return State.NOT_FOUND
            val pairKey = if (pairing) unhex(answer.getString("k")) else key
            val session = SecureSession(pairKey, n, unhex(answer.getString("m")))
            val list = answer.getJSONArray("a")
            val targets = List(list.length()) {
                InetSocketAddress(InetAddress.getByName(list.getJSONArray(it).getString(0)), list.getJSONArray(it).getInt(1))
            }
            val socket = punch(sockets, targets, session) ?: return State.NO_PATH
            winner = socket
            return Connected(socket, session, pairKey, answer.optString("pc"))
        } catch (e: org.json.JSONException) {
            throw IOException("bad answer", e)
        } finally {
            sockets.forEach { if (it !== winner) it.close() }
        }
    }

    private fun awaitListening(): Boolean {
        val deadline = System.nanoTime() + ANSWER_MS * 1_000_000
        while (!listening) {
            if (cancelled || System.nanoTime() > deadline) return false
            Thread.sleep(50)
        }
        return true
    }

    private fun awaitAnswer(nonce: String): JSONObject? {
        val end = System.nanoTime() + ANSWER_MS * 1_000_000
        while (!cancelled) {
            val left = end - System.nanoTime()
            if (left <= 0) return null
            val m = inbox.poll(left, TimeUnit.NANOSECONDS) ?: return null
            if (m.optString("n") == nonce) return m
        }
        return null
    }

    /** Sends to the PC from every socket until one of them hears it. */
    private fun punch(sockets: List<DatagramSocket>, targets: List<InetSocketAddress>, session: SecureSession): DatagramSocket? {
        val out = ByteArray(SecureSession.OVERHEAD)
        val buffer = ByteArray(2048)
        val plain = ByteArray(2048)
        val end = System.nanoTime() + PUNCH_MS * 1_000_000
        var nextSend = 0L
        sockets.forEach { it.soTimeout = 2 }
        while (!cancelled && System.nanoTime() < end) {
            if (System.nanoTime() >= nextSend) {
                nextSend = System.nanoTime() + 150_000_000
                for (s in sockets) for (t in targets) send(s, t, session, out)
            }
            for (s in sockets) {
                val p = DatagramPacket(buffer, buffer.size)
                try {
                    s.receive(p)
                } catch (_: IOException) {                 // timeout, or ICMP from a wrong candidate
                    continue
                }
                if (session.open(buffer, p.length, plain) < 0) continue
                val pc = p.socketAddress as InetSocketAddress
                repeat(3) { send(s, pc, session, out) }    // the PC now surely knows this socket
                s.connect(pc)
                Log.i(TAG, "direct path open")
                return s
            }
        }
        return null
    }

    private fun send(s: DatagramSocket, to: InetSocketAddress, session: SecureSession, out: ByteArray) {
        try {
            s.send(DatagramPacket(out, session.seal(out, 0, out), to))
        } catch (_: IOException) {                         // e.g. no route to one of the LAN candidates
        }
    }

    /**
     * [[wifi ip, port], ...] of our sockets. On the same Wi-Fi the PC writes here first, which
     * lets our packets through its firewall even when the network is marked Public there.
     */
    private fun lanAddresses(sockets: List<DatagramSocket>): JSONArray {
        val out = JSONArray()
        try {
            for (nif in NetworkInterface.getNetworkInterfaces()?.toList().orEmpty()) {
                if (!nif.isUp || nif.isLoopback) continue
                for (a in nif.inetAddresses.toList()) {
                    if (a !is Inet4Address || !a.isSiteLocalAddress) continue
                    for (s in sockets) if (out.length() < 16) out.put(JSONArray().put(a.hostAddress).put(s.localPort))
                }
            }
        } catch (e: Exception) {                           // SocketException, or a vendor ROM's surprise
            Log.w(TAG, "lan addresses: ${e.message}")
        }
        return out
    }

    /** (public ip, public ports seen, same port for every destination?) */
    private fun publicPorts(sockets: List<DatagramSocket>): Triple<String, List<Int>, Boolean>? {
        val servers = STUN.mapNotNull { (host, port) ->
            try {
                InetAddress.getAllByName(host).firstOrNull { it is Inet4Address }?.let { InetSocketAddress(it, port) }
            } catch (_: IOException) {
                null
            }
        }
        if (servers.isEmpty()) return null
        val asked = sockets.map { it to servers[0] } + servers.drop(1).map { sockets[0] to it }
        val found = arrayOfNulls<Pair<String, Int>>(asked.size)
        val ids = asked.map { ByteArray(12).also(random::nextBytes) }
        repeat(3) {
            for (i in asked.indices) if (found[i] == null) {
                val q = ByteBuffer.allocate(20).putShort(1).putShort(0).putInt(COOKIE).put(ids[i]).array()
                asked[i].first.send(DatagramPacket(q, q.size, asked[i].second))
            }
            val end = System.nanoTime() + 700_000_000
            while (System.nanoTime() < end && found.any { it == null }) {
                for (s in sockets) {
                    val p = DatagramPacket(ByteArray(512), 512)
                    s.soTimeout = 5
                    try {
                        s.receive(p)
                    } catch (_: SocketTimeoutException) {
                        continue
                    }
                    val i = ids.indexOfFirst { id -> p.length >= 20 && (0 until 12).all { p.data[8 + it] == id[it] } }
                    if (i >= 0) found[i] = parseStun(p.data, p.length)
                }
            }
            if (found.all { it != null }) return@repeat
        }
        val seen = found.filterNotNull()
        if (seen.isEmpty()) return null
        val first = found[0]
        val stable = first != null && asked.size > sockets.size && found.last() == first
        return Triple(seen[0].first, if (stable) listOf(first!!.second) else seen.map { it.second }, stable)
    }

    private fun parseStun(d: ByteArray, length: Int): Pair<String, Int>? {
        val b = ByteBuffer.wrap(d, 0, length)
        var pos = 20
        while (pos + 12 <= length) {
            val size = b.getShort(pos + 2).toInt() and 0xFFFF
            if (b.getShort(pos).toInt() == 0x20 && d[pos + 5].toInt() == 1) {
                val port = (b.getShort(pos + 6).toInt() and 0xFFFF) xor (COOKIE ushr 16)
                val ip = ByteBuffer.allocate(4).putInt(b.getInt(pos + 8) xor COOKIE).array()
                return InetAddress.getByAddress(ip).hostAddress!! to port
            }
            pos += 4 + size + (4 - size % 4) % 4
        }
        return null
    }
}

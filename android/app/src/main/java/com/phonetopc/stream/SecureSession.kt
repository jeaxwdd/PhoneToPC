package com.phonetopc.stream

import java.security.GeneralSecurityException
import java.util.concurrent.atomic.AtomicLong
import javax.crypto.Cipher
import javax.crypto.Mac
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

fun hmac(key: ByteArray, label: ByteArray): ByteArray =
    Mac.getInstance("HmacSHA256").run {
        init(SecretKeySpec(key, "HmacSHA256"))
        doFinal(label)
    }

/**
 * AES-256-GCM encryption of every datagram on a direct internet connection.
 * Must match Session in server/pairing.py:
 *     [P2P1][session id 4][counter u64][ciphertext + 16-byte tag]
 * The 16-byte head is authenticated; the counter doubles as the GCM nonce, so it
 * never repeats under a key (every connection derives fresh keys).
 *
 * seal() belongs to one thread at a time (connect, then the encoder), open() too.
 */
class SecureSession(key: ByteArray, n: ByteArray, m: ByteArray, me: String = "phone", peer: String = "pc") {

    companion object {
        const val HEAD = 16
        const val OVERHEAD = HEAD + 16
        private val MAGIC = "P2P1".toByteArray()
    }

    private val sid: ByteArray
    private val txKey: SecretKeySpec
    private val rxKey: SecretKeySpec
    private val tx = Cipher.getInstance("AES/GCM/NoPadding")
    private val rx = Cipher.getInstance("AES/GCM/NoPadding")
    private val counter = AtomicLong()

    init {
        val base = hmac(key, "session".toByteArray() + n + m)
        sid = hmac(base, "id".toByteArray()).copyOf(4)
        txKey = SecretKeySpec(hmac(base, me.toByteArray()), "AES")
        rxKey = SecretKeySpec(hmac(base, peer.toByteArray()), "AES")
    }

    /** Encrypts [length] bytes of [data] into [out]; returns the packet size. */
    fun seal(data: ByteArray, length: Int, out: ByteArray): Int {
        val count = counter.incrementAndGet()
        System.arraycopy(MAGIC, 0, out, 0, 4)
        System.arraycopy(sid, 0, out, 4, 4)
        for (i in 0 until 8) out[8 + i] = (count ushr (56 - 8 * i)).toByte()
        tx.init(Cipher.ENCRYPT_MODE, txKey, GCMParameterSpec(128, nonce(out)))
        tx.updateAAD(out, 0, HEAD)
        return HEAD + tx.doFinal(data, 0, length, out, HEAD)
    }

    /** Decrypts a packet into [out]; returns the plaintext size, or -1 if it is not genuine. */
    fun open(packet: ByteArray, length: Int, out: ByteArray): Int {
        if (length < OVERHEAD) return -1
        for (i in 0 until 4) if (packet[i] != MAGIC[i] || packet[4 + i] != sid[i]) return -1
        return try {
            rx.init(Cipher.DECRYPT_MODE, rxKey, GCMParameterSpec(128, nonce(packet)))
            rx.updateAAD(packet, 0, HEAD)
            rx.doFinal(packet, HEAD, length - HEAD, out, 0)
        } catch (_: GeneralSecurityException) {
            -1
        }
    }

    private fun nonce(head: ByteArray) = ByteArray(12).also { System.arraycopy(head, 8, it, 4, 8) }
}

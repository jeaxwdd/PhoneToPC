package com.phonetopc.stream

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.telephony.TelephonyManager
import org.json.JSONObject

/**
 * Names and pictures of the traffic signs the PC reads: the files of server/signs, packed as
 * assets (build.gradle.kts). A sign's class on the wire is [FIRST] + its place in "classes".
 */
class SignBook(private val context: Context) {
    companion object {
        const val FIRST = 100
        private val LANGS = listOf("tr", "en", "zh", "hi", "es", "fr", "ar", "bn", "pt", "ru",
            "ur", "id", "de", "ja", "ko", "vi", "it", "fa", "pl", "th")          // as in server/i18n.py
        /** Read once: the overlay is made anew at every turn of the phone. */
        private var data: JSONObject? = null
        private val pictures = HashMap<String, Bitmap?>()
    }

    private val json = data ?: try {
        JSONObject(context.assets.open("signs.json").bufferedReader().use { it.readText() })
    } catch (_: Exception) {
        JSONObject("{\"classes\":[],\"names\":{}}")
    }.also { data = it }
    private val classes = json.getJSONArray("classes")
    private val names = json.getJSONObject("names")
    private val lang = context.resources.configuration.locales[0].language
        .let { LANGS.indexOf(if (it == "in") "id" else it) }.let { if (it < 0) 1 else it }

    fun key(cls: Int): String? = (cls - FIRST).let { if (it in 0 until classes.length()) classes.getString(it) else null }

    fun name(cls: Int): String? {
        val k = key(cls)?.removePrefix("us_") ?: return null
        val number = k.removePrefix("speed_").takeIf { it.all(Char::isDigit) }
        return names.optJSONArray(if (number != null) "speed" else k)?.getString(lang)?.replace("#", number ?: "")
    }

    fun picture(key: String?): Bitmap? = key?.let {
        pictures.getOrPut(it) {
            try {
                context.assets.open("$it.png").use(BitmapFactory::decodeStream)
            } catch (_: Exception) {
                null
            }
        }
    }

    /** British speed limits look like the others and mean miles. */
    val british = (context.getSystemService(Context.TELEPHONY_SERVICE) as? TelephonyManager)?.networkCountryIso == "gb"
}

/** The speed limit that holds on this road, from the signs passed. Plain logic (tests/android-jvm). */
class SpeedLimit {
    companion object {
        // ponytail: nobody tells the phone it turned into another road; a limit not seen again is
        // dropped after this time. A map would know better.
        private const val KEEP_NS = 300_000_000_000L
        private val ENDS = setOf("end_speed", "end_all", "zone_30_end", "motorway", "motorway_end", "expressway", "expressway_end")
    }

    /** Sign shown for it, null = no limit known. */
    var key: String? = null
        private set
    var metresPerSecond = Float.NaN
        private set
    private var seen = 0L

    fun see(sign: String?, british: Boolean, now: Long) {
        val number = when {
            sign == null -> return
            sign in ENDS -> return clear()
            sign == "zone_30" -> 30
            else -> sign.substringAfter("speed_", "").toIntOrNull() ?: return
        }
        key = sign
        metresPerSecond = number / if (british || sign.startsWith("us_")) 2.23694f else 3.6f
        seen = now
    }

    fun tick(now: Long) { if (key != null && now - seen > KEEP_NS) clear() }

    /** A little over is no news: the car's own speedometer shows that much too high. */
    fun exceeded(own: Float) = own > metresPerSecond * 1.03f + 0.8f       // NaN: never

    fun clear() { key = null; metresPerSecond = Float.NaN }
}

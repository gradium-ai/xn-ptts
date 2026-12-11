package ai.gradium.phonon.tts

import ai.gradium.phonon.PhononTTS
import ai.gradium.phonon.engine.ModelStore
import android.content.Context
import android.system.Os
import org.json.JSONObject
import java.io.File
import java.util.Locale

/** A loaded model. Calls into it must hold its lock: the library takes one call at a time. */
class Loaded(val tts: PhononTTS, val speakers: List<String>, val languages: List<String>) : AutoCloseable {
    /** The voice spoken when a request names none: `default` if the checkpoint has one. */
    val defaultSpeaker = if ("default" in speakers) "default" else speakers.firstOrNull()

    override fun close() = tts.close()
}

/** The installed checkpoint and the model loaded from it. */
object Model : ModelStore<Loaded>("PhononModel", ::missing, ::open) {
    /** The languages the runtime normalizes text for. */
    val SUPPORTED = listOf(
        "en", "fr", "de", "es", "pt", "ar", "hi", "ko", "pl", "sv", "fi", "no", "it", "nl", "ja",
    )

    /**
     * The languages the installed checkpoint speaks, read from its config without loading it.
     * A config that lists none is taken to speak them all.
     */
    fun languages(context: Context): List<String> =
        if (installed(context)) languagesOf(dir(context)) else emptyList()

    /** A language as Android names it, two or three letters, to one of [SUPPORTED], or null. */
    fun code(language: String?): String? {
        if (language.isNullOrEmpty()) return null
        val iso3 = when (language.lowercase(Locale.ROOT)) {
            "fre" -> "fra"
            "ger" -> "deu"
            else -> try {
                Locale.forLanguageTag(language).isO3Language
            } catch (e: Exception) {
                return null
            }
        }
        return SUPPORTED.firstOrNull { Locale.forLanguageTag(it).isO3Language == iso3 }
    }
}

private fun missing(dir: File): String? {
    for (name in listOf("config.json", "tokenizer.json")) {
        if (!File(dir, name).isFile) return name
    }
    if (!File(dir, "model.q8.gguf").isFile && !File(dir, "model.safetensors").isFile) {
        return "model.q8.gguf or model.safetensors"
    }
    return null
}

private fun languagesOf(dir: File): List<String> {
    val listed = try {
        JSONObject(File(dir, "config.json").readText()).optJSONArray("languages")
    } catch (e: Exception) {
        null
    }
    val names = (0 until (listed?.length() ?: 0)).map { listed!!.getString(it) }
    return if (names.isEmpty()) Model.SUPPORTED else Model.SUPPORTED.filter { it in names }
}

private fun open(dir: File): Loaded {
    val languages = languagesOf(dir)
    // Before the first load: the library's thread pool reads it once. One thread per core is too
    // many on phones that mix fast and slow cores. A value already set wins.
    Os.setenv("RAYON_NUM_THREADS", "2", false)
    // Text is normalized per request with setLanguage; this is only the first one.
    val tts = PhononTTS(dir.path, languages.firstOrNull() ?: "none")
    return Loaded(tts, tts.voices, languages)
}

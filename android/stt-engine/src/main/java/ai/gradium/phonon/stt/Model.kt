package ai.gradium.phonon.stt

import ai.gradium.phonon.Graphon
import ai.gradium.phonon.engine.ModelStore
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.util.Locale

/** The installed export and the model loaded from it. Each recognition is a session on it. */
object Model : ModelStore<Graphon>("GraphonModel", ::missing, { Graphon(it.path) }) {
    /**
     * The languages the installed export was made for, as two-letter codes, read from its config
     * without loading it. Empty when it does not say.
     */
    fun languages(context: Context): List<String> {
        if (!installed(context)) return emptyList()
        val lang = try {
            JSONObject(File(dir(context), "config.json").readText())
                .optJSONObject("conditions")?.optString("lang")
        } catch (e: Exception) {
            null
        }
        return lang.orEmpty().split(',').map { it.trim() }.filter { it.isNotEmpty() }
    }

    /** Whether the export transcribes [language], a BCP 47 tag such as `en-US`. Any, if it does not say. */
    fun speaks(context: Context, language: String?): Boolean {
        if (language.isNullOrEmpty()) return true
        val wanted = Locale.forLanguageTag(language).language
        val languages = languages(context)
        return languages.isEmpty() || languages.any { Locale.forLanguageTag(it).language == wanted }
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

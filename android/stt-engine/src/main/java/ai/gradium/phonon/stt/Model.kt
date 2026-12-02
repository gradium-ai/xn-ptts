package ai.gradium.phonon.stt

import ai.gradium.phonon.Graphon
import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit

/**
 * The installed export and the model loaded from it, shared by the service and the settings
 * screen, which run in one process. The model is loaded once, off the main thread, and kept:
 * each recognition is a session on it.
 */
object Model {
    private const val TAG = "GraphonModel"

    sealed class State {
        object NotInstalled : State()
        object Loading : State()
        class Ready(val graphon: Graphon) : State()
        class Failed(val message: String) : State()
    }

    @Volatile var state: State = State.NotInstalled
        private set

    private val loader = Executors.newSingleThreadExecutor()
    private var pending: Future<*>? = null

    fun dir(context: Context) = File(context.filesDir, "model")

    /** Whether an export folder is in place. It may still fail to load. */
    fun installed(context: Context): Boolean = missing(dir(context)) == null

    /** What an export folder lacks, or null when it has what it needs. */
    fun missing(dir: File): String? {
        for (name in listOf("config.json", "tokenizer.json")) {
            if (!File(dir, name).isFile) return name
        }
        if (!File(dir, "model.q8.gguf").isFile && !File(dir, "model.safetensors").isFile) {
            return "model.q8.gguf or model.safetensors"
        }
        // Graphon has an audio encoder of its own; Graphlet does not.
        val graphon = try {
            JSONObject(File(dir, "config.json").readText()).has("gemimi")
        } catch (e: Exception) {
            return "a readable config.json"
        }
        if (graphon && !File(dir, "gemimi.q8.gguf").isFile && !File(dir, "gemimi.safetensors").isFile) {
            return "gemimi.q8.gguf or gemimi.safetensors"
        }
        return null
    }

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

    /** Start loading the installed export, unless it is loaded or loading already. */
    @Synchronized
    fun load(context: Context): Future<*>? {
        if (state is State.Ready || pending?.isDone == false) return pending
        if (!installed(context)) {
            state = State.NotInstalled
            return null
        }
        val dir = dir(context).path
        state = State.Loading
        pending = loader.submit {
            state = try {
                State.Ready(Graphon(dir))
            } catch (t: Throwable) {
                Log.e(TAG, "loading $dir failed", t)
                State.Failed(t.message ?: t.toString())
            }
        }
        return pending
    }

    /** The loaded model, waiting for a load in progress. Null when none could be loaded. */
    fun await(context: Context): Graphon? {
        try {
            load(context)?.get(LOAD_TIMEOUT_S, TimeUnit.SECONDS)
        } catch (e: Exception) {
            Log.w(TAG, "waiting for the model failed", e)
        }
        return (state as? State.Ready)?.graphon
    }

    /**
     * Replace the installed export with what [fill] writes into an empty folder, then load it.
     * [fill] runs on the calling thread, which must not be the main one.
     */
    fun install(context: Context, fill: (File) -> Unit) {
        val staging = File(context.filesDir, "model.staging")
        staging.deleteRecursively()
        staging.mkdirs()
        try {
            fill(staging)
            missing(staging)?.let { error("the folder has no $it") }
            // Held across the swap, so a load() from the service cannot start on the old folder
            // between unloading it and replacing it.
            synchronized(this) {
                unload()
                dir(context).deleteRecursively()
                check(staging.renameTo(dir(context))) { "could not move the export into place" }
            }
        } finally {
            staging.deleteRecursively()
        }
        load(context)
    }

    /** Free the loaded model. Sessions still running on it keep it alive until they end. */
    @Synchronized
    private fun unload() {
        pending?.get()
        (state as? State.Ready)?.graphon?.close()
        state = State.NotInstalled
        pending = null
    }

    private const val LOAD_TIMEOUT_S = 60L
}

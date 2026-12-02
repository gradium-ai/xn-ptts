package ai.gradium.phonon.engine

import android.content.Context
import android.util.Log
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit

/** Where a [ModelStore]'s model stands. */
sealed class ModelState<out T> {
    object NotInstalled : ModelState<Nothing>()
    object Loading : ModelState<Nothing>()
    class Ready<T>(val model: T) : ModelState<T>()
    class Failed(val message: String) : ModelState<Nothing>()
}

/**
 * The installed model folder and the model loaded from it, shared by an engine's service and its
 * settings screen, which run in one process. The model is loaded once, off the main thread, and
 * kept. Calls into a loaded model hold its lock, which [install] also takes before freeing it.
 *
 * @param missing what a folder lacks, or null when it has what the model needs.
 * @param open loads the model from a complete folder.
 */
open class ModelStore<T : AutoCloseable>(
    private val tag: String,
    val missing: (File) -> String?,
    private val open: (File) -> T,
) {
    @Volatile var state: ModelState<T> = ModelState.NotInstalled
        private set

    private val loader = Executors.newSingleThreadExecutor()
    private var pending: Future<*>? = null

    fun dir(context: Context) = File(context.filesDir, "model")

    /** Whether a complete folder is in place. It may still fail to load. */
    fun installed(context: Context) = missing(dir(context)) == null

    /** Start loading the installed folder, unless it is loaded or loading already. */
    @Synchronized
    fun load(context: Context): Future<*>? {
        if (state is ModelState.Ready || pending?.isDone == false) return pending
        if (!installed(context)) {
            state = ModelState.NotInstalled
            return null
        }
        val dir = dir(context)
        state = ModelState.Loading
        pending = loader.submit {
            state = try {
                ModelState.Ready(open(dir))
            } catch (t: Throwable) {
                Log.e(tag, "loading $dir failed", t)
                ModelState.Failed(t.message ?: t.toString())
            }
        }
        return pending
    }

    /** The loaded model, waiting for a load in progress. Null when none could be loaded. */
    fun await(context: Context): T? {
        try {
            load(context)?.get(LOAD_TIMEOUT_S, TimeUnit.SECONDS)
        } catch (e: Exception) {
            Log.w(tag, "waiting for the model failed", e)
        }
        return (state as? ModelState.Ready)?.model
    }

    /**
     * Replace the installed folder with what [fill] writes into an empty one, then load it.
     * [fill] runs on the calling thread, which must not be the main one. This is the one way in:
     * a download from a model hub would be another [fill].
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
                check(staging.renameTo(dir(context))) { "could not move the model into place" }
            }
        } finally {
            staging.deleteRecursively()
        }
        load(context)
    }

    /** Free the loaded model, once whatever holds its lock has finished. */
    @Synchronized
    private fun unload() {
        pending?.get()
        (state as? ModelState.Ready)?.model?.let { synchronized(it) { it.close() } }
        state = ModelState.NotInstalled
        pending = null
    }

    private companion object {
        const val LOAD_TIMEOUT_S = 60L
    }
}

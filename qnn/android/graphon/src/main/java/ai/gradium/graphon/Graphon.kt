package ai.gradium.graphon

import android.content.Context
import android.os.Build
import java.io.File

/**
 * A Graphon speech-to-text model on a Snapdragon NPU. Load it once, reuse it, and [close] it when
 * done. It runs one [Session] at a time. Every call blocks, so make them off the main thread.
 */
class Graphon internal constructor(private var handle: Long, private val native: NativeEngine) : AutoCloseable {
    private val lock = Any()
    private var current: Session? = null

    /** The rate of the audio a session takes, in Hz: 24000. Audio at another rate must be resampled first. */
    val sampleRate: Int = native.sampleRate(handle)

    /** Start a stream of audio. The one before must be finished or closed. */
    fun session(): Session = synchronized(lock) {
        check(handle != 0L) { "Graphon is closed" }
        check(current == null) { "Graphon runs one session at a time: finish or close the other one first" }
        native.start(handle)
        Session().also { current = it }
    }

    /** Waits for a running call, and ends an open session. */
    override fun close() = synchronized(lock) {
        current = null
        if (handle != 0L) native.close(handle)
        handle = 0
    }

    /** A word (sometimes a few short ones), and about where it starts and ends in the audio, in seconds. */
    data class Word(val text: String, val start: Double, val end: Double)

    /** One stream of audio. An error from the NPU ends it; the model can start another. */
    inner class Session internal constructor() : AutoCloseable {
        /**
         * Feed mono floats in [-1, 1] at [sampleRate], in pieces of any length. Returns the words
         * the model finished writing, which run behind the audio.
         */
        fun push(samples: FloatArray): List<Word> = words { native.push(handle, samples) }

        /** Bring out the last words, and end the session. */
        fun finish(): List<Word> = synchronized(lock) { words { native.finish(handle) }.also { close() } }

        /** Ends the session without its last words, unless it is finished. */
        override fun close() = synchronized(lock) { if (current === this) current = null }

        private fun words(call: () -> Array<Word>): List<Word> = synchronized(lock) {
            check(current === this) { "The session is over" }
            try {
                call().asList()
            } catch (e: Throwable) {
                current = null
                throw e
            }
        }
    }

    companion object {
        /**
         * Load a bundle that `qnn/graphon` exported and compiled from [modelDir]. It must declare
         * this phone's Build.SOC_MODEL in its soc_models metadata. There is no CPU fallback.
         */
        @JvmStatic
        fun load(context: Context, modelDir: File): Graphon {
            val libraries = File(context.applicationInfo.nativeLibraryDir)
            check(File(libraries, "libQnnHtp.so").isFile) {
                "QNN needs extracted native libraries. Set android.packaging.jniLibs.useLegacyPackaging = true in the app."
            }
            val engine = QnnNative()
            val handle = engine.create(modelDir.canonicalPath, Build.SOC_MODEL.uppercase(java.util.Locale.ROOT), libraries.absolutePath)
            return Graphon(handle, engine)
        }
    }
}

internal interface NativeEngine {
    fun sampleRate(handle: Long): Int
    fun start(handle: Long)
    fun push(handle: Long, samples: FloatArray): Array<Graphon.Word>
    fun finish(handle: Long): Array<Graphon.Word>
    fun close(handle: Long)
}
internal class QnnNative : NativeEngine {
    init { System.loadLibrary("graphon_qnn") }
    external fun create(bundle: String, soc: String, libraries: String): Long
    external override fun sampleRate(handle: Long): Int
    external override fun start(handle: Long)
    external override fun push(handle: Long, samples: FloatArray): Array<Graphon.Word>
    external override fun finish(handle: Long): Array<Graphon.Word>
    external override fun close(handle: Long)
}

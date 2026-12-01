// Graphon speech to text for Android: a Kotlin wrapper over libptts_ffi.so (see README.md), called
// through JNA, beside PhononTTS.kt for text to speech. Copy this file into your app and change the
// package to yours.
package ai.gradium.phonon

import com.sun.jna.Callback
import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer

/**
 * A loaded speech-to-text model. Loading is the slow part, so keep one around and reuse it, and
 * [close] it when done. Sessions on it keep it alive until they are closed too.
 *
 * Each [session] is one stream of audio, from the microphone or a file: [Session.push] the samples
 * as they arrive and get back each word as the model writes it, [delay] seconds behind the audio.
 * Any number of sessions can run on one model, each on its own thread.
 *
 * Every call blocks, so make them off the main thread.
 *
 * @param modelDir an export folder: `config.json`, the weights and `tokenizer.json`, for Graphon or
 *   the smaller Graphlet.
 * @param threads how many CPU threads the model's work is split over. It is fixed for the whole
 *   process by the first model loaded, PhononTTS included, so only the first one sets it. Left
 *   out, it is four, or fewer on a phone with fewer cores: one stream gets slower, not faster,
 *   with a thread per core. `RAYON_NUM_THREADS`, when already set, also wins over the default.
 */
class Graphon(modelDir: String, threads: Int? = null) : AutoCloseable {
    private var handle: Pointer?

    init {
        require(threads == null || threads >= 1) { "threads must be at least 1" }
        val count = threads ?: minOf(4, Runtime.getRuntime().availableProcessors())
        // Read by the CPU backend when it first runs: overwrite only a choice the caller made.
        libc.setenv("RAYON_NUM_THREADS", count.toString(), if (threads == null) 0 else 1)
        handle = lib.ptts_stt_new(modelDir) ?: throw IllegalStateException(lib.ptts_stt_last_error())
    }

    /** The rate of the audio the model reads, in Hz. Sessions take any rate and resample it. */
    val sampleRate: Int
        get() = lib.ptts_stt_sample_rate(open())

    /** Seconds the words run behind the audio. */
    val delay: Double
        get() = lib.ptts_stt_delay(open())

    /** The languages the export was made for; empty when it does not say. */
    val languages: List<String>
        get() {
            val block = lib.ptts_stt_languages(open())
            val names = mutableListOf<String>()
            var offset = 0L
            while (true) {
                val name = block.getString(offset, "UTF-8")
                if (name.isEmpty()) return names
                names += name
                offset += name.toByteArray(Charsets.UTF_8).size + 1
            }
        }

    /**
     * The windows of the end-of-turn heads, in seconds, in the order [Session.inactivity] reports
     * them; empty for a model without them.
     */
    val inactivityWindows: FloatArray
        get() {
            val h = open()
            val n = lib.ptts_stt_inactivity_windows(h, null, 0)
            val out = FloatArray(n.toInt())
            if (n > 0) lib.ptts_stt_inactivity_windows(h, out, n)
            return out
        }

    /** Start a stream of audio at [sampleRate] Hz, or at the model's own rate for 0. */
    fun session(sampleRate: Int = 0): Session {
        require(sampleRate >= 0) { "the sample rate must be positive, or 0 for the model's" }
        val s = lib.ptts_stt_session_new(open(), sampleRate)
            ?: throw IllegalStateException(lib.ptts_stt_last_error())
        return Session(s, inactivityWindows.size)
    }

    /**
     * Transcribe a whole recording: mono floats in [-1, 1] at [sampleRate] Hz. It runs as a live
     * session would, so the words are the same.
     */
    fun transcribe(samples: FloatArray, sampleRate: Int): List<Word> = session(sampleRate).use { s ->
        val words = mutableListOf<Word>()
        // A second at a time, as a live stream comes.
        for (start in samples.indices step maxOf(sampleRate, 1)) {
            words += s.push(samples.copyOfRange(start, minOf(start + sampleRate, samples.size)))
        }
        words + s.flush()
    }

    override fun close() {
        handle?.let { lib.ptts_stt_free(it) }
        handle = null
    }

    private fun open() = handle ?: throw IllegalStateException("Graphon is closed")

    /** A word (sometimes a few short ones), and about where it starts and ends in the audio, in seconds. */
    data class Word(val text: String, val start: Double, val end: Double)

    /** One stream of audio. Use it from one thread at a time, and [close] it when done. */
    class Session internal constructor(private var handle: Pointer?, private val windows: Int) :
        AutoCloseable {
        private val words = mutableListOf<Word>()

        // A field rather than a local, so the callback outlives every call that hands it to native code.
        private val onWord = Lib.WordFn { text, start, end, _ ->
            words += Word(text.getString(0, "UTF-8"), start, end)
        }

        /**
         * Feed mono floats in [-1, 1] at the session's rate, in pieces of any length. Returns the
         * words the model finished writing, which run [Graphon.delay] behind the audio.
         */
        fun push(samples: FloatArray): List<Word> =
            take(lib.ptts_stt_push(open(), samples, samples.size.toLong(), onWord, null))

        /**
         * Bring out the last words of the audio pushed so far, by running the model's delay on
         * silence. The session carries on after it: a flush ends a turn, not the session.
         */
        fun flush(): List<Word> = take(lib.ptts_stt_flush(open(), onWord, null))

        /**
         * The probability that the speaker stays silent for each of [Graphon.inactivityWindows],
         * after the last push; empty before the first step and for a model without the heads.
         */
        fun inactivity(): FloatArray {
            val out = FloatArray(windows)
            val n = lib.ptts_stt_inactivity(open(), out, windows.toLong())
            return out.copyOf(minOf(n.toInt(), windows))
        }

        /**
         * Whether the speaker has likely finished a turn: the longest window's probability of
         * silence is past [threshold]. Always false for a model without end-of-turn heads.
         */
        fun turnEnded(threshold: Float = 0.5f): Boolean = (inactivity().lastOrNull() ?: 0f) > threshold

        private fun take(ok: Byte): List<Word> {
            val out = words.toList()
            words.clear()
            if (ok.toInt() == 0) throw IllegalStateException(lib.ptts_stt_last_error())
            return out
        }

        override fun close() {
            handle?.let { lib.ptts_stt_session_free(it) }
            handle = null
        }

        private fun open() = handle ?: throw IllegalStateException("the session is closed")
    }

    /** ptts.h. A C `bool` return is one byte, which JNA's `Boolean` (four) would misread. */
    @Suppress("FunctionName")
    private interface Lib : Library {
        fun ptts_stt_new(dir: String): Pointer?
        fun ptts_stt_sample_rate(h: Pointer): Int
        fun ptts_stt_delay(h: Pointer): Double
        fun ptts_stt_languages(h: Pointer): Pointer
        fun ptts_stt_inactivity_windows(h: Pointer, out: FloatArray?, capacity: Long): Long
        fun ptts_stt_session_new(h: Pointer, sampleRate: Int): Pointer?
        fun ptts_stt_push(s: Pointer, pcm: FloatArray, n: Long, cb: WordFn, user: Pointer?): Byte
        fun ptts_stt_flush(s: Pointer, cb: WordFn, user: Pointer?): Byte
        fun ptts_stt_inactivity(s: Pointer, out: FloatArray, capacity: Long): Long
        fun ptts_stt_last_error(): String?
        fun ptts_stt_session_free(s: Pointer)
        fun ptts_stt_free(h: Pointer)

        /** `PttsWordFn`: the text is borrowed for the call, so it is copied out at once. */
        fun interface WordFn : Callback {
            fun invoke(text: Pointer, start: Double, end: Double, user: Pointer?)
        }
    }

    /** The C library's `setenv`, which the native side reads: Java's environment is a copy. */
    private interface LibC : Library {
        fun setenv(name: String, value: String, overwrite: Int): Int
    }

    private companion object {
        val lib: Lib = Native.load("ptts_ffi", Lib::class.java)
        val libc: LibC = Native.load("c", LibC::class.java)
    }
}

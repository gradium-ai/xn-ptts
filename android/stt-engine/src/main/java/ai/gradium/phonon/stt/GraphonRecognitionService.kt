package ai.gradium.phonon.stt

import ai.gradium.phonon.Graphon
import android.Manifest
import android.annotation.TargetApi
import android.content.ContextParams
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.speech.RecognitionService
import android.speech.RecognitionSupport
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Graphon as a system speech recognizer: what `SpeechRecognizer` reaches when this app is the
 * phone's voice input, or when a caller names this service.
 *
 * Each recognition is one utterance: the service records the microphone (or reads the audio the
 * caller passes in `EXTRA_AUDIO_SOURCE`), sends the words as partial results as the model writes
 * them, and ends once the speaker has finished: on the model's end-of-turn heads when the export
 * has them, after a stretch with no new words otherwise, or when the caller stops listening.
 */
class GraphonRecognitionService : RecognitionService() {
    private val worker = Executors.newSingleThreadExecutor()
    @Volatile private var current: Listening? = null

    override fun onCreate() {
        super.onCreate()
        Model.load(this)
    }

    override fun onStartListening(intent: Intent, listener: Callback) {
        current?.cancel()
        val listening = Listening(intent, listener)
        current = listening
        worker.execute { listening.run() }
    }

    /** The caller has heard enough: stop recording and deliver what was said. */
    override fun onStopListening(listener: Callback) {
        current?.stop()
    }

    override fun onCancel(listener: Callback) {
        current?.cancel()
    }

    @TargetApi(33)
    override fun onCheckRecognitionSupport(intent: Intent, supportCallback: SupportCallback) {
        val languages = Model.languages(this)
        supportCallback.onSupportResult(
            RecognitionSupport.Builder().setInstalledOnDeviceLanguages(languages).build(),
        )
    }

    override fun onDestroy() {
        current?.cancel()
        worker.shutdown()
        super.onDestroy()
    }

    /** One utterance, run on the worker thread. */
    private inner class Listening(private val intent: Intent, private val listener: Callback) {
        @Volatile private var stopped = false
        @Volatile private var cancelled = false

        fun stop() {
            stopped = true
        }

        fun cancel() {
            cancelled = true
            stopped = true
        }

        fun run() {
            try {
                listen()
            } catch (t: Throwable) {
                Log.e(TAG, "recognition failed", t)
                fail(SpeechRecognizer.ERROR_CLIENT)
            }
        }

        private fun fail(error: Int) {
            if (!cancelled) listener.error(error)
        }

        private fun listen() {
            val context = this@GraphonRecognitionService
            if (!Model.installed(context)) return fail(SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE)
            if (!Model.speaks(context, intent.getStringExtra(RecognizerIntent.EXTRA_LANGUAGE))) {
                return fail(SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED)
            }
            val graphon = Model.await(context) ?: return fail(SpeechRecognizer.ERROR_SERVER)
            val source = open() ?: return
            val partial = intent.getBooleanExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
            val (delay, heads) = graphon.delay to graphon.inactivityWindows.isNotEmpty()
            val words = mutableListOf<String>()
            graphon.session(source.rate).use { session ->
                source.use {
                    listener.readyForSpeech(Bundle())
                    var heard = 0.0 // seconds of audio read
                    var lastWord = 0.0 // when the latest word was written
                    while (!stopped) {
                        val pcm = source.read() ?: break
                        heard += pcm.size.toDouble() / source.rate
                        listener.rmsChanged(rmsDb(pcm))
                        val new = session.push(pcm)
                        if (new.isNotEmpty()) {
                            if (words.isEmpty()) listener.beginningOfSpeech()
                            words += new.map { it.text }
                            lastWord = heard
                            if (partial) listener.partialResults(results(words))
                        }
                        if (words.isEmpty() && heard > NO_SPEECH_S + delay) break
                        val ended = if (heads) session.turnEnded() else heard - lastWord > QUIET_S + delay
                        if ((words.isNotEmpty() && ended) || heard > MAX_S) break
                    }
                }
                if (cancelled) return
                listener.endOfSpeech()
                words += session.flush().map { it.text }
            }
            if (cancelled) return
            if (words.isEmpty()) return fail(SpeechRecognizer.ERROR_NO_MATCH)
            listener.results(results(words))
        }

        /** The microphone, or the caller's audio; null after reporting why it cannot be read. */
        private fun open(): Source? {
            val passed = if (Build.VERSION.SDK_INT >= 33) {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra<ParcelFileDescriptor>(RecognizerIntent.EXTRA_AUDIO_SOURCE)
            } else {
                null
            }
            if (passed != null) {
                val encoding = intent.getIntExtra(
                    RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT,
                )
                if (encoding != AudioFormat.ENCODING_PCM_16BIT && encoding != AudioFormat.ENCODING_PCM_FLOAT) {
                    fail(SpeechRecognizer.ERROR_AUDIO)
                    return null
                }
                return Stream(
                    ParcelFileDescriptor.AutoCloseInputStream(passed),
                    intent.getIntExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, RATE),
                    intent.getIntExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1),
                    encoding == AudioFormat.ENCODING_PCM_FLOAT,
                )
            }
            val context = this@GraphonRecognitionService
            if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                fail(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS)
                return null
            }
            return try {
                Microphone(listener)
            } catch (e: Exception) {
                Log.e(TAG, "the microphone did not start", e)
                fail(SpeechRecognizer.ERROR_AUDIO)
                null
            }
        }
    }

    /** Mono audio in [-1, 1], a tenth of a second at a time. */
    private interface Source : AutoCloseable {
        val rate: Int

        /** The next piece, or null at the end. */
        fun read(): FloatArray?
    }

    /** The microphone, at the model-friendly rate every phone records at. */
    private inner class Microphone(listener: Callback) : Source {
        override val rate = RATE
        private val record: AudioRecord
        private val buffer = FloatArray(RATE / 10)

        init {
            val format = AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                .setSampleRate(RATE)
                .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                .build()
            val builder = AudioRecord.Builder()
                .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                .setAudioFormat(format)
                .setBufferSizeInBytes(RATE * 4)
            // Recording on the caller's behalf, so the microphone is open while it is in the
            // foreground and shows as its use.
            if (Build.VERSION.SDK_INT >= 31) {
                val params = ContextParams.Builder().setNextAttributionSource(listener.callingAttributionSource).build()
                builder.setContext(createContext(params))
            }
            @Suppress("MissingPermission")
            record = builder.build()
            check(record.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord did not initialize" }
            record.startRecording()
        }

        override fun read(): FloatArray? {
            val n = record.read(buffer, 0, buffer.size, AudioRecord.READ_BLOCKING)
            if (n < 0) error("AudioRecord.read failed: $n")
            return buffer.copyOf(n)
        }

        override fun close() {
            record.stop()
            record.release()
        }
    }

    /** The caller's audio, as `EXTRA_AUDIO_SOURCE` and its format extras describe it. */
    private class Stream(
        private val input: InputStream,
        override val rate: Int,
        private val channels: Int,
        private val float: Boolean,
    ) : Source {
        private val width = if (float) 4 else 2
        private val bytes = ByteArray(rate / 10 * channels * width)

        override fun read(): FloatArray? {
            var n = 0
            while (n < bytes.size) {
                val got = input.read(bytes, n, bytes.size - n)
                if (got < 0) break
                n += got
            }
            val frames = n / (width * channels)
            if (frames == 0) return null
            val buf = ByteBuffer.wrap(bytes, 0, n).order(ByteOrder.LITTLE_ENDIAN)
            // The first channel.
            return FloatArray(frames) {
                val at = it * width * channels
                if (float) buf.getFloat(at) else buf.getShort(at) / 32768f
            }
        }

        override fun close() = input.close()
    }

    private companion object {
        const val TAG = "GraphonService"

        /** The rate the microphone records at. */
        const val RATE = 16000

        /** Seconds with no word, past the model's delay, after which nobody is speaking. */
        const val NO_SPEECH_S = 8.0

        /** Without end-of-turn heads: seconds after the last word that end the utterance. */
        const val QUIET_S = 1.5

        /** The longest utterance, in seconds. */
        const val MAX_S = 60.0

        fun results(words: List<String>) = Bundle().apply {
            putStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION, arrayListOf(words.joinToString(" ")))
        }

        /** The loudness `rmsChanged` takes: roughly 0 for silence to 10 for loud speech. */
        fun rmsDb(pcm: FloatArray): Float {
            if (pcm.isEmpty()) return 0f
            val rms = sqrt(pcm.fold(0.0) { sum, x -> sum + x * x } / pcm.size)
            return ((20 * log10(rms.coerceAtLeast(1e-6)) + 60) / 5).toFloat().coerceIn(-2f, 10f)
        }
    }
}

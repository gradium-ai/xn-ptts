package ai.gradium.phonon.stt

import android.content.ComponentName
import android.content.Intent
import android.media.MediaPlayer
import android.os.Build
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.provider.Settings
import android.speech.SpeechRecognizer
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/**
 * The service as any app reaches it: through [SpeechRecognizer], bound to this package's
 * service. The audio comes from `test-speech.wav` in the app's files folder (16-bit mono, any
 * rate) through `EXTRA_AUDIO_SOURCE`, so no microphone is involved; put it there with
 * `adb shell "cat speech.wav | run-as ai.gradium.phonon.stt sh -c 'cat > files/test-speech.wav'"`.
 * Tests needing an export are skipped without one, and [withoutModel] runs only then.
 */
class RecognizerTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    private class Outcome {
        val done = CountDownLatch(1)
        @Volatile var text: String? = null
        @Volatile var error: Int? = null
        val partials = mutableListOf<String>()
    }

    /**
     * Recognize what [intent] asks for, through this package's service, or through the phone's
     * default recognizer when [default]; waits for the outcome.
     */
    private fun recognize(intent: Intent, default: Boolean = false): Outcome {
        val outcome = Outcome()
        var recognizer: SpeechRecognizer? = null
        instrumentation.runOnMainSync {
            val service = ComponentName(context, GraphonRecognitionService::class.java)
            val r = if (default) {
                SpeechRecognizer.createSpeechRecognizer(context)
            } else {
                SpeechRecognizer.createSpeechRecognizer(context, service)
            }
            r.setRecognitionListener(object : RecognitionListener {
                override fun onResults(results: Bundle?) {
                    outcome.text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                    outcome.done.countDown()
                }

                override fun onPartialResults(partialResults: Bundle?) {
                    partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                        ?.let { synchronized(outcome.partials) { outcome.partials += it } }
                }

                override fun onError(error: Int) {
                    outcome.error = error
                    outcome.done.countDown()
                }

                override fun onReadyForSpeech(params: Bundle?) {}
                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() {}
                override fun onEvent(eventType: Int, params: Bundle?) {}
            })
            r.startListening(intent)
            recognizer = r
        }
        assertTrue("no outcome", outcome.done.await(120, TimeUnit.SECONDS))
        instrumentation.runOnMainSync { recognizer?.destroy() }
        return outcome
    }

    /** An intent passing the samples of [wav] through a pipe, as a caller with its own audio does. */
    private fun fromFile(wav: File): Intent {
        val bytes = wav.readBytes()
        val le = { at: Int, n: Int -> (0 until n).sumOf { (bytes[at + it].toInt() and 0xff) shl (8 * it) } }
        var at = 12
        while (String(bytes, at, 4) != "data") at += 8 + le(at + 4, 4)
        val (read, write) = ParcelFileDescriptor.createPipe()
        thread {
            // The service stops reading once the speaker's turn has ended, which closes the pipe.
            try {
                ParcelFileDescriptor.AutoCloseOutputStream(write).use { it.write(bytes, at + 8, le(at + 4, 4)) }
            } catch (e: java.io.IOException) {
            }
        }
        return Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, read)
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, le(24, 4))
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, le(22, 2))
    }

    private fun speech(): File {
        assumeTrue("an export is installed", Model.installed(context))
        assumeTrue("EXTRA_AUDIO_SOURCE needs Android 13", Build.VERSION.SDK_INT >= 33)
        val wav = File(context.filesDir, "test-speech.wav")
        assumeTrue("files/test-speech.wav is there", wav.isFile)
        return wav
    }

    @Test
    fun withoutModel() {
        assumeTrue("an export is installed", !Model.installed(context))
        val outcome = recognize(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH))
        assertEquals(SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, outcome.error)
    }

    @Test
    fun transcribesTheCallersAudio() {
        val outcome = recognize(fromFile(speech()))
        assertEquals(null, outcome.error)
        val text = outcome.text.orEmpty()
        assertTrue("nothing heard", text.isNotBlank())
        assertTrue("no partial results", outcome.partials.isNotEmpty())
        // Each partial result is the start of the final one.
        assertTrue(outcome.partials.all { text.startsWith(it) })
        File(context.filesDir, "test-result.txt").writeText(text)
    }

    /** When this app is the phone's voice input, an app asking for any recognizer gets it. */
    @Test
    fun isTheDefaultRecognizer() {
        val wav = speech()
        val default = Settings.Secure.getString(context.contentResolver, "voice_recognition_service")
        assumeTrue("this app is the voice input", default?.startsWith(context.packageName + "/") == true)
        val outcome = recognize(fromFile(wav), default = true)
        assertEquals(null, outcome.error)
        assertTrue("nothing heard", outcome.text.orEmpty().isNotBlank())
    }

    /**
     * The microphone, hearing the test speech played on the phone's speaker. Only with
     * `-e mic true`, since it needs a quiet room and the speaker on.
     */
    @Test
    fun transcribesTheMicrophone() {
        val wav = speech()
        assumeTrue("asked for with -e mic true", InstrumentationRegistry.getArguments().getString("mic") == "true")
        val player = MediaPlayer().apply {
            setDataSource(wav.path)
            prepare()
        }
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        // The recognizer needs a moment to open the microphone.
        thread {
            Thread.sleep(1000)
            player.start()
        }
        val outcome = recognize(intent)
        player.release()
        assertEquals(null, outcome.error)
        File(context.filesDir, "test-mic-result.txt").writeText(outcome.text.orEmpty())
        assertTrue("nothing heard", outcome.text.orEmpty().isNotBlank())
    }

    @Test
    fun refusesAnotherLanguage() {
        speech()
        val languages = Model.languages(context)
        assumeTrue("the export names its languages", languages.isNotEmpty() && "ja" !in languages)
        val outcome = recognize(fromFile(speech()).putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ja-JP"))
        assertEquals(SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, outcome.error)
    }
}

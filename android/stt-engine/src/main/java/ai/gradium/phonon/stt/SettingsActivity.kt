package ai.gradium.phonon.stt

import android.Manifest
import android.app.Activity
import android.content.ComponentName
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import android.provider.Settings
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import kotlin.concurrent.thread

/**
 * The recognizer's settings, which the system voice input settings open: what is installed, a way
 * to install an export folder from the phone's storage, the microphone permission the service
 * records with, and a button to try it.
 */
class SettingsActivity : Activity() {
    private lateinit var status: TextView
    private lateinit var importButton: Button
    private lateinit var tryButton: Button
    private lateinit var heard: TextView
    private var recognizer: SpeechRecognizer? = null
    @Volatile private var importing: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val pad = (16 * resources.displayMetrics.density).toInt()
        val title = TextView(this).apply {
            text = getString(R.string.app_name)
            textSize = 24f
            setPadding(0, 0, 0, pad)
        }
        status = TextView(this).apply { setPadding(0, 0, 0, pad) }
        importButton = Button(this).apply {
            text = getString(R.string.import_folder)
            setOnClickListener { startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), PICK) }
        }
        val systemSettings = Button(this).apply {
            text = getString(R.string.system_settings)
            setOnClickListener { startActivity(Intent(Settings.ACTION_VOICE_INPUT_SETTINGS)) }
        }
        tryButton = Button(this).apply {
            text = getString(R.string.try_it)
            setOnClickListener { listen() }
        }
        heard = TextView(this).apply {
            textSize = 18f
            setPadding(0, pad, 0, pad)
        }
        val help = TextView(this).apply { text = getString(R.string.import_help) }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            for (v in listOf(title, status, importButton, systemSettings, tryButton, heard, help)) {
                addView(v, MATCH_PARENT, WRAP_CONTENT)
            }
        }
        // Keeps clear of the status and navigation bars, which the app draws under.
        setContentView(ScrollView(this).apply { fitsSystemWindows = true; addView(column) })
        Model.load(this)
        // The service records with this app's permission, so it is asked for here, once.
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MIC)
        }
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    override fun onDestroy() {
        recognizer?.destroy()
        super.onDestroy()
    }

    /** Recognize one utterance through this app's own service, as any app would. */
    private fun listen() {
        recognizer?.destroy()
        val service = ComponentName(this, GraphonRecognitionService::class.java)
        val r = SpeechRecognizer.createSpeechRecognizer(this, service)
        recognizer = r
        r.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                heard.text = getString(R.string.speak_now)
            }

            override fun onPartialResults(partialResults: Bundle?) {
                heard.text = text(partialResults) ?: heard.text
            }

            override fun onResults(results: Bundle?) {
                heard.text = text(results) ?: ""
            }

            override fun onError(error: Int) {
                heard.text = getString(R.string.recognition_error, error)
            }

            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        r.startListening(
            Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true),
        )
    }

    private fun text(results: Bundle?) =
        results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        val tree = data?.data
        if (requestCode != PICK || resultCode != RESULT_OK || tree == null) return
        importing = getString(R.string.importing)
        refresh()
        thread {
            val error = try {
                Model.install(this) { into -> copyExport(tree, into) }
                Model.await(this)
                null
            } catch (e: Exception) {
                e.message ?: e.toString()
            }
            importing = null
            runOnUiThread {
                refresh()
                if (error != null) status.text = getString(R.string.import_failed, error)
            }
        }
    }

    private fun refresh() {
        importButton.isEnabled = importing == null
        tryButton.isEnabled = Model.state is Model.State.Ready
        status.text = importing ?: when (val s = Model.state) {
            is Model.State.NotInstalled -> getString(R.string.not_installed)
            is Model.State.Loading -> getString(R.string.loading)
            is Model.State.Failed -> getString(R.string.load_failed, s.message)
            is Model.State.Ready -> getString(
                R.string.ready,
                Model.languages(this).joinToString(", ").ifEmpty { "-" },
                if (s.graphon.inactivityWindows.isEmpty()) getString(R.string.no) else getString(R.string.yes),
            )
        }
        if (Model.state is Model.State.Loading) status.postDelayed(::refresh, 500)
    }

    /** Copy the files an export needs from the picked folder into [into]. */
    private fun copyExport(tree: Uri, into: File) {
        val root = children(tree, DocumentsContract.getTreeDocumentId(tree))
        // The library loads the GGUF files when they are there, so the float ones are not worth the space.
        val skip = buildSet {
            if ("model.q8.gguf" in root) add("model.safetensors")
            if ("gemimi.q8.gguf" in root) add("gemimi.safetensors")
        }
        for ((name, entry) in root) {
            val (id, isDir) = entry
            if (!isDir && name in FILES && name !in skip) copy(tree, id, File(into, name))
        }
    }

    /** A folder's entries by name: each one's document id and whether it is a folder. */
    private fun children(tree: Uri, id: String): Map<String, Pair<String, Boolean>> {
        val uri = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id)
        val columns = arrayOf(Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE)
        val out = mutableMapOf<String, Pair<String, Boolean>>()
        contentResolver.query(uri, columns, null, null, null)?.use {
            while (it.moveToNext()) out[it.getString(1)] = it.getString(0) to (it.getString(2) == Document.MIME_TYPE_DIR)
        }
        return out
    }

    private fun copy(tree: Uri, id: String, to: File) {
        importing = getString(R.string.copying, to.name)
        runOnUiThread(::refresh)
        to.parentFile?.mkdirs()
        val uri = DocumentsContract.buildDocumentUriUsingTree(tree, id)
        val input = contentResolver.openInputStream(uri) ?: error("cannot read ${to.name}")
        input.use { from -> to.outputStream().use { from.copyTo(it, 1 shl 20) } }
    }

    private companion object {
        const val PICK = 1
        const val MIC = 2

        /** What an export folder holds. */
        val FILES = setOf(
            "config.json", "tokenizer.json",
            "model.q8.gguf", "model.safetensors", "gemimi.q8.gguf", "gemimi.safetensors",
        )
    }
}

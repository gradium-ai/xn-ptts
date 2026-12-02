package ai.gradium.phonon.tts

import ai.gradium.phonon.engine.ModelState
import ai.gradium.phonon.engine.importFolder
import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import kotlin.concurrent.thread

/**
 * The engine's settings, which the system text-to-speech settings open: what is installed, and a
 * way to install a checkpoint folder from the phone's storage.
 */
class SettingsActivity : Activity() {
    private lateinit var status: TextView
    private lateinit var importButton: Button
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
            setOnClickListener { startActivity(Intent("com.android.settings.TTS_SETTINGS")) }
        }
        val help = TextView(this).apply {
            text = getString(R.string.import_help)
            setPadding(0, pad, 0, 0)
        }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            for (v in listOf(title, status, importButton, systemSettings, help)) addView(v, MATCH_PARENT, WRAP_CONTENT)
        }
        // Keeps clear of the status and navigation bars, which the app draws under.
        setContentView(ScrollView(this).apply { fitsSystemWindows = true; addView(column) })
        Model.load(this)
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        val tree = data?.data
        if (requestCode != PICK || resultCode != RESULT_OK || tree == null) return
        importing = getString(R.string.importing)
        refresh()
        thread {
            val error = try {
                Model.install(this) { into ->
                    importFolder(contentResolver, tree, into, FILES, VOICE_DIRS) { name ->
                        importing = getString(R.string.copying, name)
                        runOnUiThread(::refresh)
                    }
                }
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
        status.text = importing ?: when (val s = Model.state) {
            is ModelState.NotInstalled -> getString(R.string.not_installed)
            is ModelState.Loading -> getString(R.string.loading)
            is ModelState.Failed -> getString(R.string.load_failed, s.message)
            is ModelState.Ready -> getString(
                R.string.ready,
                s.model.languages.joinToString(", "),
                s.model.speakers.joinToString(", ").ifEmpty { "-" },
            )
        }
        if (Model.state is ModelState.Loading) status.postDelayed(::refresh, 500)
    }

    private companion object {
        const val PICK = 1

        /** What a checkpoint folder holds, as android/README.md lists it. */
        val FILES = setOf("config.json", "tokenizer.json", "model.q8.gguf", "model.safetensors", "default-voice.safetensors")
        val VOICE_DIRS = setOf("voices", "embeddings")
    }
}

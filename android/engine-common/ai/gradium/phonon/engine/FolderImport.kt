package ai.gradium.phonon.engine

import android.app.Activity
import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import java.io.File
import kotlin.concurrent.thread

/** One settings screen's import. Only the UI thread reads or updates [progress]. */
class ModelImport(
    private val activity: Activity,
    private val importing: Int,
    private val copying: Int,
    private val refresh: () -> Unit,
) {
    var progress: String? = null
        private set

    fun start(
        model: ModelStore<*>,
        tree: Uri,
        files: Set<String>,
        folders: Set<String> = emptySet(),
        onError: (String) -> Unit,
    ) {
        progress = activity.getString(importing)
        refresh()
        thread {
            val error = try {
                model.install(activity) { into ->
                    importFolder(activity.contentResolver, tree, into, files, folders) { name ->
                        activity.runOnUiThread {
                            progress = activity.getString(copying, name)
                            refresh()
                        }
                    }
                }
                model.await(activity)
                null
            } catch (e: Exception) {
                e.message ?: e.toString()
            }
            activity.runOnUiThread {
                progress = null
                refresh()
                if (error != null) onError(error)
            }
        }
    }
}

/**
 * Copy what a model needs from a folder the user picked with `ACTION_OPEN_DOCUMENT_TREE` into
 * [into]: the [files] at its top, and the `.safetensors` files inside its [folders]. A float
 * `X.safetensors` is left out when `X.q8.gguf` is there too: the library loads the GGUF.
 * [progress] gets each file's name before it is copied.
 */
fun importFolder(
    resolver: ContentResolver,
    tree: Uri,
    into: File,
    files: Set<String>,
    folders: Set<String> = emptySet(),
    progress: (String) -> Unit = {},
) {
    fun children(id: String): Map<String, Pair<String, Boolean>> {
        val uri = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id)
        val columns = arrayOf(Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE)
        val out = mutableMapOf<String, Pair<String, Boolean>>()
        resolver.query(uri, columns, null, null, null)?.use {
            while (it.moveToNext()) out[it.getString(1)] = it.getString(0) to (it.getString(2) == Document.MIME_TYPE_DIR)
        }
        return out
    }

    fun copy(id: String, to: File) {
        progress(to.name)
        to.parentFile?.mkdirs()
        val input = resolver.openInputStream(DocumentsContract.buildDocumentUriUsingTree(tree, id))
            ?: error("cannot read ${to.name}")
        input.use { from -> to.outputStream().use { from.copyTo(it, 1 shl 20) } }
    }

    val root = children(DocumentsContract.getTreeDocumentId(tree))
    for ((name, entry) in root) {
        val (id, isDir) = entry
        val quantized = name.removeSuffix(".safetensors") + ".q8.gguf"
        when {
            !isDir && name in files && !(name.endsWith(".safetensors") && quantized in root) -> copy(id, File(into, name))
            isDir && name in folders -> for ((child, inner) in children(id)) {
                // The name comes from the document provider: keep it inside the folder.
                if (!inner.second && child.endsWith(".safetensors") && '/' !in child) {
                    copy(inner.first, File(into, "$name/$child"))
                }
            }
        }
    }
}

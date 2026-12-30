package ai.gradium.graphon

import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

/**
 * The real JNI layer and streaming loop on this machine's JVM, with ONNX Runtime in place of QNN.
 * GRAPHON_TEST_DIR is the folder qnn/graphon/test_export.py --keep wrote.
 */
class NativeTest {
    private fun line(w: Graphon.Word) = "%.2f\t%.2f\t%s".format(Locale.ROOT, w.start, w.end, w.text)

    @Test fun wordsMatchTheReference() {
        val dir = System.getenv("GRAPHON_TEST_DIR").orEmpty()
        assumeTrue("GRAPHON_TEST_DIR is not set", dir.isNotEmpty())
        val native = QnnNative()
        assertThrows(IllegalStateException::class.java) { native.create("$dir/missing", "SM8750", dir) }
        val wav = File(dir, "audio.wav").readBytes()
        // Python's wave module writes the plain 44-byte header.
        val pcm = ByteBuffer.wrap(wav, 44, wav.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val samples = FloatArray(pcm.remaining()) { pcm[it] / 32768f }
        val expected = File(dir, "words.txt").readLines()

        Graphon(native.create("$dir/bundle", "SM8750", dir), native).use { model ->
            model.session().use { it.push(samples.copyOf(samples.size / 2)) } // Leaves nothing behind.
            for (piece in listOf(777, samples.size)) {
                val session = model.session()
                assertTrue(session.push(FloatArray(0)).isEmpty())
                val words = (samples.indices step piece).flatMap {
                    session.push(samples.copyOfRange(it, minOf(it + piece, samples.size)))
                }
                assertTrue("no word came before the end", words.isNotEmpty())
                assertEquals(expected, (words + session.finish()).map(::line))
            }
            // Bad audio is an error, not words, and the model carries on after it.
            assertThrows(IllegalStateException::class.java) { model.session().push(FloatArray(samples.size) { Float.NaN }) }
            assertTrue(model.session().finish().size <= expected.size)
        }
    }
}

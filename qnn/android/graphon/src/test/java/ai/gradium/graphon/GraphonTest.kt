package ai.gradium.graphon

import org.junit.Assert.*
import org.junit.Test

class GraphonTest {
    private class Engine : NativeEngine {
        var starts = 0
        var closes = 0
        var fail = false
        override fun sampleRate(handle: Long) = 24000
        override fun start(handle: Long) { starts++ }
        override fun push(handle: Long, samples: FloatArray): Array<Graphon.Word> {
            check(!fail) { "NPU" }
            return arrayOf(Graphon.Word("hello", 0.0, 0.5))
        }
        override fun finish(handle: Long) = arrayOf(Graphon.Word("world", 0.5, 1.0))
        override fun close(handle: Long) { closes++ }
    }
    private val engine = Engine()
    private val model = Graphon(1, engine)
    private val audio = FloatArray(1920)

    private fun assertOver(call: () -> Unit) { assertThrows(IllegalStateException::class.java) { call() } }

    @Test fun oneSessionAtATime() {
        assertEquals(24000, model.sampleRate)
        val first = model.session()
        assertOver { model.session() }
        assertEquals(listOf(Graphon.Word("hello", 0.0, 0.5)), first.push(audio))
        assertEquals(listOf(Graphon.Word("world", 0.5, 1.0)), first.finish())
        assertOver { first.push(audio) }
        assertOver { first.finish() }
        val second = model.session()
        first.close() // Must not end the second.
        second.push(audio)
        second.close()
        assertOver { second.push(audio) }
        model.session()
        assertEquals(3, engine.starts)
    }
    @Test fun anErrorEndsTheSessionOnly() {
        val session = model.session()
        engine.fail = true
        assertOver { session.push(audio) }
        engine.fail = false
        assertOver { session.push(audio) }
        model.session().push(audio)
        assertEquals(2, engine.starts)
    }
    @Test fun closingTheModelEndsItsSession() {
        val session = model.session()
        model.close()
        model.close()
        assertEquals(1, engine.closes)
        assertOver { session.push(audio) }
        session.close()
        assertOver { model.session() }
    }
}

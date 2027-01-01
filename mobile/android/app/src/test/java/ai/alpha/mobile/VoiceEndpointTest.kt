package ai.alpha.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Testes JVM da máquina de estados de endpointing (Etapa 4).
 * Espelham o comportamento do pipeline do host: preroll, onset, silêncio que
 * fecha a frase e o limite maior depois da wake word.
 */
class VoiceEndpointTest {

    private val frame = 512
    private val frameMs = frame * 1000 / 16000   // 32 ms

    private fun silent() = ShortArray(frame)
    private fun speech() = ShortArray(frame) { 1000 }

    private fun ep() = VoiceEndpoint(
        frameSamples = frame,
        sampleRate = 16000,
        onsetFrames = 2,
        prerollFrames = 7,
        silenceMsToEndpoint = 400,
        silenceMsAfterWake = 1500,
    )

    @Test
    fun silencio_nao_abre_segmento() {
        val e = ep()
        repeat(50) {
            val s = e.feed(silent(), 0.0f)
            assertNull(s.utterance)
            assertFalse(e.isActive)
        }
    }

    @Test
    fun onset_abre_segmento_e_preroll_entra_no_pcm() {
        val e = ep()
        // 3 frames de silêncio (preroll) + 2 de fala (onset)
        repeat(3) { e.feed(silent(), 0.0f) }
        e.feed(speech(), 0.9f)
        assertFalse(e.isActive)
        e.feed(speech(), 0.9f)
        assertTrue(e.isActive)
        assertTrue(e.wantsKws)
    }

    /** Alimenta silêncio até a frase fechar; devolve o Step que fechou. */
    private fun feedUntilClose(e: VoiceEndpoint, maxFrames: Int = 200): VoiceEndpoint.Step {
        var step = VoiceEndpoint.Step()
        var i = 0
        while (i++ < maxFrames) {
            step = e.feed(silent(), 0.0f)
            if (step.utterance != null || step.discarded) return step
        }
        return step
    }

    @Test
    fun sem_wake_word_a_frase_e_descartada() {
        val e = ep()
        repeat(2) { e.feed(speech(), 0.9f) }
        assertTrue(e.isActive)
        val step = feedUntilClose(e)
        assertTrue(step.discarded)
        assertNull(step.utterance)
        assertFalse(e.isActive)
    }

    @Test
    fun wake_word_entrega_o_pcm_da_frase() {
        val e = ep()
        repeat(2) { e.feed(speech(), 0.9f) }
        e.onWake("AE1 L F AH0")
        assertTrue(e.isAwake)
        assertFalse(e.wantsKws)   // depois do disparo o KWS para de ser alimentado
        val step = feedUntilClose(e)
        assertNotNull(step.utterance)
        assertEquals("AE1 L F AH0", step.wakeWord)
        assertFalse(step.discarded)
        assertTrue(step.utterance!!.isNotEmpty())
    }

    @Test
    fun depois_da_wake_word_o_silencio_limite_e_maior() {
        val e = ep()
        repeat(2) { e.feed(speech(), 0.9f) }
        e.onWake("alpha")
        // 400 ms de silêncio NÃO fecham (limite 1500 ms)
        var step = VoiceEndpoint.Step()
        repeat(13) { step = e.feed(silent(), 0.0f) }
        assertNull(step.utterance)
        assertTrue(e.isActive)
        // mais silêncio até passar de 1500 ms
        step = feedUntilClose(e)
        assertNotNull(step.utterance)
    }

    @Test
    fun reset_volta_ao_inicio() {
        val e = ep()
        repeat(2) { e.feed(speech(), 0.9f) }
        e.onWake("alpha")
        e.reset()
        assertFalse(e.isActive)
        assertFalse(e.isAwake)
        assertFalse(e.wantsKws)
    }

    @Test
    fun force_wake_abre_escuta_sem_wake_word() {
        val e = ep()
        // Gesto de assistente do sistema: abre já acordado, sem KWS.
        e.forceWake("assist")
        assertTrue(e.isActive)
        assertTrue(e.isAwake)
        assertFalse(e.wantsKws)
        // A fala entra e o silêncio fecha a frase com o texto.
        repeat(3) { e.feed(speech(), 0.9f) }
        val step = feedUntilClose(e)
        assertNotNull(step.utterance)
        assertEquals("assist", step.wakeWord)
        assertFalse(step.discarded)
    }

    @Test
    fun frase_longa_demais_fecha_sozinha() {
        val e = VoiceEndpoint(
            frameSamples = frame, sampleRate = 16000,
            onsetFrames = 2, prerollFrames = 7,
            silenceMsToEndpoint = 400, silenceMsAfterWake = 1500,
            maxUtteranceMs = 1000,
        )
        repeat(2) { e.feed(speech(), 0.9f) }
        e.onWake("alpha")
        var step = VoiceEndpoint.Step()
        var guard = 0
        while (step.utterance == null && guard++ < 200) {
            step = e.feed(speech(), 0.9f)
        }
        assertNotNull(step.utterance)
    }
}

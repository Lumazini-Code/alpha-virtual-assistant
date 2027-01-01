package ai.alpha.mobile

/**
 * Máquina de estados do endpointing de voz — pura, sem dependência de Android,
 * para rodar em teste JVM.
 *
 * Espelha o pipeline do host (Modules/transcribe/main.cpp): preroll antes do
 * onset, onset por N frames de fala seguidos, e o silêncio que fecha a frase
 * (400 ms; 1500 ms depois da wake word, para não cortar o comando).
 *
 * O KWS é alimentado pelo chamador só quando [wantsKws] é true — em silêncio o
 * custo é zero, como no host.
 */
class VoiceEndpoint(
    private val frameSamples: Int = 512,
    private val sampleRate: Int = 16000,
    private val onsetFrames: Int = 2,
    private val prerollFrames: Int = 7,
    private val silenceMsToEndpoint: Int = 400,
    private val silenceMsAfterWake: Int = 1500,
    private val maxUtteranceMs: Int = 30_000,
) {
    /** Resultado de um frame: a frase fechada (se fechou) e a wake word. */
    data class Step(
        val utterance: ShortArray? = null,
        val wakeWord: String? = null,
        val discarded: Boolean = false,
    )

    private val frameMs: Int = frameSamples * 1000 / sampleRate

    private val preroll = ArrayDeque<ShortArray>()
    private val chunks = ArrayList<ShortArray>()
    private var bufferedSamples = 0

    private var active = false
    private var woke = false
    private var wakeWord = ""
    private var speechRun = 0
    private var silenceMs = 0
    private var utteranceMs = 0

    /** O KWS deve ser alimentado neste frame? (só em fala, antes do disparo) */
    val wantsKws: Boolean get() = active && !woke

    /** Segmento de fala aberto (VAD). */
    val isActive: Boolean get() = active

    /** A wake word já disparou nesta frase. */
    val isAwake: Boolean get() = woke

    /** Wake word detectada pelo KWS — chamada pelo chamador. */
    fun onWake(keyword: String) {
        if (!active || woke) return
        woke = true
        wakeWord = keyword
        silenceMs = 0
    }

    /**
     * Escuta imediata, sem wake word (gesto de assistente do sistema).
     * Abre o segmento já "acordado": o próximo silêncio fecha a frase.
     */
    fun forceWake(keyword: String = "assist") {
        active = true
        woke = true
        wakeWord = keyword
        silenceMs = 0
        speechRun = 0
        chunks.clear()
        bufferedSamples = 0
        preroll.clear()
    }

    /**
     * Alimenta um frame de áudio (s16le) e a probabilidade de fala do VAD.
     * Devolve a frase fechada quando o silêncio atinge o limite.
     */
    fun feed(frame: ShortArray, vadProb: Float): Step {
        val isSpeech = vadProb >= VAD_THRESHOLD

        if (!active) {
            preroll.addLast(frame.copyOf())
            while (preroll.size > prerollFrames) preroll.removeFirst()

            speechRun = if (isSpeech) speechRun + 1 else 0
            if (speechRun < onsetFrames) return Step()

            // Onset: abre o segmento com o preroll (inclui o começo da fala).
            active = true
            woke = false
            wakeWord = ""
            silenceMs = 0
            speechRun = 0
            chunks.clear()
            bufferedSamples = 0
            for (f in preroll) append(f)
            utteranceMs = preroll.size * frameMs
            preroll.clear()
            return Step()
        }

        append(frame)
        utteranceMs += frameMs
        silenceMs = if (isSpeech) 0 else silenceMs + frameMs

        val limit = if (woke) silenceMsAfterWake else silenceMsToEndpoint
        val tooLong = utteranceMs >= maxUtteranceMs
        if (silenceMs < limit && !tooLong) return Step()

        val pcm = concat()
        val word = if (woke) wakeWord else null
        val discarded = !woke || pcm.isEmpty()
        reset()
        return Step(
            utterance = if (discarded) null else pcm,
            wakeWord = word,
            discarded = discarded,
        )
    }

    /** Volta ao estado inicial (fim de frase ou parada do serviço). */
    fun reset() {
        active = false
        woke = false
        wakeWord = ""
        speechRun = 0
        silenceMs = 0
        utteranceMs = 0
        preroll.clear()
        chunks.clear()
        bufferedSamples = 0
    }

    private fun append(frame: ShortArray) {
        chunks.add(frame.copyOf())
        bufferedSamples += frame.size
    }

    private fun concat(): ShortArray {
        val out = ShortArray(bufferedSamples)
        var off = 0
        for (c in chunks) {
            System.arraycopy(c, 0, out, off, c.size)
            off += c.size
        }
        return out
    }

    companion object {
        /** Mesmo limiar do TEN VAD no host (VAD_THRESHOLD = 0.5). */
        const val VAD_THRESHOLD = 0.5f
    }
}

package ai.alpha.mobile

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Sessão de fala do celular (Etapa 5).
 *
 * O serviço de wake word entrega os pedaços de PCM conforme a fala acontece
 * ([feed]) e avisa o fim da frase ([finish]). A sessão manda cada pedaço para
 * POST /orch/voice/utterance/stream (texto parcial a cada pedaço; o último
 * fecha a frase) e, no fim, dispara o turno em POST /orch/execute lendo o SSE
 * (resposta em `delta` e áudio em `audio_start`/`audio`).
 *
 * Tudo numa thread própria; os callbacks chegam na thread de fundo e a
 * activity faz o post para a main.
 */
class VoiceSession(
    private val context: Context,
    private val cb: Callback,
) {
    interface Callback {
        fun onPartial(text: String)
        fun onFinal(text: String, speaker: String?)
        fun onAnswer(delta: String)
        fun onAudio(pcm: ByteArray, sampleRate: Int)
        fun onDone()
        fun onError(message: String)
    }

    private val cancelled = AtomicBoolean(false)
    private val finished = AtomicBoolean(false)
    private val queue = LinkedBlockingQueue<ShortArray>()
    private var thread: Thread? = null
    private val streamId = UUID.randomUUID().toString()
    private var wakeWord = ""

    fun start(wake: String) {
        wakeWord = wake
        thread = Thread { run() }.also { it.isDaemon = true; it.start() }
    }

    fun cancel() {
        cancelled.set(true)
        thread?.interrupt()
    }

    /** Pedaço de PCM da frase em andamento (chamado pela thread do microfone). */
    fun feed(chunk: ShortArray) {
        if (!cancelled.get() && !finished.get()) queue.offer(chunk)
    }

    /** Fim da frase: o próximo envio leva X-Final=1 e o turno começa. */
    fun finish() {
        finished.set(true)
    }

    private fun run() {
        try {
            val address = Prefs.address(context).trimEnd('/')
            val token = Prefs.token(context)
            if (address.isEmpty() || token.isEmpty()) {
                cb.onError("Aparelho não pareado.")
                return
            }
            var lastText = ""
            var sent = 0
            // 1) streaming: manda cada pedaço conforme chega.
            while (!cancelled.get()) {
                val chunk = queue.poll(50, java.util.concurrent.TimeUnit.MILLISECONDS)
                if (chunk == null) {
                    if (finished.get()) break
                    continue
                }
                val isLast = finished.get() && queue.isEmpty()
                val res = postStream(address, token, chunk, isLast)
                if (res == null) {
                    cb.onError("Falha ao enviar o áudio.")
                    return
                }
                sent++
                val text = res.optString("text", "")
                if (text.isNotBlank()) {
                    lastText = text
                    if (!isLast) cb.onPartial(text)
                }
                if (isLast) {
                    val speaker = res.optJSONObject("speaker")?.optString("name")
                    cb.onFinal(text.ifBlank { lastText }, speaker)
                    break
                }
            }
            if (sent == 0) {
                cb.onError("Nada foi capturado.")
                return
            }
            // 2) turno: SSE com a resposta e o áudio.
            val text = lastText.trim()
            if (text.isEmpty()) {
                cb.onDone()
                return
            }
            runTurn(address, token, text)
        } catch (e: Exception) {
            if (!cancelled.get()) cb.onError(e.message ?: "falha na sessão de voz")
        }
    }

    private fun postStream(address: String, token: String, chunk: ShortArray, final: Boolean): JSONObject? {
        val bytes = ByteArray(chunk.size * 2)
        for (i in chunk.indices) {
            val v = chunk[i].toInt()
            bytes[i * 2] = (v and 0xff).toByte()
            bytes[i * 2 + 1] = ((v shr 8) and 0xff).toByte()
        }
        val conn = (URL("$address/orch/voice/utterance/stream").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 15000
            readTimeout = 60000
            setRequestProperty("Authorization", "Bearer $token")
            setRequestProperty("Content-Type", "application/octet-stream")
            setRequestProperty("X-Sample-Rate", "16000")
            setRequestProperty("X-Stream-Id", streamId)
            setRequestProperty("X-Final", if (final) "1" else "0")
            setRequestProperty("X-Wake-Word", wakeWord)
            setRequestProperty("X-App-Instance-Id", Prefs.appInstanceId)
        }
        try {
            conn.outputStream.use { it.write(bytes) }
            val code = conn.responseCode
            val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                ?.bufferedReader()?.use { it.readText() } ?: ""
            if (code !in 200..299) {
                Log.w(TAG, "stream HTTP $code: $body")
                return null
            }
            return JSONObject(body)
        } finally {
            conn.disconnect()
        }
    }

    private fun runTurn(address: String, token: String, text: String) {
        // O texto já foi transcrito no streaming; o turno é o /execute normal
        // (o proxy do Manager injeta o device_id autenticado no corpo).
        val body = JSONObject()
            .put("input", text)
            .put("source", "voice")
            .put("tts", true)
            .put("tts_output", "client")
            .put("lang", "pt")
            .put("app_instance_id", Prefs.appInstanceId)
            .toString()
        val conn = (URL("$address/orch/execute").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 15000
            readTimeout = 300000
            setRequestProperty("Authorization", "Bearer $token")
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
        }
        try {
            conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            if (code !in 200..299) {
                cb.onError("Alpha respondeu HTTP $code")
                return
            }
            val reader = BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8))
            var event = ""
            val data = StringBuilder()
            var sampleRate = 44100
            while (!cancelled.get()) {
                val line = reader.readLine() ?: break
                when {
                    line.startsWith("event:") -> event = line.removePrefix("event:").trim()
                    line.startsWith("data:") -> {
                        if (data.isNotEmpty()) data.append("\n")
                        data.append(line.removePrefix("data:").trim())
                    }
                    line.isEmpty() -> {
                        if (event.isNotEmpty()) {
                            handleEvent(event, data.toString(), sampleRate) { sampleRate = it }
                        }
                        event = ""
                        data.setLength(0)
                    }
                }
            }
            cb.onDone()
        } finally {
            conn.disconnect()
        }
    }

    private fun handleEvent(event: String, raw: String, sampleRate: Int, setRate: (Int) -> Unit) {
        val o = try { JSONObject(raw) } catch (_: Exception) { return }
        when (event) {
            "transcript" -> {
                val t = o.optString("text", "")
                if (t.isNotBlank()) cb.onFinal(t, o.optJSONObject("speaker")?.optString("name"))
            }
            "delta" -> {
                val d = o.optString("text", "")
                if (d.isNotEmpty()) cb.onAnswer(d)
            }
            "audio_start" -> {
                val sr = o.optInt("sample_rate", 44100)
                setRate(sr)
            }
            "audio" -> {
                val b64 = o.optString("data", "")
                if (b64.isNotEmpty()) cb.onAudio(VoiceAudio.decodeB64(b64), sampleRate)
            }
            "done" -> cb.onDone()
            "error" -> cb.onError(o.optString("error", "erro no turno"))
        }
    }

    companion object {
        private const val TAG = "AvaVoiceSession"
    }
}

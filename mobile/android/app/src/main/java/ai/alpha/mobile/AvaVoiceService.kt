package ai.alpha.mobile

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.KeywordSpotter
import com.k2fsa.sherpa.onnx.KeywordSpotterConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineStream
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import com.k2fsa.sherpa.onnx.TenVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Escuta a wake word no aparelho (Etapa 4).
 *
 * AudioRecord 16 kHz mono → silero VAD (janela 512) → KeywordSpotter do
 * sherpa-onnx com o MESMO modelo gigaspeech e o MESMO keywords.txt do host.
 * O KWS só é alimentado dentro de segmentos de fala (em silêncio o custo é
 * zero, como no main.cpp). Quando a wake word dispara, o PCM da frase é
 * entregue ao [VoiceListener] — o envio ao PC é da Etapa 5.
 *
 * Foreground service com tipo "microphone": o Android 14+ exige a permissão
 * FOREGROUND_SERVICE_MICROPHONE e o RECORD_AUDIO concedido.
 */
class AvaVoiceService : Service() {

    interface VoiceListener {
        fun onWake(word: String)
        fun onUtterance(pcm: ShortArray, wakeWord: String)
        fun onError(message: String)
        /** Nível de voz (0..1) durante a frase — alimenta as barras do overlay. */
        fun onLevel(level: Float) {}
        /** Pedaço de PCM da frase em andamento (streaming para o PC). */
        fun onChunk(chunk: ShortArray) {}
    }

    private val running = AtomicBoolean(false)
    private var thread: Thread? = null
    @Volatile
    private var record: AudioRecord? = null
    private var vad: Vad? = null
    private var kws: KeywordSpotter? = null
    private var stream: OnlineStream? = null
    private var aec: AcousticEchoCanceler? = null

    /** Durante o TTS: o KWS volta a ouvir para o barge-in. */
    @Volatile
    private var bargeIn = false

    /** Gesto de assistente do sistema: escuta imediata, sem wake word. */
    @Volatile
    private var forceListen = false



    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        instance = this
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (!hasMicPermission()) {
            Log.w(TAG, "sem RECORD_AUDIO — serviço de voz não inicia")
            stopSelf()
            return START_NOT_STICKY
        }
        startForeground(NOTIF_ID, buildNotification())
        if (running.compareAndSet(false, true)) {
            isRunning = true
            thread = Thread { loop() }.also { it.isDaemon = true; it.start() }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        running.set(false)
        isRunning = false
        bargeIn = false
        if (instance === this) instance = null
        // Para o AudioRecord para desbloquear o read() da thread do loop e
        // espera ela sair. O releaseEngine() é feito SÓ no finally do loop:
        // liberar os objetos nativos dos dois lados (aqui e no loop) é
        // double free — o Scudo aborta o processo.
        try { record?.stop() } catch (_: Exception) {}
        val t = thread
        thread = null
        if (t != null && t !== Thread.currentThread()) {
            try { t.join(2000) } catch (_: InterruptedException) {}
        }
        super.onDestroy()
    }

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun createChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (nm.getNotificationChannel(CHANNEL_VOICE) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_VOICE, "Alpha escutando", NotificationManager.IMPORTANCE_LOW)
            )
        }
    }

    private fun buildNotification(): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, AvaVoiceService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return NotificationCompat.Builder(this, CHANNEL_VOICE)
            .setContentTitle("Alpha escutando")
            .setContentText("Diga \"Alpha\" para falar")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setContentIntent(open)
            .addAction(0, "Parar", stop)
            .build()
    }

    private fun loop() {
        try {
            initEngine()
        } catch (e: Exception) {
            Log.e(TAG, "falha ao carregar o motor de voz", e)
            listener?.onError(e.message ?: "falha ao carregar o motor de voz")
            running.set(false)
            stopSelf()
            return
        }

        val endpoint = VoiceEndpoint(frameSamples = FRAME_SAMPLES, sampleRate = SAMPLE_RATE)
        val buf = ShortArray(FRAME_SAMPLES)
        val f32 = FloatArray(FRAME_SAMPLES)
        // O KWS roda CONTINUO (~5% de um core, medido no aparelho) e o VAD so
        // e alimentado depois da wake word. O VAD do sherpa custa ~21% e tem
        // precisao degradada (o modelo espera a feature de pitch, que o sherpa
        // zera) — antes ele gateava o KWS e a wake word nunca disparava.
        var kwsStream = kws?.createStream("")

        try {
            while (running.get()) {
                val n = record?.read(buf, 0, buf.size) ?: -1
                if (n <= 0) {
                    if (n < 0) break
                    continue
                }
                for (i in 0 until n) f32[i] = buf[i] / 32768.0f

                // Gesto de assistente do sistema: abre a escuta sem wake word.
                if (forceListen) {
                    forceListen = false
                    endpoint.forceWake("assist")
                    listener?.onWake("assist")
                }

                // Barge-in: durante o TTS o KWS volta a ouvir (com o AEC
                // cancelando o eco da propria voz).
                if (bargeIn) {
                    val s = kwsStream
                    if (s != null) {
                        s.acceptWaveform(f32, SAMPLE_RATE)
                        while (kws?.isReady(s) == true) {
                            kws?.decode(s)
                            val kw = kws?.getResult(s)?.keyword ?: ""
                            if (kw.isNotBlank()) {
                                bargeIn = false
                                endpoint.reset()
                                endpoint.onWake(kw)
                                listener?.onWake(kw)
                                break
                            }
                        }
                    }
                    continue
                }

                // KWS continuo: alimenta todo frame e procura a wake word.
                if (!endpoint.isAwake) {
                    val s = kwsStream
                    if (s != null) {
                        s.acceptWaveform(f32, SAMPLE_RATE)
                        while (kws?.isReady(s) == true) {
                            kws?.decode(s)
                            val kw = kws?.getResult(s)?.keyword ?: ""
                            if (kw.isNotBlank()) {
                                Log.i(TAG, "wake word: $kw")
                                endpoint.onWake(kw)
                                listener?.onWake(kw)
                                break
                            }
                        }
                    }
                }

                // Depois da wake word: o VAD fecha a frase e o PCM vai para o PC.
                if (endpoint.isAwake) {
                    val prob = vad?.compute(f32) ?: 0f
                    val step = endpoint.feed(buf.copyOf(n), prob)
                    listener?.onLevel(prob)
                    listener?.onChunk(buf.copyOf(n))
                    if (step.utterance != null && step.wakeWord != null) {
                        listener?.onUtterance(step.utterance, step.wakeWord)
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "loop de voz falhou", e)
            listener?.onError(e.message ?: "loop de voz falhou")
        } finally {
            try { kwsStream?.release() } catch (_: Exception) {}
            kwsStream = null
            releaseEngine()
            isRunning = false
        }
    }


    private fun initEngine() {
        // Checagem explícita (o lint exige antes de construir o AudioRecord;
        // onStartCommand já barra, mas o caminho do initEngine é outro).
        if (!hasMicPermission()) {
            throw IllegalStateException("sem permissão de microfone (RECORD_AUDIO)")
        }
        val assets = assets
        // TEN VAD (o mesmo do host, 332 KB) em vez do silero: o silero
        // consumia ~27% de um core em repouso no aparelho; o TEN VAD é bem
        // mais leve e usa a mesma janela de 256 amostras do main.cpp.
        val vadCfg = VadModelConfig(
            tenVadModelConfig = TenVadModelConfig(
                model = "ten-vad-int8.onnx",
                threshold = 0.5f,
                minSilenceDuration = 0.25f,
                minSpeechDuration = 0.25f,
                windowSize = FRAME_SAMPLES,
                maxSpeechDuration = 30.0f,
            ),
            sampleRate = SAMPLE_RATE,
            numThreads = 1,
            provider = "cpu",
        )
        vad = Vad(assets, vadCfg)

        val kwsCfg = KeywordSpotterConfig(
            featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
            modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = "sherpa-onnx/encoder-epoch-13-avg-2-chunk-8-left-64.onnx",
                    decoder = "sherpa-onnx/decoder-epoch-13-avg-2-chunk-8-left-64.onnx",
                    joiner = "sherpa-onnx/joiner-epoch-13-avg-2-chunk-8-left-64.onnx",
                ),
                tokens = "sherpa-onnx/tokens.txt",
                numThreads = 1,
                provider = "cpu",
                modelType = "zipformer2",
            ),
            maxActivePaths = 4,
            keywordsFile = "sherpa-onnx/keywords.txt",
            keywordsScore = 1.0f,
            keywordsThreshold = 0.25f,
            numTrailingBlanks = 1,
        )
        kws = KeywordSpotter(assets, kwsCfg)
        stream = kws?.createStream("")

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        @SuppressLint("MissingPermission")
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minBuf, FRAME_SAMPLES * 2 * 4),
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            throw IllegalStateException("AudioRecord não inicializou")
        }
        // O AEC só é ligado durante o barge-in (quando o TTS toca): deixá-lo
        // sempre ativo custa ~12% de um core em repouso (o pipeline de captura
        // com cancelamento de eco é bem mais caro que o normal).
        try {
            if (AcousticEchoCanceler.isAvailable()) {
                aec = AcousticEchoCanceler.create(rec.audioSessionId)?.also { it.enabled = false }
            }
        } catch (e: Exception) {
            Log.w(TAG, "AEC indisponível: ${e.message}")
        }
        rec.startRecording()
        record = rec
    }

    /** Liga/desliga o AEC (só durante o barge-in, quando o TTS toca). */
    private fun setAec(on: Boolean) {
        try { aec?.enabled = on } catch (_: Exception) {}
    }

    private fun releaseEngine() {
        try { aec?.enabled = false } catch (_: Exception) {}
        try { aec?.release() } catch (_: Exception) {}
        aec = null
        try { record?.stop() } catch (_: Exception) {}
        try { record?.release() } catch (_: Exception) {}
        record = null
        try { stream?.release() } catch (_: Exception) {}
        stream = null
        try { kws?.release() } catch (_: Exception) {}
        kws = null
        try { vad?.release() } catch (_: Exception) {}
        vad = null
    }

    companion object {
        private const val TAG = "AvaVoice"
        private const val CHANNEL_VOICE = "ava_voice"
        private const val NOTIF_ID = 2
        private const val ACTION_STOP = "ai.alpha.mobile.VOICE_STOP"
        const val SAMPLE_RATE = 16000
        // Janela de 256 amostras (16 ms): é a janela com que o TEN VAD foi
        // treinado (o modelo tem 768 pontos de janela e o sherpa aplica os
        // primeiros n). Com 512 o VAD degrada e o onset nunca dispara.
        const val FRAME_SAMPLES = 256

        /** Listener opcional (a Etapa 5 pluga o envio ao PC aqui). */
        @Volatile
        var listener: VoiceListener? = null

        /** O serviço está escutando? (lido pela bridge para a UI) */
        @Volatile
        var isRunning: Boolean = false
            private set

        /** Instância viva (para o overlay ligar o barge-in durante o TTS). */
        @Volatile
        var instance: AvaVoiceService? = null
            private set

        /** Liga/desliga o barge-in (KWS ouvindo durante o TTS). */
        fun setBargeIn(on: Boolean) {
            instance?.bargeIn = on
            instance?.setAec(on)
        }

        /** Gesto de assistente do sistema: escuta imediata, sem wake word. */
        fun forceListen() {
            instance?.forceListen = true
        }

        fun start(context: Context) {
            val i = Intent(context, AvaVoiceService::class.java)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(i)
            } else {
                context.startService(i)
            }
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, AvaVoiceService::class.java))
        }
    }
}

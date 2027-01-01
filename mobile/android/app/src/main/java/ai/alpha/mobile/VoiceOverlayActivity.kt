package ai.alpha.mobile

import android.animation.Animator
import android.animation.AnimatorListenerAdapter
import android.animation.ValueAnimator
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity

/**
 * Overlay de ativação por voz (Etapa 5).
 *
 * Abre quando a wake word dispara: fundo da cor do app, ícone branco da Alpha
 * meio "fora" do cartão no topo, 5 barras que reagem à voz e a transcrição em
 * tempo real embaixo. Quando a frase fecha, as barras encolhem até sumir e a
 * mensagem do usuário aparece como bolha de chat; a resposta da Alpha entra
 * abaixo.
 *
 * O envio ao PC e a leitura do SSE ficam no [VoiceSession]; esta activity só
 * desenha.
 */
class VoiceOverlayActivity : AppCompatActivity() {

    private lateinit var bars: LinearLayout
    private lateinit var transcript: TextView
    private lateinit var hint: TextView
    private lateinit var bubble: TextView
    private lateinit var answer: TextView
    private lateinit var icon: View
    private lateinit var card: View

    private val barViews = ArrayList<View>()
    private val barLevels = FloatArray(BAR_COUNT)
    private val barTargets = FloatArray(BAR_COUNT)
    private var barAnimator: ValueAnimator? = null
    private val main = Handler(Looper.getMainLooper())

    private var session: VoiceSession? = null
    private var phase = Phase.LISTENING

    private enum class Phase { LISTENING, TRANSITION, ANSWERING }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_voice_overlay)

        // Tela acesa e visível sobre o bloqueio (como o assistente do sistema).
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
            setShowWhenLocked(true)
            setTurnScreenOn(true)
        } else {
            @Suppress("DEPRECATION")
            window.addFlags(
                WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED or
                    WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON
            )
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        bars = findViewById(R.id.voiceBars)
        transcript = findViewById(R.id.voiceTranscript)
        hint = findViewById(R.id.voiceHint)
        bubble = findViewById(R.id.voiceBubble)
        answer = findViewById(R.id.voiceAnswer)
        icon = findViewById(R.id.voiceIcon)
        card = findViewById(R.id.voiceCard)

        buildBars()
        startBarAnimation()

        // Gesto de assistente do sistema (ACTION_ASSIST / VOICE_COMMAND):
        // abre já escutando, sem wake word.
        val fromAssistant = intent.action == Intent.ACTION_ASSIST ||
            intent.action == "android.intent.action.VOICE_COMMAND"
        val wake = intent.getStringExtra(EXTRA_WAKE) ?: if (fromAssistant) "assist" else ""
        if (wake.isNotBlank()) hint.text = getString(R.string.voice_listening)
        if (fromAssistant) {
            // O serviço de voz precisa estar de pé para capturar a frase.
            try {
                AvaVoiceService.start(this)
            } catch (_: Exception) {
            }
            AvaVoiceService.forceListen()
        }

        session = VoiceSession(this, object : VoiceSession.Callback {
            override fun onPartial(text: String) { main.post { showPartial(text) } }
            override fun onFinal(text: String, speaker: String?) { main.post { onFinalTranscript(text) } }
            override fun onAnswer(delta: String) { main.post { appendAnswer(delta) } }
            override fun onAudio(pcm: ByteArray, sampleRate: Int) { main.post { playAudio(pcm, sampleRate) } }
            override fun onDone() { main.post { finishSoon() } }
            override fun onError(message: String) { main.post { showError(message) } }
        })
        VoiceCoordinator.attach(this)
        VoiceCoordinator.bindSession(session)
        session?.start(wake)

        // Gancho de debug (só em build debug): simula a transcrição final para
        // exercitar a transição sem precisar falar no microfone.
        if (BuildConfig.DEBUG) {
            val dbg = intent.getStringExtra(EXTRA_DEBUG_TEXT)
            if (!dbg.isNullOrBlank()) {
                main.postDelayed({ onFinalTranscript(dbg) }, 1200)
                val ans = intent.getStringExtra(EXTRA_DEBUG_ANSWER)
                if (!ans.isNullOrBlank()) {
                    main.postDelayed({ appendAnswer(ans) }, 2200)
                }
            }
        }
    }

    override fun onDestroy() {
        barAnimator?.cancel()
        AvaVoiceService.setBargeIn(false)
        VoiceCoordinator.detach(this)
        VoiceCoordinator.bindSession(null)
        session?.cancel()
        session = null
        VoiceAudio.release()
        super.onDestroy()
    }

    // ── barras ──────────────────────────────────────────────────────────────

    private fun buildBars() {
        val density = resources.displayMetrics.density
        val w = (10 * density).toInt()
        val gap = (12 * density).toInt()
        for (i in 0 until BAR_COUNT) {
            val v = View(this)
            val lp = LinearLayout.LayoutParams(w, (BAR_MIN_DP * density).toInt())
            lp.setMargins(gap / 2, 0, gap / 2, 0)
            v.layoutParams = lp
            val bg = GradientDrawable()
            bg.shape = GradientDrawable.RECTANGLE
            bg.cornerRadius = w / 2f
            bg.setColor(Color.parseColor("#e8e8e6"))
            v.background = bg
            bars.addView(v)
            barViews.add(v)
        }
    }

    /**
     * Anima as barras: cada uma persegue um alvo que muda com o nível de voz.
     * Sem voz (repouso) as barras respiram devagar, para não parecerem mortas.
     */
    private fun startBarAnimation() {
        val density = resources.displayMetrics.density
        val minH = (BAR_MIN_DP * density).toInt()
        val maxH = (BAR_MAX_DP * density).toInt()
        barAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 90
            repeatCount = ValueAnimator.INFINITE
            addUpdateListener {
                val t = System.currentTimeMillis() / 1000f
                for (i in 0 until BAR_COUNT) {
                    // Em repouso as barras respiram com fases diferentes (a
                    // onda do desenho), para não ficarem todas iguais.
                    val idle = 0.30f + 0.22f * kotlin.math.sin(t * 2.2f + i * 1.1f)
                    val target = maxOf(barTargets[i], idle)
                    barLevels[i] += (target - barLevels[i]) * 0.30f
                    val h = (minH + barLevels[i] * (maxH - minH)).toInt()
                    val v = barViews[i]
                    val lp = v.layoutParams
                    if (lp.height != h) {
                        lp.height = h
                        v.layoutParams = lp
                    }
                }
            }
            start()
        }
    }

    /** Nível de voz (0..1) — chamado pelo serviço a cada frame. */
    fun setLevel(level: Float) {
        val l = level.coerceIn(0f, 1f)
        for (i in 0 until BAR_COUNT) {
            // Cada barra reage com uma fase/ganho diferente para parecer natural.
            val phase = i * 0.7f
            barTargets[i] = (l * (0.55f + 0.45f * kotlin.math.sin(phase + l * 6f))).coerceIn(0f, 1f)
        }
    }

    // ── transcrição / resposta ──────────────────────────────────────────────

    private fun showPartial(text: String) {
        if (phase != Phase.LISTENING) return
        transcript.text = text
        transcript.visibility = View.VISIBLE
    }

    private fun onFinalTranscript(text: String) {
        if (phase != Phase.LISTENING) return
        phase = Phase.TRANSITION
        transcript.text = text
        hint.visibility = View.GONE

        // Transição: as barras encolhem até sumir e a bolha do usuário aparece.
        val shrink = ValueAnimator.ofFloat(1f, 0f).apply {
            duration = 260
            addUpdateListener { a ->
                val f = a.animatedValue as Float
                bars.alpha = f
                bars.scaleY = 0.2f + 0.8f * f
                transcript.alpha = f
            }
            addListener(object : AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: Animator) {
                    bars.visibility = View.GONE
                    transcript.visibility = View.GONE
                    showBubble(text)
                }
            })
        }
        shrink.start()
    }

    private fun showBubble(text: String) {
        bubble.text = text
        bubble.visibility = View.VISIBLE
        bubble.alpha = 0f
        bubble.translationY = -24f
        bubble.animate().alpha(1f).translationY(0f).setDuration(220).start()
        phase = Phase.ANSWERING
    }

    private fun appendAnswer(delta: String) {
        if (phase == Phase.LISTENING) return
        if (answer.visibility != View.VISIBLE) {
            answer.visibility = View.VISIBLE
            answer.alpha = 0f
            answer.animate().alpha(1f).setDuration(180).start()
        }
        answer.text = (answer.text.toString() + delta)
    }

    private fun playAudio(pcm: ByteArray, sampleRate: Int) {
        // Barge-in: enquanto o TTS toca, o KWS volta a ouvir (com o AEC
        // cancelando o eco) para o usuário poder interromper falando.
        AvaVoiceService.setBargeIn(true)
        VoiceAudio.play(pcm, sampleRate)
    }

    private fun showError(message: String) {
        hint.visibility = View.VISIBLE
        hint.text = message
    }

    private fun finishSoon() {
        main.postDelayed({ if (!isFinishing) finish() }, 1200)
    }

    companion object {
        const val EXTRA_WAKE = "wake"
        const val EXTRA_DEBUG_TEXT = "debug_text"
        const val EXTRA_DEBUG_ANSWER = "debug_answer"
        private const val BAR_COUNT = 5
        private const val BAR_MIN_DP = 14
        private const val BAR_MAX_DP = 84

        fun launch(context: Context, wake: String) {
            val i = Intent(context, VoiceOverlayActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                putExtra(EXTRA_WAKE, wake)
            }
            context.startActivity(i)
        }
    }
}

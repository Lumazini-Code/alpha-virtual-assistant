package ai.alpha.mobile

import android.content.Context
import android.os.Handler
import android.os.Looper
import java.util.concurrent.CopyOnWriteArrayList

/**
 * Liga o [AvaVoiceService] ao [VoiceOverlayActivity] (Etapa 5).
 *
 * Quando a wake word dispara, abre o overlay e passa a alimentá-lo com o
 * nível de voz e os pedaços de PCM. Os pedaços que chegam ANTES de o overlay
 * criar a sessão ficam num buffer e são entregues assim que ela é ligada —
 * sem isso o começo do comando se perderia na corrida entre o serviço e a
 * activity.
 */
object VoiceCoordinator : AvaVoiceService.VoiceListener {

    private val main = Handler(Looper.getMainLooper())
    private var overlay: VoiceOverlayActivity? = null
    private var session: VoiceSession? = null
    private var appContext: Context? = null
    private val pending = CopyOnWriteArrayList<ShortArray>()

    fun install(context: Context) {
        appContext = context.applicationContext
        AvaVoiceService.listener = this
    }

    fun attach(activity: VoiceOverlayActivity) {
        overlay = activity
    }

    fun detach(activity: VoiceOverlayActivity) {
        if (overlay === activity) overlay = null
    }

    /** A activity criou a sessão de streaming; entrega o que estava esperando. */
    fun bindSession(s: VoiceSession?) {
        session = s
        if (s != null) {
            for (c in pending) s.feed(c)
            pending.clear()
        }
    }

    override fun onWake(word: String) {
        val ctx = appContext ?: return
        pending.clear()
        main.post {
            if (overlay == null) VoiceOverlayActivity.launch(ctx, word)
        }
    }

    override fun onLevel(level: Float) {
        main.post { overlay?.setLevel(level) }
    }

    override fun onChunk(chunk: ShortArray) {
        val s = session
        if (s != null) s.feed(chunk) else pending.add(chunk)
    }

    override fun onUtterance(pcm: ShortArray, wakeWord: String) {
        // Fim da frase: a sessão manda o último pedaço com X-Final=1 e dispara
        // o turno. Os pedaços já foram repassados por onChunk.
        session?.finish()
    }

    override fun onError(message: String) {
        // O overlay mostra o erro pela própria sessão.
    }
}

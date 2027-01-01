package ai.alpha.mobile

import org.json.JSONObject
import java.util.ArrayDeque

/**
 * Buffer em memória das notificações recentes (últimas N). O
 * NotificationListenerService alimenta; o bridge lê. Não persiste nada em
 * disco — reiniciar o app zera o buffer.
 */
object NotificationStore {
    private const val MAX = 100
    private val items = ArrayDeque<JSONObject>()

    @Synchronized
    fun add(app: String, title: String, text: String, postedAt: Long) {
        val obj = JSONObject()
            .put("app", app)
            .put("title", title)
            .put("text", text)
            .put("posted_at", postedAt)
        items.addFirst(obj)
        while (items.size > MAX) items.removeLast()
    }

    @Synchronized
    fun recent(limit: Int): List<JSONObject> = items.take(limit.coerceIn(1, MAX))
}

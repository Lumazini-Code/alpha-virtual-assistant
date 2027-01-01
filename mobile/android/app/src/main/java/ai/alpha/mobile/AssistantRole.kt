package ai.alpha.mobile

import android.app.Activity
import android.app.role.RoleManager
import android.content.Context
import android.os.Build

/**
 * Assistente padrão do Android (Etapa 6).
 *
 * O papel ROLE_ASSISTANT (API 29+) dá ao app o gesto de assistente do sistema
 * (segurar home / botão power) e o intent ACTION_ASSIST. Não dá escuta
 * contínua: hotword de terceiro é system-only — a wake word continua sendo o
 * foreground service da Etapa 4.
 */
object AssistantRole {
    const val REQUEST_CODE = 2001

    fun isDefault(context: Context): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        val rm = context.getSystemService(Context.ROLE_SERVICE) as? RoleManager ?: return false
        return rm.isRoleHeld(RoleManager.ROLE_ASSISTANT)
    }

    /** Abre o diálogo do sistema para o usuário escolher o Alpha. */
    fun request(activity: Activity): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        val rm = activity.getSystemService(Context.ROLE_SERVICE) as? RoleManager ?: return false
        if (rm.isRoleHeld(RoleManager.ROLE_ASSISTANT)) return false
        return try {
            val intent = rm.createRequestRoleIntent(RoleManager.ROLE_ASSISTANT)
            activity.startActivityForResult(intent, REQUEST_CODE)
            true
        } catch (_: Exception) {
            false
        }
    }
}

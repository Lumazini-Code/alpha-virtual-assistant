package ai.alpha.mobile

import android.content.Context
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey
import java.util.UUID

/**
 * Armazenamento seguro do pareamento: endereço do Alpha, token do dispositivo
 * e um app_instance_id aleatório por processo (o grant de shell é preso a ele,
 * então reiniciar o app invalida o desbloqueio).
 */
object Prefs {
    private const val FILE = "ava_device"
    private const val KEY_ADDR = "addr"
    private const val KEY_TOKEN = "token"
    private const val KEY_DEVICE = "device_id"

    private fun sp(context: Context) = EncryptedSharedPreferences.create(
        context,
        FILE,
        MasterKey.Builder(context).setKeyScheme(MasterKey.KeyScheme.AES256_GCM).build(),
        EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
        EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
    )

    fun address(context: Context): String = sp(context).getString(KEY_ADDR, "") ?: ""
    fun token(context: Context): String = sp(context).getString(KEY_TOKEN, "") ?: ""
    fun deviceId(context: Context): String = sp(context).getString(KEY_DEVICE, "") ?: ""

    fun save(context: Context, address: String, token: String, deviceId: String) {
        sp(context).edit()
            .putString(KEY_ADDR, address)
            .putString(KEY_TOKEN, token)
            .putString(KEY_DEVICE, deviceId)
            .apply()
    }

    fun clear(context: Context) {
        sp(context).edit().clear().apply()
    }

    /** Id aleatório por processo: reiniciar o app gera outro e invalida o grant. */
    val appInstanceId: String = UUID.randomUUID().toString()
}

package ai.alpha.mobile

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.location.LocationManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Build
import android.provider.Settings
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject

/**
 * Bridge nativo exposto à WebUI como window.AvaNative.
 *
 * Registrado com WebViewCompat.addWebMessageListener restrito à origem do
 * Alpha (nunca addJavascriptInterface). Cada método devolve JSON com
 * timestamp; métodos que dependem de permissão devolvem {error:"permission"}
 * quando ela não foi concedida — o app nunca pede permissão sozinho.
 */
class NativeBridge(private val activity: Context) {

    fun handle(method: String, args: JSONObject?): String {
        val out = try {
            when (method) {
                "device_info" -> deviceInfo()
                "battery" -> battery()
                "network" -> network()
                "location" -> location()
                "notifications_recent" -> notificationsRecent(args?.optInt("limit", 20) ?: 20)
                "permissions" -> permissions()
                "biometric" -> biometric()
                "pubkey" -> JSONObject().put("pubkey", BiometricKey.publicKeyB64())
                "voice_status" -> voiceStatus()
                "voice_start" -> voiceStart()
                "voice_stop" -> voiceStop()
                "assistant_status" -> JSONObject().put("default", AssistantRole.isDefault(activity))
                "assistant_request" -> JSONObject().put("requested", AssistantRole.request(activity as Activity))
                else -> JSONObject().put("error", "método desconhecido: $method")
            }
        } catch (e: Exception) {
            JSONObject().put("error", e.message ?: e.javaClass.simpleName)
        }
        out.put("ts", System.currentTimeMillis())
        return out.toString()
    }

    private fun deviceInfo(): JSONObject = JSONObject()
        .put("manufacturer", Build.MANUFACTURER)
        .put("model", Build.MODEL)
        .put("device", Build.DEVICE)
        .put("android", Build.VERSION.RELEASE)
        .put("sdk", Build.VERSION.SDK_INT)
        .put("app_instance_id", Prefs.appInstanceId)

    private fun battery(): JSONObject {
        val bm = activity.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        val intent = activity.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        return JSONObject().put("percent", pct).put("charging", charging)
    }

    private fun network(): JSONObject {
        val cm = activity.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork)
        val connected = caps != null
        val wifi = caps?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true
        val cellular = caps?.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) == true
        val vpn = caps?.hasTransport(NetworkCapabilities.TRANSPORT_VPN) == true
        return JSONObject()
            .put("connected", connected)
            .put("wifi", wifi)
            .put("cellular", cellular)
            .put("vpn", vpn)
    }

    private fun hasLocationPermission(): Boolean =
        ContextCompat.checkSelfPermission(activity, Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED ||
            ContextCompat.checkSelfPermission(activity, Manifest.permission.ACCESS_COARSE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED

    private fun location(): JSONObject {
        if (!hasLocationPermission()) {
            return JSONObject().put("error", "permission")
        }
        val lm = activity.getSystemService(Context.LOCATION_SERVICE) as LocationManager
        val providers = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)
        var best: android.location.Location? = null
        for (p in providers) {
            try {
                val loc = lm.getLastKnownLocation(p) ?: continue
                if (best == null || loc.time > best.time) best = loc
            } catch (_: SecurityException) {
                return JSONObject().put("error", "permission")
            } catch (_: Exception) {
            }
        }
        if (best == null) return JSONObject().put("error", "sem localização conhecida")
        return JSONObject()
            .put("lat", best.latitude)
            .put("lon", best.longitude)
            .put("accuracy", best.accuracy.toDouble())
            .put("time", best.time)
            .put("provider", best.provider)
    }

    private fun notificationsEnabled(): Boolean =
        Settings.Secure.getString(
            activity.contentResolver,
            "enabled_notification_listeners",
        )?.contains(activity.packageName) == true

    private fun notificationsRecent(limit: Int): JSONObject {
        if (!notificationsEnabled()) return JSONObject().put("error", "permission")
        val items = NotificationStore.recent(limit)
        val arr = JSONArray()
        for (n in items) arr.put(n)
        return JSONObject().put("items", arr)
    }

    private fun permissions(): JSONObject = JSONObject()
        .put("location", hasLocationPermission())
        .put("notifications", notificationsEnabled())
        .put(
            "post_notifications",
            Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
                ContextCompat.checkSelfPermission(activity, Manifest.permission.POST_NOTIFICATIONS) ==
                PackageManager.PERMISSION_GRANTED,
        )

    private fun biometric(): JSONObject {
        val can = androidx.biometric.BiometricManager.from(activity)
            .canAuthenticate(androidx.biometric.BiometricManager.Authenticators.BIOMETRIC_WEAK)
        return JSONObject()
            .put("available", can == androidx.biometric.BiometricManager.BIOMETRIC_SUCCESS)
            .put("code", can)
    }

    // ── voz no aparelho (Etapa 4) ──────────────────────────────────────────

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun voiceStatus(): JSONObject = JSONObject()
        .put("mic", hasMicPermission())
        .put("running", AvaVoiceService.isRunning)

    private fun voiceStart(): JSONObject {
        if (!hasMicPermission()) return JSONObject().put("error", "permission")
        return try {
            AvaVoiceService.start(activity)
            JSONObject().put("ok", true)
        } catch (e: Exception) {
            JSONObject().put("error", e.message ?: "falha ao iniciar a voz")
        }
    }

    private fun voiceStop(): JSONObject {
        return try {
            AvaVoiceService.stop(activity)
            JSONObject().put("ok", true)
        } catch (e: Exception) {
            JSONObject().put("error", e.message ?: "falha ao parar a voz")
        }
    }

    /** Pede a permissão de microfone (o app não pede sozinho). */
    fun requestMicPermission() {
        val act = activity as? Activity ?: return
        ActivityCompat.requestPermissions(
            act,
            arrayOf(Manifest.permission.RECORD_AUDIO),
            1002,
        )
    }

    /** Pede a permissão de localização (o app não pede sozinho). */
    fun requestLocationPermission() {
        val act = activity as? Activity ?: return
        ActivityCompat.requestPermissions(
            act,
            arrayOf(
                Manifest.permission.ACCESS_FINE_LOCATION,
                Manifest.permission.ACCESS_COARSE_LOCATION,
            ),
            1001,
        )
    }
}

package ai.alpha.mobile

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Serviço persistente do aparelho: mantém um SSE aberto em
 * /orch/device/stream e recebe comandos do orchestrator (notify,
 * request_location, request_battery). Sem FCM, sem Google.
 *
 * Roda em foreground (notificação permanente "Alpha conectada") porque o
 * Android mata serviço em background. Reconecta com backoff exponencial.
 */
class AvaLinkService : Service() {

    private val running = AtomicBoolean(false)
    private var thread: Thread? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        startForeground(NOTIF_ID, buildNotification())
        if (running.compareAndSet(false, true)) {
            thread = Thread { loop() }.also { it.isDaemon = true; it.start() }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        running.set(false)
        thread?.interrupt()
        thread = null
        super.onDestroy()
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (nm.getNotificationChannel(CHANNEL_LINK) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_LINK, "Alpha conectada", NotificationManager.IMPORTANCE_LOW)
            )
        }
        if (nm.getNotificationChannel(CHANNEL_ALPHA) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_ALPHA, "Alpha", NotificationManager.IMPORTANCE_DEFAULT)
            )
        }
    }

    private fun buildNotification(): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, AvaLinkService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return NotificationCompat.Builder(this, CHANNEL_LINK)
            .setContentTitle("Alpha conectada")
            .setContentText("Recebendo notificações do computador")
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setOngoing(true)
            .setContentIntent(open)
            .addAction(0, "Desconectar", stop)
            .build()
    }

    /** Loop de conexão: abre o SSE, lê linhas, reconecta com backoff. */
    private fun loop() {
        var backoff = 2000L
        while (running.get()) {
            try {
                val address = Prefs.address(this)
                val token = Prefs.token(this)
                if (address.isEmpty() || token.isEmpty()) {
                    Thread.sleep(5000)
                    continue
                }
                val conn = (URL("$address/orch/device/stream").openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 15000
                    readTimeout = 0            // SSE: sem timeout de leitura
                    setRequestProperty("Accept", "text/event-stream")
                    setRequestProperty("Authorization", "Bearer $token")
                }
                val status = conn.responseCode
                if (status != 200) {
                    conn.disconnect()
                    throw IllegalStateException("HTTP $status")
                }
                backoff = 2000L
                BufferedReader(InputStreamReader(conn.inputStream)).use { reader ->
                    var event = ""
                    var data = ""
                    while (running.get()) {
                        val line = reader.readLine() ?: break
                        when {
                            line.startsWith("event:") -> event = line.removePrefix("event:").trim()
                            line.startsWith("data:") -> data = line.removePrefix("data:").trim()
                            line.isEmpty() -> {
                                if (event.isNotEmpty()) handle(event, data)
                                event = ""
                                data = ""
                            }
                        }
                    }
                }
                conn.disconnect()
            } catch (e: Exception) {
                if (!running.get()) break
                try {
                    Thread.sleep(backoff)
                } catch (_: InterruptedException) {
                    break
                }
                backoff = (backoff * 2).coerceAtMost(60000L)
            }
        }
    }

    /** Allowlist de comandos: nada de execução arbitrária. */
    private fun handle(event: String, data: String) {
        val obj = try {
            JSONObject(data)
        } catch (_: Exception) {
            JSONObject()
        }
        when (event) {
            "notify" -> postNotification(
                obj.optString("title", "Alpha"),
                obj.optString("body", ""),
                obj.optString("tag", ""),
            )
            "request_location" -> pushTelemetry("location", collectLocation())
            "request_battery" -> pushTelemetry("battery", collectBattery())
            "request_notifications" -> pushTelemetry("notifications", collectNotifications())
        }
    }

    /** Envia a telemetria ao orchestrator (POST /orch/device/telemetry). */
    private fun pushTelemetry(kind: String, data: JSONObject) {
        if (data.length() == 0) return
        try {
            val address = Prefs.address(this)
            val token = Prefs.token(this)
            if (address.isEmpty() || token.isEmpty()) return
            val body = JSONObject()
                .put("kind", kind)
                .put("data", data)
                .toString()
            val conn = (URL("$address/orch/device/telemetry").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10000
                readTimeout = 10000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Authorization", "Bearer $token")
            }
            conn.outputStream.use { it.write(body.toByteArray()) }
            conn.responseCode
            conn.disconnect()
        } catch (_: Exception) {
        }
    }

    private fun collectLocation(): JSONObject {
        val bridge = NativeBridge(this)
        val raw = try {
            JSONObject(bridge.handle("location", null))
        } catch (_: Exception) {
            return JSONObject()
        }
        if (raw.has("error")) return JSONObject()
        return JSONObject()
            .put("lat", raw.optDouble("lat"))
            .put("lon", raw.optDouble("lon"))
            .put("accuracy", raw.optDouble("accuracy"))
            .put("provider", raw.optString("provider"))
            .put("time", raw.optLong("time"))
    }

    private fun collectBattery(): JSONObject {
        val bridge = NativeBridge(this)
        return try {
            val raw = JSONObject(bridge.handle("battery", null))
            JSONObject()
                .put("percent", raw.optInt("percent"))
                .put("charging", raw.optBoolean("charging"))
        } catch (_: Exception) {
            JSONObject()
        }
    }

    private fun collectNotifications(): JSONObject {
        val items = NotificationStore.recent(20)
        val arr = org.json.JSONArray()
        for (n in items) arr.put(n)
        return JSONObject().put("items", arr)
    }

    private fun postNotification(title: String, body: String, tag: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val n = NotificationCompat.Builder(this, CHANNEL_ALPHA)
            .setContentTitle(title)
            .setContentText(body)
            .setStyle(NotificationCompat.BigTextStyle().bigText(body))
            .setSmallIcon(android.R.drawable.stat_notify_chat)
            .setAutoCancel(true)
            .setContentIntent(open)
            .build()
        nm.notify(if (tag.isEmpty()) NOTIF_ALPHA else tag.hashCode(), n)
    }

    companion object {
        const val CHANNEL_LINK = "ava_link"
        const val CHANNEL_ALPHA = "ava_alpha"
        const val NOTIF_ID = 1001
        const val NOTIF_ALPHA = 1002
        const val ACTION_STOP = "ai.alpha.mobile.STOP_LINK"

        fun start(context: Context) {
            val i = Intent(context, AvaLinkService::class.java)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(i)
            } else {
                context.startService(i)
            }
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, AvaLinkService::class.java))
        }
    }
}

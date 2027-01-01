package ai.alpha.mobile

import android.content.Intent
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/** Tela de pareamento: endereço do Alpha + código de 6 dígitos gerado no desktop. */
class PairActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_pair)

        val addrField = findViewById<EditText>(R.id.pair_addr)
        val codeField = findViewById<EditText>(R.id.pair_code)
        val nameField = findViewById<EditText>(R.id.pair_name)
        val note = findViewById<TextView>(R.id.pair_note)
        val button = findViewById<Button>(R.id.pair_go)

        addrField.setText(Prefs.address(this))
        nameField.setText(android.os.Build.MODEL ?: "Celular")

        button.setOnClickListener {
            val addr = normalize(addrField.text.toString())
            val code = codeField.text.toString().trim()
            val name = nameField.text.toString().trim().ifEmpty { "Celular" }
            if (addr.isEmpty()) {
                note.text = "Informe o endereço do Alpha."
                return@setOnClickListener
            }
            if (code.length != 6) {
                note.text = "O código tem 6 dígitos."
                return@setOnClickListener
            }
            button.isEnabled = false
            note.text = "Pareando…"
            thread {
                try {
                    // Pubkey EC P-256 do Android Keystore: o Manager a usa para
                    // verificar a assinatura do desbloqueio por biometria.
                    val pubkey = try {
                        BiometricKey.publicKeyB64()
                    } catch (_: Exception) {
                        null
                    }
                    val body = JSONObject()
                        .put("code", code)
                        .put("device_name", name)
                        .apply { if (pubkey != null) put("pubkey", pubkey) }
                        .toString()
                    val conn = (URL("$addr/pair").openConnection() as HttpURLConnection).apply {
                        requestMethod = "POST"
                        connectTimeout = 15000
                        readTimeout = 15000
                        doOutput = true
                        setRequestProperty("Content-Type", "application/json")
                    }
                    conn.outputStream.use { it.write(body.toByteArray()) }
                    val status = conn.responseCode
                    val text = (if (status in 200..299) conn.inputStream else conn.errorStream)
                        ?.bufferedReader()?.use { it.readText() } ?: ""
                    if (status !in 200..299) {
                        throw IllegalStateException(JSONObject(text).optString("error", "HTTP $status"))
                    }
                    val json = JSONObject(text)
                    val token = json.getString("token")
                    val deviceId = json.getString("device_id")
                    Prefs.save(this, addr, token, deviceId)
                    runOnUiThread {
                        note.text = "Pareado."
                        startActivity(Intent(this, MainActivity::class.java))
                        finish()
                    }
                } catch (e: Exception) {
                    runOnUiThread {
                        button.isEnabled = true
                        note.text = "Falha: ${e.message}"
                    }
                }
            }
        }
    }

    private fun normalize(raw: String): String {
        var s = raw.trim()
        if (s.isEmpty()) return ""
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "https://$s"
        return s.trimEnd('/')
    }
}

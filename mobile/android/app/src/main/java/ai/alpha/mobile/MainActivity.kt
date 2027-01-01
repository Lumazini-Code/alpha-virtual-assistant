package ai.alpha.mobile

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.webkit.PermissionRequest
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.appcompat.app.AppCompatActivity
import androidx.biometric.BiometricManager
import androidx.biometric.BiometricPrompt
import androidx.core.content.ContextCompat
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import org.json.JSONObject

/**
 * Tela principal: WebView carregando a WebUI servida pelo Alpha.
 *
 * Carrega a URL remota (e não um HTML empacotado) para preservar o
 * same-origin: /orch, /memory e /mcpapi continuam funcionando sem CORS e o
 * Bearer é injetado pelo proxy no servidor.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var web: WebView
    private lateinit var bridge: NativeBridge
    private var origin: String = ""
    // File chooser do <input type=file>: sem WebChromeClient o WebView não
    // abre nada e o anexo nunca chega.
    private var fileCallback: ValueCallback<Array<Uri>>? = null

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val address = Prefs.address(this)
        val token = Prefs.token(this)
        if (address.isEmpty() || token.isEmpty()) {
            startActivity(Intent(this, PairActivity::class.java))
            finish()
            return
        }

        web = WebView(this)
        setContentView(web)
        bridge = NativeBridge(this)

        web.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = false
            // allowContentAccess PRECISA ficar true: o file chooser devolve
            // URIs content:// (DocumentsUI) e com o acesso a content desligado
            // o FileReader falha — o anexo era removido em silêncio e as
            // fotos nunca chegavam. A navegação continua restrita à origem do
            // Alpha (shouldOverrideUrlLoading), então não há exposição extra.
            allowContentAccess = true
            mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
            safeBrowsingEnabled = true
            mediaPlaybackRequiresUserGesture = false
            setSupportMultipleWindows(false)
            // Sem estes dois o WebView ignora o <meta viewport> e usa largura
            // de layout ~980px: o @media (max-width) nunca dispara e a página
            // sai no layout de desktop numa tela de celular.
            useWideViewPort = true
            loadWithOverviewMode = true
            textZoom = 100
        }
        if (!BuildConfig.DEBUG) {
            WebView.setWebContentsDebuggingEnabled(false)
        }

        val parsed = Uri.parse(address)
        origin = "${parsed.scheme}://${parsed.host}" + (if (parsed.port > 0) ":${parsed.port}" else "")

        web.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                val url = request.url
                val sameOrigin = url.scheme + "://" + url.host + (if (url.port > 0) ":${url.port}" else "")
                if (sameOrigin == origin) return false
                // Link externo abre no navegador do sistema, nunca na WebView.
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, url))
                } catch (_: Exception) {
                }
                return true
            }

            override fun onReceivedHttpError(
                view: WebView,
                request: WebResourceRequest,
                errorResponse: WebResourceResponse,
            ) {
                if (errorResponse.statusCode == 401 && request.isForMainFrame) {
                    Prefs.clear(this@MainActivity)
                    startActivity(Intent(this@MainActivity, PairActivity::class.java))
                    finish()
                }
            }
        }

        // Token e app_instance_id entram ANTES de qualquer script da página.
        // addDocumentStartJavaScript roda no início do documento (não há
        // addJavascriptInterface: nada de ponte JS exposta a frames).
        val bootstrap = "window.__AVA_APP_INSTANCE__='${Prefs.appInstanceId}';" +
            "try{const c=JSON.parse(localStorage.getItem('ava-web')||'{}');" +
            "c.token='$token';localStorage.setItem('ava-web',JSON.stringify(c));}catch(e){}"
        if (WebViewFeature.isFeatureSupported(WebViewFeature.DOCUMENT_START_SCRIPT)) {
            WebViewCompat.addDocumentStartJavaScript(web, bootstrap, setOf(origin))
        } else {
            web.evaluateJavascript(bootstrap, null)
        }

        web.webChromeClient = object : WebChromeClient() {
            // Cadastro de voz pela WebUI (recordPcm → getUserMedia): sem
            // onPermissionRequest o WebView nega o microfone em silêncio.
            override fun onPermissionRequest(request: PermissionRequest) {
                val wantsAudio = request.resources.contains(PermissionRequest.RESOURCE_AUDIO_CAPTURE)
                if (wantsAudio && ContextCompat.checkSelfPermission(
                        this@MainActivity, android.Manifest.permission.RECORD_AUDIO
                    ) == android.content.pm.PackageManager.PERMISSION_GRANTED
                ) {
                    request.grant(arrayOf(PermissionRequest.RESOURCE_AUDIO_CAPTURE))
                } else {
                    request.deny()
                }
            }

            override fun onShowFileChooser(
                view: WebView,
                callback: ValueCallback<Array<Uri>>,
                params: FileChooserParams,
            ): Boolean {
                fileCallback?.onReceiveValue(null)
                fileCallback = callback
                val intent = try {
                    params.createIntent()
                } catch (_: Exception) {
                    Intent(Intent.ACTION_GET_CONTENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = "*/*"
                    }
                }
                if (params.mode == FileChooserParams.MODE_OPEN_MULTIPLE) {
                    intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
                }
                return try {
                    @Suppress("DEPRECATION")
                    startActivityForResult(intent, FILE_CHOOSER_REQUEST)
                    true
                } catch (_: Exception) {
                    fileCallback = null
                    false
                }
            }
        }

        registerBridge()
        // Coordenador de voz: liga o serviço de wake word ao overlay.
        VoiceCoordinator.install(this)
        // Serviço persistente: SSE para receber notificações do computador.
        try {
            AvaLinkService.start(this)
        } catch (_: Exception) {
        }
        web.loadUrl(address)
    }

    /**
     * window.AvaNative: bridge restrito à origem do Alpha. O JS chama
     * AvaNative.postMessage(JSON.stringify({id, method, args})) e recebe a
     * resposta em window.__avaNativeReply(id, json).
     */
    private fun registerBridge() {
        if (!WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) return
        WebViewCompat.addWebMessageListener(
            web,
            "AvaNative",
            setOf(origin),
        ) { _, message, _, isMainFrame, replyProxy ->
            if (!isMainFrame) return@addWebMessageListener
            val payload = message.data ?: return@addWebMessageListener
            val req = try {
                JSONObject(payload)
            } catch (_: Exception) {
                return@addWebMessageListener
            }
            val id = req.optString("id")
            val method = req.optString("method")
            val args = req.optJSONObject("args")
            if (method == "unlockShell") {
                // Biometria: o prompt precisa da UI; a resposta volta por
                // replyProxy quando o usuário autentica (ou falha).
                val challengeId = args?.optString("challenge_id").orEmpty()
                val sessionId = args?.optString("session_id").orEmpty()
                runOnUiThread {
                    promptBiometric(challengeId, sessionId) { result ->
                        replyProxy.postMessage(
                            JSONObject().put("id", id).put("result", result).toString()
                        )
                    }
                }
                return@addWebMessageListener
            }
            if (method == "requestLocationPermission") {
                runOnUiThread { bridge.requestLocationPermission() }
                replyProxy.postMessage(
                    JSONObject().put("id", id).put("result", JSONObject().put("ok", true)).toString()
                )
                return@addWebMessageListener
            }
            val result = JSONObject(bridge.handle(method, args))
            replyProxy.postMessage(
                JSONObject().put("id", id).put("result", result).toString()
            )
        }
    }

    /**
     * Pede a prova do usuário e assina "challenge_id:session_id".
     *
     * Aceita biometria fraca OU o PIN/padrão/senha do aparelho
     * (DEVICE_CREDENTIAL): em aparelho sem digital cadastrada o prompt de
     * biometria forte simplesmente não abre. A chave do Keystore não é presa
     * ao sensor — quem exige a prova é este prompt.
     */
    private fun promptBiometric(challengeId: String, sessionId: String, done: (JSONObject) -> Unit) {
        val allowed = BiometricManager.Authenticators.BIOMETRIC_WEAK or
            BiometricManager.Authenticators.DEVICE_CREDENTIAL
        val can = BiometricManager.from(this).canAuthenticate(allowed)
        if (can != BiometricManager.BIOMETRIC_SUCCESS) {
            done(JSONObject().put("error", "biometria/PIN indisponível (código $can)"))
            return
        }
        val prompt = BiometricPrompt(
            this,
            ContextCompat.getMainExecutor(this),
            object : BiometricPrompt.AuthenticationCallback() {
                override fun onAuthenticationSucceeded(result: BiometricPrompt.AuthenticationResult) {
                    try {
                        val b64 = BiometricKey.sign("$challengeId:$sessionId")
                        done(JSONObject().put("signature", b64))
                    } catch (e: Exception) {
                        done(JSONObject().put("error", "assinatura: ${e.message}"))
                    }
                }

                override fun onAuthenticationError(code: Int, msg: CharSequence) {
                    done(JSONObject().put("error", msg.toString()))
                }

                override fun onAuthenticationFailed() {
                    // O prompt continua aberto; nada a fazer aqui.
                }
            },
        )
        val info = BiometricPrompt.PromptInfo.Builder()
            .setTitle("Desbloquear execução no computador")
            .setSubtitle("Confirme sua identidade para liberar shell e tools MCP")
            .setAllowedAuthenticators(allowed)
            .build()
        prompt.authenticate(info)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        if (requestCode == FILE_CHOOSER_REQUEST) {
            val cb = fileCallback
            fileCallback = null
            if (cb == null) {
                super.onActivityResult(requestCode, resultCode, data)
                return
            }
            val uris: Array<Uri>? = when {
                resultCode != RESULT_OK || data == null -> null
                data.clipData != null -> {
                    val clip = data.clipData!!
                    Array(clip.itemCount) { clip.getItemAt(it).uri }
                }
                data.data != null -> arrayOf(data.data!!)
                else -> null
            }
            cb.onReceiveValue(uris)
            return
        }
        super.onActivityResult(requestCode, resultCode, data)
    }

    override fun onBackPressed() {
        if (::web.isInitialized && web.canGoBack()) web.goBack() else super.onBackPressed()
    }

    companion object {
        private const val FILE_CHOOSER_REQUEST = 2001
    }
}

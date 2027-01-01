package ai.alpha.mobile

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.PrivateKey
import java.security.Signature
import java.security.spec.ECGenParameterSpec

/**
 * Chave EC P-256 no Android Keystore para o desbloqueio de shell.
 *
 * A chave NÃO é presa à biometria (setUserAuthenticationRequired=false): em
 * aparelho sem biometria forte (ou sem digital cadastrada) uma chave presa ao
 * sensor não assina nada e o desbloqueio morre. Quem exige a prova é o
 * BiometricPrompt no MainActivity — biometria fraca ou o PIN/padrão do
 * aparelho — e só depois dele a chave assina "challenge_id:session_id".
 *
 * A pubkey vai para o Manager no /pair e é usada para verificar a assinatura.
 */
object BiometricKey {
    private const val ALIAS = "ava_shell_key_v2"
    private const val PROVIDER = "AndroidKeyStore"

    fun ensureKey(): ByteArray {
        val ks = KeyStore.getInstance(PROVIDER).apply { load(null) }
        if (!ks.containsAlias(ALIAS)) {
            val gen = KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, PROVIDER)
            val spec = KeyGenParameterSpec.Builder(
                ALIAS,
                KeyProperties.PURPOSE_SIGN or KeyProperties.PURPOSE_VERIFY,
            )
                .setAlgorithmParameterSpec(ECGenParameterSpec("secp256r1"))
                .setDigests(KeyProperties.DIGEST_SHA256)
                .build()
            gen.initialize(spec)
            gen.generateKeyPair()
        }
        val cert = ks.getCertificate(ALIAS)
        // SEC1 uncompressed (0x04 || X || Y) — formato que o p256 do Rust lê.
        val der = cert.publicKey.encoded
        val tail = der.copyOfRange(der.size - 65, der.size)
        return if (tail[0] == 0x04.toByte()) tail else der
    }

    fun publicKeyB64(): String =
        Base64.encodeToString(ensureKey(), Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)

    fun sign(message: String): String {
        // Garante que a chave existe: getKey() devolve null (e o cast estoura
        // "null cannot be cast to non-null type PrivateKey") se o pareamento
        // aconteceu antes de a chave ser gerada.
        ensureKey()
        val ks = KeyStore.getInstance(PROVIDER).apply { load(null) }
        val key = ks.getKey(ALIAS, null) as? PrivateKey
            ?: throw IllegalStateException("chave do Keystore ausente")
        val sig = Signature.getInstance("SHA256withECDSA").apply {
            initSign(key)
            update(message.toByteArray(Charsets.UTF_8))
        }
        return Base64.encodeToString(sig.sign(), Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)
    }
}

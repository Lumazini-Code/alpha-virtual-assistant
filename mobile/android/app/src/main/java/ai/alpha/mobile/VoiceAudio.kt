package ai.alpha.mobile

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Base64
import android.util.Log

/**
 * Reprodução do áudio da resposta (PCM s16le mono, 44,1 kHz) que chega pelo
 * SSE do orchestrator. Um AudioTrack persistente por sessão de fala; os
 * pedaços são escritos em ordem.
 */
object VoiceAudio {
    private const val TAG = "AvaVoiceAudio"

    private var track: AudioTrack? = null
    private var rate = 44100

    @Synchronized
    fun play(pcm: ByteArray, sampleRate: Int) {
        if (pcm.isEmpty()) return
        try {
            if (track == null || rate != sampleRate) {
                release()
                rate = sampleRate
                val minBuf = AudioTrack.getMinBufferSize(
                    sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
                )
                track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_ASSISTANT)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(sampleRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(maxOf(minBuf, 8192))
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build()
                track?.play()
            }
            track?.write(pcm, 0, pcm.size)
        } catch (e: Exception) {
            Log.w(TAG, "falha ao tocar áudio: ${e.message}")
        }
    }

    @Synchronized
    fun release() {
        try { track?.stop() } catch (_: Exception) {}
        try { track?.release() } catch (_: Exception) {}
        track = null
    }

    /** Decodifica o base64 do evento `audio` do SSE. */
    fun decodeB64(b64: String): ByteArray =
        try { Base64.decode(b64, Base64.DEFAULT) } catch (_: Exception) { ByteArray(0) }
}

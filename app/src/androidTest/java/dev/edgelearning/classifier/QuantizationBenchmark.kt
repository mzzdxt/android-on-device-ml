package dev.edgelearning.classifier

import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject

internal fun runQuantizationBenchmark(context: Context, allowEmulator: Boolean): JSONObject {
    val isEmulator = listOf(Build.FINGERPRINT, Build.MODEL, Build.HARDWARE, Build.PRODUCT).any {
        it.contains("generic") || it.contains("sdk_gphone") || it.contains("ranchu") || it.contains("goldfish")
    }
    check(!isEmulator || allowEmulator) {
        "Use a physical phone for performance measurements. allow_emulator only verifies the measurement path."
    }
    val photo = context.assets.open("flowers-daisy.png").use { BitmapFactory.decodeStream(it) }
    val input = photo.toModelRgb(ClassifierModel.FLOWERS.imageSize).normalizeModelInput()
    photo.recycle()
    val power = context.getSystemService(PowerManager::class.java)
    val rounds = JSONArray()
    val sequence = listOf(ClassifierModel.FLOWERS, ClassifierModel.FLOWERS_INT8)
    // Alternate order to reduce bias from the first model to run.
    repeat(3) { round ->
        val models = if (round % 2 == 0) sequence else sequence.asReversed()
        for (model in models) {
            val thermalStart = if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else -1
            val started = SystemClock.elapsedRealtimeNanos()
            LiteRtModelSession.open(context.assets, model).use { engine ->
                val opened = SystemClock.elapsedRealtimeNanos()
                val firstScores = engine.scores(input)
                val firstResult = SystemClock.elapsedRealtimeNanos()
                check(firstScores.size == 3 && firstScores.all { it.isFinite() })
                repeat(10) { engine.scores(input) }
                val timings = JSONArray()
                repeat(60) {
                    val start = SystemClock.elapsedRealtimeNanos()
                    engine.scores(input)
                    timings.put(ms(SystemClock.elapsedRealtimeNanos() - start))
                }
                rounds.put(JSONObject().apply {
                    put("pair", round + 1)
                    put("model", model.fileName)
                    put("session_init_ms", ms(opened - started))
                    put("first_inference_ms", ms(firstResult - opened))
                    put("warm_inference_ms", timings)
                    put("thermal_start", thermalStart)
                    put("thermal_end", if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else -1)
                })
            }
        }
    }
    return JSONObject().apply {
        put("device", Build.MODEL)
        put("sdk", Build.VERSION.SDK_INT)
        put("abi", Build.SUPPORTED_ABIS.first())
        put("emulator", isEmulator)
        put("backend", "LiteRT 2.3.0 CPU")
        put("rounds", rounds)
    }
}

private fun ms(nanoseconds: Long): Double = nanoseconds / 1_000_000.0

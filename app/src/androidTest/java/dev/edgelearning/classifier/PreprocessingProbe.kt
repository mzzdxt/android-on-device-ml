package dev.edgelearning.classifier

import android.app.Activity
import android.app.Instrumentation
import android.graphics.BitmapFactory
import android.os.Bundle
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PreprocessingProbe : Instrumentation() {
    private var mode: String? = null
    private var allowEmulator = false

    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        mode = arguments?.getString("model")
        allowEmulator = arguments?.getString("allow_emulator") == "true"
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val code = try {
            val assets = targetContext.assets
            val message = if (mode == "benchmark") {
                runQuantizationBenchmark(targetContext, allowEmulator).toString()
            } else if (mode == "flowers") {
                val config = ClassifierModel.FLOWERS
                val classifier = LiteRtClassifier(assets, config)
                assets.open(config.labelsFile).bufferedReader().use { it.readLines() }.joinToString("\n") { label ->
                    val image = assets.open("flowers-$label.png").use { BitmapFactory.decodeStream(it) }
                    val predictions = classifier.classify(image)
                    val scores = predictions.sortedBy { it.classIndex }.joinToString(",") { it.score.toString() }
                    val ranking = predictions.joinToString(",") { it.label }
                    "$label: $scores\nrank $label: $ranking"
                }
            } else {
                val rgb = assets.open("labrador.jpg").use { BitmapFactory.decodeStream(it) }
                    .toModelRgb(ClassifierModel.IMAGENET.imageSize)
                val input = rgb.normalizeModelInput()
                val output = LiteRtClassifier(assets).scores(input)
                val directory = File(targetContext.filesDir, "preprocessing-probe")
                directory.mkdirs()
                File(directory, "resize-rgb.bin").writeBytes(rgb)
                File(directory, "input-f32le.bin").writeFloats(input)
                File(directory, "output-f32le.bin").writeFloats(output)
                "Captured RGB pixels, input tensor, and output tensor."
            }
            result.putString("stream", "\n$message\n")
            Activity.RESULT_OK
        } catch (error: Exception) {
            result.putString("stream", "\n${error.stackTraceToString()}\n")
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }

    private fun File.writeFloats(values: FloatArray) {
        val buffer = ByteBuffer.allocate(values.size * Float.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        buffer.asFloatBuffer().put(values)
        writeBytes(buffer.array())
    }
}

package dev.edgelearning.classifier

import android.content.res.AssetManager
import android.graphics.Bitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment

private const val MODEL_NAME = "efficientnet_lite0.tflite"
private const val IMAGE_SIZE = 224
private const val CHANNEL_MEAN = 127.5f
private const val CHANNEL_STD = 127.5f

data class Prediction(val classIndex: Int, val label: String, val score: Float)

class LiteRtClassifier(private val assets: AssetManager) {
    fun classify(image: Bitmap): List<Prediction> {
        val input = image.toModelInput()
        val labels = assets.open("labels.txt").bufferedReader().use { it.readLines() }

        val scores = Environment.create().use { environment ->
            CompiledModel.create(
                assets,
                MODEL_NAME,
                CompiledModel.Options(Accelerator.CPU),
                environment,
            ).use { model ->
                val inputs = model.createInputBuffers()
                try {
                    val outputs = model.createOutputBuffers()
                    try {
                        inputs.single().writeFloat(input)
                        model.run(inputs, outputs)
                        outputs.single().readFloat()
                    } finally {
                        outputs.forEach { it.close() }
                    }
                } finally {
                    inputs.forEach { it.close() }
                }
            }
        }

        check(scores.size == labels.size) { "类别分数和标签数量不一致。" }
        check(scores.all { it.isFinite() }) { "模型返回了无效分数。" }

        return scores.indices
            .sortedByDescending { scores[it] }
            .take(3)
            .map { index -> Prediction(index, labels[index], scores[index]) }
    }

    private fun Bitmap.toModelInput(): FloatArray {
        val resized = Bitmap.createScaledBitmap(this, IMAGE_SIZE, IMAGE_SIZE, true)
        val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)
        resized.getPixels(pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)
        if (resized !== this) resized.recycle()

        val input = FloatArray(pixels.size * 3)
        for ((index, pixel) in pixels.withIndex()) {
            val offset = index * 3
            input[offset] = normalize(pixel shr 16 and 0xff)
            input[offset + 1] = normalize(pixel shr 8 and 0xff)
            input[offset + 2] = normalize(pixel and 0xff)
        }
        return input
    }

    private fun normalize(channel: Int): Float = (channel - CHANNEL_MEAN) / CHANNEL_STD
}

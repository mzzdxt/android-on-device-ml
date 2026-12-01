package dev.edgelearning.classifier

import android.content.res.AssetManager
import android.graphics.Bitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import dev.edgelearning.core.ClassificationEngine
import dev.edgelearning.core.ImageClassifier
import dev.edgelearning.core.Prediction

private const val CHANNEL_MEAN = 127.5f
private const val CHANNEL_STD = 127.5f

internal enum class ClassifierModel(val fileName: String, val labelsFile: String, val imageSize: Int) {
    IMAGENET("efficientnet_lite0.tflite", "labels.txt", 224),
    FLOWERS("flowers.tflite", "flowers-labels.txt", 96),
    FLOWERS_INT8("flowers-int8.tflite", "flowers-labels.txt", 96),
}

internal class LiteRtClassifier(
    private val assets: AssetManager,
    private val config: ClassifierModel = ClassifierModel.IMAGENET,
) : ClassificationEngine {
    fun classify(image: Bitmap): List<Prediction> {
        val labels = config.readLabels(assets)
        return ImageClassifier(this, labels).classify(
            image.toModelRgb(config.imageSize).normalizeModelInput(),
        )
    }

    override fun scores(input: FloatArray): FloatArray =
        LiteRtModelSession.open(assets, config).use { it.scores(input) }
}

internal fun ClassifierModel.readLabels(assets: AssetManager): List<String> =
    assets.open(labelsFile).bufferedReader().use { it.readLines() }

internal class LiteRtModelSession private constructor(
    private val config: ClassifierModel,
    private val environment: Environment,
    private val model: CompiledModel,
    private val inputs: List<TensorBuffer>,
    private val outputs: List<TensorBuffer>,
) : ClassificationEngine, AutoCloseable {
    override fun scores(input: FloatArray): FloatArray {
        require(input.size == config.imageSize * config.imageSize * 3)
        inputs.single().writeFloat(input)
        model.run(inputs, outputs)
        return outputs.single().readFloat()
    }

    override fun close() {
        outputs.forEach { it.close() }
        inputs.forEach { it.close() }
        model.close()
        environment.close()
    }

    companion object {
        fun open(assets: AssetManager, config: ClassifierModel): LiteRtModelSession {
            val environment = Environment.create()
            var model: CompiledModel? = null
            var inputs: List<TensorBuffer> = emptyList()
            try {
                model = CompiledModel.create(
                    assets,
                    config.fileName,
                    CompiledModel.Options(Accelerator.CPU),
                    environment,
                )
                inputs = model.createInputBuffers()
                return LiteRtModelSession(config, environment, model, inputs, model.createOutputBuffers())
            } catch (error: Throwable) {
                inputs.forEach { it.close() }
                model?.close()
                environment.close()
                throw error
            }
        }
    }
}

internal fun Bitmap.toModelRgb(size: Int): ByteArray {
    val resized = Bitmap.createScaledBitmap(this, size, size, true)
    val pixels = IntArray(size * size)
    resized.getPixels(pixels, 0, size, 0, 0, size, size)
    if (resized !== this) resized.recycle()

    val rgb = ByteArray(pixels.size * 3)
    for ((index, pixel) in pixels.withIndex()) {
        val offset = index * 3
        rgb[offset] = (pixel shr 16).toByte()
        rgb[offset + 1] = (pixel shr 8).toByte()
        rgb[offset + 2] = pixel.toByte()
    }
    return rgb
}

internal fun ByteArray.normalizeModelInput(): FloatArray = FloatArray(size) { index ->
    val channel = this[index].toInt() and 0xff
    (channel - CHANNEL_MEAN) / CHANNEL_STD
}

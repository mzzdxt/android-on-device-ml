package dev.edgelearning.classifier

import android.app.Activity
import android.app.Instrumentation
import android.graphics.BitmapFactory
import android.os.Bundle
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PreprocessingProbe : Instrumentation() {
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val code = try {
            val assets = targetContext.assets
            val rgb = assets.open("labrador.jpg").use { BitmapFactory.decodeStream(it) }.toModelRgb()
            val input = rgb.normalizeModelInput()
            val output = LiteRtClassifier(assets).scores(input)
            val directory = File(targetContext.filesDir, "preprocessing-probe")
            directory.mkdirs()
            File(directory, "resize-rgb.bin").writeBytes(rgb)
            File(directory, "input-f32le.bin").writeFloats(input)
            File(directory, "output-f32le.bin").writeFloats(output)
            result.putString("stream", "\nCaptured RGB pixels, input tensor, and output tensor.\n")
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

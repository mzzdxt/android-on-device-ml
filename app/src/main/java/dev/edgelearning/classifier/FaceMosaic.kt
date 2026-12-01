package dev.edgelearning.classifier

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlin.math.ceil
import kotlin.math.floor

internal data class MaskedFrame(val timeMs: Int, val bitmap: Bitmap, val boxes: List<Rect>)

internal class FaceMosaic : AutoCloseable {
    private val detector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.1f)
            .build(),
    )

    fun mask(source: Bitmap, timeMs: Int): MaskedFrame {
        val edge = maxOf(source.width, source.height)
        val detectorImage = if (edge <= 480) source else Bitmap.createScaledBitmap(
            source,
            (source.width.toLong() * 480 / edge).toInt().coerceAtLeast(1),
            (source.height.toLong() * 480 / edge).toInt().coerceAtLeast(1),
            true,
        )
        val boxes = try {
            val faces = Tasks.await(detector.process(InputImage.fromBitmap(detectorImage, 0)))
            val scaleX = source.width.toDouble() / detectorImage.width
            val scaleY = source.height.toDouble() / detectorImage.height
            faces.map { face -> remap(face.boundingBox, source.width, source.height, scaleX, scaleY) }
                .filterNot { it.isEmpty }
        } finally {
            if (detectorImage !== source) detectorImage.recycle()
        }

        val result = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(result)
        val paint = Paint().apply { isFilterBitmap = false }
        for (box in boxes) {
            val region = Bitmap.createBitmap(source, box.left, box.top, box.width(), box.height())
            val tiny = Bitmap.createScaledBitmap(region, 6, 6, false)
            canvas.drawBitmap(tiny, null, box, paint)
            if (tiny !== region) tiny.recycle()
            if (region !== source) region.recycle()
        }
        return MaskedFrame(timeMs, result, boxes)
    }

    override fun close() {
        detector.close()
    }

    private fun remap(box: Rect, width: Int, height: Int, sx: Double, sy: Double): Rect {
        val padX = box.width() / 8.0
        val padY = box.height() / 8.0
        return Rect(
            floor((box.left - padX) * sx).toInt().coerceIn(0, width),
            floor((box.top - padY) * sy).toInt().coerceIn(0, height),
            ceil((box.right + padX) * sx).toInt().coerceIn(0, width),
            ceil((box.bottom + padY) * sy).toInt().coerceIn(0, height),
        )
    }
}

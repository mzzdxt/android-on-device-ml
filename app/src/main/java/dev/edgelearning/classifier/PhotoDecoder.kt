package dev.edgelearning.classifier

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import androidx.exifinterface.media.ExifInterface
import java.io.IOException

private const val MAX_PHOTO_EDGE = 1600

internal fun ContentResolver.decodePhoto(uri: Uri): Bitmap {
    if (Build.VERSION.SDK_INT >= 28) {
        return ImageDecoder.decodeBitmap(ImageDecoder.createSource(this, uri)) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
            val edge = maxOf(info.size.width, info.size.height)
            if (edge > MAX_PHOTO_EDGE) {
                decoder.setTargetSize(
                    (info.size.width.toLong() * MAX_PHOTO_EDGE / edge).coerceAtLeast(1).toInt(),
                    (info.size.height.toLong() * MAX_PHOTO_EDGE / edge).coerceAtLeast(1).toInt(),
                )
            }
        }
    }

    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
    val edge = maxOf(options.outWidth, options.outHeight)
    require(edge > 0) { "图片尺寸无效。" }
    options.inJustDecodeBounds = false
    options.inSampleSize = 1
    while (edge / options.inSampleSize > MAX_PHOTO_EDGE) options.inSampleSize *= 2
    options.inPreferredConfig = Bitmap.Config.ARGB_8888
    val bitmap = requireNotNull(openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) })
    val exif = try {
        openInputStream(uri)?.use { ExifInterface(it) }
    } catch (_: IOException) {
        null
    }
    if (exif == null) return bitmap
    val transform = Matrix().apply {
        if (exif.isFlipped) setScale(-1f, 1f)
        postRotate(exif.rotationDegrees.toFloat())
    }
    if (transform.isIdentity) return bitmap
    return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, transform, true).also {
        if (it !== bitmap) bitmap.recycle()
    }
}

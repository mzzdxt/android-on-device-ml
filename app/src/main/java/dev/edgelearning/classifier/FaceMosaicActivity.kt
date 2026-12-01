package dev.edgelearning.classifier

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.CheckBox
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import java.util.concurrent.Executors

class FaceMosaicActivity : ComponentActivity() {
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var fineSampling: CheckBox
    private lateinit var preview: ImageView
    private lateinit var status: TextView
    private lateinit var next: Button
    private val buttons = mutableListOf<Button>()
    private var images: List<MaskedFrame> = emptyList()
    private var position = 0

    private val pickPhoto = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) runExperiment("photo") { mosaic, _ ->
            listOf(maskPhoto(mosaic, contentResolver.decodePhoto(uri), 0))
        }
    }
    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) runExperiment("video") { mosaic, interval ->
            readVideo(mosaic, interval) { setDataSource(this@FaceMosaicActivity, uri) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        preview = ImageView(this).apply { scaleType = ImageView.ScaleType.FIT_CENTER }
        status = TextView(this).apply { setText(R.string.mosaic_prompt) }
        fineSampling = CheckBox(this).apply { setText(R.string.mosaic_fine_sampling) }
        next = Button(this).apply {
            setText(R.string.mosaic_next_frame)
            isEnabled = false
            setOnClickListener {
                position = (position + 1) % images.size
                showFrame()
            }
        }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16, 16, 16, 16)
            addView(preview, LinearLayout.LayoutParams(-1, 0, 1f))
            addView(status)
            addView(fineSampling)
            addButton(R.string.pick_photo) { pickPhoto.launch("image/*") }
            addButton(R.string.mosaic_choose_video) { pickVideo.launch("video/*") }
            val availableAssets = assets.list("").orEmpty()
            if ("face-demo.png" in availableAssets) addButton(R.string.mosaic_sample_photo) {
                runExperiment("sample_photo") { mosaic, _ ->
                    val image = assets.open("face-demo.png").use { BitmapFactory.decodeStream(it) }
                    listOf(maskPhoto(mosaic, image, 0))
                }
            }
            if ("face-demo.mp4" in availableAssets) addButton(R.string.mosaic_sample_video) {
                runExperiment("sample_video") { mosaic, interval ->
                    readVideo(mosaic, interval) {
                        assets.openFd("face-demo.mp4").use { setDataSource(it.fileDescriptor, it.startOffset, it.length) }
                    }
                }
            }
            addView(next)
        }
        setContentView(content)
    }

    private fun LinearLayout.addButton(label: Int, onClick: () -> Unit) {
        addView(Button(this@FaceMosaicActivity).apply {
            setText(label)
            setOnClickListener { onClick() }
            buttons.add(this)
        })
    }

    private fun runExperiment(source: String, operation: (FaceMosaic, Int) -> List<MaskedFrame>) {
        buttons.forEach { it.isEnabled = false }
        next.isEnabled = false
        fineSampling.isEnabled = false
        val sampleInterval = if (fineSampling.isChecked) 125 else 500
        status.setText(R.string.mosaic_processing)
        worker.execute {
            val masked = try {
                FaceMosaic().use { operation(it, sampleInterval) }
            } catch (error: Exception) {
                Log.e(TAG, "Mosaic preview failed", error)
                null
            }
            masked?.forEach { frame ->
                Log.i(TAG, "source=$source step_ms=$sampleInterval time_ms=${frame.timeMs} faces=${frame.boxes.size} boxes=${frame.boxes}")
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                buttons.forEach { it.isEnabled = true }
                fineSampling.isEnabled = true
                if (masked.isNullOrEmpty()) {
                    status.setText(R.string.mosaic_failed)
                } else {
                    images = masked
                    position = 0
                    showFrame()
                }
                next.isEnabled = images.size > 1
            }
        }
    }

    private fun readVideo(
        mosaic: FaceMosaic,
        intervalMs: Int,
        open: MediaMetadataRetriever.() -> Unit,
    ): List<MaskedFrame> {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.open()
            val length = requireNotNull(retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION))
                .toInt().coerceAtMost(2000)
            val width = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toInt() ?: 640
            val height = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toInt() ?: 480
            val edge = maxOf(width, height).coerceAtLeast(640)
            val targetWidth = (width.toLong() * 640 / edge).toInt().coerceAtLeast(1)
            val targetHeight = (height.toLong() * 640 / edge).toInt().coerceAtLeast(1)
            return (0 until length step intervalMs).map { time ->
                val image = if (Build.VERSION.SDK_INT >= 27) {
                    retriever.getScaledFrameAtTime(time * 1000L, MediaMetadataRetriever.OPTION_CLOSEST, targetWidth, targetHeight)
                } else {
                    retriever.getFrameAtTime(time * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                }
                maskPhoto(mosaic, requireNotNull(image), time)
            }
        } finally {
            retriever.release()
        }
    }

    private fun maskPhoto(mosaic: FaceMosaic, photo: Bitmap, time: Int): MaskedFrame {
        val edge = maxOf(photo.width, photo.height)
        val resized = if (edge <= 640) photo else Bitmap.createScaledBitmap(
            photo,
            (photo.width.toLong() * 640 / edge).toInt().coerceAtLeast(1),
            (photo.height.toLong() * 640 / edge).toInt().coerceAtLeast(1),
            true,
        )
        return try {
            mosaic.mask(resized, time)
        } finally {
            if (resized !== photo) resized.recycle()
            photo.recycle()
        }
    }

    private fun showFrame() {
        val frame = images[position]
        preview.setImageBitmap(frame.bitmap)
        val number = position + 1
        status.text = getString(R.string.mosaic_result, frame.timeMs, frame.boxes.size, number, images.size)
    }

    override fun onDestroy() {
        worker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "FaceMosaicLab"
    }
}

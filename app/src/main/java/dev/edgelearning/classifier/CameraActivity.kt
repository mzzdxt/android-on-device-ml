package dev.edgelearning.classifier

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import dev.edgelearning.core.topPredictions
import java.util.concurrent.Executors

class CameraActivity : ComponentActivity() {
    private val analyzerExecutor = Executors.newSingleThreadExecutor()
    private lateinit var preview: PreviewView
    private lateinit var output: TextView
    private var analysis: ImageAnalysis? = null
    private var model: LiteRtModelSession? = null // Accessed by analyzerExecutor.
    private val configModel = ClassifierModel.IMAGENET
    private val labels by lazy { configModel.readLabels(assets) }
    @Volatile private var delayAnalysis = false
    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else output.setText(R.string.camera_permission_required)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        preview = PreviewView(this).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE }
        output = TextView(this).apply {
            setText(R.string.camera_starting)
            textSize = 16f
        }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16, 16, 16, 16)
            addView(preview, LinearLayout.LayoutParams(-1, 0, 1f))
            addView(CheckBox(this@CameraActivity).apply {
                setText(R.string.camera_experiment)
                setOnCheckedChangeListener { _, checked -> delayAnalysis = checked }
            })
            addView(output)
        }
        setContentView(content)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (isDestroyed) return@addListener
            try {
                val provider = providerFuture.get()
                val camera = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) {
                    CameraSelector.DEFAULT_BACK_CAMERA
                } else {
                    CameraSelector.DEFAULT_FRONT_CAMERA
                }
                val stream = Preview.Builder().build().apply { setSurfaceProvider(preview.surfaceProvider) }
                val selector = ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER),
                    ).build()
                val frames = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setResolutionSelector(selector)
                    .build()
                provider.bindToLifecycle(this, camera, stream, frames)
                analysis = frames
                frames.setAnalyzer(analyzerExecutor, ::analyze)
            } catch (error: Exception) {
                reportFailure(error)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(image: ImageProxy) {
        val started = SystemClock.elapsedRealtimeNanos()
        val slow = delayAnalysis
        try {
            image.use {
                val timestamp = image.imageInfo.timestamp
                val rotation = image.imageInfo.rotationDegrees
                val dimensions = "${image.width}x${image.height}"
                val pixels = image.toBitmap()
                val normalized = try {
                    val transform = Matrix().apply { postRotate(rotation.toFloat()) }
                    val upright = if (rotation == 0) pixels else
                        Bitmap.createBitmap(pixels, 0, 0, pixels.width, pixels.height, transform, true)
                    try {
                        upright.toModelRgb(configModel.imageSize).normalizeModelInput()
                    } finally {
                        if (upright !== pixels) upright.recycle()
                    }
                } finally {
                    pixels.recycle()
                }
                val prepared = SystemClock.elapsedRealtimeNanos()
                val engine = model ?: LiteRtModelSession.open(assets, configModel).also { model = it }
                val inferenceStart = SystemClock.elapsedRealtimeNanos()
                val scores = engine.scores(normalized)
                val inferred = SystemClock.elapsedRealtimeNanos()
                val prediction = topPredictions(scores, labels, 1).single().label
                if (slow) Thread.sleep(120)

                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    val ui = SystemClock.elapsedRealtimeNanos()
                    val elapsed = ms(ui - started)
                    output.text = getString(R.string.camera_frame_result, prediction, elapsed)
                    Log.i(
                        TAG,
                        "slow=$slow sensor_ns=$timestamp size=$dimensions rotation=$rotation " +
                            "preprocess_ms=${ms(prepared - started)} inference_ms=${ms(inferred - inferenceStart)} " +
                            "callback_to_ui_ms=$elapsed",
                    )
                }
            }
        } catch (error: Exception) {
            reportFailure(error)
        } catch (error: UnsatisfiedLinkError) {
            reportFailure(error)
        }
    }

    private fun reportFailure(error: Throwable) {
        Log.e(TAG, "Camera classification failed", error)
        runOnUiThread {
            if (!isDestroyed) {
                analysis?.clearAnalyzer()
                output.setText(R.string.camera_error)
            }
        }
    }

    override fun onDestroy() {
        analysis?.clearAnalyzer()
        analyzerExecutor.execute { model?.close() }
        analyzerExecutor.shutdown()
        super.onDestroy()
    }

    private fun ms(nanoseconds: Long): Double = nanoseconds / 1_000_000.0

    companion object {
        private const val TAG = "CameraLab"
    }
}

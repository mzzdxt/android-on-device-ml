package dev.edgelearning.classifier

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.util.TypedValue
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import java.text.NumberFormat
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private lateinit var classifyButton: Button
    private lateinit var pickPhotoButton: Button
    private var flowersButton: Button? = null
    private lateinit var photoView: ImageView
    private lateinit var photo: Bitmap
    private lateinit var resultsText: TextView
    private var selectedUri: Uri? = null
    private val pickPhoto = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) loadPhoto(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        photo = assets.open("labrador.jpg").use { BitmapFactory.decodeStream(it) }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(20), dp(24), dp(24))
        }

        content.addView(TextView(this).apply {
            setText(R.string.app_name)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 26f)
        })
        photoView = ImageView(this).apply {
            setImageBitmap(photo)
            contentDescription = getString(R.string.sample_image_description)
            adjustViewBounds = true
            maxHeight = dp(300)
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        content.addView(photoView, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(16)
        })

        pickPhotoButton = Button(this).apply {
            setText(R.string.pick_photo)
            setOnClickListener { pickPhoto.launch("image/*") }
        }
        content.addView(pickPhotoButton)
        classifyButton = Button(this).apply {
            setText(R.string.run_classification)
            setOnClickListener { classify(photo) }
        }
        content.addView(classifyButton)
        val packagedAssets = assets.list("").orEmpty()
        val flowers = ClassifierModel.FLOWERS
        if (flowers.fileName in packagedAssets && flowers.labelsFile in packagedAssets) {
            flowersButton = Button(this).apply {
                setText(R.string.run_flowers_classification)
                setOnClickListener { classify(photo, flowers) }
                content.addView(this)
            }
        }
        content.addView(Button(this).apply {
            setText(R.string.open_camera)
            setOnClickListener { startActivity(Intent(this@MainActivity, CameraActivity::class.java)) }
        })
        content.addView(Button(this).apply {
            setText(R.string.open_face_mosaic)
            setOnClickListener { startActivity(Intent(this@MainActivity, FaceMosaicActivity::class.java)) }
        })
        resultsText = TextView(this).apply {
            setText(R.string.initial_status)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            accessibilityLiveRegion = TextView.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        content.addView(resultsText)

        setContentView(ScrollView(this).apply { addView(content) })
        savedInstanceState?.getString(SELECTED_URI)?.let { loadPhoto(Uri.parse(it)) }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putString(SELECTED_URI, selectedUri?.toString())
        super.onSaveInstanceState(outState)
    }

    private fun loadPhoto(uri: Uri) {
        setControlsEnabled(false)
        resultsText.setText(R.string.loading_photo)
        inferenceExecutor.execute {
            val decoded = try {
                contentResolver.decodePhoto(uri)
            } catch (error: Exception) {
                Log.w(TAG, "Photo decode failed", error)
                null
            }
            runOnUiThread {
                if (!isDestroyed) {
                    if (decoded == null) {
                        resultsText.setText(R.string.photo_load_failed)
                    } else {
                        selectedUri = uri
                        photo = decoded
                        photoView.setImageBitmap(photo)
                        photoView.contentDescription = getString(R.string.selected_photo_description)
                        resultsText.setText(R.string.initial_status)
                    }
                    setControlsEnabled(true)
                }
            }
        }
    }

    private fun classify(image: Bitmap, config: ClassifierModel = ClassifierModel.IMAGENET) {
        setControlsEnabled(false)
        resultsText.setText(R.string.running_status)
        inferenceExecutor.execute {
            val resultText = try {
                val predictions = LiteRtClassifier(assets, config).classify(image)
                predictions.forEachIndexed { rank, prediction ->
                    Log.i(TAG, "rank=${rank + 1} index=${prediction.classIndex} score=${prediction.score} label=${prediction.label}")
                }
                val percentFormat = NumberFormat.getPercentInstance().apply {
                    minimumFractionDigits = 2
                    maximumFractionDigits = 2
                }
                predictions.mapIndexed { rank, prediction ->
                    val displayRank: Int = rank + 1
                    getString(
                        R.string.prediction_row,
                        displayRank,
                        prediction.label,
                        percentFormat.format(prediction.score.toDouble()),
                    )
                }.joinToString("\n")
            } catch (error: Exception) {
                Log.e(TAG, "Classification failed", error)
                getString(R.string.classification_failed)
            } catch (error: UnsatisfiedLinkError) {
                Log.e(TAG, "LiteRT native library could not be loaded", error)
                getString(R.string.runtime_load_failed)
            }
            runOnUiThread {
                if (!isDestroyed) {
                    resultsText.text = resultText
                    setControlsEnabled(true)
                }
            }
        }
    }

    private fun setControlsEnabled(enabled: Boolean) {
        pickPhotoButton.isEnabled = enabled
        classifyButton.isEnabled = enabled
        flowersButton?.isEnabled = enabled
    }

    override fun onDestroy() {
        inferenceExecutor.shutdown()
        super.onDestroy()
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val TAG = "EdgeClassifier"
        private const val SELECTED_URI = "selectedUri"
    }
}

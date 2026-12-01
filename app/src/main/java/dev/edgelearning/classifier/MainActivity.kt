package dev.edgelearning.classifier

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import android.util.TypedValue
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.text.NumberFormat
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private lateinit var classifyButton: Button
    private lateinit var resultsText: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val image = assets.open("labrador.jpg").use { BitmapFactory.decodeStream(it) }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(20), dp(24), dp(24))
        }

        content.addView(TextView(this).apply {
            setText(R.string.app_name)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 26f)
        })
        content.addView(ImageView(this).apply {
            setImageBitmap(image)
            contentDescription = getString(R.string.sample_image_description)
            adjustViewBounds = true
            maxHeight = dp(300)
            scaleType = ImageView.ScaleType.FIT_CENTER
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(16)
        })

        classifyButton = Button(this).apply {
            setText(R.string.run_classification)
            setOnClickListener { classify(image) }
        }
        content.addView(classifyButton)
        resultsText = TextView(this).apply {
            setText(R.string.initial_status)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            accessibilityLiveRegion = TextView.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        content.addView(resultsText)

        setContentView(ScrollView(this).apply { addView(content) })
    }

    private fun classify(image: Bitmap) {
        classifyButton.isEnabled = false
        resultsText.setText(R.string.running_status)
        inferenceExecutor.execute {
            val resultText = try {
                val predictions = LiteRtClassifier(assets).classify(image)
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
                    classifyButton.isEnabled = true
                }
            }
        }
    }

    override fun onDestroy() {
        inferenceExecutor.shutdown()
        super.onDestroy()
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val TAG = "EdgeClassifier"
    }
}

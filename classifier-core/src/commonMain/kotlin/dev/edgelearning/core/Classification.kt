package dev.edgelearning.core

data class Prediction(val classIndex: Int, val label: String, val score: Float)

fun interface ClassificationEngine {
    fun scores(input: FloatArray): FloatArray
}

class ImageClassifier(
    private val engine: ClassificationEngine,
    private val labels: List<String>,
) {
    fun classify(input: FloatArray): List<Prediction> = topPredictions(engine.scores(input), labels, 3)
}

fun topPredictions(scores: FloatArray, labels: List<String>, limit: Int): List<Prediction> {
    check(scores.size == labels.size) { "The score and label counts differ." }
    check(scores.all { it.isFinite() }) { "The model returned non-finite scores." }

    return scores.indices
        .sortedByDescending { scores[it] }
        .take(limit)
        .map { index -> Prediction(index, labels[index], scores[index]) }
}
